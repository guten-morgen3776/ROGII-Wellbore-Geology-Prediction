"""
exp218 CatBoost GPU 軽チューニング用ノート(tune_catboost_gpu.ipynb)を生成する。

方針:
  - 学習入力は exp218_tuning_matrix.npz(build_tuning_matrix.py, Kaggle にアップロード)1 つだけ。
    2GB parquet も exp041 combiner も不要。fold/ES holdout は exp218 と bit 同一で固定済。
  - honest tw-fold OOF(exp218 と同一プロトコル)を GPU CatBoost で回す。engine=GPU の差だけが変数。
  - ★同一エンジン基準: まず「exp218 引き継ぎ params の GPU baseline」を測り、以降の全 config は
    それとの Δ で採否を見る([[exp141]] 同一エンジン比較 / [[exp145]] 単一fold罠回避=全 config full 5-fold)。
  - 主要 param のみ座標スイープ(depth / learning_rate / l2_leaf_reg / min_data_in_leaf +少数の副次)。

  EXP/exp008/.venv/bin/python EXP/exp218/build_tune_nb.py
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tune_catboost_gpu.ipynb")

MD0 = r"""# exp218 — CatBoost **GPU** 軽チューニング(honest tw-fold OOF, 773井)

exp218 で「HGB→CB は aug 系で honest CV −0.10〜0.12(利得は within 成分)」と判明。ここでは **CatBoost の主要 param のみ**を
GPU で軽くチューニングし、deployed config(**aug_top50**, HGB 8.3540 / CB-CPU 8.2548 / LB 8.139)を更に下げられるか測る。

**学習法・特徴・点集合・fold・早期停止 well-holdout・apply_pp・blend は exp218 と完全同一**(学習器 param だけ動かす)。

## 🔌 アタッチが必要な外部データセット(1 つだけ)

| データセット | Kaggle 上の絶対パス | 要否 |
|---|---|---|
| **exp218 tuning matrix** | `/kaggle/input/exp218-tuning-matrix/exp218_tuning_matrix.npz` | **必須**(これ1つで完結) |

- 生成元: ローカル `EXP/exp218/build_tuning_matrix.py`(483MB npz)。中身 = aug_top50 の 50 特徴 X(float32, 3.78M点) /
  target / well / folds(typewell 5-fold) / 各 fold の ES holdout well(exp218 と bit 同一) / d41(exp041 OOF, blend用) / 特徴名。
- **コンペデータ(competitions/...)は不要**(特徴は matrix に焼き込み済)。
- **Accelerator = GPU**(T4 か P100。CatBoost `task_type='GPU'`)。出力 = `exp218_tune_results.csv`(→ /kaggle/working)。
- ★アタッチ後、下の「パス設定」セルの `MATRIX_PATH` だけ実データセット slug に合わせれば全て通る(自動探索なし)。
"""

CELL_PATHS = r"""# ========================== 🗂️ パス設定(ここだけ直せば全て済む) ==========================
import os
# アップロードした tuning matrix データセットのパス(dataset slug に合わせて必要なら1行だけ変更)
MATRIX_PATH = "/kaggle/input/exp218-tuning-matrix/exp218_tuning_matrix.npz"
OUT_DIR     = "/kaggle/working"

# 対象 config: "aug_top50"(deployed, LB8.139 と直接比較) / "aug_top30"(CB-CPU 最良 8.2210)
CONFIG_NAME = "aug_top50"

# GPU / 学習設定(exp218 と同じ早期停止プロトコル)
GPU_DEVICES = "0"
ES_MAXCAP   = 4000      # 木数上限(早期停止が支配)
OD_WAIT     = 150       # native patience(= exp218 の HGB 3x50=150 相当)

for p in [MATRIX_PATH]:
    print(("OK   " if os.path.exists(p) else "⚠ MISSING ") + p)
os.makedirs(OUT_DIR, exist_ok=True)
print("CONFIG_NAME =", CONFIG_NAME)
"""

CELL_LOAD = r"""# ============================ ロード & 参照定数 ============================
import time, json
import numpy as np, pandas as pd

Z = np.load(MATRIX_PATH, allow_pickle=True)
Xall   = Z["X"]                      # (3.78M, 50) float32  aug_top50 の順
feats  = [str(c) for c in Z["feats"]]
tgt    = Z["target"].astype(np.float64)
well   = Z["well"].astype(str)
folds  = Z["folds"].astype(np.int64)
d41    = Z["d41"].astype(np.float64)
aug50  = [str(c) for c in Z["aug50"]]
aug30  = [str(c) for c in Z["aug30"]]
ES_WELLS = {f: Z[f"es_wells_f{f}"].astype(str) for f in range(5)}
assert aug30 == aug50[:30], "aug_top30 must be aug_top50 prefix"

# config -> 使う列(aug_top30 は aug_top50 の先頭30列)
NCOL = 30 if CONFIG_NAME == "aug_top30" else 50
X = np.ascontiguousarray(Xall[:, :NCOL])
print(f"X {X.shape}  points={len(tgt):,}  flat={np.sqrt(np.mean(tgt**2)):.4f} (exp001 flat=15.9099)")

# apply_pp に必要な列(feature list 内に必ず存在)
MI = feats.index("md_since"); PI = feats.index("pf_ancc_delta")
md_since = Xall[:, MI].astype(np.float64)
pf_delta = Xall[:, PI].astype(np.float64)

# exp218(ローカル CPU)の参照値
REF = {
    "aug_top50": dict(HGB=8.3540, CB_CPU=8.2548, LGB_CPU=8.3427, LB_HGB=8.139),
    "aug_top30": dict(HGB=8.3362, CB_CPU=8.2210, LGB_CPU=8.3833, LB_HGB=None),
}[CONFIG_NAME]
HGB_REF = REF["HGB"]; CB_CPU_REF = REF["CB_CPU"]
print(f"参照(local CPU): HGB={HGB_REF}  CB-CPU={CB_CPU_REF}  (採用: HGBから −0.1 以上)")

# apply_pp(exp071/exp218 と同一。α1/τ85/w_pf.09)
PP = dict(alpha=1.0, tau=85.0, w_pf=0.09)
def apply_pp(md_since, model_delta, pf_delta, alpha, tau, w_pf):
    d = model_delta * (1 - w_pf) + pf_delta * w_pf
    d = d * (1.0 - np.exp(-np.maximum(md_since, 0.0) / tau))
    return d * alpha

def pooled(x): return float(np.sqrt(np.mean((x - tgt) ** 2)))
def decomp(residual, well):
    dfd = pd.DataFrame({"w": well, "r": residual})
    mu = dfd.groupby("w")["r"].transform("mean").values
    bms, wms = np.mean(mu ** 2), np.mean((residual - mu) ** 2)
    return np.sqrt(bms), np.sqrt(wms)
WS = np.round(np.arange(0.0, 1.0001, 0.05), 2)
def evaluate(model_delta):
    d_sub1 = apply_pp(md_since, model_delta, pf_delta, **PP)
    pp = pooled(d_sub1)
    wb, bb = min(((w, pooled(w * d41 + (1 - w) * d_sub1)) for w in WS), key=lambda t: t[1])
    b, wi = decomp(d_sub1 - tgt, well)
    return dict(pp=pp, between=b, within=wi, best_blend=bb, w_best=wb)
"""

CELL_HARNESS = r"""# ==================== GPU CatBoost honest tw-fold OOF(exp218 プロトコル) ====================
from catboost import CatBoostRegressor

# 早期停止の ES holdout / test fold は matrix に焼き込んだ es_wells から再構成(exp218 と bit 同一)
MASKS = []
for f in range(5):
    es_mask = np.isin(well, ES_WELLS[f])
    te = folds == f
    fit_mask = (folds != f) & ~es_mask
    MASKS.append((te, fit_mask, es_mask))
    assert np.all(folds[es_mask] != f)
print("fold sizes:", [(int(te.sum()), int(fm.sum()), int(em.sum())) for te, fm, em in MASKS])

def train_cb_gpu(params, cap=ES_MAXCAP, od_wait=OD_WAIT, tag=""):
    y = tgt.astype(np.float32)
    pred = np.zeros(len(X), np.float64); iters = []
    for f, (te, fit_mask, es_mask) in enumerate(MASKS):
        t0 = time.time()
        m = CatBoostRegressor(loss_function="RMSE", task_type="GPU", devices=GPU_DEVICES,
                              iterations=cap, od_type="Iter", od_wait=od_wait,
                              use_best_model=True, allow_writing_files=False, verbose=False,
                              random_seed=0, **params)
        m.fit(X[fit_mask], y[fit_mask], eval_set=(X[es_mask], y[es_mask]))
        pred[te] = m.predict(X[te]); bi = int(m.get_best_iteration()); iters.append(bi)
        print(f"    {tag} fold{f}: best_iter={bi:4d} ({time.time()-t0:.0f}s)", flush=True)
    return pred, iters

# 引き継ぎベース(exp218 CB と同一の 1:1 マップ)
BASE = dict(depth=6, learning_rate=0.05, l2_leaf_reg=10.0, min_data_in_leaf=40, border_count=254)
print("BASE params (exp218 inherited):", BASE)
"""

CELL_BASELINE = r"""# ============ GPU baseline(= exp218 引き継ぎ params)を先に確立(同一エンジン基準) ============
CACHE = {}
def run_cfg(name, override):
    if name in CACHE:
        return CACHE[name]
    cpath = os.path.join(OUT_DIR, f"oof_cb_{CONFIG_NAME}__{name}.npz")
    if os.path.exists(cpath):
        z = np.load(cpath); pred = z["pred"]; iters = list(z["iters"])
        print(f"[{name}] cached")
    else:
        params = dict(BASE); params.update(override)
        print(f"=== {name}: {override if override else '(baseline)'} ===", flush=True)
        pred, iters = train_cb_gpu(params, tag=name)
        np.savez_compressed(cpath, pred=pred, iters=np.array(iters))
    ev = evaluate(pred)
    row = dict(name=name, raw=float(np.sqrt(np.mean((pred - tgt) ** 2))),
               med_iter=int(np.median(iters)), **ev)
    CACHE[name] = row
    return row

t0 = time.time()
base_row = run_cfg("baseline", {})
GPU_BASE = base_row["pp"]
print(f"\n★ GPU baseline pp = {GPU_BASE:.4f}")
print(f"   vs HGB(local {HGB_REF}) : Δ={GPU_BASE-HGB_REF:+.4f}")
print(f"   vs CB-CPU(local {CB_CPU_REF}) : Δ={GPU_BASE-CB_CPU_REF:+.4f}  (GPU↔CPU エンジン差)")
print(f"   raw={base_row['raw']:.4f} within={base_row['within']:.3f} between={base_row['between']:.3f} "
      f"blend={base_row['best_blend']:.4f} med_iter={base_row['med_iter']} ({time.time()-t0:.0f}s)")
"""

CELL_SWEEP = r"""# ==================== 主要 param 座標スイープ(各 full 5-fold, 逐次キャッシュ) ====================
# baseline から 1 軸ずつ動かす(軽チューニング)。採否は「同一エンジン GPU baseline との Δ」で読む。
SWEEP = [
    ("depth4",     dict(depth=4)),
    ("depth8",     dict(depth=8)),
    ("depth10",    dict(depth=10)),
    ("lr0.03",     dict(learning_rate=0.03)),
    ("lr0.10",     dict(learning_rate=0.10)),
    ("l2_1",       dict(l2_leaf_reg=1.0)),
    ("l2_3",       dict(l2_leaf_reg=3.0)),
    ("l2_30",      dict(l2_leaf_reg=30.0)),
    ("minleaf1",   dict(min_data_in_leaf=1)),
    ("minleaf20",  dict(min_data_in_leaf=20)),
    ("border128",  dict(border_count=128)),
    ("bern0.8",    dict(bootstrap_type="Bernoulli", subsample=0.8)),
]
rows = [base_row]
for name, ov in SWEEP:
    r = run_cfg(name, ov)
    rows.append(r)
    print(f"  -> {name:12} pp={r['pp']:.4f}  Δgpu_base={r['pp']-GPU_BASE:+.4f}  "
          f"Δhgb={r['pp']-HGB_REF:+.4f}  within={r['within']:.3f} blend={r['best_blend']:.4f} it={r['med_iter']}",
          flush=True)
res = pd.DataFrame(rows)
"""

CELL_COMBO = r"""# ==================== ベスト軸の合成(combo)+ 結果整理 ====================
# 各軸で GPU baseline を最も下げた設定を集めて 1 つに合成 → full 5-fold で確認。
axis_of = {"depth4":"depth","depth8":"depth","depth10":"depth","lr0.03":"lr","lr0.10":"lr",
           "l2_1":"l2","l2_3":"l2","l2_30":"l2","minleaf1":"minleaf","minleaf20":"minleaf",
           "border128":"border","bern0.8":"bootstrap"}
sweep_map = dict(SWEEP)
best_combo = {}
for axis in ["depth","lr","l2","minleaf"]:
    cands = [r for r in rows if r["name"] in axis_of and axis_of[r["name"]] == axis]
    cand_names = [c["name"] for c in cands] + ["baseline"]
    best = min([r for r in rows if r["name"] in cand_names], key=lambda r: r["pp"])
    if best["name"] != "baseline":
        best_combo.update(sweep_map[best["name"]])
print("best-of-axis combo override:", best_combo if best_combo else "(baseline 最良)")

if best_combo:
    r = run_cfg("combo", best_combo); rows.append(r)
    print(f"  -> combo       pp={r['pp']:.4f}  Δgpu_base={r['pp']-GPU_BASE:+.4f}  Δhgb={r['pp']-HGB_REF:+.4f}")
res = pd.DataFrame(rows).sort_values("pp").reset_index(drop=True)
res["d_gpu_base"] = res["pp"] - GPU_BASE
res["d_hgb"] = res["pp"] - HGB_REF
res.to_csv(os.path.join(OUT_DIR, f"exp218_tune_results_{CONFIG_NAME}.csv"), index=False)
show = res[["name","raw","pp","d_gpu_base","d_hgb","within","between","best_blend","w_best","med_iter"]]
print(f"\n=== exp218 GPU CatBoost tuning ({CONFIG_NAME}) — pp 昇順 ===")
print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

best = res.iloc[0]
print(f"\n★ best = {best['name']}  pp={best['pp']:.4f}")
print(f"   vs GPU baseline {GPU_BASE:.4f} : Δ={best['pp']-GPU_BASE:+.4f}")
print(f"   vs HGB(local)   {HGB_REF:.4f} : Δ={best['pp']-HGB_REF:+.4f}  (採用ライン −0.1)")
print(f"   vs CB-CPU(local){CB_CPU_REF:.4f} : Δ={best['pp']-CB_CPU_REF:+.4f}")
"""

CELL_FIG = r"""# ==================== 図 (ASCII ラベル= Kaggle のフォント有無に依存せず文字化けしない) ====================
import matplotlib
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # あれば使う(無くても図は ASCII なので問題なし)
except Exception:
    pass
r = res.sort_values("pp")
fig, ax = plt.subplots(figsize=(12, 6))
colors = ["#d1495b" if n == "baseline" else ("#2ca02c" if n == "combo" else "#1f77b4") for n in r["name"]]
ax.bar(np.arange(len(r)), r["pp"], color=colors)
for i, (_, row) in enumerate(r.iterrows()):
    ax.text(i, row["pp"] + 0.002, f"{row['pp']:.3f}", ha="center", fontsize=7, rotation=90)
ax.axhline(GPU_BASE, color="#d1495b", ls=":", label=f"GPU baseline {GPU_BASE:.3f} (same-engine ref)")
ax.axhline(HGB_REF, color="k", ls="-", alpha=.5, label=f"HGB local {HGB_REF:.3f}")
ax.axhline(HGB_REF - 0.1, color="green", ls="--", alpha=.6, label="adopt line (HGB-0.1)")
ax.set_xticks(np.arange(len(r))); ax.set_xticklabels(r["name"], rotation=40, ha="right", fontsize=8)
ax.set_ylabel("honest tw-fold OOF pooled RMSE [ft]")
ax.set_title(f"exp218 GPU CatBoost light param tuning ({CONFIG_NAME})")
ax.legend(fontsize=8); ax.grid(alpha=.3, axis="y")
lo = r["pp"].min(); hi = min(r["pp"].max(), HGB_REF + 0.05)
ax.set_ylim(lo - 0.05, hi + 0.03)
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, f"fig_exp218_tune_{CONFIG_NAME}.png"), dpi=130)
plt.show()
print("saved csv + fig to", OUT_DIR)
"""

CELL_NOTE = r"""# ==================== 使い方メモ ====================
# 1) このノートは CONFIG_NAME="aug_top50"(deployed) がデフォルト。パス設定セルで "aug_top30" に変えて
#    もう一度 Run すれば CB-CPU 最良 config でも同じスイープが走る(キャッシュは config 別)。
# 2) 採否は ★同一エンジン(GPU baseline)との Δ で読む。HGB(local CPU)との絶対比較は −0.1 の採用ラインだが、
#    GPU↔CPU にはエンジン差(baseline セルの Δ)があるので、最終判断は「best config を submission NB(GPU)に載せて
#    LB で 8.139 と比較」。honest CV の best は候補選定用。
# 3) 単一 fold で param を選ばない([[exp145]] 罠)。本ノートは全 config full 5-fold。
"""

cells = [
    ("markdown", MD0),
    ("code", CELL_PATHS),
    ("code", CELL_LOAD),
    ("code", CELL_HARNESS),
    ("code", CELL_BASELINE),
    ("code", CELL_SWEEP),
    ("code", CELL_COMBO),
    ("code", CELL_FIG),
    ("code", CELL_NOTE),
]

def mkcell(kind, src):
    src = src if src.endswith("\n") else src + "\n"
    lines = src.splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}

nb = {
    "cells": [mkcell(k, s) for k, s in cells],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "nbformat": 4, "nbformat_minor": 5,
}
with open(OUT, "w") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", OUT, f"({len(cells)} cells)")
