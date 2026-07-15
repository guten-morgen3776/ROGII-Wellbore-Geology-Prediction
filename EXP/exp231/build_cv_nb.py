"""
exp231 — Kaggle GPU ノート(exp231_gpu_pf_cv.ipynb)を生成する。

ノートの中身(1 本完結):
  [1] GPU preflight(CUDA 無しなら即停止。exp230 の教訓: 静かに劣化させない)
  [2] 773 井を prep → **GPU PF**(exp180 カーネル継承 = exp219/gpu 版)で
        base(scale 3/5/8/12 + seed std) と combined(REF=1, scale 5) を計算
      → PF 特徴 7 列を exp034 点順に組み立て(beam/selector 係数は行列に同梱済 = CPU/GPU 両アームで同一)
  [3] CatBoost(GPU, deployed combo params)を **exp218 と同一プロトコル**で 5-fold OOF 学習
      × arm{pf_cpu(=現行), pf_gpu(=差替)} × config{aug_top50, aug_top30, top50+exp195+pf}
  [4] apply_pp → 773 井 honest pooled RMSE(+ exp041 blend)→ 表・図・CSV

  EXP/exp008/.venv/bin/python EXP/exp231/build_cv_nb.py
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "exp231_gpu_pf_cv.ipynb")

ENGINE_SRC = open(os.path.join(HERE, "pf_gpu_engine231.py")).read()

# pf_common の自動探索(glob フォールバック)は **埋め込み時に潰す**。
# CLAUDE.md の運用ルール: パスは冒頭「パス設定」セル 1 つに集約し、自動探索は使わない。
_PFC = open(os.path.join(ROOT, "EXP", "exp160", "pf_common.py")).read()
_A = _PFC.index("def find_input_dir():")
_B = _PFC.index("def train_dir():")
PFCOMMON_SRC = _PFC[:_A] + (
    'def find_input_dir():\n'
    '    """★exp231: 自動探索を廃し、冒頭パス設定セルの COMP_DIR を返すだけにした(NB 運用ルール)。"""\n'
    '    return COMP_DIR\n\n\n'
) + _PFC[_B:]

# ★`__file__` を使う行を除去する。**NB のセルには `__file__` が無い**ので NameError になる。
#   これらは元 find_input_dir の探索候補(_ROOT/input)を組むためだけの行で、上の置換で dead code。
PFCOMMON_SRC = "\n".join(l for l in PFCOMMON_SRC.splitlines()
                         if "__file__" not in l and not l.startswith(("_HERE =", "_ROOT ="))) + "\n"

assert "/kaggle/input/" not in PFCOMMON_SRC, "pf_common の探索候補が残っている"
assert "__file__" not in PFCOMMON_SRC and "_ROOT" not in PFCOMMON_SRC, "__file__/_ROOT が残っている"
assert "__file__" not in ENGINE_SRC, "engine に __file__ が残っている"


MD0 = r"""# exp231 — exp218 CatBoost の **PF 特徴を GPU 版に差し替え**て 773 井 honest CV を測る

exp218 の CB(deployed combo, LB **8.011**)が食っている PF 特徴は、いま **exp160 CPU numba PF**(MT19937)で作られている。
これを **GPU PF**(numba.cuda / xoroshiro128p)で作り直し、**学習器・特徴セット・点集合・fold・早期停止・後処理・blend を
一切変えずに** 773 井 honest CV がどう動くかを測る。

**なぜやるか**([EXP/exp230/README.md](../exp230/README.md)): exp230 の新律速は CB アームの**テスト特徴生成**
(per-well の 128seed×500particle CPU PF = **90〜135 分**)。GPU PF アームは同じ隠し井の `combined` を**既に計算済**で流用できるが、
**CB は numba-MT 実現値で学習済**なので train/test の実現がズレる → 使えない。**train 特徴も GPU で作り直して CB を再学習すれば
そのズレが消え、exp230 は ≈3.0-3.5h → ≈1.7h になる。** 本 NB はその前提となる「CV 中立性」の実測。

**判定**: `pf_gpu` が `pf_cpu` に対して **wash(±0.05 程度)なら GO**(exp186: numba↔GPU 差は RNG stream 実現差で期待値中立)。
明確に悪化するなら NO-GO(= GPU PF 流用は諦め、CPU PF を回し続ける)。

## 🔌 アタッチが必要な外部データセット

| データセット | Kaggle 上の絶対パス | 要否 |
|---|---|---|
| **コンペデータ** | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | **必須**(GPU PF の入力 = hz/typewell CSV) |
| **exp231 matrix** | `/kaggle/input/exp231-matrix/exp231_matrix.npz` | **必須**(665MB。特徴 X・target・well・fold・ES holdout・d41・beam・selector 係数) |

- matrix 生成元 = ローカル `EXP/exp231/build_matrix231.py`。**exp218 と bit 同一の fold/ES 分割**を焼き込み済。
- **Accelerator = GPU**(T4/P100)。**GPU が無いと [1] で即停止**する(静かに CPU 劣化させない)。

## 📤 出力(→ `/kaggle/working`)

| ファイル | 中身 | 用途 |
|---|---|---|
| **`exp231_matrix_gpu.npz`** | 入力 matrix と**同一スキーマ**で **PF 列だけ GPU 版に差し替えた学習行列**(X/target/well/folds/es_wells/d41…)。`pf_source="gpu"` を刻印 | ★**学習データの流用**。後続 NB は `MATRIX_PATH` をこれに向けるだけで GPU-PF 学習を再現できる |
| **`exp231_pf_gpu_feats.npz`** | GPU PF **7 列**(3,783,989 点, exp034 点順)+ 井スライス(`wells/w_start/w_end/last`)+ メタ | ★軽い方。既存の行列に列だけ差し込みたい場合 |
| `exp231_results.csv` / `fig_exp231_cv.png` | 773 井 honest CV の結果表・図 | 判定 |
"""


CELL_PATHS = r'''# ========================== 🗂️ パス設定(ここだけ直せば全て済む) ==========================
import os

COMP_DIR    = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
MATRIX_PATH = "/kaggle/input/exp231-matrix/exp231_matrix.npz"
OUT_DIR     = "/kaggle/working"

# ---- PF(GPU)設定: exp170 の CPU PF と同一の意味論 ----
N_SEEDS   = 128          # exp170 と同じ(SeedSequence(12345) 128 seed の GPU 対応物)
PREC      = "f32"        # exp180/exp219/exp230 の deploy 設定(T4 で f64 は ~30x 遅い)
RNG_SEED  = 12345
SCALES    = (3.0, 5.0, 8.0, 12.0)     # likpf 多スケール(5.0 = base)

# ---- CatBoost: exp218 の **deployed combo**(LB 8.011 を出した設定) ----
CB_PARAMS = dict(depth=4, learning_rate=0.03, l2_leaf_reg=1, border_count=254)
ES_MAXCAP, OD_WAIT = 4000, 150        # exp218 と同一の早期停止プロトコル

# ---- 走らせる arm × config ----
ARMS    = ["pf_cpu", "pf_gpu"]                          # pf_cpu = 現行(exp160 CPU PF)= 基準
CONFIGS = ["aug_top50", "aug_top30", "top50+exp195+pf"] # aug_top50 = deployed(exp218 CB-GPU combo = 8.2251)

# ---- ★出力: GPU PF で作った学習データを後で流用するため必ず保存する ----
SAVE_PF_FEATS   = True   # exp231_pf_gpu_feats.npz  … GPU PF 7 列(+点順メタ)。軽い(~100MB)
SAVE_GPU_MATRIX = True   # exp231_matrix_gpu.npz    … 入力 matrix の PF 列を GPU 版に差し替えた**学習行列そのもの**
                         #   → 後続 NB は MATRIX_PATH をこれに向けるだけで GPU-PF 学習を再現できる(~650MB)

# 参照値(exp218。同一 config・同一 CB params・同一 GPU エンジン)
REF_CV = {"aug_top50": 8.2251}    # → LB 8.011

for p in (COMP_DIR, MATRIX_PATH):
    print(("OK   " if os.path.exists(p) else "⚠ MISSING ") + p)
os.makedirs(OUT_DIR, exist_ok=True)
'''


CELL_PREFLIGHT = r'''# ===================== [1] GPU preflight(無ければ即停止) =====================
# exp230 の教訓: GPU 無しで走らせると「静かに劣化した結果」が出る。冒頭数秒で落とす。
from numba import cuda
assert cuda.is_available(), "❌ CUDA が見えない。Accelerator=GPU にしてください(CPU では PF が別物になる)"

_name = cuda.get_current_device().name          # numba のバージョンで bytes / str の両方があり得る
if isinstance(_name, bytes):
    _name = _name.decode()
print("CUDA OK:", _name)

import numba, catboost, numpy as np, pandas as pd
print("numba", numba.__version__, "| catboost", catboost.__version__, "| numpy", np.__version__)
'''


CELL_ENGINE = "# ===================== [2a] GPU PF エンジン(EXP/exp231/pf_gpu_engine231.py を埋め込み) =====================\n" \
              + ENGINE_SRC


CELL_PFCOMMON = (
    "# ============ [2b] prep_well 等(EXP/exp160/pf_common.py を埋め込み。探索は COMP_DIR に置換済) ============\n"
    + PFCOMMON_SRC
)


CELL_PF = r'''# ===================== [2c] 773 井の PF 特徴を GPU で作り直す =====================
import time, json
import numpy as np

t0 = time.time()
Z = np.load(MATRIX_PATH, allow_pickle=True)
wells   = Z["wells"].astype(str)          # 773(exp034 点順の井ブロック順)
w_start = Z["w_start"].astype(np.int64)
w_end   = Z["w_end"].astype(np.int64)
last_w  = Z["last"].astype(np.float64)    # 井ごと persistence(= last_known_tvt)
beam_d  = Z["beam_d"].astype(np.float64)  # 点ごと (beam − last)。**PF ではないので両アーム共通**
sel_sc  = Z["sel_scale"].astype(np.float64)
sel_bw  = Z["sel_beam_w"].astype(np.float64)
sel_hw  = Z["sel_hold_w"].astype(np.float64)
target  = Z["target"].astype(np.float64)
feats   = [str(c) for c in Z["feats"]]
PF_COLS = [str(c) for c in Z["pf_cols"]]
NPTS    = len(target)
print(f"matrix: {NPTS:,} pts / {len(wells)} wells / {len(feats)} feats  ({time.time()-t0:.0f}s)")

# ---- prep(+ combined 用の自ビルド参照)----
t0 = time.time()
preps = {}
for i, wid in enumerate(wells):
    S = prep_well(wid, os.path.join(COMP_DIR, "train"))
    assert S is not None, f"prep failed: {wid}"
    a, b = w_start[i], w_end[i]
    assert len(S["md_v"]) == b - a, f"{wid}: n {len(S['md_v'])} != slice {b-a}"
    assert abs(S["last_tvt"] - last_w[i]) < 1e-6, f"{wid}: last_tvt mismatch"
    # 点順アラインメント検算(exp170 と同一: method 非依存 target = true − last)
    assert np.max(np.abs((S["true"] - S["last_tvt"]) - target[a:b])) < 5e-2, f"{wid}: target misaligned"
    hw, _tw = load_well(wid, os.path.join(COMP_DIR, "train"))
    ev = hw["TVT_input"].isna().values
    S.update(build_setup(hw, int(ev.sum()), hw["X"].values[ev], hw["Y"].values[ev]))
    preps[wid] = S
n_build = sum(preps[w].get("has_build", False) for w in wells)
print(f"prep done: {len(preps)} wells, has_build={n_build}  ({time.time()-t0:.0f}s)")

# ---- GPU PF: base(4 scale + seed std) と combined(REF=1, scale 5) ----
t0 = time.time()
E_base = build_momentum_engine("base", pn_mult=1.0, prec=PREC, rng_seed=RNG_SEED)
B = E_base["run_batched"](preps, list(wells), n_seeds=N_SEEDS, scales=SCALES, with_std=True)
print(f"GPU PF base done ({time.time()-t0:.0f}s)")

t0 = time.time()
E_comb = build_momentum_engine("combined", pn_mult=1.0, prec=PREC, rng_seed=RNG_SEED)
C = E_comb["run_batched"](preps, list(wells), n_seeds=N_SEEDS, scales=(5.0,))
print(f"GPU PF combined done ({time.time()-t0:.0f}s)")

# ---- 7 列を exp034 点順に組み立て ----
SCALE2COL = {3.0: "pf_lik_s3_d", 5.0: "pf_base_d", 8.0: "pf_lik_s8_d", 12.0: "pf_lik_s12_d"}
G = {c: np.full(NPTS, np.nan, np.float32) for c in PF_COLS}
for i, wid in enumerate(wells):
    a, b = w_start[i], w_end[i]
    pers = last_w[i]
    for s, col in SCALE2COL.items():
        G[col][a:b] = (B[wid][s] - pers).astype(np.float32)
    G["pf_combined_d"][a:b] = (C[wid][5.0] - pers).astype(np.float32)
    G["pf_seedstd"][a:b] = B[wid]["std"].astype(np.float32)
    # selector = (1−hold)·[(1−bw)·base_s + bw·beam] + hold·last  ⇒  delta 空間では下式
    # (ローカル build_matrix231.py で cached CPU 版を max|Δ|=7e-6 で再構成できることを検証済)
    s_key = float(round(sel_sc[i]))
    base_s_d = B[wid][s_key if s_key in SCALES else 5.0] - pers
    G["pf_selector_d"][a:b] = ((1 - sel_hw[i]) * ((1 - sel_bw[i]) * base_s_d
                                                  + sel_bw[i] * beam_d[a:b])).astype(np.float32)

for c in PF_COLS:
    assert np.isfinite(G[c]).all(), f"{c} に NaN/inf"

# ---- 健全性: CPU 版との比較(同一手法・RNG 違いなので高相関のはず。standalone RMSE も出す) ----
Xcpu = Z["X"]
print("\n列                 corr(CPU,GPU)   RMSE_cpu   RMSE_gpu   (PF standalone; persistence=15.9099)")
for c in PF_COLS:
    xc = Xcpu[:, feats.index(c)].astype(np.float64)
    xg = G[c].astype(np.float64)
    r = float(np.corrcoef(xc, xg)[0, 1])
    if c == "pf_seedstd":
        print(f"  {c:16} {r:+.4f}      (spread 列: mean {xc.mean():.3f} → {xg.mean():.3f})")
    else:
        rc = float(np.sqrt(np.mean((xc - target) ** 2)))
        rg = float(np.sqrt(np.mean((xg - target) ** 2)))
        print(f"  {c:16} {r:+.4f}      {rc:7.4f}    {rg:7.4f}   ({rg-rc:+.4f})")

# =========================================================================================
# ★出力: GPU PF で作った学習データ(後続 exp で流用する)
# =========================================================================================
META = dict(engine="exp219/gpu momentum kernel (= exp180 fused kernel を verbatim 継承)",
            n_seeds=N_SEEDS, prec=PREC, rng_seed=RNG_SEED, scales=list(SCALES),
            variants="base(REF=0) + combined(REF=1, 自ビルド×型井 ramp)",
            point_order="exp034 canonical (773 wells, 3,783,989 pts)",
            note="delta 規約 = pred − last_known_tvt。pf_seedstd だけ spread(delta でない)。"
                 "pf_selector_d は beam(CPU 決定論)を matrix から流用して合成。")

if SAVE_PF_FEATS:
    t0 = time.time()
    p = os.path.join(OUT_DIR, "exp231_pf_gpu_feats.npz")
    np.savez_compressed(
        p,
        # 点順メタを同梱して自己記述にする(exp034 点順・井スライス・persistence)
        wells=wells, w_start=w_start, w_end=w_end, last=last_w,
        pf_cols=np.array(PF_COLS), meta=np.array(json.dumps(META, ensure_ascii=False)),
        **{c: G[c] for c in PF_COLS},
    )
    print(f"\n★saved {p}  ({os.path.getsize(p)/1e6:.0f} MB, {time.time()-t0:.0f}s)")
    print("   = GPU PF 7 列(3,783,989 点, exp034 点順)+ 井スライス。後続 exp はこれを attach すれば足りる。")

if SAVE_GPU_MATRIX:
    t0 = time.time()
    p = os.path.join(OUT_DIR, "exp231_matrix_gpu.npz")
    payload = {k: Z[k] for k in Z.files}          # 入力 matrix の全キーを引き継ぐ
    Xg = Xcpu.copy()
    for c in PF_COLS:                              # PF 列だけ GPU 版に差し替え
        Xg[:, feats.index(c)] = G[c]
    payload["X"] = Xg
    payload["pf_source"] = np.array("gpu")         # ★CPU 版 matrix と取り違えないための刻印
    payload["meta"] = np.array(json.dumps(META, ensure_ascii=False))
    np.savez_compressed(p, **payload)
    del payload, Xg
    print(f"★saved {p}  ({os.path.getsize(p)/1e6:.0f} MB, {time.time()-t0:.0f}s)")
    print("   = 入力 matrix と同一スキーマで PF 列だけ GPU 版。後続 NB は MATRIX_PATH をこれに向けるだけ。")
'''


CELL_TRAIN = r'''# ===================== [3] CatBoost(GPU)を exp218 と同一プロトコルで学習 =====================
import time
import numpy as np
from catboost import CatBoostRegressor

well  = Z["well"].astype(str)
folds = Z["folds"].astype(np.int64)
d41   = Z["d41"].astype(np.float64)
ES_WELLS = {f: Z[f"es_wells_f{f}"].astype(str) for f in range(5)}
CFG_IDX  = {c: Z[f"cfg_{c}"].astype(np.int64) for c in CONFIGS}

PP = dict(alpha=1.0, tau=85.0, w_pf=0.09)          # exp071/exp218 と同一
I_MD, I_PF = feats.index("md_since"), feats.index("pf_ancc_delta")
md_since  = Xcpu[:, I_MD].astype(np.float64)
pf_ancc_d = Xcpu[:, I_PF].astype(np.float64)       # ★継承 base 由来の別系統 PF。後処理用で **差替対象外**


def apply_pp(model_delta, alpha, tau, w_pf):
    d = model_delta * (1 - w_pf) + pf_ancc_d * w_pf
    d = d * (1.0 - np.exp(-np.maximum(md_since, 0.0) / tau))
    return d * alpha


def decomp(residual):
    df = pd.DataFrame({"w": well, "r": residual})
    mu = df.groupby("w")["r"].transform("mean").values
    b, wi = np.mean(mu ** 2), np.mean((residual - mu) ** 2)
    return np.sqrt(b), np.sqrt(wi)


WS = np.round(np.arange(0.0, 1.0001, 0.05), 2)


def evaluate(d_sub1):
    pp = float(np.sqrt(np.mean((d_sub1 - target) ** 2)))
    wb, bb = min(((w, float(np.sqrt(np.mean((w * d41 + (1 - w) * d_sub1 - target) ** 2)))) for w in WS),
                 key=lambda x: x[1])
    b, wi = decomp(d_sub1 - target)
    return dict(pp=pp, between=b, within=wi, best_blend=bb, w_best=wb)


def build_X(arm, cfg):
    """arm=pf_cpu は matrix の X をそのまま、pf_gpu は PF 7 列だけ GPU 版で上書き。"""
    idx = CFG_IDX[cfg]
    X = np.ascontiguousarray(Xcpu[:, idx])
    if arm == "pf_gpu":
        names = [feats[i] for i in idx]
        for k, nm in enumerate(names):
            if nm in PF_COLS:
                X[:, k] = G[nm]
    return X, [feats[i] for i in idx]


rows = []
for cfg in CONFIGS:
    for arm in ARMS:
        t0 = time.time()
        X, names = build_X(arm, cfg)
        npf = sum(n in PF_COLS for n in names)
        pred = np.zeros(NPTS, np.float64)
        iters = []
        for f in range(5):
            te = folds == f
            es = np.isin(well, ES_WELLS[f]) & ~te      # exp218 と bit 同一の ES holdout
            fit = ~te & ~es
            m = CatBoostRegressor(loss_function="RMSE", iterations=ES_MAXCAP,
                                  task_type="GPU", devices="0", random_seed=0,
                                  od_type="Iter", od_wait=OD_WAIT, use_best_model=True,
                                  allow_writing_files=False, verbose=False, **CB_PARAMS)
            m.fit(X[fit], target[fit].astype(np.float32),
                  eval_set=(X[es], target[es].astype(np.float32)))
            pred[te] = m.predict(X[te])
            iters.append(int(m.get_best_iteration()))
            del m
        raw = float(np.sqrt(np.mean((pred - target) ** 2)))
        ev = evaluate(apply_pp(pred, **PP))
        rows.append(dict(config=cfg, arm=arm, n_pf_cols=npf, raw=raw, **ev,
                         best_iter=int(np.mean(iters)), sec=int(time.time() - t0)))
        print(f"[{cfg:16} {arm:6}] pf列={npf}  raw={raw:.4f}  pp={ev['pp']:.4f}  "
              f"blend={ev['best_blend']:.4f}  iters~{np.mean(iters):.0f}  ({time.time()-t0:.0f}s)")
        del X

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT_DIR, "exp231_results.csv"), index=False)
print("\nsaved exp231_results.csv")
'''


CELL_REPORT = r'''# ===================== [4] 結果(773 井 honest CV)と判定 =====================
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

piv = res.pivot(index="config", columns="arm", values="pp").reindex(CONFIGS)
piv["Δ(gpu−cpu)"] = piv["pf_gpu"] - piv["pf_cpu"]
piv["n_pf_cols"] = [int(res[(res.config == c)].n_pf_cols.iloc[0]) for c in CONFIGS]
print("=== exp231: 773井 honest tw-fold OOF pooled RMSE (CatBoost GPU, deployed combo params) ===")
print(piv.to_string(float_format=lambda x: f"{x:.4f}"))

for c, ref in REF_CV.items():
    if c in piv.index:
        got = piv.loc[c, "pf_cpu"]
        print(f"\n[ハーネス健全性] {c}: pf_cpu = {got:.4f}  vs exp218 参照 {ref:.4f}  (Δ={got-ref:+.4f})")
        print("  → |Δ| が 0.01 以内なら exp218 と同一パスを再現できている(GPU CB の非決定性ぶんは残る)")

d50 = piv.loc["aug_top50", "Δ(gpu−cpu)"] if "aug_top50" in piv.index else float("nan")
print(f"\n★判定(deployed aug_top50): Δ(gpu−cpu) = {d50:+.4f} ft")
print("   wash(|Δ|≲0.05) → 🟢 GO: exp230 で GPU PF を CB にも流用でき、テスト特徴生成 90-135分 を削れる")
print("   明確に悪化        → 🔴 NO-GO: CB は CPU PF のまま維持")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
ax = axes[0]
x = np.arange(len(CONFIGS)); wbar = 0.35
for k, arm in enumerate(ARMS):
    v = [float(piv.loc[c, arm]) for c in CONFIGS]
    ax.bar(x + (k - 0.5) * wbar, v, wbar, label=arm,
           color={"pf_cpu": "#888888", "pf_gpu": "#d1495b"}[arm])
    for i, vv in enumerate(v):
        ax.text(x[i] + (k - 0.5) * wbar, vv + 0.004, f"{vv:.3f}", ha="center", fontsize=8, rotation=90)
if "aug_top50" in REF_CV:
    ax.axhline(REF_CV["aug_top50"], color="crimson", ls=":", lw=1.2,
               label=f"exp218 CB-GPU aug_top50 = {REF_CV['aug_top50']:.3f} (LB 8.011)")
ax.set_xticks(x); ax.set_xticklabels(CONFIGS, rotation=12, ha="right")
ax.set_ylabel("honest tw-fold OOF pooled RMSE [ft]")
ax.set_title("exp231: PF特徴 CPU(exp160) → GPU(exp180/219) 差替")
allv = [float(piv.loc[c, a]) for c in CONFIGS for a in ARMS]
ax.set_ylim(min(allv) - 0.08, max(allv) + 0.08); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

ax = axes[1]
d = [float(piv.loc[c, "Δ(gpu−cpu)"]) for c in CONFIGS]
ax.barh(np.arange(len(CONFIGS)), d, color=["#2a9d8f" if v <= 0 else "#e76f51" for v in d])
for i, v in enumerate(d):
    ax.text(v + (0.002 if v >= 0 else -0.002), i, f"{v:+.4f}", va="center",
            ha="left" if v >= 0 else "right", fontsize=9)
ax.axvline(0, color="k", lw=1)
ax.axvspan(-0.05, 0.05, color="green", alpha=0.10, label="wash 帯(±0.05)= GO")
ax.set_yticks(np.arange(len(CONFIGS))); ax.set_yticklabels(CONFIGS)
ax.set_xlabel("Δ pooled RMSE (pf_gpu − pf_cpu) [ft]   ← 負が改善")
ax.set_title("差分(正体は RNG stream 実現差: exp186)")
ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig_exp231_cv.png"), dpi=130)
print("\nsaved fig_exp231_cv.png")
'''


def nb(cells):
    out = []
    for kind, src in cells:
        if kind == "md":
            out.append(dict(cell_type="markdown", metadata={}, source=src.splitlines(keepends=True)))
        else:
            out.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                            source=src.splitlines(keepends=True)))
    return dict(cells=out, metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        language_info=dict(name="python", version="3.11"),
        accelerator="GPU"), nbformat=4, nbformat_minor=5)


def main():
    cells = [
        ("md", MD0),
        ("code", CELL_PATHS),
        ("code", CELL_PREFLIGHT),
        ("code", CELL_ENGINE),
        ("code", CELL_PFCOMMON),
        ("code", CELL_PF),
        ("code", CELL_TRAIN),
        ("code", CELL_REPORT),
    ]
    with open(OUT, "w") as f:
        json.dump(nb(cells), f, indent=1)

    # --- 生成物の自己検査 ---
    txt = json.dumps(nb(cells))
    assert "glob(" not in CELL_PF and "find_input_dir()" not in CELL_PF, "パスは COMP_DIR に集約すること"
    assert "cache=True" not in ENGINE_SRC, "NB 内 njit の cache=True は Kaggle で失敗する(cuda.jit は無関係だが念のため)"
    for must in ("COMP_DIR", "MATRIX_PATH", "build_momentum_engine", "with_std=True",
                 "task_type=\\\"GPU\\\"", "od_wait=OD_WAIT"):
        assert must.replace('\\"', '"') in txt.replace('\\"', '"'), f"missing: {must}"
    print(f"[done] {OUT}  ({len(cells)} cells, {os.path.getsize(OUT)/1e3:.0f} KB)")
    print("  attach: コンペデータ + exp231_matrix.npz(665MB) / Accelerator=GPU")


if __name__ == "__main__":
    main()
