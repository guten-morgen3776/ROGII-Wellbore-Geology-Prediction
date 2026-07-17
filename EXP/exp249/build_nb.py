#!/usr/bin/env python3
"""exp249: full249 × WARP × HMM の 3-arm convex blend 比率探索 NB を生成する。

★探索は「deploy 整合(= WARP を fold/seed 平均した状態)」で行う。
セルを Python 文字列として持ち、`blend_search.ipynb` を書き出す。
NB を直接編集せず、このビルダを編集 → 再実行すること。
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

CELLS: list[tuple[str, str]] = []


def md(src: str) -> None:
    CELLS.append(("markdown", src.strip("\n")))


def code(src: str) -> None:
    CELLS.append(("code", src.strip("\n")))


# ---------------------------------------------------------------- 0. 概要
md(r"""
# exp249 — full249 × WARP × HMM 3-arm convex blend 比率探索(★deploy 整合 = 平均後で探索)

## 背景

チームメイトの提出 [`rogii-full249-warp-v001.py`](rogii-full249-warp-v001.py) は
**full249 raw + WARP の 2-arm convex blend(`WARP_WEIGHT = 0.35`)** で
**CV 7.363 / public LB 6.761**(team 最良)を記録した。

[exp242](../exp242/README.md) の誤差相関監査より、**HMM は full249(level corr 0.472)・
WARP(hmm-warp 0.22)の双方から全アーム中最も独立**。3 本目のアームとして HMM を足せば上積みが期待できる。

## ★探索は「平均後」の WARP で行う(deploy 整合)

提出時の WARP は `load_bundle(warp_raw_bundle.pt)` → `predict_ensemble` = **5 fold モデルの平均**。
一方ふつうの honest OOF は **単一モデル(held-out fold の1本)**の予測なので、
**deploy より弱い状態で重みを最適化してしまう**(= WARP 重みが過小に出る)。
探索は deploy と同じ「平均後」のアームで行わなければ意味がない。

**問題**: bundle をそのまま train 井に当てると、各井は**自分を学習に使った 4 本にも予測される**ので
leak する([[exp137]] / [[exp210]] と同型の罠)。

**解決**: [exp229 idea5](../exp229/idea5/README.md) の **full 5-fold × 3seed multi-seed OOF**
(`results-5/oof_multiseed.npz`)を使う。これは井ごとに **その井を学習に使っていない**モデルを
S 本平均した honest な「平均後」予測なので、**deploy(5本平均, test 井は全モデルにとって未見)の
正しい代理**になる。S=1→2→3 の梯子で平均化の効果そのものも測れる。

## 実行環境

**ローカル実行**(Kaggle 不要)。学習なし・既存 OOF を読むだけで数十秒。

```bash
EXP/exp008/.venv/bin/python EXP/exp249/build_nb.py
EXP/exp008/.venv/bin/python -m nbconvert --to notebook --execute --inplace \
    EXP/exp249/blend_search.ipynb --ExecutePreprocessor.timeout=1800
```

## 入力アセット(すべてローカル。パスは次セルに集約)

| アーム | ファイル | 中身 | standalone |
|---|---|---|---|
| canonical | `EXP/exp178/arms178.npz` | well/target の正準順(整列基準) | — |
| **full249** | `EXP/exp242/artifacts/full/oof_full249.npz` | yiyu full249 の honest OOF([[exp242]] で bit 一致再現) | 7.877 |
| **warp(平均後)** | `EXP/exp229/idea5/results-5/oof_multiseed.npz` | ★5-fold × seed{49,1049,2049} の honest OOF(per_seed / ensemble) | S=1 11.250 / S=3 10.894 |
| warp(参考) | `EXP/exp207/oof_raw.npz` | exp207 単一モデル OOF(MPS run) | 11.309 |
| **hmm** | `EXP/exp223/cv773_hmm.npz` | HMM スムーサー(exp223/224)の honest OOF。**学習なし=平均化の余地なし** | 11.044 |

★ exp207 oof_raw(11.3089)と exp229 の seed49(11.2498)の差は **GPU の RNG stream 差**
([[exp186-cap-precision-not-the-shift-rng-is]])。平均化の効果を測るときは
**同一 run 内の seed49 を S=1 の比較対象**にする(apples to apples)。

## 出力

- `exp249_blend_curves.png` / `exp249_blend_ternary.png` / `exp249_blend_bootstrap.png` / `exp249_avg_ladder.png`
- `blend_weights.json` … 採用重み(提出スクリプトへ転記する値)
""")

# ---------------------------------------------------------------- 1. パス設定
md(r"""
## 1. パス設定(★ここだけ直せば全セルに効く)
""")

code(r"""
from pathlib import Path

REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
OUT_DIR = REPO / "EXP" / "exp249"

PATHS = {
    "canonical(well/target)":   REPO / "EXP/exp178/arms178.npz",
    "full249 OOF (exp242)":     REPO / "EXP/exp242/artifacts/full/oof_full249.npz",
    "warp multiseed (exp229)":  REPO / "EXP/exp229/idea5/results-5/oof_multiseed.npz",
    "warp single (exp207 参考)": REPO / "EXP/exp207/oof_raw.npz",
    "hmm OOF (exp223)":         REPO / "EXP/exp223/cv773_hmm.npz",
}

# チームメイト提出の参照値(§5 の検算に使う)
TEAMMATE_WARP_W = 0.35
TEAMMATE_CV_REPORTED = 7.363
TEAMMATE_LB = 6.761

# ★deploy 整合の主アーム: 提出は 5fold 平均なので「平均後」の S=3 ensemble を本線とする
DEPLOY_WARP = "S=3 ens"

for k, v in PATHS.items():
    print(f"{'OK ' if v.exists() else '⚠ MISSING'}  {k:26s} {v}")
""")

# ---------------------------------------------------------------- 2. import
code(r"""
import itertools, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:  # py3.12 で壊れている環境向けフォールバック
    import matplotlib.font_manager as fm
    for _p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
               "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
        if Path(_p).exists():
            fm.fontManager.addfont(_p)
            plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
            break
plt.rcParams["figure.dpi"] = 120


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
""")

# ---------------------------------------------------------------- 3. アーム読込
md(r"""
## 2. アーム読込(canonical 整列 + 集計の検算)

全アームを **drift 空間**(`TVT = last_tvt + drift`)に揃える。WARP / HMM は TVT 予測なので
`drift = (pred − true) + target` で変換する(`pred − true` は誤差、`target` は真の drift)。

WARP は **平均本数 S の梯子**(S=1 の 3 seed 個別 / S=2 / S=3 ensemble)を作る。
**S=3 ens が deploy(bundle 5本平均)の代理**。

**集計の検算**: flat persistence(drift=0)の pooled RMSE が exp001 の **15.9099** に一致すれば、
このハーネスの集計が公式 773 CV と同一であることの確証になる。
""")

code(r"""
z178 = np.load(PATHS["canonical(well/target)"], allow_pickle=True)
well = z178["well"].astype(str)
target = z178["target"].astype(np.float64)
N = len(target)


def chk(w, name):
    assert np.array_equal(np.asarray(w).astype(str), well), f"{name}: well 順が canonical と不一致"


# --- full249 (exp242 で bit-faithful 移植した yiyu モデルの honest OOF)
zf = np.load(PATHS["full249 OOF (exp242)"], allow_pickle=True)
chk(zf["well"], "full249")
assert np.abs(zf["target"].astype(np.float64) - target).max() < 1e-2, "full249 target 不整合"
full249 = zf["oof"].astype(np.float64)

# --- hmm (exp223) : 学習なしのスムーサー = 平均化の余地なし、OOF がそのまま deploy 挙動
zh = np.load(PATHS["hmm OOF (exp223)"], allow_pickle=True)
chk(np.repeat(zh["wid"].astype(str), zh["n"]), "hmm")
hmm = (zh["hmm"].astype(np.float64) - zh["true"].astype(np.float64)) + target

# --- warp: exp229 idea5 の multi-seed honest OOF(★平均後 = deploy 整合)
zm = np.load(PATHS["warp multiseed (exp229)"], allow_pickle=True)
chk(np.repeat(zm["wid"].astype(str), zm["n"]), "warp multiseed")
tm = zm["true"].astype(np.float64)
per_seed = zm["per_seed"].astype(np.float64)   # (3, N) seed_roots=[49,1049,2049]
seed_roots = list(zm["seed_roots"])


def to_drift(pred_tvt):
    return (pred_tvt - tm) + target


WARP_VARIANTS = {
    f"S=1 (seed{seed_roots[0]})": to_drift(per_seed[0]),
    f"S=1 (seed{seed_roots[1]})": to_drift(per_seed[1]),
    f"S=1 (seed{seed_roots[2]})": to_drift(per_seed[2]),
    "S=2 (49+2049)":              to_drift(per_seed[[0, 2]].mean(0)),
    "S=3 ens":                    to_drift(per_seed.mean(0)),
}

# 参考: exp207 単一モデル OOF(MPS run、RNG stream が違う)
zw = np.load(PATHS["warp single (exp207 参考)"], allow_pickle=True)
chk(np.repeat(zw["wid"].astype(str), zw["n"]), "warp exp207")
WARP_VARIANTS["exp207 単一(参考)"] = (zw["pred"].astype(np.float64)
                                      - zw["true"].astype(np.float64)) + target

print(f"N={N:,} wells={len(pd.unique(well))} seed_roots={seed_roots}")

flat = rmse(np.zeros_like(target), target)
print(f"\nflat persistence pooled = {flat:.4f}  (期待 15.9099)")
assert abs(flat - 15.9099) < 1e-3, "集計がおかしい(公式773 CV と不一致)"
print("→ 集計は公式 773 CV と同一 ✓")
""")

# ---------------------------------------------------------------- 4. standalone/相関
md(r"""
## 3. standalone CV と誤差相関

blend 価値の源泉は **level 誤差(井別 offset)の独立性**。exp228/exp242 より誤差の ~66% は
井別 offset なので、per-well level 誤差の相関を見る。
""")

code(r"""
def lvl(v):
    d = pd.DataFrame({"w": well, "p": v, "t": target}).groupby("w", sort=False).mean()
    return (d["p"] - d["t"]).to_numpy()


lvl_f, lvl_h = lvl(full249), lvl(hmm)
rows = []
for k, v in WARP_VARIANTS.items():
    L = lvl(v)
    rows.append({"warp variant": k, "standalone": rmse(v, target),
                 "ρ_level(full249)": np.corrcoef(L, lvl_f)[0, 1],
                 "ρ_level(hmm)": np.corrcoef(L, lvl_h)[0, 1]})
print(pd.DataFrame(rows).round(4).to_string(index=False))
print(f"\nfull249 standalone = {rmse(full249, target):.4f}")
print(f"hmm     standalone = {rmse(hmm, target):.4f}")
print(f"ρ_level(full249, hmm) = {np.corrcoef(lvl_f, lvl_h)[0,1]:.3f}")
""")

md(r"""
### ★平均化は「standalone を上げるが、脱相関を削る」

seed 平均は**独立ノイズだけ**を消すので、残るのは**系統誤差(井別 offset の共通成分)**。
その結果 standalone は改善するのに **full249 との level 相関は上がる**(ρ 0.49 → 0.55)。
blend の価値は独立性から来るので、**平均化は standalone の改善ほどには blend に効かない**。
これが §6 の梯子で効いてくる。
""")

# ---------------------------------------------------------------- 5. Gram
md(r"""
## 4. per-well Gram 分解(高速評価の土台)

convex 重み $w$($\sum w_i = 1$, $w_i \ge 0$)に対する SSE は 2次形式で書ける:

$$\mathrm{SSE}(w) = w^\top G w - 2 w^\top c + s,\quad G = P^\top P,\ c = P^\top y,\ s = y^\top y$$

これを**井ごとに前計算**しておけば、(a) 任意の重みの pooled RMSE が $K\times K$ の積だけで求まり
(グリッド探索が一瞬)、(b) **井単位の bootstrap** も井の $G_w, c_w, s_w, n_w$ を足し合わせるだけで済む。
""")

code(r"""
# canonical 順では各井が連続ブロック → 境界で分割
bnd = np.flatnonzero(np.r_[True, well[1:] != well[:-1], True])
slices = [slice(bnd[i], bnd[i + 1]) for i in range(len(bnd) - 1)]
W_WELLS = len(slices)
assert W_WELLS == 773, f"井ブロック分割に失敗: {W_WELLS}"
NAMES = ["full249", "warp", "hmm"]
K = 3


def build_gram(warp_vec):
    P = np.column_stack([full249, warp_vec, hmm])
    Gw = np.zeros((W_WELLS, K, K)); cw = np.zeros((W_WELLS, K))
    sw = np.zeros(W_WELLS); nw = np.zeros(W_WELLS)
    for i, sl in enumerate(slices):
        Pi, yi = P[sl], target[sl]
        Gw[i] = Pi.T @ Pi; cw[i] = Pi.T @ yi
        sw[i] = yi @ yi; nw[i] = len(yi)
    return Gw, cw, sw, nw


def rmse_w(Wm, G, c, s, NN):
    Wm = np.atleast_2d(np.asarray(Wm, dtype=np.float64))
    sse = np.einsum("mi,ij,mj->m", Wm, G, Wm) - 2 * Wm @ c + s
    return np.sqrt(np.maximum(sse, 0.0) / NN)


GRAM = {k: build_gram(v) for k, v in WARP_VARIANTS.items()}

# 検算: 単体アームの RMSE が §3 と一致するか
Gw, cw, sw, nw = GRAM[DEPLOY_WARP]
G, c, s, NN = Gw.sum(0), cw.sum(0), sw.sum(), nw.sum()
for i, (k, v) in enumerate(zip(NAMES, [full249, WARP_VARIANTS[DEPLOY_WARP], hmm])):
    a, b = float(rmse_w(np.eye(K)[i], G, c, s, NN)[0]), rmse(v, target)
    assert abs(a - b) < 1e-6, f"{k}: Gram {a} != direct {b}"
print("Gram 分解の検算 OK(単体 RMSE が直接計算と一致)")
""")

code(r"""
# 3-arm convex グリッド(step 0.01, 5151点)
STEP = 0.01
n = int(round(1 / STEP))
Wg = np.array([(i * STEP, j * STEP, 1 - i * STEP - j * STEP)
               for i in range(n + 1) for j in range(n + 1 - i)])
Wg = Wg / Wg.sum(1, keepdims=True)
print(f"grid 点数={len(Wg):,}")


def search(variant):
    Gw, cw, sw, nw = GRAM[variant]
    G, c, s, NN = Gw.sum(0), cw.sum(0), sw.sum(), nw.sum()
    rg = rmse_w(Wg, G, c, s, NN)
    j = int(np.argmin(rg))
    ws = np.linspace(0, 1, 101)
    curve = rmse_w(np.column_stack([1 - ws, ws, np.zeros_like(ws)]), G, c, s, NN)
    j2 = int(np.argmin(curve))
    return {"w_best": Wg[j], "rmse_best": float(rg[j]), "rg": rg,
            "curve_2arm": curve, "w2_best": float(ws[j2]), "rmse_2arm": float(curve[j2]),
            "rmse_035": float(rmse_w([1 - TEAMMATE_WARP_W, TEAMMATE_WARP_W, 0], G, c, s, NN)[0]),
            "rmse_f249_alone": float(curve[0])}


RES = {k: search(k) for k in WARP_VARIANTS}
ws_grid = np.linspace(0, 1, 101)
""")

# ---------------------------------------------------------------- 6. 検算
md(r"""
## 5. ★チームメイトの 2-arm blend(WARP 0.35)を deploy 整合で検算
""")

code(r"""
r = RES[DEPLOY_WARP]
print(f"--- deploy 整合(warp = {DEPLOY_WARP} = 平均後)---")
print(f"  報告値              : CV {TEAMMATE_CV_REPORTED:.3f} / public LB {TEAMMATE_LB:.3f} (warp {TEAMMATE_WARP_W})")
print(f"  honest @0.35        : {r['rmse_035']:.4f}   (差 {r['rmse_035'] - TEAMMATE_CV_REPORTED:+.3f})")
print(f"  honest 最適 2arm    : {r['rmse_2arm']:.4f} @ warp={r['w2_best']:.2f}")
print(f"  full249 単体        : {r['rmse_f249_alone']:.4f}")
""")

md(r"""
### 報告 CV 7.363 は「平均後」で探索しても再現しない

平均後(deploy 整合)の WARP で測っても **warp=0.35 は full249 単体より悪い**。
2-arm の最適は **warp≈0.16**。つまり **7.363 / 0.35 は「単一モデル OOF だから低く出た」では説明できない**
(§6 の梯子が示すとおり、平均化はむしろ最適 warp 重みを**下げる**)。

残る有力な仮説は **CV 側 WARP の leak**: `warp_raw_bundle.pt` を **train 井に当てて**CV を測ると、
各井は**自分を学習に使った 4 本にも予測される**ため WARP が実力以上に強く見え、最適重みが 0.35 側へ
押し上げられる([[exp137]] / [[exp210]] と同型)。**bundle を train 井に当てた RMSE と exp229 の
honest S=3(10.894)を同一井で対比**すれば確定する(未実施)。

一方 **public LB 6.761 は実測なので本物**。「blend が効く」ことは正しく、**重み 0.35 が honest CV で
裏づけられていない**という話。
""")

# ---------------------------------------------------------------- 7. 梯子
md(r"""
## 6. ★平均本数 S の梯子 — 「5fold 平均で探索する」と何が変わるか

deploy は 5 本平均。honest な平均後アーム(S=1→2→3)で最適比率がどう動くかを測る。
""")

code(r"""
rows = []
for k, v in WARP_VARIANTS.items():
    r = RES[k]
    L = lvl(v)
    rows.append({
        "warp variant": k,
        "standalone": rmse(v, target),
        "ρ_level(f249)": np.corrcoef(L, lvl_f)[0, 1],
        "3arm RMSE": r["rmse_best"],
        "w_full249": r["w_best"][0], "w_warp": r["w_best"][1], "w_hmm": r["w_best"][2],
        "2arm RMSE": r["rmse_2arm"], "2arm w_warp": r["w2_best"],
        "@0.35": r["rmse_035"],
    })
lad = pd.DataFrame(rows)
print(lad.round(4).to_string(index=False))
""")

md(r"""
### ★結論: 平均化しても最適 warp 重みは 0.15〜0.17。0.35 にはならない

- **S=1 → S=3 で standalone は 11.25 → 10.89(−0.36)と改善**するのに、
  **3arm blend はむしろ悪化(7.470 → 7.517)**、最適 warp 重みは **0.16 → 0.15** とほぼ不動。
- 理由は §3 のとおり: 平均は独立ノイズを消す = **full249 との level 相関が 0.493 → 0.550 に上がる**。
  standalone の改善分を脱相関の目減りが食う。
- → **「単一モデル OOF で測ったから warp 重みが低く出た」は否定**。deploy 整合で測っても答えは同じ。
- なお **full249 も deploy では 5fold 平均**(こちらの OOF は単一モデル)なので、その分を補正すれば
  full249 側がさらに強くなる = **warp 重みはむしろもっと下がる**。0.35 へ向かう経路は無い。
""")

# ---------------------------------------------------------------- 8. 3-arm 探索
md(r"""
## 7. 3-arm 最適(deploy 整合)
""")

code(r"""
r = RES[DEPLOY_WARP]
Gw, cw, sw, nw = GRAM[DEPLOY_WARP]
G, c, s, NN = Gw.sum(0), cw.sum(0), sw.sum(), nw.sum()
order = np.argsort(r["rg"])
print(f"=== 上位10(warp = {DEPLOY_WARP})===")
print(f"  {'full249':>8s} {'warp':>6s} {'hmm':>6s}   RMSE")
for t in order[:10]:
    a, b, cc = Wg[t]
    print(f"  {a:8.2f} {b:6.2f} {cc:6.2f}   {r['rg'][t]:.4f}")

W_BEST, R_BEST = Wg[order[0]], r["rmse_best"]
print(f"\n★ 3-arm 最適: full249={W_BEST[0]:.2f} warp={W_BEST[1]:.2f} hmm={W_BEST[2]:.2f} → {R_BEST:.4f}")
print(f"   vs full249 単体 {r['rmse_f249_alone']:.4f} : {R_BEST - r['rmse_f249_alone']:+.4f}")
print(f"   vs 2arm 最適    {r['rmse_2arm']:.4f} : {R_BEST - r['rmse_2arm']:+.4f}")
print(f"   vs teammate0.35 {r['rmse_035']:.4f} : {R_BEST - r['rmse_035']:+.4f}")

res = minimize(lambda w: float(rmse_w(w, G, c, s, NN)[0]), x0=np.full(K, 1 / K), method="SLSQP",
               bounds=[(0, 1)] * K, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
print(f"\nSLSQP: {np.round(res.x,4)} RMSE={res.fun:.4f} / grid: {np.round(W_BEST,4)} RMSE={R_BEST:.4f}")
assert abs(res.fun - R_BEST) < 5e-3, "グリッドと SLSQP が不一致(局所解の疑い)"
""")

# ---------------------------------------------------------------- 9. bootstrap
md(r"""
## 8. bootstrap(井単位、B=2000)— HMM の上積みは本物か

重テール(少数の破滅井が SSE を支配)なので点推定の差だけでは判断できない。**井を resample** して
3-arm 最適 vs 2-arm 最適 vs full249 単体の差の分布を見る([[feedback-thin-tail-is-variance-not-zero-expectation]])。
""")

code(r"""
B = 2000
rng = np.random.default_rng(0)
idx = rng.integers(0, W_WELLS, size=(B, W_WELLS))
Gb, cb_, sb, nb = Gw[idx].sum(1), cw[idx].sum(1), sw[idx].sum(1), nw[idx].sum(1)


def rmse_boot(w):
    w = np.asarray(w, dtype=np.float64)
    sse = np.einsum("i,bij,j->b", w, Gb, w) - 2 * (cb_ @ w) + sb
    return np.sqrt(np.maximum(sse, 0.0) / nb)


CANDS = {
    "full249 単体":                     np.array([1.0, 0.0, 0.0]),
    f"2arm 最適(warp={r['w2_best']:.2f})": np.array([1 - r["w2_best"], r["w2_best"], 0.0]),
    "teammate(warp=0.35)":              np.array([1 - TEAMMATE_WARP_W, TEAMMATE_WARP_W, 0.0]),
    "★3arm 最適":                       W_BEST,
}
boot = {k: rmse_boot(v) for k, v in CANDS.items()}
rows = [{"候補": k, "点推定": float(rmse_w(v, G, c, s, NN)[0]), "boot mean": boot[k].mean(),
         "CI2.5%": np.percentile(boot[k], 2.5), "CI97.5%": np.percentile(boot[k], 97.5)}
        for k, v in CANDS.items()]
print(pd.DataFrame(rows).round(4).to_string(index=False))

print("\n=== 対比較(Δ = ★3arm − 相手、負なら 3arm が良い)===")
for k in CANDS:
    if k == "★3arm 最適":
        continue
    d = boot["★3arm 最適"] - boot[k]
    print(f"  vs {k:26s} Δ={d.mean():+.4f}  95%CI[{np.percentile(d,2.5):+.4f},{np.percentile(d,97.5):+.4f}]  "
          f"P(3arm 良)={float((d<0).mean()):.3f}")
""")

code(r"""
# bootstrap ごとに最適重みを取り直す → 重みの安定性
chunk = 200
best_w_boot = np.zeros((B, K))
for st in range(0, B, chunk):
    en = min(st + chunk, B)
    sse = (np.einsum("mi,bij,mj->bm", Wg, Gb[st:en], Wg)
           - 2 * (Wg @ cb_[st:en].T).T + sb[st:en, None])
    best_w_boot[st:en] = Wg[np.argmin(sse / nb[st:en, None], axis=1)]

print(f"=== bootstrap 最適重みの分布(井 resample {B}回, warp={DEPLOY_WARP})===")
print(pd.DataFrame(best_w_boot, columns=NAMES).describe(
    percentiles=[0.025, 0.5, 0.975]).loc[["mean", "2.5%", "50%", "97.5%"]].round(3).to_string())
print(f"\nP(hmm 重み > 0)  = {float((best_w_boot[:,2] > 0).mean()):.3f}")
print(f"P(warp 重み > 0) = {float((best_w_boot[:,1] > 0).mean()):.3f}")
print(f"P(warp 重み ≥ 0.35) = {float((best_w_boot[:,1] >= 0.35).mean()):.3f}   ← teammate 設定の妥当性")
""")

# ---------------------------------------------------------------- 10. OOS
md(r"""
## 9. 重み探索自体の過学習チェック(leave-one-fold-out)

4 fold で重みを決めて残り 1 fold で評価(重み選択の OOS 転移)。full-fit とほぼ一致すれば
重み探索は過学習していない([[exp243]] と同型)。
""")

code(r"""
gkf = GroupKFold(n_splits=5)
well_ids = np.array([well[sl.start] for sl in slices])
oos_sse, oos_n, fold_ws = 0.0, 0.0, []
for f, (tr, va) in enumerate(gkf.split(np.zeros(W_WELLS), groups=well_ids), 1):
    r_tr = rmse_w(Wg, Gw[tr].sum(0), cw[tr].sum(0), sw[tr].sum(), nw[tr].sum())
    w_f = Wg[int(np.argmin(r_tr))]
    Gv, cv_, sv, nv = Gw[va].sum(0), cw[va].sum(0), sw[va].sum(), nw[va].sum()
    sse_v = float(w_f @ Gv @ w_f - 2 * w_f @ cv_ + sv)
    oos_sse += sse_v; oos_n += nv; fold_ws.append(w_f)
    print(f"fold{f}: w={np.round(w_f,2)} → val RMSE={np.sqrt(sse_v/nv):.4f} (n_val_wells={len(va)})")

oos_rmse = float(np.sqrt(oos_sse / oos_n))
print(f"\n重み選択 OOS pooled = {oos_rmse:.4f}   vs full-fit {R_BEST:.4f}   (差 {oos_rmse - R_BEST:+.4f})")
print(f"fold 別重みの分散: {np.std(np.array(fold_ws), axis=0).round(3)} (arms={NAMES})")
""")

# ---------------------------------------------------------------- 11. 図
md(r"""
## 10. 図
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
ax = axes[0]
for k in ["S=1 (seed49)", "S=2 (49+2049)", "S=3 ens"]:
    ax.plot(ws_grid, RES[k]["curve_2arm"], label=f"warp {k} (standalone {rmse(WARP_VARIANTS[k],target):.2f})")
ax.axvline(TEAMMATE_WARP_W, color="crimson", ls="--", lw=1, label=f"teammate warp={TEAMMATE_WARP_W}")
ax.set_xlabel("warp の重み"); ax.set_ylabel("pooled RMSE (honest)")
ax.set_title("2-arm(full249+warp): 平均本数 S を変えても最適 w は ~0.16")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
rr = RES[DEPLOY_WARP]
sub = Wg[:, 2] == 0
ax.plot(Wg[sub][:, 1], rr["rg"][sub], label="hmm=0 (2arm)")
for h in [0.10, 0.20, 0.30]:
    sub = np.isclose(Wg[:, 2], h)
    ax.plot(Wg[sub][:, 1], rr["rg"][sub], label=f"hmm={h:.2f}")
ax.scatter([W_BEST[1]], [R_BEST], color="green", zorder=5, s=40, label="★3arm 最適")
ax.set_xlabel("warp の重み"); ax.set_ylabel("pooled RMSE")
ax.set_title(f"hmm を足すと曲線全体が下がる(warp={DEPLOY_WARP})")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.suptitle("exp249: full249 × WARP × HMM blend(honest OOF 773井, deploy 整合)")
fig.tight_layout()
fig.savefig(OUT_DIR / "exp249_blend_curves.png", bbox_inches="tight")
print("saved exp249_blend_curves.png")
""")

code(r"""
# 平均本数の梯子: standalone は良くなるのに blend は良くならない
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
ks = ["S=1 (seed49)", "S=2 (49+2049)", "S=3 ens"]
xs = [1, 2, 3]
axes[0].plot(xs, [rmse(WARP_VARIANTS[k], target) for k in ks], "o-", color="tab:blue")
axes[0].set_xlabel("平均本数 S"); axes[0].set_ylabel("WARP standalone RMSE")
axes[0].set_title("(a) 平均で standalone は改善"); axes[0].set_xticks(xs); axes[0].grid(alpha=0.3)

axes[1].plot(xs, [np.corrcoef(lvl(WARP_VARIANTS[k]), lvl_f)[0, 1] for k in ks], "o-", color="tab:red")
axes[1].set_xlabel("平均本数 S"); axes[1].set_ylabel("ρ_level(warp, full249)")
axes[1].set_title("(b) しかし full249 との相関は上昇"); axes[1].set_xticks(xs); axes[1].grid(alpha=0.3)

ax = axes[2]
ax.plot(xs, [RES[k]["rmse_best"] for k in ks], "o-", color="tab:green", label="3arm blend RMSE")
ax2 = ax.twinx()
ax2.plot(xs, [RES[k]["w_best"][1] for k in ks], "s--", color="tab:gray", label="最適 warp 重み")
ax2.axhline(TEAMMATE_WARP_W, color="crimson", ls=":", lw=1)
ax2.text(1.05, TEAMMATE_WARP_W + 0.005, "teammate 0.35", color="crimson", fontsize=8)
ax2.set_ylim(0, 0.4); ax2.set_ylabel("最適 warp 重み")
ax.set_xlabel("平均本数 S"); ax.set_ylabel("3arm blend RMSE"); ax.set_xticks(xs)
ax.set_title("(c) blend は改善せず・最適 w も動かない")
ax.legend(loc="upper left", fontsize=8); ax2.legend(loc="lower left", fontsize=8); ax.grid(alpha=0.3)
fig.suptitle("exp249: 「5fold 平均で探索」しても最適 warp 重みは 0.35 にならない")
fig.tight_layout()
fig.savefig(OUT_DIR / "exp249_avg_ladder.png", bbox_inches="tight")
print("saved exp249_avg_ladder.png")
""")

code(r"""
# 三角図(simplex heatmap, deploy 整合)
fig, ax = plt.subplots(figsize=(6.4, 5.6))
x = Wg[:, 1] + 0.5 * Wg[:, 2]
y = (np.sqrt(3) / 2) * Wg[:, 2]
sc = ax.scatter(x, y, c=rr["rg"], s=14, cmap="viridis_r",
                vmin=rr["rg"].min(), vmax=np.percentile(rr["rg"], 60))
plt.colorbar(sc, ax=ax, label="pooled RMSE (honest, deploy 整合)")
ax.scatter([W_BEST[1] + 0.5 * W_BEST[2]], [(np.sqrt(3) / 2) * W_BEST[2]], marker="*", s=260,
           c="red", edgecolor="white", zorder=5, label=f"★最適 {np.round(W_BEST,2)} → {R_BEST:.3f}")
ax.scatter([TEAMMATE_WARP_W], [0], marker="X", s=120, c="crimson", edgecolor="white", zorder=5,
           label=f"teammate warp=0.35 → {rr['rmse_035']:.3f}")
for (px, py, lab) in [(0, 0, "full249"), (1, 0, "warp"), (0.5, np.sqrt(3) / 2, "hmm")]:
    ax.annotate(lab, (px, py), fontsize=11, fontweight="bold", ha="center", va="center",
                xytext=(0, -14 if py == 0 else 14), textcoords="offset points")
ax.set_aspect("equal"); ax.axis("off"); ax.legend(loc="upper right", fontsize=8)
ax.set_title(f"exp249: 3-arm convex blend 探索(warp={DEPLOY_WARP}, 5151点)")
fig.tight_layout()
fig.savefig(OUT_DIR / "exp249_blend_ternary.png", bbox_inches="tight")
print("saved exp249_blend_ternary.png")
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
for k in CANDS:
    ax.hist(boot[k], bins=60, alpha=0.5, label=f"{k} ({rmse_w(CANDS[k], G, c, s, NN)[0]:.3f})")
ax.set_xlabel("pooled RMSE"); ax.set_ylabel("bootstrap 頻度")
ax.set_title(f"bootstrap 分布(井 resample B={B})"); ax.legend(fontsize=8)

ax = axes[1]
for i, k in enumerate(NAMES):
    ax.hist(best_w_boot[:, i], bins=np.linspace(0, 1, 51), alpha=0.55, label=k)
ax.axvline(TEAMMATE_WARP_W, color="crimson", ls="--", lw=1, label="teammate warp=0.35")
ax.set_xlabel("bootstrap ごとの最適重み"); ax.set_ylabel("頻度")
ax.set_title("最適重みの安定性"); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT_DIR / "exp249_blend_bootstrap.png", bbox_inches="tight")
print("saved exp249_blend_bootstrap.png")
""")

# ---------------------------------------------------------------- 12. 保存
md(r"""
## 11. 採用重みの保存(提出スクリプトへ転記する値)
""")

code(r"""
d2 = boot["★3arm 最適"] - boot[f"2arm 最適(warp={r['w2_best']:.2f})"]
payload = {
    "deploy_warp_variant": DEPLOY_WARP,
    "arms": NAMES,
    "weights_best_3arm": {k: float(v) for k, v in zip(NAMES, W_BEST)},
    "rmse_best_3arm": R_BEST,
    "rmse_2arm_best": RES[DEPLOY_WARP]["rmse_2arm"],
    "weights_2arm_best": {"full249": 1 - RES[DEPLOY_WARP]["w2_best"],
                          "warp": RES[DEPLOY_WARP]["w2_best"], "hmm": 0.0},
    "rmse_teammate_035_honest": RES[DEPLOY_WARP]["rmse_035"],
    "rmse_full249_alone": RES[DEPLOY_WARP]["rmse_f249_alone"],
    "rmse_weight_selection_oos": oos_rmse,
    "ladder_avg_S": {k: {"standalone": rmse(WARP_VARIANTS[k], target),
                         "rmse_best_3arm": RES[k]["rmse_best"],
                         "w_warp_best": float(RES[k]["w_best"][1])} for k in WARP_VARIANTS},
    "bootstrap": {
        "B": B,
        "delta_vs_2arm_best_mean": float(d2.mean()),
        "P_3arm_better_than_2arm": float((d2 < 0).mean()),
        "P_3arm_better_than_full249": float((boot["★3arm 最適"] - boot["full249 単体"] < 0).mean()),
        "P_best_warp_weight_ge_035": float((best_w_boot[:, 1] >= TEAMMATE_WARP_W).mean()),
    },
    "note": ("探索は deploy 整合(WARP=平均後, exp229 idea5 の honest multiseed OOF)で実施。"
             "teammate 報告 CV 7.363 は単一/平均どちらでも再現せず(§5)。"),
}
(OUT_DIR / "blend_weights.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
print(json.dumps(payload, ensure_ascii=False, indent=2))
""")

md(r"""
## 12. 提出への反映

`rogii-full249-warp-v001.py` は 2-arm 固定なので、HMM を載せるには:

```python
WARP_WEIGHT = <blend_weights.json の weights_best_3arm["warp"]>
HMM_WEIGHT  = <blend_weights.json の weights_best_3arm["hmm"]>
drift_final = ((1 - WARP_WEIGHT - HMM_WEIGHT) * drift_f249
               + WARP_WEIGHT * drift_warp
               + HMM_WEIGHT  * drift_hmm).astype(np.float32)
```

`drift_hmm` は test 側の HMM 推論が必要。**exp224 の GPU HMM(numba.cuda 融合カーネル、CV 等価 11.0503)**
を移植するのが最短(CPU 版は 773 井で重い)。[[exp235-hmm-sweep-and-batched-rates-bug]] の
batched 初期 rate 事前バグは修正済み版を使うこと。

WARP 側は現行どおり `warp_raw_bundle.pt`(5fold 平均)のままでよい
— 本 NB の重みは**その平均後の状態で最適化**してある。
""")

nb = {
    "cells": [
        {"cell_type": t, "metadata": {}, "source": src.splitlines(keepends=True),
         **({"execution_count": None, "outputs": []} if t == "code" else {})}
        for t, src in CELLS
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.15"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = HERE / "blend_search.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print(f"wrote {out}  cells={len(CELLS)}")
