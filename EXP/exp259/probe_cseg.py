"""exp259 — exp249 の 3-arm blend(full249 × WARP × HMM)に cseg を足す前調査(ローカル)

目的: 「cseg を 4本目に足す価値があるか」の GO/NO-GO を、保存済み OOF だけで判定する。
本調整(最適重みの確定)は Kaggle GPU 上で GPU 実現の cseg を使って行うので、
ここでは **符号と概算の重み** が分かればよい。

★cseg は CPU(numba)実現の OOF を使う(EXP/exp222/oof_cseg.npz, standalone 10.68195)。
  GPU 実現は RNG stream 差で standalone が ~-0.13 強く出る(exp219: 10.5511)ため、
  最適混合比は GPU 側で +0.05 程度 上振れする見込み(exp219 実測 λ 0.35→0.40, plateau 重複)。
  → ここで出す重みは **下限側の推定** として読む。

使い方:
    EXP/exp008/.venv/bin/python EXP/exp259/probe_cseg.py
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

PATHS = {
    "canonical": REPO / "EXP/exp178/arms178.npz",
    "full249":   REPO / "EXP/exp242/artifacts/full/oof_full249.npz",
    "warp":      REPO / "EXP/exp229/idea5/results-5/oof_multiseed.npz",
    "hmm":       REPO / "EXP/exp223/cv773_hmm.npz",
    "cseg":      REPO / "EXP/exp222/oof_cseg.npz",
}


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ---------------------------------------------------------------- 1. load & align
print("=" * 72)
print("1. ロード & 整列(canonical = exp178 の 773 井順)")
print("=" * 72)
for k, v in PATHS.items():
    assert v.exists(), f"MISSING: {k} -> {v}"
    print(f"  OK  {k:9s} {v.relative_to(REPO)}")

z178 = np.load(PATHS["canonical"], allow_pickle=True)
well = z178["well"].astype(str)
target = z178["target"].astype(np.float64)   # drift 空間の真値
N = len(target)


def chk(w, name):
    assert np.array_equal(np.asarray(w).astype(str), well), f"{name}: well 順が canonical と不一致"


# full249: drift 予測がそのまま入っている
zf = np.load(PATHS["full249"], allow_pickle=True)
chk(zf["well"], "full249")
assert np.abs(zf["target"].astype(np.float64) - target).max() < 1e-2
full249 = zf["oof"].astype(np.float64)

# hmm: TVT 予測 → drift へ
zh = np.load(PATHS["hmm"], allow_pickle=True)
chk(np.repeat(zh["wid"].astype(str), zh["n"]), "hmm")
hmm = (zh["hmm"].astype(np.float64) - zh["true"].astype(np.float64)) + target

# warp: exp229 idea5 の multi-seed(S=3 ens = deploy 代理)
zm = np.load(PATHS["warp"], allow_pickle=True)
chk(np.repeat(zm["wid"].astype(str), zm["n"]), "warp")
tm = zm["true"].astype(np.float64)
warp = (zm["per_seed"].astype(np.float64).mean(0) - tm) + target

# cseg: exp222 の 773 井 OOF。target が canonical と一致するので drift 空間そのまま
zc = np.load(PATHS["cseg"], allow_pickle=True)
chk(zc["well"], "cseg")
assert np.abs(zc["target"].astype(np.float64) - target).max() < 1e-2, "cseg target 不整合"
cseg = zc["cseg"].astype(np.float64)

# ★集計の検算(CLAUDE.md 鉄則): flat persistence が exp001 の 15.9099 に一致するか
flat = rmse(np.zeros_like(target), target)
print(f"\nN={N:,}  wells={len(pd.unique(well))}")
print(f"flat persistence pooled = {flat:.4f}  (期待 15.9099)")
assert abs(flat - 15.9099) < 1e-3, "集計が公式 773 CV と不一致"
print("→ 集計は公式 773 CV と同一 ✓")

NAMES = ["full249", "warp", "hmm", "cseg"]
ARMS = [full249, warp, hmm, cseg]
K = len(NAMES)

# ---------------------------------------------------------------- 2. standalone / 相関
print()
print("=" * 72)
print("2. standalone CV と誤差相関(blend 価値の源泉 = level 誤差の独立性)")
print("=" * 72)


def lvl(v):
    d = pd.DataFrame({"w": well, "p": v, "t": target}).groupby("w", sort=False).mean()
    return (d["p"] - d["t"]).to_numpy()


LV = {k: lvl(v) for k, v in zip(NAMES, ARMS)}
standalone = {k: rmse(v, target) for k, v in zip(NAMES, ARMS)}
print("\nstandalone RMSE:")
for k in NAMES:
    print(f"  {k:8s} {standalone[k]:8.4f}")
# exp219 が seg_pf カーネル verbatim で報告した EXACT 値
assert abs(standalone["cseg"] - 10.68195) < 1e-4, "cseg standalone が exp219 の EXACT 値と不一致"
print("  → cseg = 10.68195 = exp219 の EXACT 値と一致 ✓")

rho_lvl = pd.DataFrame(
    [[np.corrcoef(LV[a], LV[b])[0, 1] for b in NAMES] for a in NAMES],
    index=NAMES, columns=NAMES)
err = {k: v - target for k, v in zip(NAMES, ARMS)}
rho_pt = pd.DataFrame(
    [[np.corrcoef(err[a], err[b])[0, 1] for b in NAMES] for a in NAMES],
    index=NAMES, columns=NAMES)
print("\nρ(level 誤差, 井別 offset):")
print(rho_lvl.round(3).to_string())
print("\nρ(per-point 誤差):")
print(rho_pt.round(3).to_string())

# ---------------------------------------------------------------- 3. per-well Gram
print()
print("=" * 72)
print("3. per-well Gram 分解")
print("=" * 72)
bnd = np.flatnonzero(np.r_[True, well[1:] != well[:-1], True])
slices = [slice(bnd[i], bnd[i + 1]) for i in range(len(bnd) - 1)]
NW = len(slices)
assert NW == 773, f"井ブロック分割に失敗: {NW}"

P = np.column_stack(ARMS)
Gw = np.zeros((NW, K, K))
cw = np.zeros((NW, K))
sw = np.zeros(NW)
nw = np.zeros(NW)
for i, sl in enumerate(slices):
    Pi, yi = P[sl], target[sl]
    Gw[i] = Pi.T @ Pi
    cw[i] = Pi.T @ yi
    sw[i] = yi @ yi
    nw[i] = len(yi)
G, c, s, NN = Gw.sum(0), cw.sum(0), sw.sum(), nw.sum()


def rmse_w(Wm, G=G, c=c, s=s, NN=NN):
    Wm = np.atleast_2d(np.asarray(Wm, dtype=np.float64))
    sse = np.einsum("mi,ij,mj->m", Wm, G, Wm) - 2.0 * Wm @ c + s
    return np.sqrt(np.maximum(sse, 0.0) / NN)


for i, k in enumerate(NAMES):
    a, b = float(rmse_w(np.eye(K)[i])[0]), standalone[k]
    assert abs(a - b) < 1e-6, f"{k}: Gram {a} != direct {b}"
print("Gram 分解の検算 OK(単体 RMSE が直接計算と一致)")


def simplex_grid(k, step):
    """convex 単体上の格子(合計 1, 非負)= stars and bars, C(m+k-1, k-1) 点"""
    m = int(round(1.0 / step))
    pts = []
    for cut in combinations(range(1, m + k), k - 1):
        prev, row = 0, []
        for x in cut:
            row.append(x - prev - 1)
            prev = x
        row.append(m + k - 1 - prev)
        pts.append(row)
    g = np.asarray(pts, dtype=np.float64) / m
    assert np.allclose(g.sum(1), 1.0), "simplex_grid: 重み和が 1 でない"
    return g


# ---------------------------------------------------------------- 4. 最適重み
print()
print("=" * 72)
print("4. 4-arm convex 最適重み(step 0.01 グリッド + SLSQP 検算)")
print("=" * 72)
grid4 = simplex_grid(4, 0.01)
r4 = rmse_w(grid4)
i4 = int(np.argmin(r4))
w4, best4 = grid4[i4], float(r4[i4])

# 3-arm(exp249 = cseg 無し)を同じハーネスで測り直す
idx3 = [0, 1, 2]
G3, c3 = G[np.ix_(idx3, idx3)], c[idx3]
grid3 = simplex_grid(3, 0.01)
r3 = np.sqrt(np.maximum(
    np.einsum("mi,ij,mj->m", grid3, G3, grid3) - 2.0 * grid3 @ c3 + s, 0.0) / NN)
i3 = int(np.argmin(r3))
w3, best3 = grid3[i3], float(r3[i3])
w3_full = np.r_[w3, 0.0]


def slsqp(K_):
    f = lambda w: float(rmse_w(np.r_[w, np.zeros(K - K_)])[0])
    res = minimize(f, np.full(K_, 1.0 / K_), method="SLSQP",
                   bounds=[(0, 1)] * K_,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}])
    return res.x, float(res.fun)


w4s, b4s = slsqp(4)
w3s, b3s = slsqp(3)

rows = [
    {"候補": "full249 単体", "重み": "1 / 0 / 0 / 0", "honest CV": standalone["full249"]},
    {"候補": "exp249 提出 (0.60/0.20/0.20)", "重み": "0.60 / 0.20 / 0.20 / 0",
     "honest CV": float(rmse_w([0.60, 0.20, 0.20, 0.0])[0])},
    {"候補": "3arm 最適 (cseg 無し)", "重み": " / ".join(f"{x:.2f}" for x in w3_full),
     "honest CV": best3},
    {"候補": "★4arm 最適 (cseg 有り)", "重み": " / ".join(f"{x:.2f}" for x in w4),
     "honest CV": best4},
]
df_main = pd.DataFrame(rows)
df_main["vs 3arm 最適"] = df_main["honest CV"] - best3
print()
print(df_main.round(4).to_string(index=False))
print(f"\nSLSQP 検算: 4arm {np.round(w4s,3)} -> {b4s:.4f} (グリッド {best4:.4f})")
print(f"           3arm {np.round(w3s,3)} -> {b3s:.4f} (グリッド {best3:.4f})")
print(f"\n★cseg 追加の raw 利得 = {best4 - best3:+.4f}")

# ---------------------------------------------------------------- 5. bootstrap
print()
print("=" * 72)
print("5. bootstrap(井 resample, B=2000)")
print("=" * 72)
B = 2000
rng = np.random.default_rng(0)
boot_idx = rng.integers(0, NW, size=(B, NW))

# (a) 固定重みの対比較
FIXED = {
    "4arm 最適": w4,
    "3arm 最適": w3_full,
    "exp249 提出": np.array([0.60, 0.20, 0.20, 0.0]),
    "full249 単体": np.array([1.0, 0, 0, 0]),
}
Gb = np.einsum("bw,wij->bij", np.zeros((1, NW)), Gw)  # placeholder for dtype
boot_r = {k: np.empty(B) for k in FIXED}
CH = 200  # チャンク(メモリ節約)
for st in range(0, B, CH):
    sel = boot_idx[st:st + CH]
    Gb = Gw[sel].sum(1)          # (b, K, K)
    cb = cw[sel].sum(1)          # (b, K)
    sb = sw[sel].sum(1)
    nb = nw[sel].sum(1)
    for k, wv in FIXED.items():
        sse = np.einsum("i,bij,j->b", wv, Gb, wv) - 2.0 * (cb @ wv) + sb
        boot_r[k][st:st + len(sel)] = np.sqrt(np.maximum(sse, 0.0) / nb)

print("\n対比較(Δ = 4arm 最適 − 相手, 負なら 4arm が良い):")
cmp_rows = []
for k in ["3arm 最適", "exp249 提出", "full249 単体"]:
    d = boot_r["4arm 最適"] - boot_r[k]
    cmp_rows.append({
        "相手": k,
        "Δ": float(np.mean(d)),
        "95%CI_lo": float(np.percentile(d, 2.5)),
        "95%CI_hi": float(np.percentile(d, 97.5)),
        "P(4arm 良)": float(np.mean(d < 0)),
    })
df_cmp = pd.DataFrame(cmp_rows)
print(df_cmp.round(4).to_string(index=False))

# (b) 最適重みの分布(粗グリッド step 0.025)
grid_b = simplex_grid(4, 0.025)
wopt_boot = np.empty((B, K))
for st in range(0, B, CH):
    sel = boot_idx[st:st + CH]
    Gb = Gw[sel].sum(1)
    cb = cw[sel].sum(1)
    sb = sw[sel].sum(1)
    nb = nw[sel].sum(1)
    sse = (np.einsum("mi,bij,mj->bm", grid_b, Gb, grid_b)
           - 2.0 * (cb @ grid_b.T) + sb[:, None])
    wopt_boot[st:st + len(sel)] = grid_b[np.argmin(sse, axis=1)]

print("\n最適重みの bootstrap 分布:")
wrows = []
for i, k in enumerate(NAMES):
    v = wopt_boot[:, i]
    wrows.append({"arm": k, "median": float(np.median(v)),
                  "2.5%": float(np.percentile(v, 2.5)),
                  "97.5%": float(np.percentile(v, 97.5)),
                  "P(w>0)": float(np.mean(v > 0))})
df_w = pd.DataFrame(wrows)
print(df_w.round(3).to_string(index=False))
p_cseg_pos = float(np.mean(wopt_boot[:, 3] > 0))
print(f"\n★P(cseg 重み > 0) = {p_cseg_pos:.3f}")

# ---------------------------------------------------------------- 6. 重み探索の過学習チェック
print()
print("=" * 72)
print("6. 重み探索自体の過学習チェック(leave-one-fold-out, 5 fold × 井)")
print("=" * 72)
rng2 = np.random.default_rng(42)
fold = rng2.permutation(NW) % 5
oos_sse4 = oos_sse3 = 0.0
oos_n = 0.0
lofo_w = []
for f in range(5):
    tr, te = fold != f, fold == f
    Gt, ct, st_, nt = Gw[tr].sum(0), cw[tr].sum(0), sw[tr].sum(), nw[tr].sum()
    rt = np.sqrt(np.maximum(
        np.einsum("mi,ij,mj->m", grid4, Gt, grid4) - 2.0 * grid4 @ ct + st_, 0.0) / nt)
    wf = grid4[int(np.argmin(rt))]
    rt3 = np.sqrt(np.maximum(
        np.einsum("mi,ij,mj->m", grid3, Gt[np.ix_(idx3, idx3)], grid3)
        - 2.0 * grid3 @ ct[idx3] + st_, 0.0) / nt)
    wf3 = np.r_[grid3[int(np.argmin(rt3))], 0.0]
    lofo_w.append(wf)
    Ge, ce, se, ne = Gw[te].sum(0), cw[te].sum(0), sw[te].sum(), nw[te].sum()
    oos_sse4 += float(wf @ Ge @ wf - 2.0 * ce @ wf + se)
    oos_sse3 += float(wf3 @ Ge @ wf3 - 2.0 * ce @ wf3 + se)
    oos_n += ne
    print(f"  fold{f}: w4={np.round(wf,3)}  w3={np.round(wf3[:3],3)}")
oos4 = float(np.sqrt(oos_sse4 / oos_n))
oos3 = float(np.sqrt(oos_sse3 / oos_n))
print(f"\n  OOS pooled: 4arm {oos4:.4f} / 3arm {oos3:.4f}  (Δ {oos4-oos3:+.4f})")
print(f"  full-fit  : 4arm {best4:.4f} / 3arm {best3:.4f}  (Δ {best4-best3:+.4f})")
print(f"  → 楽観バイアス(full-fit − OOS): 4arm {best4-oos4:+.4f} / 3arm {best3-oos3:+.4f}")

# ---------------------------------------------------------------- 7. cseg 重み感度
print()
print("=" * 72)
print("7. cseg 重み感度(他3本は最適比を保ったまま cseg 比率 β を掃引)")
print("=" * 72)
base3 = w3  # 3arm 最適比
betas = np.arange(0.0, 0.605, 0.025)
sweep = []
for b in betas:
    wv = np.r_[(1.0 - b) * base3, b]
    sweep.append({"beta_cseg": float(b), "honest CV": float(rmse_w(wv)[0])})
df_sweep = pd.DataFrame(sweep)
b_star = float(df_sweep.loc[df_sweep["honest CV"].idxmin(), "beta_cseg"])
print(df_sweep.round(4).to_string(index=False))
print(f"\n★β* = {b_star:.3f}  (CV {df_sweep['honest CV'].min():.4f})")
print("⚠ GPU 実現の cseg は standalone が ~-0.13 強い(10.5511 vs 10.6820)ため、")
print("  Kaggle 上の本調整では β* は +0.05 程度 上振れする見込み(exp219 実測 λ 0.35→0.40)。")

# ---------------------------------------------------------------- 7b. GPU 実現の感度
print()
print("=" * 72)
print("7b. ★GPU 実現なら結論が変わるか(cseg 誤差を GPU standalone まで縮めた代理)")
print("=" * 72)
# GPU cseg(exp219 実測 10.5511)を「相関構造そのまま・standalone だけ強い」代理で作る。
# 誤差ベクトルを定数倍するので ρ は完全に不変 = GPU の利点だけを最大限に与える楽観的な仮定。
CSEG_GPU_STANDALONE = 10.5511
scale = CSEG_GPU_STANDALONE / standalone["cseg"]
cseg_gpu = target + (cseg - target) * scale
assert abs(rmse(cseg_gpu, target) - CSEG_GPU_STANDALONE) < 1e-6
assert abs(np.corrcoef(lvl(cseg_gpu), LV["full249"])[0, 1] - rho_lvl.loc["cseg", "full249"]) < 1e-9

Pg = np.column_stack([full249, warp, hmm, cseg_gpu])
Gg = Pg.T @ Pg
cg = Pg.T @ target
rg = np.sqrt(np.maximum(
    np.einsum("mi,ij,mj->m", grid4, Gg, grid4) - 2.0 * grid4 @ cg + s, 0.0) / NN)
ig = int(np.argmin(rg))
w4g, best4g = grid4[ig], float(rg[ig])
print(f"  cseg(CPU 実現) standalone {standalone['cseg']:.4f} → 4arm 最適 {best4:.4f}"
      f"  w={np.round(w4,3)}  利得 {best4-best3:+.4f}")
print(f"  cseg(GPU 代理) standalone {CSEG_GPU_STANDALONE:.4f} → 4arm 最適 {best4g:.4f}"
      f"  w={np.round(w4g,3)}  利得 {best4g-best3:+.4f}")
print("\n  → GPU 実現の standalone 優位を全部与えても利得はこの程度。")
print("    cseg が効かない理由は RNG 実現でなく ρ_level(cseg, full249)="
      f"{rho_lvl.loc['cseg','full249']:.3f} という構造(PF 族の冗長性)。")

# ---------------------------------------------------------------- 8. 図
print()
print("=" * 72)
print("8. 図の出力")
print("=" * 72)
fig = plt.figure(figsize=(15, 10))

ax = fig.add_subplot(2, 3, 1)
im = ax.imshow(rho_lvl.values, vmin=0, vmax=1, cmap="RdYlBu_r")
ax.set_xticks(range(K)); ax.set_xticklabels(NAMES, rotation=45, ha="right")
ax.set_yticks(range(K)); ax.set_yticklabels(NAMES)
for i in range(K):
    for j in range(K):
        ax.text(j, i, f"{rho_lvl.values[i,j]:.2f}", ha="center", va="center",
                color="white" if rho_lvl.values[i, j] > 0.6 else "black", fontsize=10)
ax.set_title("① level 誤差相関 ρ(井別 offset)")
fig.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(2, 3, 2)
ax.bar(NAMES, [standalone[k] for k in NAMES], color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
for i, k in enumerate(NAMES):
    ax.text(i, standalone[k] + 0.1, f"{standalone[k]:.2f}", ha="center", fontsize=9)
ax.axhline(flat, ls="--", c="gray", lw=1)
ax.text(3.4, flat + 0.15, f"flat {flat:.2f}", ha="right", fontsize=8, color="gray")
ax.set_ylabel("standalone RMSE (ft)")
ax.set_title("② 各アーム standalone")

ax = fig.add_subplot(2, 3, 3)
ax.plot(df_sweep["beta_cseg"], df_sweep["honest CV"], "o-", color="#C44E52")
ax.axhline(best3, ls="--", c="gray", lw=1, label=f"3arm 最適 {best3:.4f}")
ax.axvline(b_star, ls=":", c="#C44E52", lw=1.2, label=f"β* = {b_star:.3f}")
ax.axvspan(b_star, min(b_star + 0.10, betas[-1]), color="#C44E52", alpha=0.10)
ax.set_xlabel("cseg 重み β"); ax.set_ylabel("honest CV (ft)")
ax.set_title("③ cseg 比率の掃引(帯 = GPU 実現での上振れ見込み)")
ax.legend(fontsize=8)

ax = fig.add_subplot(2, 3, 4)
d = boot_r["4arm 最適"] - boot_r["3arm 最適"]
ax.hist(d, bins=60, color="#C44E52", alpha=0.75)
ax.axvline(0, c="k", lw=1)
ax.axvline(float(np.mean(d)), c="darkred", ls="--", lw=1.5,
           label=f"Δ={np.mean(d):+.3f}\nP(改善)={np.mean(d<0):.3f}")
ax.set_xlabel("Δ RMSE (4arm − 3arm)"); ax.set_ylabel("頻度")
ax.set_title("④ bootstrap: cseg 追加の利得")
ax.legend(fontsize=8)

ax = fig.add_subplot(2, 3, 5)
ax.boxplot([wopt_boot[:, i] for i in range(K)], labels=NAMES, showfliers=False)
ax.set_ylabel("最適重み"); ax.set_title("⑤ bootstrap 最適重み分布")
ax.tick_params(axis="x", rotation=45)

ax = fig.add_subplot(2, 3, 6)
ax.axis("off")
txt = [
    "【exp259 前調査サマリ】",
    "",
    f"3arm 最適 (cseg 無し) : {best3:.4f}",
    f"    w = {np.round(w3_full, 3)}",
    f"4arm 最適 (cseg 有り) : {best4:.4f}",
    f"    w = {np.round(w4, 3)}",
    "",
    f"cseg 追加の利得   : {best4-best3:+.4f} ft",
    f"P(4arm > 3arm)    : {float(np.mean(d<0)):.3f}",
    f"P(cseg 重み > 0)  : {p_cseg_pos:.3f}",
    "",
    f"ρ_level(cseg, full249) = {rho_lvl.loc['cseg','full249']:.3f}",
    f"ρ_level(cseg, warp)    = {rho_lvl.loc['cseg','warp']:.3f}",
    f"ρ_level(cseg, hmm)     = {rho_lvl.loc['cseg','hmm']:.3f}",
    "",
    "⚠ cseg は CPU 実現。GPU 実現では",
    "  standalone -0.13 → β* は +0.05 上振れ見込み",
]
ax.text(0.02, 0.98, "\n".join(txt), va="top", ha="left", fontsize=10)

fig.suptitle("exp259 — exp249 3-arm blend に cseg を足す前調査(ローカル / CPU 実現 OOF)",
             fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "exp259_probe.png", dpi=130)
print(f"  saved: {OUT/'exp259_probe.png'}")

# ---------------------------------------------------------------- 9. 保存
payload = {
    "note": "cseg は CPU(numba)実現の OOF。GPU 実現では最適 beta が +0.05 程度 上振れ見込み。",
    "standalone": standalone,
    "rho_level": rho_lvl.round(4).to_dict(),
    "rho_perpoint": rho_pt.round(4).to_dict(),
    "arms": NAMES,
    "w_3arm_opt": [float(x) for x in w3_full],
    "cv_3arm_opt": best3,
    "w_4arm_opt": [float(x) for x in w4],
    "cv_4arm_opt": best4,
    "gain_cseg": best4 - best3,
    "cv_exp249_submitted": float(rmse_w([0.60, 0.20, 0.20, 0.0])[0]),
    "bootstrap": df_cmp.to_dict("records"),
    "weight_dist": df_w.to_dict("records"),
    "P_cseg_weight_positive": p_cseg_pos,
    "beta_sweep": df_sweep.to_dict("records"),
    "beta_star_cpu": b_star,
    "gpu_sensitivity": {"cseg_gpu_standalone": CSEG_GPU_STANDALONE,
                        "w_4arm_opt_gpu": [float(x) for x in w4g],
                        "cv_4arm_opt_gpu": best4g,
                        "gain_gpu": best4g - best3},
    "lofo": {"oos_4arm": oos4, "oos_3arm": oos3,
             "optimism_4arm": best4 - oos4, "optimism_3arm": best3 - oos3},
}
(OUT / "probe_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
df_sweep.to_csv(OUT / "beta_sweep.csv", index=False)
print(f"  saved: {OUT/'probe_results.json'}")
print(f"  saved: {OUT/'beta_sweep.csv'}")
print("\n完了")
