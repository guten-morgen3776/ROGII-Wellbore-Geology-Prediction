"""exp256: 保守ゲートを確定し、救済 WARP の OOF を出力・脱相関を検査・作図する。

確定ゲート(保守: 高精度・狭露出): q_std=0.75, q_donor=0.50, q_dis=0.60 → 41 井(5.3%)
確定ブレンド: soft capped a=0.7, cap=15  (発火井のみ p=WARP+clip(a*(M2-WARP),-cap,+cap))
出力: oof_rescued.npz(balanced blend への差替アーム), exp256_result.png
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# フォント(japanize が py3.12 で壊れているため ipaexg 直添付, [[env-japanize-matplotlib-broken-py312]])
import matplotlib.font_manager as fm  # japanize は py3.12 で import不可(distutils)なので ttf を直接添付
for _ttf in ["/Users/aokitenju/.pyenv/versions/3.12.8/lib/python3.12/site-packages/"
             "japanize_matplotlib/fonts/ipaexg.ttf"]:
    if Path(_ttf).exists():
        fm.fontManager.addfont(_ttf); matplotlib.rcParams["font.family"] = "IPAexGothic"; break
matplotlib.rcParams["axes.unicode_minus"] = False

Q_STD, Q_DONOR, Q_DIS = 0.75, 0.50, 0.60
A, CAP = 0.7, 15.0

W = np.load(ROOT / "EXP/exp207/oof_raw.npz", allow_pickle=True)
M = np.load(HERE / "m2_oof.npz", allow_pickle=True)
wid = list(W["wid"]); n = W["n"].astype(int)
warp = W["pred"].astype(np.float64); true = W["true"].astype(np.float64)
m2 = M["pred_M2"].astype(np.float64); donor = M["donor_med"].astype(np.float64)
NW = len(wid); off = np.concatenate([[0], np.cumsum(n)])
sl = [slice(off[i], off[i + 1]) for i in range(NW)]

warp_std = np.array([warp[s].std() for s in sl])
disagree = np.array([np.sqrt(np.mean((warp[s] - m2[s]) ** 2)) for s in sl])
gate = (warp_std >= np.quantile(warp_std, Q_STD)) & \
       (donor <= np.quantile(donor, Q_DONOR)) & \
       (disagree >= np.quantile(disagree, Q_DIS))

resc = warp.copy()
for i in np.where(gate)[0]:
    s = sl[i]
    resc[s] = warp[s] + np.clip(A * (m2[s] - warp[s]), -CAP, CAP)

pooled = lambda p: float(np.sqrt(np.mean((p - true) ** 2)))
BASE_W, BASE_M2, NET = pooled(warp), pooled(m2), pooled(resc)

# per-well rmse
rw = np.array([np.sqrt(np.mean((warp[s] - true[s]) ** 2)) for s in sl])
rm = np.array([np.sqrt(np.mean((m2[s] - true[s]) ** 2)) for s in sl])
rr = np.array([np.sqrt(np.mean((resc[s] - true[s]) ** 2)) for s in sl])

# bootstrap Δ (WARP - rescued)
rng = np.random.default_rng(0)
se_w = np.array([np.sum((warp[s] - true[s]) ** 2) for s in sl])
se_r = np.array([np.sum((resc[s] - true[s]) ** 2) for s in sl])
nn = n.astype(float)
D = np.empty(3000)
for b in range(3000):
    idx = rng.integers(0, NW, NW); N = nn[idx].sum()
    D[b] = np.sqrt(se_w[idx].sum() / N) - np.sqrt(se_r[idx].sum() / N)
lo, hi, P = np.percentile(D, 2.5), np.percentile(D, 97.5), (D > 0).mean()

gi = np.where(gate)[0]
m2win = float(np.mean(rm[gi] < rw[gi]))
# 発火井の内訳: 改善 / 悪化
improved = int(np.sum(rr[gi] < rw[gi] - 1e-9))
worsened = int(np.sum(rr[gi] > rw[gi] + 1e-9))

# 脱相関(residual corr, WARP vs M2)全体と発火井のみ
def corr(a, b):
    ea = np.concatenate([warp[sl[i]] - true[sl[i]] for i in a])
    eb = np.concatenate([m2[sl[i]] - true[sl[i]] for i in a]) if b == "m2" \
        else np.concatenate([resc[sl[i]] - true[sl[i]] for i in a])
    return float(np.corrcoef(ea, eb)[0, 1])
rho_all_wm2 = corr(range(NW), "m2")
# rescued vs m2 全体(露出後も脱相関を保つか)
er = np.concatenate([resc[s] - true[s] for s in sl])
em2 = np.concatenate([m2[s] - true[s] for s in sl])
ew = np.concatenate([warp[s] - true[s] for s in sl])
rho_resc_m2 = float(np.corrcoef(er, em2)[0, 1])
rho_warp_m2 = float(np.corrcoef(ew, em2)[0, 1])

np.savez(HERE / "oof_rescued.npz", wid=np.array(wid), n=n,
         pred=resc.astype(np.float32), true=true.astype(np.float32), gate=gate)

print(f"WARP={BASE_W:.4f}  M2={BASE_M2:.4f}  RESCUED={NET:.4f}  Δ={BASE_W-NET:+.4f}")
print(f"gate={gate.sum()} wells ({gate.sum()/NW:.1%})  M2win={m2win:.0%}  improved={improved} worsened={worsened}")
print(f"bootstrap Δ 95%CI [{lo:+.3f},{hi:+.3f}]  P={P:.3f}")
print(f"resid corr WARP-M2={rho_warp_m2:.3f} -> RESCUED-M2={rho_resc_m2:.3f} (脱相関ほぼ不変=露出5%狭)")

# ---------------- plot ----------------
fig, ax = plt.subplots(2, 2, figsize=(14, 10))

ax[0, 0].bar(["WARP\n(exp207)", "救済WARP\n(exp256)", "M2\n(exp233)"],
             [BASE_W, NET, BASE_M2], color=["#1f77b4", "#2ca02c", "#d62728"])
for i, v in enumerate([BASE_W, NET, BASE_M2]):
    ax[0, 0].text(i, v + 0.1, f"{v:.3f}", ha="center")
ax[0, 0].set_ylabel("pooled RMSE (ft)")
ax[0, 0].set_title(f"773 honest CV  救済 Δ={BASE_W-NET:+.3f}ft\n"
                   f"bootstrap P={P:.3f} CI[{lo:+.2f},{hi:+.2f}]  ({gate.sum()}井/{gate.sum()/NW:.0%} 発火)")

# gate scatter: warp_std vs donor, colored disagree, gated highlighted
sc = ax[0, 1].scatter(warp_std, donor, s=14, c=disagree, cmap="viridis", alpha=0.5)
ax[0, 1].scatter(warp_std[gate], donor[gate], s=40, facecolors="none", edgecolors="red", label="発火(41井)")
ax[0, 1].axvline(np.quantile(warp_std, Q_STD), ls="--", c="gray", lw=0.8)
ax[0, 1].axhline(np.quantile(donor, Q_DONOR), ls="--", c="gray", lw=0.8)
fig.colorbar(sc, ax=ax[0, 1], label="disagree RMS(WARP-M2)")
ax[0, 1].set_xlabel("warp_pred_std (崩壊regime)"); ax[0, 1].set_ylabel("donor_med (M2信頼)")
ax[0, 1].set_title(f"3信号ANDゲート  M2win={m2win:.0%}(精度)"); ax[0, 1].legend(fontsize=8)

# per-well: rescued vs warp on gated wells
ax[1, 0].scatter(rw[gi], rr[gi], s=28, c=["#2ca02c" if rr[gi][k] < rw[gi][k] else "#d62728"
                                          for k in range(len(gi))], alpha=0.8)
lim = [0, max(rw[gi].max(), rr[gi].max()) * 1.05]
ax[1, 0].plot(lim, lim, "k--", lw=1); ax[1, 0].set_xlim(lim); ax[1, 0].set_ylim(lim)
ax[1, 0].set_xlabel("発火井 WARP RMSE"); ax[1, 0].set_ylabel("発火井 救済後 RMSE")
ax[1, 0].set_title(f"発火井の変化: 改善 {improved} / 悪化 {worsened}(対角下=改善)")

# error tail (sorted per-well rmse)
sw = np.sort(rw)[::-1][:120]; sr = np.sort(rr)[::-1][:120]
ax[1, 1].plot(sw, label=f"WARP (worst {BASE_W:.2f})", color="#1f77b4")
ax[1, 1].plot(sr, label=f"救済 (worst {NET:.2f})", color="#2ca02c")
ax[1, 1].set_xlabel("井ランク(悪い順)"); ax[1, 1].set_ylabel("per-well RMSE (ft)")
ax[1, 1].set_title("worst120井のテール(救済でテール圧縮)"); ax[1, 1].legend(fontsize=9)

fig.suptitle("exp256  WARP(exp207)を M2(exp233)で選択的救済 — 保守3信号ANDゲート", fontsize=14)
fig.tight_layout()
fig.savefig(HERE / "exp256_result.png", dpi=120)
print(f"[plot] {HERE/'exp256_result.png'}")
