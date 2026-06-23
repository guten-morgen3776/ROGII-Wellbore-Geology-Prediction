"""exp116 続き: 近傍(a,b)+掘削方位b+収縮 の検証図(fig12)。"""
import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.spatial import cKDTree

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(OUT))
TRAIN = os.path.join(ROOT, "input", "train")

ref = pd.read_csv(os.path.join(OUT, "well_features.csv")).set_index("case")
az = np.radians(ref["azimuth"].values); U_all = np.c_[np.sin(az), np.cos(az)]
PSxy = ref[["ps_x", "ps_y"]].values; cidx = {c: i for i, c in enumerate(ref.index.to_numpy())}

W = {}
for f in sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))):
    case = os.path.basename(f).split("__")[0]
    if case not in cidx:
        continue
    df = pd.read_csv(f); md, Z, TVT, TI = df.MD.values, df.Z.values, df.TVT.values, df.TVT_input.values
    known = ~np.isnan(TI); ev = ~known
    if ev.sum() == 0 or known.sum() < 20:
        continue
    ps = np.where(known)[0][-1]; dZ = Z[ev] - Z[ps]; dN = md[ev] - md[ps]; true = TVT[ev]; tps = TVT[ps]
    dt = true - tps
    W[case] = dict(dZ=dZ, dN=dN, true=true, tps=tps, b_am1=float(np.sum(dN * (dt + dZ)) / np.sum(dN * dN)))
cases = list(W.keys()); N = len(cases)
pos = PSxy[[cidx[c] for c in cases]]; U = U_all[[cidx[c] for c in cases]]
b_am1 = np.array([W[c]["b_am1"] for c in cases]); tree = cKDTree(pos)

K = 80
b_drill = np.empty(N)
for i in range(N):
    d, nn = tree.query(pos[i], k=K + 1); nb = np.array([j for j in nn if j != i][:K])
    dd = np.hypot(*(pos[nb] - pos[i]).T); w = 1 / np.maximum(dd, 1.0) ** 2; w /= w.sum()
    Uw = U[nb] * np.sqrt(w)[:, None]; D, *_ = np.linalg.lstsq(Uw, b_am1[nb] * np.sqrt(w), rcond=None)
    b_drill[i] = D @ U[i]

def rmse(c):
    sse = 0; n = 0
    for i in range(N):
        w = W[cases[i]]; e = (w["tps"] - c * (w["dZ"] - b_drill[i] * w["dN"])) - w["true"]
        sse += np.sum(e * e); n += len(e)
    return np.sqrt(sse / n)

cs = np.round(np.arange(0.0, 1.21, 0.1), 2)
rc = [rmse(c) for c in cs]
cbest = cs[int(np.argmin(rc))]; rbest = min(rc)
oosR2 = 1 - np.sum((b_am1 - b_drill) ** 2) / np.sum((b_am1 - b_am1.mean()) ** 2)
corr = np.corrcoef(b_am1, b_drill)[0, 1]

fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))
# (a) RMSE 階段
names = ["persistence", "本手法\n(掘削方位b+収縮)", "UK 面推定\n(exp029)", "blend\n(既存最良)"]
vals = [15.91, rbest, 10.64, 8.26]
cols = ["#7f7f7f", "#2ca02c", "#1f77b4", "#9467bd"]
ax[0].bar(names, vals, color=cols)
for i, v in enumerate(vals):
    ax[0].text(i, v + 0.2, f"{v:.2f}", ha="center", fontsize=11, weight="bold")
ax[0].axhline(15.91, color="k", ls=":", lw=1)
ax[0].set_ylabel("pooled RMSE (ft, 773 honest)")
ax[0].set_title(f"(a) 本手法は persistence を +{15.91-rbest:.2f} 改善(honest {rbest:.2f})\nだが UK/blend には届かず=標準では非優位")
ax[0].set_ylim(0, 17)
# (b) b 掘削方位推定の妥当性
ax[1].scatter(b_am1, b_drill, s=10, alpha=.4, color="#2ca02c")
lim = [b_am1.min(), b_am1.max()]; ax[1].plot(lim, lim, "r--", label="1:1")
ax[1].set_xlabel("真の最適 b (b_am1=地層ディップ率)")
ax[1].set_ylabel("掘削方位からの推定 b (近傍D·u, LOO)")
ax[1].set_title(f"(b) b は掘削方位で当たる(ユーザ指摘どおり)\nOOS R²={oosR2:.3f}  corr={corr:.3f}")
ax[1].legend()
# (c) c sweep
ax[2].plot(cs, rc, "o-", color="#2ca02c")
ax[2].axhline(15.91, color="#7f7f7f", ls="--", label="persistence 15.91")
ax[2].axhline(10.64, color="#1f77b4", ls=":", label="UK 10.64")
ax[2].axvline(cbest, color="k", ls=":", lw=1)
ax[2].set_xlabel("収縮係数 c (a_eff=-c)")
ax[2].set_ylabel("pooled RMSE")
ax[2].set_title(f"(c) 収縮の内部最適 c≈{cbest:.1f}(=a_eff≈-{cbest:.1f})\n生a=-1(c=1)はレバー腕で悪化")
ax[2].legend()
fig.suptitle("exp116  近傍(a,b)+掘削方位b+収縮 で TVT 予測(ユーザ再設計): persistence 超え達成・UK未満", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig12_neighbor_ab.png"), dpi=110)
plt.close(fig)
print(f"saved fig12  best c={cbest} rmse={rbest:.3f}  b OOS R²={oosR2:.3f}")
