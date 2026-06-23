"""
exp112 / analyze_datum.py

補足解析: typewell group は (1) 地理だけでどれだけ復元できるか(kNN純度),
(2) 空間的に近いペアでも別group なら TVT データムがズレるか を可視化。
これは exp029(nugget=井固有レベルoffset)/exp106(cross-well面ズレ)への構造的説明候補。
"""
import pandas as pd, numpy as np, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.spatial.distance import pdist, squareform

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "master.csv"))
xy = df[["x_mid", "y_mid"]].values
grp = df.grp.values
n = len(df)
D = squareform(pdist(xy))
np.fill_diagonal(D, np.inf)

fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

# Panel A: kNN same-group purity
ax = axes[0]
ks = [1, 2, 3, 5, 10, 20]
pur = []
for k in ks:
    idx = np.argsort(D, axis=1)[:, :k]
    pur.append(np.mean([np.mean(grp[idx[i]] == grp[i]) for i in range(n)]))
ax.bar([str(k) for k in ks], [100 * p for p in pur], color="C0")
for i, p in enumerate(pur):
    ax.text(i, 100 * p + 1, f"{100*p:.0f}%", ha="center", fontsize=10)
ax.set_xlabel("近傍本数 k"); ax.set_ylabel("近傍が同 typewell group な割合 (%)")
ax.set_ylim(0, 100)
ax.set_title("(A) group は地理でほぼ復元可\n最近傍の 90% が同group = フィールド=group")

# Panel B: close pairs, Δ(common bottom TVT) same vs diff group
ax = axes[1]
iu = np.triu_indices(n, 1)
dist = squareform(pdist(xy))[iu]
same = grp[iu[0]] == grp[iu[1]]
twmax = df.tw_tvt_max.values
dtw = np.abs(twmax[iu[0]] - twmax[iu[1]])
close = dist < 8000
bins = np.linspace(0, 800, 50)
ax.hist(dtw[close & same], bins=bins, density=True, alpha=0.6, color="C0",
        label=f"同group (n={np.sum(close&same)})")
ax.hist(dtw[close & ~same], bins=bins, density=True, alpha=0.5, color="C3",
        label=f"別group (n={np.sum(close&~same)})")
ax.set_xlabel("|Δ 共通底TVT (tw_tvt_max)|  (ft)")
ax.set_ylabel("密度")
ax.set_title("(B) 空間的に近い(<8000ft)坑井ペアでも\n別groupなら TVT データムが ~200ft ズレる\n(同group=完全共通0ft)")
ax.legend()

# Panel C: 隣接する別group の例(空間オーバーラップ帯)
ax = axes[2]
nearest_other = np.array([D[i][grp != grp[i]].argmin() for i in range(n)])
nd = np.array([D[i][grp != grp[i]].min() for i in range(n)])
# 最近接別group距離が小さい well 周辺を描く: 上位 overlap well の group ペアを色分け
ov = np.argsort(nd)[:120]
shown = df.iloc[ov]
gids = shown.grp.unique()
cmap = plt.get_cmap("tab20")
for j, gid in enumerate(gids):
    s = shown[shown.grp == gid]
    ax.scatter(s.x_mid, s.y_mid, s=30, color=cmap(j % 20), label=f"g{gid}")
ax.set_xlabel("X (ft)"); ax.set_ylabel("Y (ft)")
ax.set_title("(C) 別groupが空間的に隣接する『境界帯』\n(10%の坑井で最近傍が別group=別データム)")
ax.set_aspect("equal")

fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_datum_purity.png"), dpi=130)
plt.close(fig)
print("wrote fig_datum_purity.png")
print(f"kNN purity: k=1 {100*pur[0]:.0f}%  k=5 {100*pur[3]:.0f}%  k=10 {100*pur[4]:.0f}%")
print(f"close pairs Δdatum: same median {np.median(dtw[close&same]):.0f}ft  diff median {np.median(dtw[close&~same]):.0f}ft")
