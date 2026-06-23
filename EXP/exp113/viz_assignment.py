"""
exp113 / viz_assignment.py

幾何中央値で推定した typewell 位置の Voronoi 図と、
「最近傍typewell規則」に反する坑道(violation)を可視化。
さらに group territory の凸包侵入(別groupの坑道が自group凸包内にどれだけ入るか)を解析。
"""
import numpy as np, pandas as pd, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.spatial import Voronoi, voronoi_plot_2d, ConvexHull
from matplotlib.path import Path as MplPath

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "..", "exp112", "master.csv"))
GROUPS = sorted(df.grp.unique())
SZ = df.groupby("grp").size()
gens = np.load(os.path.join(HERE, "gens_mid.npy"))  # (G,2) heel-... 実は mid 幾何中央値
mid = df[["x_mid", "y_mid"]].values
own_idx = np.array([GROUPS.index(g) for g in df.grp.values])

# violation 判定(mid)
D = np.linalg.norm(mid[:, None, :] - gens[None, :, :], axis=2)
nearest = D.argmin(1)
viol = nearest != own_idx

# ---- Fig 1: Voronoi 全体図 + violation ----
fig, ax = plt.subplots(figsize=(13, 11))
vor = Voronoi(gens)
voronoi_plot_2d(vor, ax=ax, show_vertices=False, show_points=False,
                line_colors="gray", line_width=0.7, line_alpha=0.5)
cmap = plt.get_cmap("tab20")
for j, g in enumerate(GROUPS):
    s = df[df.grp == g]
    ax.scatter(s.x_mid, s.y_mid, s=12, color=cmap(j % 20), alpha=0.8)
ax.scatter(gens[:, 0], gens[:, 1], marker="*", s=160, color="black",
           edgecolor="white", linewidth=0.6, zorder=5, label="推定typewell(幾何中央値)")
ax.scatter(mid[viol, 0], mid[viol, 1], marker="x", s=55, color="red", linewidth=1.6,
           zorder=6, label=f"違反坑道 (自typewellが最近傍でない) n={viol.sum()}")
ax.set_xlim(df.x_mid.min() - 5000, df.x_mid.max() + 5000)
ax.set_ylim(df.y_mid.min() - 5000, df.y_mid.max() + 5000)
ax.set_xlabel("X (ft)"); ax.set_ylabel("Y (ft)"); ax.set_aspect("equal")
ax.set_title(f"幾何中央値 typewell の Voronoi 分割 vs 実 group 割当\n"
             f"純度 {100*(~viol).mean():.0f}% — 残り {100*viol.mean():.0f}% は最近傍規則に反する"
             f"(★=推定typewell, 色=実group, 赤×=違反)")
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_voronoi_violations.png"), dpi=130)
plt.close(fig)

# ---- Fig 2: 凸包侵入(territory overlap)----
# 各 group の凸包に、他 group の坑道が何本入っているか
intr_rows = []
hulls = {}
for g in GROUPS:
    s = df[df.grp == g][["x_mid", "y_mid"]].values
    if len(s) < 3:
        continue
    try:
        h = ConvexHull(s)
        hulls[g] = MplPath(s[h.vertices])
    except Exception:
        continue
intr_count = {}
for g, path in hulls.items():
    other = df[df.grp != g][["x_mid", "y_mid"]].values
    other_g = df[df.grp != g].grp.values
    inside = path.contains_points(other)
    intr_count[g] = inside.sum()
    if inside.sum() > 0:
        # どの group が侵入しているか
        from collections import Counter
        cc = Counter(other_g[inside])
        intr_rows.append(dict(grp=g, size=int(SZ[g]), n_intruders=int(inside.sum()),
                              top_intruder_grp=int(cc.most_common(1)[0][0]),
                              top_intruder_n=int(cc.most_common(1)[0][1])))
intr = pd.DataFrame(intr_rows).sort_values("n_intruders", ascending=False)
intr.to_csv(os.path.join(HERE, "hull_intrusion.csv"), index=False)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
ax = axes[0]
# margin 分布
from numpy import inf
Dm = D.copy()
Dm[np.arange(len(df)), own_idx] = inf
own_d = D[np.arange(len(df)), own_idx]
margin = own_d - Dm.min(1)
ax.hist(margin[~viol], bins=np.linspace(-12000, 0, 40), color="C0", alpha=0.7, label="整合(自typewell最近傍)")
ax.hist(margin[viol], bins=np.linspace(0, 16000, 40), color="C3", alpha=0.7, label="違反")
ax.axvline(0, color="k", lw=1)
ax.axvline(2000, color="gray", ls=":", label="境界級閾値2000ft")
ax.set_xlabel("margin = 自typewell距離 − 最近の他typewell距離 (ft)\n負=整合, 正=違反(大ほど深い侵入)")
ax.set_ylabel("坑道数")
ax.set_title(f"違反の深さ分布: 違反{viol.sum()}本のうち\n"
             f"境界級(<2000ft)は{100*(margin[viol]<2000).mean():.0f}%、"
             f"残り{100*(margin[viol]>=2000).mean():.0f}%は深い侵入(非幾何)")
ax.legend(fontsize=9)

ax = axes[1]
sizes = np.array([SZ[g] for g in hulls])
counts = np.array([intr_count[g] for g in hulls])
ax.scatter(sizes, counts, s=40, color="C2")
for g in hulls:
    if intr_count[g] >= 8:
        ax.annotate(str(g), (SZ[g], intr_count[g]), fontsize=8)
ax.set_xlabel("group サイズ"); ax.set_ylabel("自group凸包内に侵入した別group坑道数")
ax.set_title(f"フィールド territory の空間オーバーラップ\n"
             f"侵入総数={int(counts.sum())}本 — 別groupが自フィールド領域に食い込む\n"
             f"(純粋な地理分割なら侵入は少ないはず)")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_intrusion_margin.png"), dpi=130)
plt.close(fig)

print(f"violations(mid): {viol.sum()}/{len(df)} ({100*viol.mean():.1f}%)")
print(f"凸包侵入: 総侵入坑道数={int(sum(intr_count.values()))}本 (別groupが自フィールド凸包に侵入)")
print(f"侵入を受けた group 数: {int((np.array(list(intr_count.values()))>0).sum())}/{len(intr_count)}")
print("\n=== territory 侵入 上位 ===")
print(intr.head(12).to_string(index=False))
print("\nsaved fig_voronoi_violations.png, fig_intrusion_margin.png, hull_intrusion.csv")
