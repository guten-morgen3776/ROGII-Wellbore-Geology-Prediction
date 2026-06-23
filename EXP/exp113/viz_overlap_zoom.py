"""
exp113 / viz_overlap_zoom.py
空間的に重なる2フィールド(別typewell group)のズーム図。
同じ深さ・同じ場所で別 typewell に割り当てられている = 純粋な最近傍規則では作れない配置。
"""
import numpy as np, pandas as pd, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.spatial.distance import cdist

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "..", "exp112", "master.csv"))

# 重なるペア例
pairs = [(6, 3), (8, 24), (0, 30)]
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, (ga, gb) in zip(axes, pairs):
    A = df[df.grp == ga]
    B = df[df.grp == gb]
    for _, r in A.iterrows():
        ax.plot([r.x_heel, r.x_toe], [r.y_heel, r.y_toe], "-", color="C0", lw=1.6, alpha=0.8)
    for _, r in B.iterrows():
        ax.plot([r.x_heel, r.x_toe], [r.y_heel, r.y_toe], "-", color="C3", lw=1.6, alpha=0.8)
    # 幾何中央値(推定typewell)
    gma = A[["x_mid", "y_mid"]].median().values
    gmb = B[["x_mid", "y_mid"]].median().values
    ax.scatter(*gma, marker="*", s=350, color="C0", edgecolor="k", zorder=6)
    ax.scatter(*gmb, marker="*", s=350, color="C3", edgecolor="k", zorder=6)
    # 近接 cross-group ペア(mid<2500ft)を線で結ぶ
    DA = cdist(A[["x_mid", "y_mid"]].values, B[["x_mid", "y_mid"]].values)
    ia, ib = np.where(DA < 2500)
    for a, b in zip(ia, ib):
        pa = A.iloc[a][["x_mid", "y_mid"]].values
        pb = B.iloc[b][["x_mid", "y_mid"]].values
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], ":", color="purple", lw=0.8, alpha=0.6)
    dzmed = abs(A.z_mid.median() - B.z_mid.median())
    ax.set_title(f"grp{ga}(青,n={len(A)}) と grp{gb}(赤,n={len(B)})\n"
                 f"空間的に重なるが別typewell・深さ差 |Δz|={dzmed:.0f}ft のみ\n"
                 f"近接ペア(<2500ft)={len(ia)}本(紫点線)")
    ax.set_xlabel("X (ft)"); ax.set_ylabel("Y (ft)"); ax.set_aspect("equal")
fig.suptitle("別 typewell group なのに同じ場所・同じ深さで掘られた坑道(★=推定typewell位置)\n"
             "= 純粋な『最近傍の垂直井』規則では生成できない = 非幾何的な割当キーの存在", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_overlap_zoom.png"), dpi=130)
plt.close(fig)
print("wrote fig_overlap_zoom.png")
for ga, gb in pairs:
    A = df[df.grp == ga]; B = df[df.grp == gb]
    DA = cdist(A[["x_mid", "y_mid"]].values, B[["x_mid", "y_mid"]].values)
    print(f"grp{ga}↔grp{gb}: 最近接cross-pair={DA.min():.0f}ft, |Δz_med|={abs(A.z_mid.median()-B.z_mid.median()):.0f}ft")
