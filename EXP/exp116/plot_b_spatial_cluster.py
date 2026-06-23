"""
exp116 追加: b カテゴリの空間分布 と (X,Y,Z,b) クラスタリングの可視化。
ユーザ依頼:
  1) b二峰を high_b_peak/low_b_peak/edge/others で色分けし X-Y-Z 空間分布を可視化
  2) (X,Y,Z,b) で井をクラスタリングし結果を可視化
素材: well_features.csv (位置+b), b_categories.csv (カテゴリ)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
import japanize_matplotlib  # noqa
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI

OUT = os.path.dirname(os.path.abspath(__file__))

feat = pd.read_csv(os.path.join(OUT, "well_features.csv"))
cat = pd.read_csv(os.path.join(OUT, "b_categories.csv"))
df = feat.merge(cat[["case", "category", "gmm_post_pos"]], on="case", how="inner")

CATS = ["high_b_peak", "low_b_peak", "edge", "others"]
CCOL = {"high_b_peak": "#d62728", "low_b_peak": "#1f77b4",
        "edge": "#ff9f0e", "others": "#555555"}
CLAB = {"high_b_peak": "high_b_peak (b>0, updip)", "low_b_peak": "low_b_peak (b<0, downdip)",
        "edge": "edge (峰間)", "others": "others (極端裾)"}

X, Y, Z = df["x_mid"].values, df["y_mid"].values, df["z_mid"].values

# ============================================================
# 図1: b カテゴリの空間分布 (X-Y plan / 3D / 断面 / ヒスト)
# ============================================================
fig = plt.figure(figsize=(15, 11))

# (a) X-Y plan view
axa = fig.add_subplot(2, 2, 1)
for c in CATS:
    s = df["category"] == c
    axa.scatter(X[s], Y[s], s=14, c=CCOL[c], label=CLAB[c],
                alpha=.75, edgecolors="none")
axa.set_xlabel("X (x_mid)"); axa.set_ylabel("Y (y_mid)")
axa.set_title("(a) 平面図 X-Y を b カテゴリで色分け\n高b/低bが位置でなく入り混じる=方位依存")
axa.legend(fontsize=8, markerscale=1.5); axa.set_aspect("equal", "datalim")

# (b) 3D X-Y-Z
axb = fig.add_subplot(2, 2, 2, projection="3d")
for c in CATS:
    s = df["category"] == c
    axb.scatter(X[s], Y[s], Z[s], s=10, c=CCOL[c], label=c, alpha=.7, edgecolors="none")
axb.set_xlabel("X"); axb.set_ylabel("Y"); axb.set_zlabel("Z (elev, 深いほど負)")
axb.set_title("(b) 3D 空間分布 (X-Y-Z)")
axb.view_init(elev=18, azim=-60)

# (c) 断面: 地域ディップ方位に沿う座標 s vs Z, b カテゴリ色分け
#   downdip 方位 ~137.6度。s = 投影距離(地図上)
# 平面回帰 z = a + bx*X + by*Y
A = np.c_[np.ones_like(X), X, Y]
coef, *_ = np.linalg.lstsq(A, Z, rcond=None)
gx, gy = coef[1], coef[2]            # ∂Z/∂X, ∂Z/∂Y (updip 勾配=Z増加方向)
gnorm = np.hypot(gx, gy)
# downdip 単位ベクトル = -gradient/|grad|
ddx, ddy = -gx / gnorm, -gy / gnorm
s_coord = (X - X.mean()) * ddx + (Y - Y.mean()) * ddy   # downdip 方向の距離
axc = fig.add_subplot(2, 2, 3)
for c in CATS:
    m = df["category"] == c
    axc.scatter(s_coord[m], Z[m], s=12, c=CCOL[c], alpha=.7, edgecolors="none", label=c)
dip_deg_reg = np.degrees(np.arctan(gnorm))
axc.set_xlabel(f"downdip 方位({np.degrees(np.arctan2(ddx,ddy))%360:.0f}°)に沿う水平距離 (ft)")
axc.set_ylabel("Z (elevation)")
axc.set_title(f"(c) 構造断面: 地域ディップ ~{dip_deg_reg:.2f}° (面 R²={np.corrcoef(A@coef,Z)[0,1]**2:.3f})\n"
              "深さは滑らかな単一構造、カテゴリは深さに依らない")
axc.legend(fontsize=8)

# (d) b ヒスト + カテゴリ色
axd = fig.add_subplot(2, 2, 4)
bins = np.linspace(df["b_full"].min(), df["b_full"].max(), 70)
for c in CATS:
    axd.hist(df.loc[df["category"] == c, "b_full"], bins=bins,
             color=CCOL[c], alpha=.85, label=f"{c} (n={int((df['category']==c).sum())})")
axd.axvline(0, color="k", ls=":", lw=1)
axd.set_xlabel("b_full (切片, ft/ft)"); axd.set_ylabel("井数")
axd.set_title("(d) b の二峰とカテゴリ\n谷(|b|<0.005)はほぼ空: 1/773")
axd.legend(fontsize=8)

fig.suptitle("exp116  b カテゴリ(high/low/edge/others)の空間分布", fontsize=15)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig6_b_category_spatial.png"), dpi=110)
plt.close(fig)
print("saved fig6_b_category_spatial.png  (regional dip %.2f deg, downdip az %.0f)"
      % (dip_deg_reg, np.degrees(np.arctan2(ddx, ddy)) % 360))

# ============================================================
# 図2: (X,Y,Z,b) クラスタリング
# ============================================================
K = df["grp"].nunique()   # = 54, 既知フィールド数に合わせる
pos = StandardScaler().fit_transform(np.c_[X, Y, Z])
posb = StandardScaler().fit_transform(np.c_[X, Y, Z, df["b_full"].values])

km_xyz = KMeans(K, n_init=10, random_state=0).fit_predict(pos)
km_xyzb = KMeans(K, n_init=10, random_state=0).fit_predict(posb)
grp = df["grp"].values
ari_xyz = ARI(grp, km_xyz)
ari_xyzb = ARI(grp, km_xyzb)

def plan(ax, labels, title, cmap="tab20"):
    ax.scatter(X, Y, s=12, c=labels, cmap=cmap, alpha=.85, edgecolors="none")
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_title(title)
    ax.set_aspect("equal", "datalim")

fig, ax = plt.subplots(2, 3, figsize=(18, 11))
plan(ax[0, 0], km_xyz, f"(a) KMeans on (X,Y,Z)  k={K}\nARI vs typewell grp = {ari_xyz:.3f}")
plan(ax[0, 1], km_xyzb, f"(b) KMeans on (X,Y,Z,b)  k={K}\nARI vs typewell grp = {ari_xyzb:.3f}")
plan(ax[0, 2], grp, f"(c) 真の typewell group (地質コンパートメント)\n参照 (n_grp={K})")

# 下段: b を入れると何が起きるか — 代表フィールドの拡大
# 両符号を多く含む多井 grp を選ぶ
gg = df.groupby("grp").agg(n=("case", "size"),
                           fpos=("b_full", lambda x: (x > 0).mean()),
                           xm=("x_mid", "mean"), ym=("y_mid", "mean"))
gg = gg[(gg["n"] >= 12) & (gg["fpos"].between(0.3, 0.7))].sort_values("n", ascending=False)
examples = gg.index[:3].tolist()
for j, g in enumerate(examples):
    m = df["grp"] == g
    axx = ax[1, j]
    sc = axx.scatter(X[m], Y[m], s=45, c=df.loc[m, "b_full"], cmap="coolwarm",
                     vmin=-0.05, vmax=0.05, edgecolors="k", linewidths=.3)
    # (xyzb)クラスタの境界を色枠で
    axx.set_title(f"拡大: grp {g} (n={int(m.sum())}, b>0率 {gg.loc[g,'fpos']:.2f})\n"
                  "同一フィールド内に updip/downdip 両方=b は地質区画を横断")
    axx.set_xlabel("X"); axx.set_ylabel("Y"); axx.set_aspect("equal", "datalim")
    plt.colorbar(sc, ax=axx, fraction=.046, label="b_full")
fig.suptitle("exp116  (X,Y,Z,b) クラスタリング: b は grp 復元を悪化させる(掘削方位軸で直交)", fontsize=15)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig7_cluster_xyzb.png"), dpi=110)
plt.close(fig)
print(f"saved fig7_cluster_xyzb.png  ARI xyz={ari_xyz:.3f} xyzb={ari_xyzb:.3f}  examples={examples}")

# ============================================================
# 図3: b = 地域ディップを掘削方位に投影した量 (なぜ二峰/直交か)
# ============================================================
az = np.radians(df["azimuth"].values)
b = df["b_full"].values
# 各井の水平単位ベクトル (heel->toe)
ux = df["x_toe"].values - df["x_heel"].values
uy = df["y_toe"].values - df["y_heel"].values
un = np.hypot(ux, uy); ux, uy = ux / un, uy / un
proj = -(gx * ux + gy * uy)   # 掘削方向の構造勾配(downdip 進行で正)

fig, ax = plt.subplots(1, 3, figsize=(18, 5.6))
# (a) 方位 quiver, b 符号で色
axq = ax[0]
col = np.where(b > 0, CCOL["high_b_peak"], CCOL["low_b_peak"])
axq.quiver(X, Y, ux, uy, color=col, angles="xy", scale=30, width=.003, alpha=.7)
# downdip 矢印
axq.annotate("", xy=(X.mean() + ddx * 4e4, Y.mean() + ddy * 4e4),
             xytext=(X.mean(), Y.mean()),
             arrowprops=dict(arrowstyle="-|>", color="k", lw=2.5))
axq.text(X.mean(), Y.mean(), "  地域 downdip", fontsize=10, weight="bold")
axq.set_title("(a) 掘削方位(矢印) と b 符号(赤=updip b>0/青=downdip b<0)\n二方向掘り=b二峰の起源")
axq.set_xlabel("X"); axq.set_ylabel("Y"); axq.set_aspect("equal", "datalim")

# (b) 方位 vs b: 二方位掘削が b 符号を二分
r2 = np.corrcoef(proj, b)[0, 1] ** 2
axp = ax[1]
sc = axp.scatter(df["azimuth"], b, s=14, c=b, cmap="coolwarm",
                 vmin=-0.05, vmax=0.05, alpha=.7, edgecolors="none")
axp.axhline(0, color="k", ls=":", lw=1)
axp.set_xlabel("掘削方位 azimuth (度)")
axp.set_ylabel("b_full")
axp.set_title(f"(b) 二つの掘削方位 → b の符号が二分\n地域ディップの方位投影で R²={r2:.3f}")

# (c) dip_deg vs b
axd2 = ax[2]
dd = df["dip_deg"].values
mdd = np.isfinite(dd) & np.isfinite(b)
axd2.scatter(dd[mdd], b[mdd], s=12, alpha=.5, color="C2")
xs = np.sort(dd[mdd])
axd2.plot(xs, np.tan(np.radians(xs)), "r--", label="b=tan(dip)")
cc = np.corrcoef(dd[mdd], b[mdd])[0, 1]
axd2.set_xlabel("井固有 構造ディップ dip_deg (符号付き, °)")
axd2.set_ylabel("b_full")
axd2.set_title(f"(c) b は符号付き局所ディップそのもの\ncorr = {cc:.4f}")
axd2.legend()
fig.suptitle("exp116  b の正体 = 地層ディップ × 掘削方位 (∴ 位置でなく方位で決まり grp と直交)", fontsize=15)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig8_b_is_dip_projection.png"), dpi=110)
plt.close(fig)
print(f"saved fig8_b_is_dip_projection.png  proj R²={r2:.3f} corr(dip_deg,b)={cc:.4f}")
