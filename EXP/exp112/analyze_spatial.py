"""
exp112 / analyze_spatial.py

同じ垂直井(typewell group)を共有する水平坑井の空間的位置関係を解析・可視化する。

解析項目:
  1. 全フィールドの平面マップ(X-Y)を typewell group で色分け
  2. group ごとの空間コンパクトさ(centroid からの広がり, 最大ペア距離)
  3. within-group vs between-group の空間距離分布
  4. typewell スライス窓と空間位置の関係(common bottom datum / regional dip)
  5. group 内の坑井方位(azimuth)分布 — 平行掘りか
  6. 空間位置 (X,Y) → 評価ゾーン深さ/Z の地域トレンド(dip)

出力: EXP/exp112/fig_*.png, EXP/exp112/group_stats.csv
"""
import pandas as pd, numpy as np, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.spatial.distance import pdist, squareform

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "master.csv"))
SZ = df.groupby("grp").size()
df["grp_size"] = df.grp.map(SZ)

# ---------------------------------------------------------------------------
# 1. 平面マップ: 全坑井を typewell group で色分け(坑井は heel→toe の線分で描画)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 11))
big_groups = SZ[SZ >= 10].index.tolist()
cmap = plt.get_cmap("tab20")
for i, gid in enumerate(SZ.sort_values(ascending=False).index):
    sub = df[df.grp == gid]
    col = cmap(i % 20) if gid in big_groups else (0.7, 0.7, 0.7)
    for _, r in sub.iterrows():
        ax.plot([r.x_heel, r.x_toe], [r.y_heel, r.y_toe], "-", color=col, lw=1.2, alpha=0.8)
    cx, cy = sub.x_mid.mean(), sub.y_mid.mean()
    if SZ[gid] >= 14:
        ax.text(cx, cy, str(gid), fontsize=9, fontweight="bold", ha="center", va="center",
                color="black", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
ax.set_xlabel("X (ft)"); ax.set_ylabel("Y (ft)")
ax.set_title("全773坑井の平面マップ(線分=heel→toe)・色=typewell group\n"
             "同じ垂直井を共有する坑井は地理的に密集してフィールドを成す")
ax.set_aspect("equal")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_map_all.png"), dpi=130)
plt.close(fig)

# ---------------------------------------------------------------------------
# 2. group ごとの空間統計
# ---------------------------------------------------------------------------
stats = []
for gid, sub in df.groupby("grp"):
    xy = sub[["x_mid", "y_mid"]].values
    cx, cy = xy.mean(0)
    rad = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)  # centroidからの距離
    if len(sub) > 1:
        maxpair = pdist(xy).max()
    else:
        maxpair = 0.0
    stats.append(dict(
        grp=gid, size=len(sub), cx=cx, cy=cy,
        radius_med=np.median(rad), radius_max=rad.max(), maxpair=maxpair,
        tw_tvt_max_spread=sub.tw_tvt_max.max() - sub.tw_tvt_max.min(),
        tw_tvt_min_spread=sub.tw_tvt_min.max() - sub.tw_tvt_min.min(),
        az_std=sub.azimuth.std(), lat_len_med=sub.lat_len.median(),
        z_mid_med=sub.z_mid.median(),
    ))
gs = pd.DataFrame(stats).sort_values("size", ascending=False)
gs.to_csv(os.path.join(HERE, "group_stats.csv"), index=False)

# ---------------------------------------------------------------------------
# 3. within vs between distance + group compactness
# ---------------------------------------------------------------------------
xy = df[["x_mid", "y_mid"]].values
grp = df.grp.values
D = squareform(pdist(xy))
n = len(df)
same = grp[:, None] == grp[None, :]
iu = np.triu_indices(n, 1)
within = D[iu][same[iu]]
between = D[iu][~same[iu]]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
bins = np.linspace(0, 80000, 60)
ax.hist(within, bins=bins, density=True, alpha=0.6, label=f"同group内 (n={len(within)})", color="C0")
ax.hist(between, bins=bins, density=True, alpha=0.4, label=f"異group間 (n={len(between)})", color="C3")
ax.axvline(np.median(within), color="C0", ls="--", lw=2)
ax.axvline(np.median(between), color="C3", ls="--", lw=2)
ax.set_xlabel("水平距離 (ft, mid点)"); ax.set_ylabel("密度")
ax.set_title(f"坑井間距離: 同typewell内 median={np.median(within):.0f}ft\n"
             f"vs 異typewell間 median={np.median(between):.0f}ft (比 {np.median(within)/np.median(between):.2f})")
ax.legend()

ax = axes[1]
m = gs[gs["size"] >= 3]
ax.scatter(m["size"], m.maxpair, s=40, color="C2")
for _, r in m.iterrows():
    if r.maxpair > 25000 or r["size"] >= 30:
        ax.annotate(int(r.grp), (r["size"], r.maxpair), fontsize=8)
ax.set_xlabel("group サイズ(坑井数)"); ax.set_ylabel("group内 最大坑井ペア距離 (ft)")
ax.set_title("各 typewell group の空間的広がり\n(大半は <25,000ft = 単一フィールドにコンパクト)")
ax.axhline(25000, color="gray", ls=":", lw=1)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_distance.png"), dpi=130)
plt.close(fig)

# ---------------------------------------------------------------------------
# 4. typewell スライス窓と空間/深さの関係
#    - common bottom datum の確認
#    - 各 group 内: 坑井の Z(深さ) と typewell スライス上端(tw_tvt_min)の対応
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
ax.scatter(gs["size"], gs.tw_tvt_max_spread, s=40, label="bottom (tw_tvt_max)", color="C0")
ax.scatter(gs["size"], gs.tw_tvt_min_spread, s=40, label="top (tw_tvt_min)", color="C3", marker="x")
ax.set_xlabel("group サイズ"); ax.set_ylabel("group内 TVT スライス端の広がり (ft)")
ax.set_title("typewell スライス窓: 下端(bottom)は group 内で完全共通(=0)\n"
             "上端のみ可変 → 共通底アンカーから上に伸ばして切り出し")
ax.legend()

# 4b. group 内で Z 深さ と typewell スライス上端の関係(代表的な大group)
ax = axes[1]
top_grps = SZ.sort_values(ascending=False).index[:6]
for i, gid in enumerate(top_grps):
    sub = df[df.grp == gid]
    ax.scatter(-sub.z_mid, sub.tw_tvt_min, s=30, color=cmap(i), label=f"grp{gid}(n={len(sub)})")
ax.set_xlabel("坑井 mid 深さ -Z (ft)"); ax.set_ylabel("typewell スライス上端 tw_tvt_min (ft)")
ax.set_title("坑井の深さ vs 割当 typewell スライス上端\n(深い坑井ほど深いスライス? = 地域構造)")
ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_typewell_slice.png"), dpi=130)
plt.close(fig)

# ---------------------------------------------------------------------------
# 5. group 内の方位(azimuth)— 平行掘りか
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(13, 9))
top9 = SZ.sort_values(ascending=False).index[:9]
for i, gid in enumerate(top9):
    ax = fig.add_subplot(3, 3, i + 1, projection="polar")
    sub = df[df.grp == gid]
    th = np.radians(sub.azimuth.values)
    ax.scatter(th, sub.lat_len.values, s=25, color=cmap(i), alpha=0.8)
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    ax.set_title(f"grp{gid} (n={len(sub)}) az_std={sub.azimuth.std():.0f}°", fontsize=9)
    ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"], fontsize=7)
fig.suptitle("typewell group ごとの坑井方位(動径=横方向長)— 平行掘りか放射状か", fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_azimuth.png"), dpi=130)
plt.close(fig)

# ---------------------------------------------------------------------------
# 6. 地域トレンド: 平面位置 → 評価ゾーン深さ Z (regional dip)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 9))
sc = ax.scatter(df.x_mid, df.y_mid, c=df.z_mid, s=25, cmap="viridis")
plt.colorbar(sc, label="坑井 mid Z (ft, 負=深い)")
ax.set_xlabel("X (ft)"); ax.set_ylabel("Y (ft)")
ax.set_aspect("equal")
ax.set_title("平面位置 → 坑井深さ Z の地域トレンド(regional structure)")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_regional_dip.png"), dpi=130)
plt.close(fig)

# ---------------------------------------------------------------------------
# サマリ出力
# ---------------------------------------------------------------------------
print("=== group 空間統計(size>=10)===")
cols = ["grp", "size", "radius_med", "maxpair", "tw_tvt_max_spread", "tw_tvt_min_spread", "az_std", "lat_len_med"]
print(gs[gs["size"] >= 10][cols].to_string(index=False, float_format=lambda v: f"{v:.0f}"))
print()
print(f"within-group dist:  median={np.median(within):.0f}  p90={np.percentile(within,90):.0f}")
print(f"between-group dist: median={np.median(between):.0f}")
print(f"compactness: maxpair<25000ft の group 割合 = {100*(gs[gs['size']>=3].maxpair<25000).mean():.0f}%")
print(f"common bottom datum: tw_tvt_max_spread<2ft の group 割合 = {100*(gs.tw_tvt_max_spread<2).mean():.0f}%")
print(f"azimuth: group内 az_std の median = {gs[gs['size']>=5].az_std.median():.0f}°")
print("plots: fig_map_all, fig_distance, fig_typewell_slice, fig_azimuth, fig_regional_dip")
