"""
exp113 / analyze_assignment.py

問い: それぞれの坑道(水平坑井)に、データ作成者はどう typewell を対応させたか?
      単純に「最近傍の垂直井」か、別の意図(operator/lease/構造など)か?

垂直井の (X,Y) は不明。だが「同 group の坑道からの距離の和が最小になる点」
(= 幾何中央値 / Fermat-Weber 点)に typewell を仮配置すれば、
得られる配置が「最近傍 typewell」規則と幾何的に自己整合するか(=Voronoi 実現可能か)を検証できる。

検証:
  1. 各 group の typewell 位置を幾何中央値で推定(坑道の代表点: heel/mid/toe/ps、および lateral 線分)
  2. Voronoi 純度: 各坑道が「自分の group の typewell が最も近い」か。自group typewell の rank/margin
  3. 最適プロトタイプ(soft-nearest CE 最適化)での純度上限 = partition の Voronoi 実現可能性
  4. 推定 typewell 同士が衝突/重なっていないか(おかしくないか)
  5. 違反は境界(margin 小)か、深い侵入(非幾何=別意図)か
出力: EXP/exp113/fig_*.png, assignment_stats.csv, violations.csv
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


# ---------------------------------------------------------------- helpers
def geomedian(P, iters=512, eps=1e-7):
    """Weiszfeld: sum of Euclidean distances を最小化する点(幾何中央値)。"""
    P = np.asarray(P, float)
    x = P.mean(0)
    for _ in range(iters):
        d = np.linalg.norm(P - x, axis=1)
        d = np.maximum(d, eps)
        w = 1.0 / d
        xn = (P * w[:, None]).sum(0) / w.sum()
        if np.linalg.norm(xn - x) < eps:
            break
        x = xn
    return x


def seg_geomedian(H, T, iters=512, eps=1e-7):
    """坑道を heel-toe 線分とみなし、線分への距離の和を最小化する点。
    各反復で各線分の最近点を求め Weiszfeld 更新。"""
    x = np.vstack([H, T]).mean(0)
    for _ in range(iters):
        # 各線分の最近点
        d = T - H
        L2 = (d * d).sum(1)
        L2 = np.where(L2 < 1e-9, 1e-9, L2)
        t = ((x - H) * d).sum(1) / L2
        t = np.clip(t, 0, 1)
        Q = H + t[:, None] * d  # 最近点
        dist = np.linalg.norm(Q - x, axis=1)
        dist = np.maximum(dist, eps)
        w = 1.0 / dist
        xn = (Q * w[:, None]).sum(0) / w.sum()
        if np.linalg.norm(xn - x) < eps:
            break
        x = xn
    return x


def point_seg_dist(px, py, H, T):
    """点(px,py) から各 heel-toe 線分への距離 (N,)。"""
    P = np.array([px, py])
    d = T - H
    L2 = (d * d).sum(1)
    L2 = np.where(L2 < 1e-9, 1e-9, L2)
    t = ((P - H) * d).sum(1) / L2
    t = np.clip(t, 0, 1)
    Q = H + t[:, None] * d
    return np.linalg.norm(Q - P, axis=1)


def purity_report(gens, gen_groups, well_pts):
    """gens: (G,2) 各groupのtypewell推定位置, well_pts:(N,2) 各坑道代表点。
    各坑道について自group typewellが最近傍か、rank、margin。"""
    G = np.asarray(gens)
    gg = np.asarray(gen_groups)
    D = np.linalg.norm(well_pts[:, None, :] - G[None, :, :], axis=2)  # (N,G)
    own = np.array([np.where(gg == g)[0][0] for g in df.grp.values])
    own_d = D[np.arange(len(D)), own]
    order = np.argsort(D, axis=1)
    nearest = order[:, 0]
    correct = gg[nearest] == df.grp.values
    rank = (D < own_d[:, None]).sum(1)  # 0=自分が最近傍
    # margin = 自group距離 - 最近の他group距離 (負=正しく最近傍)
    D_masked = D.copy()
    for i in range(len(D)):
        D_masked[i, own[i]] = np.inf
    nearest_other = D_masked.min(1)
    margin = own_d - nearest_other
    return correct, rank, margin, own_d, nearest_other


# ---------------------------------------------------------------- 1. 代表点ごとに幾何中央値→純度
reps = {
    "heel": df[["x_heel", "y_heel"]].values,
    "mid": df[["x_mid", "y_mid"]].values,
    "toe": df[["x_toe", "y_toe"]].values,
    "ps": df[["ps_x", "ps_y"]].values,
}
H = df[["x_heel", "y_heel"]].values
T = df[["x_toe", "y_toe"]].values

rows = []
gen_store = {}
for name, pts in reps.items():
    gens = np.array([geomedian(pts[df.grp.values == g]) for g in GROUPS])
    gen_store[name] = gens
    correct, rank, margin, own_d, no = purity_report(gens, GROUPS, pts)
    big = df.grp.map(SZ).values > 1
    rows.append(dict(rep=name, purity_all=correct.mean(), purity_multi=correct[big].mean(),
                     rank_mean=rank.mean(), frac_rank0=(rank == 0).mean(),
                     own_d_med=np.median(own_d)))

# 線分(segment)版: typewell=線分距離和最小、純度も線分距離で
gens_seg = np.array([seg_geomedian(H[df.grp.values == g], T[df.grp.values == g]) for g in GROUPS])
gen_store["segment"] = gens_seg
# 線分距離での純度
Dseg = np.zeros((len(df), len(GROUPS)))
for j, g in enumerate(GROUPS):
    Dseg[:, j] = point_seg_dist(gens_seg[j, 0], gens_seg[j, 1], H, T)
own_idx = np.array([GROUPS.index(g) for g in df.grp.values])
own_dseg = Dseg[np.arange(len(df)), own_idx]
nearest_seg = Dseg.argmin(1)
correct_seg = np.array([GROUPS[k] for k in nearest_seg]) == df.grp.values
Dm = Dseg.copy()
Dm[np.arange(len(df)), own_idx] = np.inf
margin_seg = own_dseg - Dm.min(1)
rank_seg = (Dseg < own_dseg[:, None]).sum(1)
big = df.grp.map(SZ).values > 1
rows.append(dict(rep="segment", purity_all=correct_seg.mean(), purity_multi=correct_seg[big].mean(),
                 rank_mean=rank_seg.mean(), frac_rank0=(rank_seg == 0).mean(),
                 own_d_med=np.median(own_dseg)))

stats = pd.DataFrame(rows)
stats.to_csv(os.path.join(HERE, "assignment_stats.csv"), index=False)
print("=== 幾何中央値 typewell 配置 → 最近傍規則の純度 ===")
print(stats.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ---------------------------------------------------------------- 2. 最適プロトタイプ(Voronoi実現可能性の上限)
# heel 座標(base純度が最良)を中心化・スケールして soft-nearest CE を anneal 最適化。
# 硬判定純度の上限 = この partition が「最近傍typewell(点)規則」でどこまで説明できるか。
def optimal_prototype_purity(pts):
    mu, sc = pts.mean(0), pts.std(0).mean()
    Xn = (pts - mu) / sc
    y = own_idx.copy()
    G = len(GROUPS)
    # 幾何中央値で初期化(centroidより良い初期)
    M = np.array([geomedian(Xn[y == k]) if (y == k).any() else Xn.mean(0) for k in range(G)])
    best_pur, best_M = -1, M.copy()
    mt = np.zeros_like(M); vt = np.zeros_like(M); lr = 0.01
    # beta を 3→400 へ anneal(鋭く)
    for step in range(6000):
        beta = 3.0 * (400.0 / 3.0) ** (step / 6000)
        d2 = ((Xn[:, None, :] - M[None, :, :]) ** 2).sum(2)
        s = -beta * d2
        s -= s.max(1, keepdims=True)
        e = np.exp(s); p = e / e.sum(1, keepdims=True)
        pm = p.copy(); pm[np.arange(len(y)), y] -= 1.0
        # ベクトル化勾配: grad_k = sum_i pm_ik * 2 beta (Xn_i - M_k)
        coef = pm * (2 * beta)            # (N,G)
        grad = (coef.sum(0)[:, None] * (-M)) + (coef.T @ Xn) - 0  # = sum_i coef_ik*(Xn_i - M_k)
        grad = (coef.T @ Xn) - coef.sum(0)[:, None] * M
        grad /= len(y)
        mt = 0.9 * mt + 0.1 * grad
        vt = 0.999 * vt + 0.001 * (grad ** 2)
        M -= lr * mt / (np.sqrt(vt) + 1e-8)
        if step % 100 == 0:
            pred = (((Xn[:, None, :] - M[None, :, :]) ** 2).sum(2)).argmin(1)
            pur = (pred == y).mean()
            if pur > best_pur:
                best_pur, best_M = pur, M.copy()
    pred = (((Xn[:, None, :] - best_M[None, :, :]) ** 2).sum(2)).argmin(1)
    return (pred == y).mean(), (pred[big] == y[big]).mean(), best_M * sc + mu, pred

opt_purity, opt_purity_multi, M_raw, opt_pred = optimal_prototype_purity(
    df[["x_heel", "y_heel"]].values)
gen_store["optimal"] = M_raw
print(f"\n=== 最適プロトタイプ(heel座標, Voronoi実現可能性の上限)===")
print(f"hard purity all={opt_purity:.3f}  multi(size>1)={opt_purity_multi:.3f}")
print(f"  (幾何中央値 heel={stats.set_index('rep').loc['heel','purity_all']:.3f} が下限。"
      f"最適がこれを超えるほど『良い点配置なら最近傍で説明可』)")

# ---------------------------------------------------------------- 3. 推定 typewell 同士の衝突
mid = df[["x_mid", "y_mid"]].values
gens_mid = gen_store["mid"]
DG = np.linalg.norm(gens_mid[:, None, :] - gens_mid[None, :, :], axis=2)
np.fill_diagonal(DG, np.inf)
min_gen_dist = DG.min(1)
print(f"\n=== 推定typewell間距離(mid幾何中央値)===")
print(f"最近typewell間距離: median={np.median(min_gen_dist):.0f}ft  min={min_gen_dist.min():.0f}ft")
print(f"  group内坑道間距離 median 6,631ft と比較 → typewell同士はもっと離れているはず")

# ---------------------------------------------------------------- 4. 違反の解剖(mid基準)
gens = gen_store["mid"]
correct, rank, margin, own_d, no = purity_report(gens, GROUPS, mid)
viol = ~correct
vdf = df[viol].copy()
vdf["margin"] = margin[viol]
vdf["own_d"] = own_d[viol]
vdf["nearest_other_d"] = no[viol]
vdf["rank"] = rank[viol]
vdf[["case", "grp", "margin", "own_d", "nearest_other_d", "rank"]].sort_values("margin", ascending=False)\
    .to_csv(os.path.join(HERE, "violations.csv"), index=False)
print(f"\n=== 違反解剖(mid)===  違反={viol.sum()}/{len(df)} ({100*viol.mean():.1f}%)")
print(f"違反 margin (own_d - nearest_other_d, ft): median={np.median(margin[viol]):.0f}  "
      f"max={margin[viol].max():.0f}  (小=境界, 大=深い侵入)")
print(f"margin<2000ft(境界級)の違反割合: {100*(margin[viol]<2000).mean():.0f}%")

# 違反の rank 分布
print(f"全坑道 rank 分布: rank0={np.mean(rank==0)*100:.1f}%  rank1={np.mean(rank==1)*100:.1f}%  "
      f"rank2={np.mean(rank==2)*100:.1f}%  rank>=3={np.mean(rank>=3)*100:.1f}%")

np.save(os.path.join(HERE, "gens_mid.npy"), gens_mid)
print("\nsaved assignment_stats.csv, violations.csv, gens_mid.npy")
