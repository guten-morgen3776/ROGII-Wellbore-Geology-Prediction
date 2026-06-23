"""
exp115 / analyze_intent.py

データ作成の裏側の意図を分析する。2つの問い:
 (1) 一部の坑道は『別の typewell の方が良くマッチ』する → 作成者の解釈/意図があるか?
 (2) 空間的に明らかに逸脱しているのに割当 typewell がマッチ → 地層が飛地(exclave)的に
     同傾向で広がっている可能性? それとも同一貯留層の operator/lease 分割(administrative)?

中心の判別テスト(地質コンパートメント vs 行政的分割):
  空間的に逸脱した坑道(最近傍坑井が別group=local)について、
   match(well, assigned)  vs  match(well, local)  を GR-TVT で比較。
   - assigned >> local : 地質コンパートメント(同じ場所でも地質が違う→作成者は地質に従った=飛地/区画的)
   - assigned ≈ local  : administrative(同一地質を operator/lease で分けただけ)
   - assigned <  local  : mislink 候補(局所の方が良い=割当ミス疑い)

入力: exp114/profiles.pkl, exp114/match_results.csv, exp112/master.csv
出力: EXP/exp115/intent_results.csv, fig_*.png
"""
import numpy as np, pandas as pd, os, pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.spatial.distance import cdist

HERE = os.path.dirname(os.path.abspath(__file__))
master = pd.read_csv(os.path.join(HERE, "..", "exp112", "master.csv"))
mr = pd.read_csv(os.path.join(HERE, "..", "exp114", "match_results.csv"))
with open(os.path.join(HERE, "..", "exp114", "profiles.pkl"), "rb") as fh:
    well_prof, grp_prof = pickle.load(fh)
GROUPS = sorted(master.grp.unique())
SZ = master.groupby("grp").size()
case_grp = dict(zip(master.case, master.grp))

# exp113 敵対検証で同定された相互(reciprocal)group ペア(誤りの59.6%が集中)
RECIP_PAIRS = [(1, 7), (3, 13), (13, 16), (9, 26), (3, 6), (11, 14), (0, 30), (15, 40), (28, 36), (14, 37)]


# ----- match 関数(exp114 と同じ定義) -----
def lookup(gt, gg, x):
    return np.interp(x, gt, gg, left=np.nan, right=np.nan)


def match_lag0(case, g):
    wt, wg = well_prof[case]
    gt, gg = grp_prof[g]
    if len(wt) < 50 or len(gt) < 50:
        return np.nan, 0
    yt = lookup(gt, gg, wt)
    m = ~np.isnan(yt)
    if m.sum() < 100:
        return np.nan, int(m.sum())
    return np.corrcoef(wg[m], yt[m])[0, 1], int(m.sum())


def match_bestlag(case, g, lag_max=450.0, step=2.0):
    wt, wg = well_prof[case]
    gt, gg = grp_prof[g]
    if len(wt) < 50 or len(gt) < 50:
        return np.nan, np.nan
    best = (-2, np.nan)
    for lag in np.arange(-lag_max, lag_max + step, step):
        yt = lookup(gt, gg, wt + lag)
        m = ~np.isnan(yt)
        if m.sum() < 100:
            continue
        c = np.corrcoef(wg[m], yt[m])[0, 1]
        if c > best[0]:
            best = (c, lag)
    return (best[0] if best[0] > -2 else np.nan), best[1]


# ----- 空間: nearest-neighbor well の group(=local field) -----
xy = master[["x_mid", "y_mid"]].values
g_arr = master.grp.values
D = cdist(xy, xy); np.fill_diagonal(D, np.inf)
nn = D.argmin(1)
master["local_grp"] = g_arr[nn]
master["nn_dist"] = D[np.arange(len(master)), nn]
master["deviating"] = master.local_grp != master.grp

# ----- 逸脱坑道の compartment vs administrative 判定 -----
rows = []
for i, r in master.iterrows():
    case = r.case
    if not r.deviating:
        continue
    g_assigned = r.grp
    g_local = r.local_grp
    c_assigned, _ = match_bestlag(case, g_assigned)
    c_local, _ = match_bestlag(case, g_local)
    gap = c_assigned - c_local
    cls = ("compartment" if gap > 0.10 else
           "administrative" if gap >= -0.05 else "mislink_suspect")
    rows.append(dict(case=case, grp=g_assigned, local_grp=g_local, nn_dist=r.nn_dist,
                     margin=mr.set_index("case").loc[case, "margin"],
                     corr_assigned=c_assigned, corr_local=c_local, gap=gap, cls=cls))
dev = pd.DataFrame(rows)
dev.to_csv(os.path.join(HERE, "deviating_wells.csv"), index=False)

print(f"=== 空間逸脱坑道 (最近傍坑井が別group) n={len(dev)} ===")
print(dev.cls.value_counts().to_string())
print(f"\ncompartment(assigned>>local): {(dev.cls=='compartment').sum()}本 "
      f"= 同じ場所でも地質が違い、割当の遠い typewell が正しく合う(飛地/区画的)")
print(f"administrative(assigned≈local): {(dev.cls=='administrative').sum()}本 "
      f"= 同一地質を operator/lease で分割")
print(f"mislink_suspect(assigned<local): {(dev.cls=='mislink_suspect').sum()}本")
print(f"\ncompartment 群: corr_assigned median={dev[dev.cls=='compartment'].corr_assigned.median():.3f} "
      f"vs corr_local median={dev[dev.cls=='compartment'].corr_local.median():.3f}")

# ----- 相互ペアの検証: 同じ場所の2group は地質的に区別できるか -----
print("\n=== 相互(reciprocal)group ペアの地質的区別性 ===")
recip_rows = []
for a, b in RECIP_PAIRS:
    # group a の全坑道 → match(a=自) vs match(b=相手)
    for g_self, g_other in [(a, b), (b, a)]:
        cases = master[master.grp == g_self].case.tolist()
        diffs = []
        for case in cases:
            cs, _ = match_bestlag(case, g_self)
            co, _ = match_bestlag(case, g_other)
            if not np.isnan(cs) and not np.isnan(co):
                diffs.append(cs - co)
        if diffs:
            recip_rows.append(dict(pair=f"{a}-{b}", self=g_self, other=g_other,
                                   n=len(diffs), mean_self_minus_other=np.mean(diffs),
                                   frac_self_better=np.mean(np.array(diffs) > 0)))
recip = pd.DataFrame(recip_rows)
recip.to_csv(os.path.join(HERE, "reciprocal_pairs.csv"), index=False)
print(recip.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"\n→ self-other>0 が大なら地質コンパートメント、≈0 なら同一地質(administrative)")
print(f"  全ペア平均 self-other corr = {recip.mean_self_minus_other.mean():.3f}, "
      f"self_better率 平均 = {recip.frac_self_better.mean():.2f}")

# ----- 空間 exclave 検出: group が空間的に分離した複数塊に割れるか -----
print("\n=== 空間 exclave(group が分離した複数塊か)===")
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
GAP = 12000.0  # ft: これ以上離れた塊は別クラスタ
exclave_rows = []
for g in GROUPS:
    sub = master[master.grp == g]
    if len(sub) < 4:
        continue
    P = sub[["x_mid", "y_mid"]].values
    Dg = cdist(P, P)
    A = (Dg < GAP).astype(int)
    n_comp, labels = connected_components(csr_matrix(A), directed=False)
    if n_comp > 1:
        # 各塊サイズ
        sizes = [int((labels == k).sum()) for k in range(n_comp)]
        sizes.sort(reverse=True)
        if sizes[1] >= 2:  # 2番目の塊も2本以上 = 実質的な飛地
            exclave_rows.append(dict(grp=g, size=len(sub), n_clusters=n_comp, sizes=sizes))
exclave = pd.DataFrame(exclave_rows)
if len(exclave):
    print(exclave.to_string(index=False))
else:
    print(f"GAP={GAP:.0f}ft 閾値では実質的な飛地(2本以上の分離塊)を持つ group なし → 各 group は単一の連続フィールド")
exclave.to_csv(os.path.join(HERE, "exclave_groups.csv"), index=False)

print("\nsaved deviating_wells.csv, reciprocal_pairs.csv, exclave_groups.csv")
