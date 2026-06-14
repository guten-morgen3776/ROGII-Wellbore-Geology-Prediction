"""
exp058 Phase 2 — is the per-point "pull toward KNN" weight REALIZABLE from
leak-free per-point signals? (the exp031/039 detection wall)

Phase 1 showed +0.68 ft of *oracle* per-point headroom (convex selPF<->UK) beyond
per-well, and the better arm flips within-well in ~45% of wells. This phase tests
whether that headroom is reachable without oracle:

2a) correlation of each leak-free per-point signal with the per-point oracle
    preference, RAW and WELL-DEMEANED (exp051 lesson: per-point signals are often
    between-well artifacts that vanish on within-well demeaning).
2b) honest GroupKFold(typewell, 54 groups) per-point blend:
       pred = s + w(x)*(u - s),  w(x) = GBDT(leak-free per-point features)
    fit to minimise pooled SSE (weight=(u-s)^2, target=(t-s)/(u-s)).
    Compare pooled RMSE to lin2 global (8.567) and per-well gated (8.40).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

# ---------- load aligned per-point caches ----------
c34 = np.load('../exp034/exp034_components.npz', allow_pickle=True)
c19 = np.load('../exp019/cache_points.npz', allow_pickle=True)
c55 = np.load('../exp055/exp055_point.npz', allow_pickle=True)
c29 = np.load('../exp029/exp029_point.npz', allow_pickle=True)

s = c34['sel_delta'].astype(np.float64)
u = c34['uk_delta'].astype(np.float64)
t = c34['target'].astype(np.float64)
ss = c34['sel_seed_std'].astype(np.float64)
well = c34['well']
uw, inv = np.unique(well, return_inverse=True)
N = len(t)

md_since = c19['md_since'].astype(np.float64)
R_cloud = c55['R_cloud'].astype(np.float64)
R_well = c55['R_well'].astype(np.float64)
h55 = c55['h'].astype(np.float64)
gap55 = c55['gap'].astype(np.float64)
h3 = c29['h_3'].astype(np.float64)
h5 = c29['h_5'].astype(np.float64)

# ---------- per-point leak-free feature matrix ----------
disagree = u - s
feat = {
    'seed_std': ss,
    'md_since': md_since,
    'R_cloud': R_cloud, 'R_well': R_well, 'h55': h55, 'gap55': gap55,
    'h3': h3, 'h5': h5,
    'disagree': disagree, 'abs_disagree': np.abs(disagree),
    'sel': s, 'uk': u, 'abs_sel': np.abs(s), 'abs_uk': np.abs(u),
}
FN = list(feat.keys())
X = np.column_stack([feat[k] for k in FN])

# ---------- oracle per-point preference targets ----------
e_sel = np.abs(s - t); e_uk = np.abs(u - t)
better_uk = (e_uk < e_sel).astype(np.float64)             # 1 if UK better here
den = (u - s)
w_star = np.where(np.abs(den) > 1e-9, (t - s) / den, 0.0)  # oracle convex weight
w_star_c = np.clip(w_star, 0.0, 1.0)

def demean(arr):
    m = np.bincount(inv, arr) / np.bincount(inv)
    return arr - m[inv]

print("=== 2a: signal -> oracle preference (Pearson r) ===")
print(f"{'feature':>12} | {'r(better_uk)':>13} {'r(better_uk)dm':>15} | {'r(w*_clip)':>11} {'r(w*)dm':>9}")
bu_dm = demean(better_uk); ws_dm = demean(w_star_c)
for k in FN:
    a = feat[k]
    r1 = np.corrcoef(a, better_uk)[0, 1]
    r2 = np.corrcoef(demean(a), bu_dm)[0, 1]
    r3 = np.corrcoef(a, w_star_c)[0, 1]
    r4 = np.corrcoef(demean(a), ws_dm)[0, 1]
    print(f"{k:>12} | {r1:>13.4f} {r2:>15.4f} | {r3:>11.4f} {r4:>9.4f}")

# ---------- folds: typewell-group 5-fold ----------
grp = pd.read_csv('../exp019/cache_well_stats.csv')[['wid', 'typewell_group']]
gmap = dict(zip(grp.wid, grp.typewell_group.fillna(-1).astype(int)))
well_grp = np.array([gmap.get(w, -1) for w in uw])
groups = sorted(set(well_grp.tolist()))
gfold = {g: i % 5 for i, g in enumerate(groups)}
well_fold = np.array([gfold[g] for g in well_grp])     # per unique well
pt_fold = well_fold[inv]                                # per point

def rmse(e): return float(np.sqrt(np.mean(e**2)))

# ---------- baselines in this harness ----------
print("\n=== baselines (pooled RMSE) ===")
print(f"lin2 fixed .627/.707     : {rmse(0.627*s+0.707*u - t):.4f}")
# global lin2 refit OOF per fold
oof_lin2 = np.zeros(N)
for f in range(5):
    tr = pt_fold != f; te = pt_fold == f
    A = np.array([[np.dot(s[tr], s[tr]), np.dot(s[tr], u[tr])],
                  [np.dot(s[tr], u[tr]), np.dot(u[tr], u[tr])]])
    rhs = np.array([np.dot(s[tr], t[tr]), np.dot(u[tr], t[tr])])
    a, b = np.linalg.solve(A, rhs)
    oof_lin2[te] = a*s[te] + b*u[te]
print(f"lin2 global OOF(tw 5fold): {rmse(oof_lin2 - t):.4f}")

# ---------- 2b: honest per-point blend ----------
HGB = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
           min_samples_leaf=2000, l2_regularization=1.0, random_state=0)
w_target = np.clip(w_star, -2.0, 3.0)
sw = np.clip(disagree**2, 0, None)
oof_w = np.zeros(N)
for f in range(5):
    tr = pt_fold != f; te = pt_fold == f
    m = HistGradientBoostingRegressor(**HGB)
    m.fit(X[tr], w_target[tr], sample_weight=sw[tr])
    oof_w[te] = m.predict(X[te])

for clip in [(None, None), (0.0, 1.0), (-0.5, 1.5)]:
    wpred = oof_w if clip[0] is None else np.clip(oof_w, *clip)
    pred = s + wpred * (u - s)
    tag = 'no-clip' if clip[0] is None else f'clip{clip}'
    print(f"per-point blend GBDT {tag:>11}: {rmse(pred - t):.4f}")

# also: per-point blend STARTING FROM lin2 (residual correction along disagree dir)
# pred = lin2 + c(x)*(u-s); fit c to minimise SSE of (lin2 + c*(u-s) - t)
res = t - oof_lin2
c_target = np.where(np.abs(den) > 1e-9, res / den, 0.0)
oof_c = np.zeros(N)
for f in range(5):
    tr = pt_fold != f; te = pt_fold == f
    m = HistGradientBoostingRegressor(**HGB)
    m.fit(X[tr], np.clip(c_target[tr], -2, 2), sample_weight=sw[tr])
    oof_c[te] = m.predict(X[te])
pred2 = oof_lin2 + oof_c * (u - s)
print(f"lin2 + per-point GBDT corr : {rmse(pred2 - t):.4f}")

np.savez('phase2_oof.npz', oof_lin2=oof_lin2, oof_w=oof_w, oof_c=oof_c,
         pt_fold=pt_fold, better_uk=better_uk, w_star=w_star)
print("\nsaved phase2_oof.npz")
