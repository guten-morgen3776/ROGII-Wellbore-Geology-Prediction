"""
Phase 4b — robustness of the realizable gated GBDT (Y3) yardstick for the
configs that have any chance of beating control: control, D_k0.3, and the
interp sweep. Multi-seed GBDT + report lambda chosen per fold, to confirm the
control-best conclusion is not a single-seed artifact.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

c34 = np.load('../exp034/exp034_components.npz', allow_pickle=True)
u = c34['uk_delta'].astype(np.float64)
t = c34['target'].astype(np.float64)
ss = c34['sel_seed_std'].astype(np.float64)
well = c34['well']
uw, inv, counts = np.unique(well, return_inverse=True, return_counts=True)
NW = len(uw); N = len(t)

p3 = np.load('phase3_cfg.npz')
ctrl = p3['control'].astype(np.float64)
dk03 = p3['D_k0.3'].astype(np.float64)
CONFIGS = {'control': ctrl, 'D_k0.3': dk03}
for fr in (0.1, 0.25, 0.5):
    CONFIGS[f'interp_{fr}'] = (1 - fr) * ctrl + fr * dk03

grp = pd.read_csv('../exp019/cache_well_stats.csv')[['wid', 'typewell_group']]
gmap = dict(zip(grp.wid, grp.typewell_group.fillna(-1).astype(int)))
well_grp = np.array([gmap.get(w, -1) for w in uw])
groups = sorted(set(well_grp.tolist()))
gfold = {g: i % 5 for i, g in enumerate(groups)}
well_fold = np.array([gfold[g] for g in well_grp])

starts = np.concatenate([[0], np.cumsum(counts)])
SL = [slice(starts[i], starts[i + 1]) for i in range(NW)]
RIDGE = 1e-6


def rmse(e): return float(np.sqrt(np.mean(e ** 2)))


def solve_2x2(A11, A12, A22, b1, b2):
    det = A11 * A22 - A12 * A12
    return (A22 * b1 - A12 * b2) / det, (-A12 * b1 + A11 * b2) / det


def global_fold_solution(s, tr_wells):
    A11 = A12 = A22 = b1 = b2 = 0.0
    for i in np.where(tr_wells)[0]:
        sl = SL[i]; sw = s[sl]; uwv = u[sl]; tw = t[sl]
        A11 += sw @ sw; A12 += sw @ uwv; A22 += uwv @ uwv
        b1 += sw @ tw; b2 += uwv @ tw
    return solve_2x2(A11 + RIDGE, A12, A22 + RIDGE, b1, b2)


def perwell_features(s):
    n = counts.astype(float); disagree = u - s
    cols = dict(abs_dis=np.zeros(NW), std_dis=np.zeros(NW), seed=np.zeros(NW),
                seed_max=np.zeros(NW), abs_s=np.zeros(NW), abs_u=np.zeros(NW),
                corr_su=np.zeros(NW), std_s=np.zeros(NW), std_u=np.zeros(NW),
                logn=np.log(n))
    for i in range(NW):
        sl = SL[i]; sw = s[sl]; uwv = u[sl]; dd = disagree[sl]; ssd = ss[sl]
        cols['abs_dis'][i] = np.mean(np.abs(dd)); cols['std_dis'][i] = np.std(dd)
        cols['seed'][i] = np.mean(ssd); cols['seed_max'][i] = np.max(ssd)
        cols['abs_s'][i] = np.mean(np.abs(sw)); cols['abs_u'][i] = np.mean(np.abs(uwv))
        cols['std_s'][i] = np.std(sw); cols['std_u'][i] = np.std(uwv)
        cols['corr_su'][i] = (np.corrcoef(sw, uwv)[0, 1]
                              if np.std(sw) > 1e-9 and np.std(uwv) > 1e-9 else 0.0)
    return np.column_stack([cols[k] for k in cols])


def per_well_oracle(s):
    aw = np.zeros(NW); bw = np.zeros(NW)
    for i in range(NW):
        sl = SL[i]; sw = s[sl]; uwv = u[sl]; tw = t[sl]
        aw[i], bw[i] = solve_2x2(sw @ sw + RIDGE, sw @ uwv, uwv @ uwv + RIDGE,
                                 sw @ tw, uwv @ tw)
    return aw, bw


def gated_gbdt(s, seed):
    aw, bw = per_well_oracle(s)
    X = perwell_features(s); wt = counts.astype(float)
    HGB = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
               min_samples_leaf=8, l2_regularization=1.0, random_state=seed)
    pred = np.empty(N); lam_grid = np.linspace(0, 1, 11); lams = []
    for f in range(5):
        tr = well_fold != f; te = well_fold == f
        ag, bg = global_fold_solution(s, tr)
        ma = HistGradientBoostingRegressor(**HGB); mb = HistGradientBoostingRegressor(**HGB)
        ma.fit(X[tr], np.clip(aw[tr], -2, 3), sample_weight=wt[tr])
        mb.fit(X[tr], np.clip(bw[tr], -2, 3), sample_weight=wt[tr])
        pa = ma.predict(X); pb = mb.predict(X)
        # nested lambda on inner held-out train wells
        tr_idx = np.where(tr)[0]; ivw = tr_idx[well_grp[tr_idx] % 2 == 0]
        tr_inner = tr.copy(); tr_inner[ivw] = False
        ag_i, bg_i = global_fold_solution(s, tr_inner)
        best_lam = 0.0; best = np.inf
        for lam in lam_grid:
            sse = 0.0
            for i in ivw:
                a = (1 - lam) * ag_i + lam * pa[i]; b = (1 - lam) * bg_i + lam * pb[i]
                e = a * s[SL[i]] + b * u[SL[i]] - t[SL[i]]; sse += e @ e
            if sse < best: best = sse; best_lam = lam
        lams.append(best_lam)
        for i in np.where(te)[0]:
            a = (1 - best_lam) * ag + best_lam * pa[i]; b = (1 - best_lam) * bg + best_lam * pb[i]
            pred[SL[i]] = a * s[SL[i]] + b * u[SL[i]]
    return rmse(pred - t), lams


print(f"{'config':>12} | {'mean Y3':>8} | {'min':>7} {'max':>7} | seeds...")
for name, s in CONFIGS.items():
    vals = []; lset = None
    for seed in range(5):
        r, lams = gated_gbdt(s, seed)
        vals.append(r)
        if seed == 0: lset = lams
    vals = np.array(vals)
    print(f"{name:>12} | {vals.mean():>8.4f} | {vals.min():>7.4f} {vals.max():>7.4f} | "
          f"{' '.join(f'{v:.3f}' for v in vals)}  lam0={lset}")
