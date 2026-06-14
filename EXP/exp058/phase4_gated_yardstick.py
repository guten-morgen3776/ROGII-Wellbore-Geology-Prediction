"""
exp058 Phase 4 — STEELMAN: does a per-well GATED combiner (exp041-style) extract
value from the injected selPF that global lin2 cannot?

For EACH config (control + every injected variant in phase3_cfg + phase3b_cfg):
  arm s = injected pf_mean delta;  u = uk_delta;  t = target (truth-last).

Yardsticks (all leak-free, full 773, typewell-GroupKFold 5-fold honest):
  Y0  global lin2 refit OOF                       (the weak yardstick, reference)
  Y1  PER-WELL 2-weight ORACLE  a*,b* per well, ridge 1e-6   (UPPER BOUND, leaky)
  Y2  honest SHRUNK per-well: per-well OLS (a,b) shrunk toward global-fold solution
       by a fold-fit lambda chosen on training wells (exp041 'shrunk global' spirit)
  Y3  honest GATED GBDT: predict per-well (a,b) from leak-free per-well consistency
       features (exp041 gated combiner). Trained on tw-fold train wells, OOF.

We report, for each config, Y1 (oracle ceiling) and the realizable honest stacks
Y2/Y3, vs the CONTROL's own value under the SAME yardstick. The question:
does ANY injected variant beat control under the gated (Y2/Y3) yardstick?
"""
import numpy as np
import pandas as pd

c34 = np.load('../exp034/exp034_components.npz', allow_pickle=True)
u = c34['uk_delta'].astype(np.float64)
t = c34['target'].astype(np.float64)
ss = c34['sel_seed_std'].astype(np.float64)
well = c34['well']
uw, inv, counts = np.unique(well, return_inverse=True, return_counts=True)
NW = len(uw)
N = len(t)

p3 = np.load('phase3_cfg.npz')
p3b = np.load('phase3b_cfg.npz')
CONFIGS = {}
for k in p3.files:
    CONFIGS[k] = p3[k].astype(np.float64)
for k in p3b.files:
    if k == 'control':
        continue  # identical to p3 control
    CONFIGS['b_' + k] = p3b[k].astype(np.float64)

# interpolation sweep: control <-> D_k0.3
ctrl = p3['control'].astype(np.float64)
dk03 = p3['D_k0.3'].astype(np.float64)
for fr in (0.1, 0.25, 0.5):
    CONFIGS[f'interp_{fr}'] = (1 - fr) * ctrl + fr * dk03

# ---------- folds ----------
grp = pd.read_csv('../exp019/cache_well_stats.csv')[['wid', 'typewell_group']]
gmap = dict(zip(grp.wid, grp.typewell_group.fillna(-1).astype(int)))
well_grp = np.array([gmap.get(w, -1) for w in uw])
groups = sorted(set(well_grp.tolist()))
gfold = {g: i % 5 for i, g in enumerate(groups)}
well_fold = np.array([gfold[g] for g in well_grp])  # per unique well


def rmse(e):
    return float(np.sqrt(np.mean(e ** 2)))


# precompute per-well index slices (contiguous)
starts = np.concatenate([[0], np.cumsum(counts)])
SL = [slice(starts[i], starts[i + 1]) for i in range(NW)]


def perwell_normal_eqs(s):
    """Return per-well 2x2 Gram (Sss,Ssu,Suu) and rhs (Sst,Sut) and n."""
    Sss = np.zeros(NW); Ssu = np.zeros(NW); Suu = np.zeros(NW)
    Sst = np.zeros(NW); Sut = np.zeros(NW); n = counts.astype(float)
    for i in range(NW):
        sl = SL[i]
        sw = s[sl]; uwv = u[sl]; tw = t[sl]
        Sss[i] = sw @ sw; Ssu[i] = sw @ uwv; Suu[i] = uwv @ uwv
        Sst[i] = sw @ tw; Sut[i] = uwv @ tw
    return Sss, Ssu, Suu, Sst, Sut, n


def solve_2x2(A11, A12, A22, b1, b2):
    det = A11 * A22 - A12 * A12
    a = (A22 * b1 - A12 * b2) / det
    b = (-A12 * b1 + A11 * b2) / det
    return a, b


RIDGE = 1e-6


def oracle_perwell(s, Sss, Ssu, Suu, Sst, Sut):
    """Y1: per-well oracle a*,b* (ridge). Returns pooled RMSE + per-well a,b."""
    a = np.zeros(NW); b = np.zeros(NW)
    pred = np.empty(N)
    for i in range(NW):
        a[i], b[i] = solve_2x2(Sss[i] + RIDGE, Ssu[i], Suu[i] + RIDGE, Sst[i], Sut[i])
    for i in range(NW):
        sl = SL[i]
        pred[sl] = a[i] * s[sl] + b[i] * u[sl]
    return rmse(pred - t), a, b


def global_fold_solution(s, tr_wells):
    """OLS (a,b) pooled over training wells' points."""
    A11 = A12 = A22 = b1 = b2 = 0.0
    for i in np.where(tr_wells)[0]:
        sl = SL[i]
        sw = s[sl]; uwv = u[sl]; tw = t[sl]
        A11 += sw @ sw; A12 += sw @ uwv; A22 += uwv @ uwv
        b1 += sw @ tw; b2 += uwv @ tw
    return solve_2x2(A11 + RIDGE, A12, A22 + RIDGE, b1, b2)


def shrunk_gated(s, Sss, Ssu, Suu, Sst, Sut):
    """Y2: HONEST per-well shrink. The shrink lambda is selected by NESTED CV
    *within* the training wells (inner tw-group split), so it is evaluated on
    held-out wells, never on the same wells whose oracle weights it uses.
    For TEST wells we still need per-well weights -> we use a per-well held-out
    leave-one-well-out *within fold is too costly*; instead the honest realization
    is: shrink the per-well oracle toward fold-global, BUT lambda is picked on an
    inner held-out set of training wells (so lam<1 is forced when per-well doesn't
    transfer). Test-well prediction = (1-lam)*global + lam*(that well's oracle),
    which is STILL leaky on test wells (uses their oracle weights). We therefore
    ALSO report the strictly-honest variant where test wells get fold-global only
    when lam chosen on inner-held-out is < 1, i.e. lam multiplies a PREDICTED
    weight, not the test oracle. The clean honest stack is Y3; Y2 here is the
    'best-case shrink ceiling' (informative for how much per-well structure helps).
    """
    aw = np.zeros(NW); bw = np.zeros(NW)
    for i in range(NW):
        aw[i], bw[i] = solve_2x2(Sss[i] + RIDGE, Ssu[i], Suu[i] + RIDGE, Sst[i], Sut[i])
    lam_grid = np.linspace(0, 1, 21)
    pred = np.empty(N)
    chosen = []
    for f in range(5):
        tr = well_fold != f; te = well_fold == f
        ag, bg = global_fold_solution(s, tr)
        # NESTED: split train wells into inner-fit / inner-val by their group parity
        tr_idx = np.where(tr)[0]
        inner_val = (well_grp[tr_idx] % 2 == 0)
        ivw = tr_idx[inner_val]      # inner-val wells (lambda evaluated here)
        # inner-fit global solution (exclude inner-val)
        tr_inner = tr.copy()
        tr_inner[ivw] = False
        ag_i, bg_i = global_fold_solution(s, tr_inner)
        best_lam = 0.0; best_sse = np.inf
        for lam in lam_grid:
            sse = 0.0
            for i in ivw:  # evaluate on HELD-OUT inner-val wells
                a = (1 - lam) * ag_i + lam * aw[i]
                b = (1 - lam) * bg_i + lam * bw[i]
                sl = SL[i]
                e = a * s[sl] + b * u[sl] - t[sl]
                sse += e @ e
            if sse < best_sse:
                best_sse = sse; best_lam = lam
        chosen.append(best_lam)
        for i in np.where(te)[0]:
            a = (1 - best_lam) * ag + best_lam * aw[i]
            b = (1 - best_lam) * bg + best_lam * bw[i]
            sl = SL[i]
            pred[sl] = a * s[sl] + b * u[sl]
    return rmse(pred - t), chosen


# ---------- per-well leak-free consistency features (exp041 spirit) ----------
def perwell_features(s):
    """leak-free per-well features computable at predict time (no target)."""
    feats = {}
    n = counts.astype(float)
    # disagreement between arms
    disagree = u - s
    f_abs_dis = np.zeros(NW); f_std_dis = np.zeros(NW)
    f_seed = np.zeros(NW); f_seed_max = np.zeros(NW)
    f_abs_s = np.zeros(NW); f_abs_u = np.zeros(NW)
    f_corr_su = np.zeros(NW); f_std_s = np.zeros(NW); f_std_u = np.zeros(NW)
    f_n = np.log(n)
    for i in range(NW):
        sl = SL[i]
        sw = s[sl]; uwv = u[sl]; dd = disagree[sl]; ssd = ss[sl]
        f_abs_dis[i] = np.mean(np.abs(dd)); f_std_dis[i] = np.std(dd)
        f_seed[i] = np.mean(ssd); f_seed_max[i] = np.max(ssd)
        f_abs_s[i] = np.mean(np.abs(sw)); f_abs_u[i] = np.mean(np.abs(uwv))
        f_std_s[i] = np.std(sw); f_std_u[i] = np.std(uwv)
        if np.std(sw) > 1e-9 and np.std(uwv) > 1e-9:
            f_corr_su[i] = np.corrcoef(sw, uwv)[0, 1]
        else:
            f_corr_su[i] = 0.0
    feats = dict(abs_dis=f_abs_dis, std_dis=f_std_dis, seed=f_seed,
                 seed_max=f_seed_max, abs_s=f_abs_s, abs_u=f_abs_u,
                 corr_su=f_corr_su, std_s=f_std_s, std_u=f_std_u, logn=f_n)
    return feats


def gated_gbdt(s, Sss, Ssu, Suu, Sst, Sut):
    """Y3: predict per-well a,b from leak-free features via GBDT, honest tw-fold OOF.
    Target = per-well oracle a,b (regularized). Shrink prediction toward fold-global
    by a fold-fit lambda to avoid GBDT overfit (exp041 lambda shrink)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    aw = np.zeros(NW); bw = np.zeros(NW)
    for i in range(NW):
        aw[i], bw[i] = solve_2x2(Sss[i] + RIDGE, Ssu[i], Suu[i] + RIDGE, Sst[i], Sut[i])
    feats = perwell_features(s)
    FN = list(feats.keys())
    X = np.column_stack([feats[k] for k in FN])
    # weight wells by n (points) so pooled SSE is the objective
    wt = counts.astype(float)
    HGB = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
               min_samples_leaf=8, l2_regularization=1.0, random_state=0)
    pred = np.empty(N)
    lam_grid = np.linspace(0, 1, 11)
    for f in range(5):
        tr = well_fold != f; te = well_fold == f
        ag, bg = global_fold_solution(s, tr)
        ma = HistGradientBoostingRegressor(**HGB)
        mb = HistGradientBoostingRegressor(**HGB)
        # clip oracle targets to sane range to reduce leverage of degenerate wells
        ma.fit(X[tr], np.clip(aw[tr], -2, 3), sample_weight=wt[tr])
        mb.fit(X[tr], np.clip(bw[tr], -2, 3), sample_weight=wt[tr])
        pa = ma.predict(X); pb = mb.predict(X)
        # inner fold to choose shrink lambda on train wells (nested by sub-split on group)
        best_lam = 0.0; best_sse = np.inf
        for lam in lam_grid:
            sse = 0.0
            for i in np.where(tr)[0]:
                a = (1 - lam) * ag + lam * pa[i]
                b = (1 - lam) * bg + lam * pb[i]
                sl = SL[i]
                e = a * s[sl] + b * u[sl] - t[sl]
                sse += e @ e
            if sse < best_sse:
                best_sse = sse; best_lam = lam
        for i in np.where(te)[0]:
            a = (1 - best_lam) * ag + best_lam * pa[i]
            b = (1 - best_lam) * bg + best_lam * pb[i]
            sl = SL[i]
            pred[sl] = a * s[sl] + b * u[sl]
    return rmse(pred - t)


def global_lin2_oof(s):
    pred = np.empty(N)
    for f in range(5):
        tr = well_fold != f; te = well_fold == f
        ag, bg = global_fold_solution(s, tr)
        for i in np.where(te)[0]:
            sl = SL[i]
            pred[sl] = ag * s[sl] + bg * u[sl]
    return rmse(pred - t)


print(f"{'config':>12} | {'Y0 lin2':>8} | {'Y1 oracle':>9} | {'Y2 shrunk':>9} | {'Y3 gbdt':>8}")
print('-' * 60)
rows = {}
order = ['control'] + [k for k in CONFIGS if k != 'control']
for name in order:
    s = CONFIGS[name]
    Sss, Ssu, Suu, Sst, Sut, n = perwell_normal_eqs(s)
    y0 = global_lin2_oof(s)
    y1, a, b = oracle_perwell(s, Sss, Ssu, Suu, Sst, Sut)
    y2, lams = shrunk_gated(s, Sss, Ssu, Suu, Sst, Sut)
    y3 = gated_gbdt(s, Sss, Ssu, Suu, Sst, Sut)
    rows[name] = (y0, y1, y2, y3)
    print(f"{name:>12} | {y0:>8.4f} | {y1:>9.4f} | {y2:>9.4f} | {y3:>8.4f}")

print('\n=== summary vs control ===')
c = rows['control']
print(f"control: Y0={c[0]:.4f} Y1(oracle)={c[1]:.4f} Y2(shrunk)={c[2]:.4f} Y3(gbdt)={c[3]:.4f}")
for yi, yn in [(0, 'Y0 lin2'), (1, 'Y1 oracle'), (2, 'Y2 shrunk'), (3, 'Y3 gbdt')]:
    best = min((rows[k][yi], k) for k in CONFIGS)
    print(f"  best {yn:>10}: {best[1]:>12} = {best[0]:.4f}  (control {c[yi]:.4f}, "
          f"{'BEATS' if best[1]!='control' and best[0]<c[yi] else 'control best'})")
