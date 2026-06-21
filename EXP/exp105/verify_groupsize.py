import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau, mannwhitneyu

def add_const(X):
    X = np.asarray(X, float)
    if X.ndim==1: X=X[:,None]
    return np.column_stack([np.ones(len(X)), X])
def ols_predict(t, X):
    Xc = add_const(X)
    beta, *_ = np.linalg.lstsq(Xc, t, rcond=None)
    return Xc @ beta

df = pd.read_pickle('EXP/exp105/exp105_well.pkl')
n = len(df)
print("N wells:", n)

# ---- 1. RAW association: replicate with two rank methods (Spearman + Kendall) ----
gs = df['group_size'].values
y  = df['rmse_fin'].values
rho_raw, p_raw = spearmanr(gs, y)
tau_raw, pt_raw = kendalltau(gs, y)
print(f"\n[RAW] Spearman(group_size, rmse_fin)= {rho_raw:.4f} (p={p_raw:.2e})")
print(f"[RAW] Kendall tau               = {tau_raw:.4f} (p={pt_raw:.2e})")

# log group_size variant (count effect should be log-ish)
rho_log, p_log = spearmanr(np.log(gs), y)
print(f"[RAW] Spearman(log group_size, rmse_fin)= {rho_log:.4f} (p={p_log:.2e})")

# ---- 2. PARTIAL via RANK regression (different method than analyst's OLS-on-raw) ----
# Analyst: OLS rmse_fin ~ [1,knerr_wmean,frac_extrap], then spearman(group_size, resid)
# My variant A: rank-transform everything, OLS on ranks, then correlate residuals (rank partial)
def rankt(x): return pd.Series(x).rank().values
Rgs   = rankt(gs)
Ry    = rankt(y)
Rkn   = rankt(df['knerr_wmean'].values)
Rfe   = rankt(df['frac_extrap'].values)

# partial spearman = correlation of residuals of Ry~(Rkn,Rfe) and Rgs~(Rkn,Rfe)
def resid(t, X):
    return t - ols_predict(t, X)
Z = np.column_stack([Rkn, Rfe])
ry_r = resid(Ry, Z)
rgs_r = resid(Rgs, Z)
part_rank, part_p = spearmanr(rgs_r, ry_r)
print(f"\n[PARTIAL rank-method] partial Spearman(gs,rmse_fin | knerr,frac_extrap)= {part_rank:.4f} (p={part_p:.2e})")

# My variant B: replicate analyst exactly (OLS on raw y) for cross-check
res_y = y - ols_predict(y, df[['knerr_wmean','frac_extrap']].values)
part_anal, part_anal_p = spearmanr(gs, res_y)
print(f"[PARTIAL analyst-method replicate] Spearman(gs, resid_y)= {part_anal:.4f} (p={part_anal_p:.2e})")

# ratio of attenuation (how much of the raw assoc is explained away)
print(f"  attenuation raw->partial(rank): {rho_raw:.4f} -> {part_rank:.4f}  ({100*(1-part_rank/rho_raw):.0f}% killed)")
print(f"  attenuation raw->partial(anal): {rho_raw:.4f} -> {part_anal:.4f}  ({100*(1-part_anal/rho_raw):.0f}% killed)")

# ---- 3. Singleton/small group vs rest: medians of confounders ----
sing = df['group_size']==1
small = df['group_size']<=3
big = df['group_size']>=20
for name,mask in [('singleton(=1)',sing),('small(<=3)',small),('big(>=20)',big)]:
    sub=df[mask]; rest=df[~mask]
    print(f"\n[{name}] n={mask.sum()}")
    for c in ['frac_extrap','knerr_wmean','nbdist_mean','nb_maxgap_deg','reach_ratio','rmse_fin','rmse_flat']:
        print(f"   {c:14s} median {sub[c].median():.4f}  vs rest {rest[c].median():.4f}")
    u,pu = mannwhitneyu(sub['rmse_fin'], rest['rmse_fin'], alternative='greater')
    print(f"   MannWhitney rmse_fin sub>rest p={pu:.3f}")

# ---- 4. OOS: does group_size add predictive value over knerr+frac_extrap for rmse_fin? ----
# Compare two GroupKFold models. If group_size is "half confounded", adding it should give
# small but positive OOS gain. Test with TWO different fold seeds for stability.
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
groups = df['tw_group'].values
ytar = df['rmse_fin'].values

base_feats = ['knerr_wmean','frac_extrap']
def oos_r2(feats, seed):
    # GroupKFold has no shuffle; emulate different splits by permuting group ids -> reassign fold
    rng = np.random.RandomState(seed)
    uniq = np.unique(groups)
    perm = rng.permutation(uniq)
    gmap = {g:i for i,g in enumerate(perm)}
    gperm = np.array([gmap[g] for g in groups])
    gkf = GroupKFold(n_splits=5)
    pred = np.zeros(len(df))
    X = df[feats].values
    for tr,te in gkf.split(X, ytar, gperm):
        m = HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=0.05,
                                          random_state=0)
        m.fit(X[tr], ytar[tr])
        pred[te]=m.predict(X[te])
    ss_res=((ytar-pred)**2).sum()
    ss_tot=((ytar-ytar.mean())**2).sum()
    return 1-ss_res/ss_tot

for seed in [1,7,42]:
    r2_base = oos_r2(base_feats, seed)
    r2_gs   = oos_r2(base_feats+['group_size'], seed)
    print(f"\n[OOS seed={seed}] R2 base(knerr,frac_extrap)={r2_base:.4f}  +group_size={r2_gs:.4f}  delta={r2_gs-r2_base:+.4f}")

# group_size ALONE OOS (does it carry ANY signal out-of-sample?)
for seed in [1,42]:
    r2_solo = oos_r2(['group_size'], seed)
    print(f"[OOS seed={seed}] R2 group_size ALONE = {r2_solo:.4f}")
