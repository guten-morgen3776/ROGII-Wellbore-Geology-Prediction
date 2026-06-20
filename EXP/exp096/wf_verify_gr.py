#!/usr/bin/env python
"""exp096 ADVERSARIAL VERIFICATION of the gr_mechanism (M1) claim.

Independent reimplementation. Goal: try to REFUTE the prior agent's verdict
("M1 refuted; honest GR proxies null; effect is circular via TRUE-TVT oracle;
divergence dominates").

I recompute every reported key number from scratch, plus stress tests:
 - alternate partial-correlation implementation (residualize raw, not ranks)
 - bootstrap CIs on the honest GR spearmans (is null robust or just noisy?)
 - is the oracle's effect really circular? test on a HONEST mediated path
 - is divergence itself circular w/ pf? (frac_seed_div is built from seeds; pf is
   the ensemble) -> check whether divergence is a tautology
 - nonlinear / tail checks: maybe honest GR matters only in the tail
"""
import numpy as np
import pandas as pd
from scipy import stats

CSV = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv"
df = pd.read_csv(CSV)
N = len(df)
print(f"N wells = {N}")
print("NaN counts per relevant col:")
for c in ["pf_rmse","persist_rmse","gs","gr_nan_frac_ev","gr_match_oracle","frac_seed_div"]:
    print(f"  {c:>16s}: {df[c].isna().sum()} NaN, range=[{df[c].min():.3f},{df[c].max():.3f}]")
print()

# ---- sanity pooled ----
def pooled(col):
    w = df["n_eval"].values
    return np.sqrt(np.sum(w*df[col].values**2)/np.sum(w))
print(f"pooled persist = {pooled('persist_rmse'):.4f} (expect 15.9099)")
print(f"pooled PF      = {pooled('pf_rmse'):.4f} (expect ~11.169)")
print()

def sp(a,b):
    r,p = stats.spearmanr(df[a],df[b]); return r,p
def pe(a,b):
    r,p = stats.pearsonr(df[a],df[b]); return r,p

print("="*70); print("REPRODUCE reported spearmans"); print("="*70)
checks = [
    ("gr_match_oracle","pf_rmse",0.243),
    ("gs","pf_rmse",0.0302),
    ("gr_nan_frac_ev","pf_rmse",0.0423),
    ("gs","gr_match_oracle",0.2514),
    ("gr_nan_frac_ev","gr_match_oracle",0.0126),
    ("persist_rmse","pf_rmse",0.1573),
    ("frac_seed_div","pf_rmse",0.3317),
]
for a,b,claimed in checks:
    r,p = sp(a,b)
    flag = "OK" if abs(r-claimed)<0.01 else "*** MISMATCH ***"
    print(f"  spearman({a:>16s},{b:>9s}) = {r:+.4f} p={p:.2e}  claimed={claimed:+.4f}  {flag}")
rp,_ = pe("gs","pf_rmse")
print(f"  pearson (gs, pf_rmse)            = {rp:+.4f}  claimed=-0.0209  {'OK' if abs(rp+0.0209)<0.01 else 'MISMATCH'}")
print()

# ---- partial spearman, TWO independent implementations ----
def partial_sp_rankres(x,y,ctrl):
    R = df[[x,y]+list(ctrl)].rank().values
    rx,ry,Z = R[:,0],R[:,1],R[:,2:]
    Z1 = np.column_stack([np.ones(len(Z)),Z])
    bx,*_=np.linalg.lstsq(Z1,rx,rcond=None)
    by,*_=np.linalg.lstsq(Z1,ry,rcond=None)
    ex,ey = rx-Z1@bx, ry-Z1@by
    r,_ = stats.pearsonr(ex,ey); return r

def partial_sp_recursive(x,y,ctrl):
    """recursive formula partial spearman for single control (sanity)"""
    assert len(ctrl)==1
    z=ctrl[0]
    rxy,_=sp(x,y); rxz,_=sp(x,z); ryz,_=sp(y,z)
    return (rxy-rxz*ryz)/np.sqrt((1-rxz**2)*(1-ryz**2))

print("="*70); print("PARTIAL spearman: two implementations agree?"); print("="*70)
report = [
    ("gs","pf_rmse",["persist_rmse"],0.0237),
    ("gr_nan_frac_ev","pf_rmse",["persist_rmse"],0.0452),
    ("gr_match_oracle","pf_rmse",["persist_rmse"],0.2245),
    ("gs","pf_rmse",["frac_seed_div"],0.0574),
    ("gr_match_oracle","pf_rmse",["persist_rmse","frac_seed_div"],0.1964),
]
for x,y,ctrl,claimed in report:
    r1 = partial_sp_rankres(x,y,ctrl)
    extra=""
    if len(ctrl)==1:
        r2 = partial_sp_recursive(x,y,ctrl)
        extra = f" | recursive={r2:+.4f}"
    flag = "OK" if abs(r1-claimed)<0.015 else "*** MISMATCH ***"
    print(f"  partial({x:>16s},pf | {','.join(ctrl):>24s}) = {r1:+.4f}{extra}  claimed={claimed:+.4f} {flag}")
print()

# ---- OLS incremental R2 ----
print("="*70); print("STANDARDIZED OLS R^2"); print("="*70)
def stdz(v): return (v-v.mean())/v.std(ddof=0)
y = stdz(df["pf_rmse"].values)
def r2(cols):
    X=np.column_stack([np.ones(N)]+[stdz(df[c].values) for c in cols])
    b,*_=np.linalg.lstsq(X,y,rcond=None); pred=X@b
    return 1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2)
print(f"  R2[persist]                   = {r2(['persist_rmse']):.4f}  claimed 0.1285")
print(f"  R2[persist+gs+nan]            = {r2(['persist_rmse','gs','gr_nan_frac_ev']):.4f}  claimed 0.129")
print(f"  R2[persist+seed_div]          = {r2(['persist_rmse','frac_seed_div']):.4f}  claimed 0.417")
print(f"  R2[all honest+oracle]         = {r2(['persist_rmse','frac_seed_div','gs','gr_nan_frac_ev','gr_match_oracle']):.4f}  claimed 0.4389")
print()

# ---- worst decile profile ----
print("="*70); print("WORST-DECILE pf vs rest (medians)"); print("="*70)
thr=df["pf_rmse"].quantile(0.90)
w=df[df.pf_rmse>=thr]; r=df[df.pf_rmse<thr]
for c in ["gs","gr_nan_frac_ev","gr_match_oracle","persist_rmse","frac_seed_div"]:
    print(f"  {c:>16s}: worst={w[c].median():.3f}  rest={r[c].median():.3f}")
print(f"  (claimed gs worst 36.104 / rest 39.379)")
print()

# ============================================================
# ADVERSARIAL STRESS TESTS - try to rescue M1 / break the verdict
# ============================================================
print("#"*70)
print("# ADVERSARIAL STRESS TESTS")
print("#"*70)

# 1) Bootstrap CI on honest GR spearmans: is null robust, or could a real
#    small+ effect be hidden? Also CI on oracle to confirm it's real.
print("\n[1] Bootstrap 95% CI (5000 resamples) on spearman with pf_rmse:")
rng=np.random.default_rng(0)
def boot_sp(a,b,nb=5000):
    av=df[a].values; bv=df[b].values
    out=np.empty(nb)
    for i in range(nb):
        idx=rng.integers(0,N,N)
        out[i]=stats.spearmanr(av[idx],bv[idx]).correlation
    return np.percentile(out,[2.5,50,97.5])
for c in ["gs","gr_nan_frac_ev","gr_match_oracle","frac_seed_div","persist_rmse"]:
    lo,md,hi=boot_sp(c,"pf_rmse")
    incl0 = "(includes 0)" if lo<0<hi else "(excludes 0)"
    print(f"  {c:>16s}: median={md:+.3f}  CI=[{lo:+.3f},{hi:+.3f}] {incl0}")

# 2) Is the divergence story partly TAUTOLOGICAL? frac_seed_div counts seeds>30ft;
#    pf is the ensemble of those seeds. Check pf vs pf_seed_med/max correlations &
#    whether div adds over the per-seed median (a non-circular difficulty signal).
print("\n[2] Divergence circularity probe:")
for c in ["pf_seed_med","pf_seed_max","frac_seed_div"]:
    r,_=sp(c,"pf_rmse"); print(f"  spearman({c:>12s}, pf_rmse) = {r:+.4f}")
# does frac_seed_div add over pf_seed_med (both 'seed-derived')?
r_div_med = partial_sp_rankres("frac_seed_div","pf_rmse",["pf_seed_med"])
print(f"  partial(frac_seed_div, pf | pf_seed_med) = {r_div_med:+.4f}")
# how much of pf variance is just seed_med (the ensemble ~ avg of seeds)?
print(f"  R2[pf ~ pf_seed_med]            = {r2(['pf_seed_med']):.4f}")
print(f"  R2[pf ~ pf_seed_med+seed_div]   = {r2(['pf_seed_med','frac_seed_div']):.4f}")

# 3) Maybe honest GR (gs) matters ONLY in the tail. Test gs vs pf within the
#    worst-difficulty subset and via a logistic 'PF disaster' classifier.
print("\n[3] Does honest GR matter conditionally (tail / disaster)?")
# define disaster = pf_minus_pers > 0 (PF worse than trivial) AND in upper tail
df["disaster"] = (df["pf_minus_pers"]>0).astype(int)
print(f"  #wells PF worse-than-persistence = {df['disaster'].sum()} / {N}")
for c in ["gs","gr_nan_frac_ev","gr_match_oracle","persist_rmse","frac_seed_div"]:
    md_d = df.loc[df.disaster==1,c].median(); md_o = df.loc[df.disaster==0,c].median()
    u,pu = stats.mannwhitneyu(df.loc[df.disaster==1,c], df.loc[df.disaster==0,c])
    print(f"  {c:>16s}: disaster med={md_d:.3f}  ok med={md_o:.3f}  MWU p={pu:.2e}")

# within worst difficulty tercile, does gs separate pf?
hi_diff = df[df.persist_rmse>=df.persist_rmse.quantile(2/3)]
r_gs_hard,_ = stats.spearmanr(hi_diff.gs, hi_diff.pf_rmse)
r_div_hard,_= stats.spearmanr(hi_diff.frac_seed_div, hi_diff.pf_rmse)
print(f"  within hard tercile (n={len(hi_diff)}): spearman(gs,pf)={r_gs_hard:+.4f}  spearman(seed_div,pf)={r_div_hard:+.4f}")

# 4) Circularity of oracle: build an HONEST mediation. If oracle effect is purely
#    'truth-regularity shared with pf', it should vanish controlling for persist
#    (intrinsic regularity). It only drops 0.243->0.224 -> NOT fully explained by
#    persist. Re-examine: is the residual oracle effect real GR signal or truth leak?
print("\n[4] Oracle circularity re-exam:")
r_orc_raw,_ = sp("gr_match_oracle","pf_rmse")
r_orc_pers = partial_sp_rankres("gr_match_oracle","pf_rmse",["persist_rmse"])
r_orc_full = partial_sp_rankres("gr_match_oracle","pf_rmse",["persist_rmse","frac_seed_div","pf_seed_med"])
print(f"  raw={r_orc_raw:+.4f}  |persist={r_orc_pers:+.4f}  |persist,div,seedmed={r_orc_full:+.4f}")
# Does oracle correlate with pos nonlinearity (a truth-derived difficulty)?
r_orc_pos,_ = sp("gr_match_oracle","pos_lin_resid")
print(f"  spearman(gr_match_oracle, pos_lin_resid) = {r_orc_pos:+.4f}  (shared geometric difficulty?)")

# 5) M2 quick re-check (prior agent's other mechanism) for completeness
print("\n[5] M2 (prior drift) honest correlates with pf:")
for c in ["pos_lin_resid","pos_extrap_rmse","dip_mismatch","pos_range_eval","pos_lin_r2"]:
    r,p=sp(c,"pf_rmse"); print(f"  spearman({c:>14s}, pf) = {r:+.4f} p={p:.2e}")
