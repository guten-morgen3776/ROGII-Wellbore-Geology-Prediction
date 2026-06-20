import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv")

def z(x):
    x = np.asarray(x, float)
    return (x - np.nanmean(x)) / np.nanstd(x)

def ols_r2(X_cols, y):
    X = np.column_stack([np.ones(len(y))] + [z(c) for c in X_cols])
    yz = z(y)
    beta, *_ = np.linalg.lstsq(X, yz, rcond=None)
    pred = X @ beta
    ss_res = np.sum((yz - pred)**2)
    ss_tot = np.sum((yz - np.mean(yz))**2)
    return 1 - ss_res/ss_tot

pf = df["pf_rmse"].values
pfm = df["pf_minus_pers"].values
gr = df["gr_match_oracle"].values
pos = df["pos_extrap_rmse"].values
div = df["frac_seed_div"].values
smax = df["pf_seed_max"].values
pers = df["persist_rmse"].values

print("=== ADVERSARIAL PROBE 1: Is divergence CIRCULAR with the outcome? ===")
# frac_seed_div counts seeds with single-seed RMSE>30. pf_rmse is the ENSEMBLE.
# pf_seed_max is the worst single seed. These are derived from the SAME PF runs as pf_rmse.
# So 'divergence dominates' may be partly tautological: a well where many seeds blow up
# tends to have a higher ensemble RMSE. Let's quantify how mechanical this is.
print("corr pf ~ frac_seed_div (pearson):", round(np.corrcoef(pf, div)[0,1],4))
print("corr pf ~ pf_seed_med  (pearson):", round(np.corrcoef(pf, df['pf_seed_med'])[0,1],4))
print("corr pf ~ pf_seed_max  (pearson):", round(np.corrcoef(pf, smax)[0,1],4))
print("R2 pf ~ pf_seed_med only:", round(ols_r2([df['pf_seed_med'].values], pf),4))
print("R2 pf ~ pf_seed_max only:", round(ols_r2([smax], pf),4))
# how many wells actually have any divergence?
print("wells with frac_seed_div>0   :", int((div>0).sum()), "of", len(df))
print("wells with frac_seed_div>0.1 :", int((div>0.1).sum()))
print("=> divergence is a near-tautological RESTATEMENT of the outcome on a subset, not an INPUT mechanism.")

print("\n=== ADVERSARIAL PROBE 2: M1 (GR-break) understated? Use honest gs not oracle ===")
gs = df["gs"].values
print("spearman pf ~ gs (honest GR scale):", round(stats.spearmanr(pf, gs).correlation,4))
print("spearman pf ~ gr_match_oracle     :", round(stats.spearmanr(pf, gr).correlation,4))
print("R2 pf ~ gs only:", round(ols_r2([gs], pf),4))
print("R2 pf ~ gr_nan_frac_ev only:", round(ols_r2([df['gr_nan_frac_ev'].values], pf),4))
print("R2 pf ~ gr_oracle+gs+nan:", round(ols_r2([gr, gs, df['gr_nan_frac_ev'].values], pf),4))

print("\n=== ADVERSARIAL PROBE 3: 'PF over-moves on easy wells' (4th mode) ===")
# Claim: pfm R2 0.032 -> 0.638 by adding persist. But persist is by CONSTRUCTION in pfm.
# pfm = pf - persist. Regressing pfm on persist is mechanically loaded.
print("R2 pfm ~ persist only:", round(ols_r2([pers], pfm),4))
print("corr pfm ~ persist (pearson):", round(np.corrcoef(pfm, pers)[0,1],4))
# Is it just pf~persist? i.e. does pf track persist?
print("corr pf ~ persist (pearson):", round(np.corrcoef(pf, pers)[0,1],4))
print("spearman pf ~ persist:", round(stats.spearmanr(pf, pers).correlation,4))
# The 'harm on easy wells' is the residual: pf substantially HIGHER than persist on easy.
# check: among easy wells (P1) does pf actually exceed persist, and by how much absolute
df["pq"] = pd.qcut(df["persist_rmse"], 5, labels=["P1","P2","P3","P4","P5"])
p1 = df[df["pq"]=="P1"]
print("P1 mean pf:", round(p1["pf_rmse"].mean(),3), " P1 mean persist:", round(p1["persist_rmse"].mean(),3))
print("P1 mean pfm:", round(p1["pf_minus_pers"].mean(),3), " frac worse:", round((p1['pf_minus_pers']>0).mean(),3))

print("\n=== ADVERSARIAL PROBE 4: Does M1/M2 flagging beat RANDOM in worst-20? ===")
# 19/20 'explained' but each flag uses 70th pct (30% of wells flagged) OR div>0.1.
# Compute base rate: P(a random well flagged by ANY of the three)
gr_thr = np.percentile(gr, 70); pos_thr = np.percentile(pos, 70)
flag_any = (gr>gr_thr)|(pos>pos_thr)|(div>0.1)
print("base rate: frac of ALL wells flagged by any:", round(flag_any.mean(),4))
print("=> with base rate this high, 19/20 worst flagged is barely above chance for a 20-draw")
# expected number flagged in 20 random draws:
print("expected flagged in 20 random wells:", round(20*flag_any.mean(),2))
# binomial: P(>=19 of 20 flagged) under base rate
from scipy.stats import binom
p0 = flag_any.mean()
print("P(>=19/20 flagged at random):", round(1-binom.cdf(18,20,p0),4))

print("\n=== ADVERSARIAL PROBE 5: M2 truly dead? partial corr controlling for GR ===")
# M2 = pos_extrap_rmse. Prior agent: R2=0.005, refuted.
print("R2 pf ~ pos only:", round(ols_r2([pos],pf),4))
print("R2 pf ~ dip_mismatch only:", round(ols_r2([df['dip_mismatch'].values],pf),4))
print("R2 pf ~ pos_lin_resid only:", round(ols_r2([df['pos_lin_resid'].values],pf),4))
# incremental over div
print("R2 pf ~ div:", round(ols_r2([div],pf),4))
print("R2 pf ~ div+pos:", round(ols_r2([div,pos],pf),4))
print("R2 pf ~ div+gr+pos:", round(ols_r2([div,gr,pos],pf),4))
print("R2 pf ~ div+gr (no pos):", round(ols_r2([div,gr],pf),4))

print("\n=== ADVERSARIAL PROBE 6: weighted view (RMSE pooled by n_eval) ===")
# All the above is per-well unweighted. The competition metric pools points.
# Does the picture change if we weight contribution to pooled RMSE by n_eval*rmse^2?
w = df["n_eval"].values
# contribution to pooled SSE
contrib = w * pf**2
contrib_pers = w * pers**2
print("top-5 wells by SSE contribution to pooled PF:")
top = df.assign(contrib=contrib).sort_values("contrib", ascending=False).head(5)
for _,r in top.iterrows():
    print(f"  {r['wid']}: pf={r['pf_rmse']:.1f} n_eval={r['n_eval']} pfm={r['pf_minus_pers']:.1f} div={r['frac_seed_div']:.2f} gr_oracle={r['gr_match_oracle']:.1f}")
