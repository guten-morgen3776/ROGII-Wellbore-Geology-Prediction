import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr

df = pd.read_csv("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv")
m05 = df["frac_seed_div"]>0.5
print("=== Stress test the verdict (multimodality vs M1 GR) ===")
# Are div>0.5 wells just the GR-broken wells? compare gr_match_oracle dist
print("median gr_match_oracle  all:", round(df["gr_match_oracle"].median(),2),
      " div>0.5:", round(df.loc[m05,"gr_match_oracle"].median(),2))
print("median gs               all:", round(df["gs"].median(),2),
      " div>0.5:", round(df.loc[m05,"gs"].median(),2))
print("median persist_rmse     all:", round(df["persist_rmse"].median(),2),
      " div>0.5:", round(df.loc[m05,"persist_rmse"].median(),2))
print("median pos_lin_resid    all:", round(df["pos_lin_resid"].median(),2),
      " div>0.5:", round(df.loc[m05,"pos_lin_resid"].median(),2))
print("median pos_range_eval   all:", round(df["pos_range_eval"].median(),1),
      " div>0.5:", round(df.loc[m05,"pos_range_eval"].median(),1))

# Within div>0.5 wells, what predicts pf? if GR mismatch -> M1 lives even inside div bucket
sub = df[m05]
print("\nWithin div>0.5 (n=25), spearman pf vs:")
for c in ["gr_match_oracle","gs","persist_rmse","pos_lin_resid","pos_extrap_rmse","pf_seed_med","pf_seed_max"]:
    print(f"  {c:16s}", round(spearmanr(sub["pf_rmse"],sub[c])[0],3))

# Rescue robustness: does ensemble beat seed_med across ALL div>0 (not just >0.5)?
for thr in [0.0,0.1,0.25,0.5]:
    mm = df["frac_seed_div"]>thr
    frac_beat = (df.loc[mm,"pf_rmse"]<df.loc[mm,"pf_seed_med"]).mean()
    medgap = (df.loc[mm,"pf_rmse"]-df.loc[mm,"pf_seed_med"]).median()
    print(f"div>{thr}: n={mm.sum():3d} frac(pf<seed_med)={frac_beat:.3f} median(pf-seed_med)={medgap:.2f}")

# Counter-check: is the "rescue" partly because seed_med is inflated by a few diverged seeds?
# If pf ~ pf_seed_med strongly (r=0.83 overall), ensemble may NOT be doing much for typical wells.
print("\noverall pearson(pf, pf_seed_med):", round(pearsonr(df.pf_rmse,df.pf_seed_med)[0],3))
# For NON-diverging wells, is pf ~ seed_med (i.e. ensemble adds nothing)?
nd = df["frac_seed_div"]==0
print("div==0 (n=%d) median(pf-seed_med):"%nd.sum(), round((df.loc[nd,"pf_rmse"]-df.loc[nd,"pf_seed_med"]).median(),3))
