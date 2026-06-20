import numpy as np
import pandas as pd
from scipy.stats import binom

df = pd.read_csv("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv")
gr = df["gr_match_oracle"].values
pos = df["pos_extrap_rmse"].values
div = df["frac_seed_div"].values

gr_thr = np.percentile(gr,70); pos_thr=np.percentile(pos,70)
fM1 = gr>gr_thr; fM2 = pos>pos_thr; fM1M2 = fM1|fM2
print("=== Worst-20 enrichment, M1/M2 ONLY (drop circular DIV) ===")
base_m1m2 = fM1M2.mean()
print("base rate M1-or-M2:", round(base_m1m2,4))
worst = df.sort_values("pf_rmse",ascending=False).head(20)
k = int((worst["gr_match_oracle"]>gr_thr).values.sum() or 0)
flagged = ((worst["gr_match_oracle"]>gr_thr)|(worst["pos_extrap_rmse"]>pos_thr)).sum()
print("worst20 flagged by M1-or-M2:", int(flagged))
print("expected at random:", round(20*base_m1m2,2))
print("P(>=%d/20 at random):"%int(flagged), round(1-binom.cdf(int(flagged)-1,20,base_m1m2),4))

print("\n=== Worst-20 flagged by DIV ONLY ===")
base_div = (div>0.1).mean()
fdiv = (worst["frac_seed_div"]>0.1).sum()
print("base rate div>0.1:", round(base_div,4), " worst20 flagged:", int(fdiv))
print("P(>=%d/20 at random):"%int(fdiv), round(1-binom.cdf(int(fdiv)-1,20,base_div),6))

print("\n=== M1 alone enrichment ===")
fm1_worst = (worst["gr_match_oracle"]>gr_thr).sum()
print("base rate M1:", round(fM1.mean(),4)," worst20:", int(fm1_worst))
print("P(>=%d/20):"%int(fm1_worst), round(1-binom.cdf(int(fm1_worst)-1,20,fM1.mean()),5))
print("=== M2 alone enrichment ===")
fm2_worst=(worst["pos_extrap_rmse"]>pos_thr).sum()
print("base rate M2:", round(fM2.mean(),4)," worst20:", int(fm2_worst))
print("P(>=%d/20):"%int(fm2_worst), round(1-binom.cdf(int(fm2_worst)-1,20,fM2.mean()),5))
