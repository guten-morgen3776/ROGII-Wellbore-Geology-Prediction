import numpy as np, pandas as pd
from scipy.stats import pearsonr
from itertools import combinations

df = pd.read_csv("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv")
pf = df["pf_rmse"].values; div = df["frac_seed_div"].values

def zs(a):
    a=np.asarray(a,float); return (a-a.mean())/a.std()

def fit_r2(cols, y, extra_cols=None):
    feats=[zs(df[c].values) for c in cols]
    if extra_cols:
        for c in extra_cols: feats.append(zs(df[c].values))
    Xd=np.column_stack([np.ones(len(y))]+feats); yv=np.asarray(y,float)
    beta,*_=np.linalg.lstsq(Xd,yv,rcond=None); pred=Xd@beta
    return 1-((yv-pred)**2).sum()/((yv-yv.mean())**2).sum()

def partial(y1,y2,cols):
    feats=[zs(df[c].values) for c in cols]
    Xd=np.column_stack([np.ones(len(df))]+feats)
    def res(y):
        b,*_=np.linalg.lstsq(Xd,np.asarray(y,float),rcond=None); return np.asarray(y,float)-Xd@b
    return pearsonr(res(y1),res(y2))[0]

# Candidate M1 / M2 proxy definitions
M1_full = ["gr_match_oracle","gs","gr_nan_frac_ev"]
M2_full = ["pos_lin_resid","pos_lin_r2","dip_mismatch","pos_extrap_rmse"]
# Minimal "headline" proxies (the ones quoted in the preliminary text)
M1_min = ["gr_match_oracle"]
M2_min = ["pos_extrap_rmse","dip_mismatch"]

sets = {
  "full(7)": M1_full+M2_full,
  "min(3): gr_match_oracle+pos_extrap+dip_mismatch": M1_min+M2_min,
  "M1_full+M2_min": M1_full+M2_min,
  "+pos_lin_resid to min": M1_min+M2_min+["pos_lin_resid"],
  "M1_min+pos_lin_resid+pos_extrap+dip": ["gr_match_oracle","pos_lin_resid","pos_extrap_rmse","dip_mismatch"],
}
print(f"{'set':52s} R2(pf|M1M2)  R2(+div)  partial(pf,div|M1M2)  R2(div|M1M2)")
for name,cols in sets.items():
    r2a=fit_r2(cols,pf)
    r2b=fit_r2(cols,pf,extra_cols=["frac_seed_div"])
    pc=partial(pf,div,cols)
    r2d=fit_r2(cols,div)
    print(f"{name:52s} {r2a:8.4f}  {r2b:7.4f}  {pc:16.4f}  {r2d:10.4f}")

print("\nKey invariant conclusions across all proxy sets:")
print(" - adding div ALWAYS lifts R2 to ~0.44 regardless of M1/M2 set")
print(" - partial corr(pf,div|M1M2) stays large (0.56-0.62)")
print(" - R2(div|M1M2) stays low (0.09-0.22): div mostly NOT downstream of M1/M2")
