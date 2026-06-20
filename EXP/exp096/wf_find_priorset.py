import numpy as np, pandas as pd
from scipy.stats import pearsonr

df = pd.read_csv("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv")
pf = df["pf_rmse"].values; div = df["frac_seed_div"].values

def zs(a):
    a=np.asarray(a,float); return (a-a.mean())/a.std()
def fit_r2(cols,y,extra=None):
    feats=[zs(df[c].values) for c in cols]+( [zs(df[c].values) for c in (extra or [])] )
    Xd=np.column_stack([np.ones(len(y))]+feats); yv=np.asarray(y,float)
    b,*_=np.linalg.lstsq(Xd,yv,rcond=None); p=Xd@b
    return 1-((yv-p)**2).sum()/((yv-yv.mean())**2).sum()
def partial(y1,y2,cols):
    feats=[zs(df[c].values) for c in cols]; Xd=np.column_stack([np.ones(len(df))]+feats)
    def r(y): b,*_=np.linalg.lstsq(Xd,np.asarray(y,float),rcond=None); return np.asarray(y,float)-Xd@b
    return pearsonr(r(y1),r(y2))[0]

# Prior reported: R2(div|M1M2)=0.2234, R2(pf|M1M2)=0.1835, R2(+div)=0.4395, partial=0.5599
# Try sets that INCLUDE persist_rmse (intrinsic difficulty) - prior text leans on persist_rmse spearman 0.30
cands = {
 "incl persist_rmse + full": ["gr_match_oracle","gs","gr_nan_frac_ev","pos_lin_resid","pos_lin_r2","dip_mismatch","pos_extrap_rmse","persist_rmse"],
 "M1M2+persist+pos_range": ["gr_match_oracle","gs","gr_nan_frac_ev","pos_lin_resid","pos_lin_r2","dip_mismatch","pos_extrap_rmse","persist_rmse","pos_range_eval"],
 "persist+pos_lin_resid+gr_match": ["persist_rmse","pos_lin_resid","gr_match_oracle"],
 "persist+pos_lin_resid+gr_match+pos_extrap+dip": ["persist_rmse","pos_lin_resid","gr_match_oracle","pos_extrap_rmse","dip_mismatch"],
}
print(f"{'set':48s} R2(div|set) R2(pf|set) R2(+div) partial")
for n,c in cands.items():
    print(f"{n:48s} {fit_r2(c,div):9.4f} {fit_r2(c,pf):9.4f} {fit_r2(c,pf,extra=['frac_seed_div']):8.4f} {partial(pf,div,c):7.4f}")
