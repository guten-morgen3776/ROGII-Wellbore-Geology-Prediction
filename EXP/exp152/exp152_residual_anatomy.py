"""
exp152 — anatomy of the CURRENT BLEND residual, to decide which new model class is most orthogonal.
Decompose res_cur into between-well (per-well mean) and within-well (deviation). A new arm helps the
blend only on the component it can independently predict. The dominant irreducible error is the
per-well LEVEL OFFSET (exp105/106). Key questions:
  1. What fraction of res_cur^2 is between (level) vs within (shape)?
  2. Could an arm that predicts the per-well level offset be orthogonal to the blend's within residual?
     -> i.e. is res_between independently predictable at all (exp105 leak-free OOS R^2~0.16 says ~irreducible)?
  3. Does U2Net+GBDT already split such that residual between-corr is the source of the 0.838?
"""
import numpy as np, pandas as pd, sys
sys.path.insert(0,"/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H
D=H.load(); t=D["target"]; well=D["well"]

def best_convex2(a,b,t):
    d=a-b;w=np.dot(t-b,d)/np.dot(d,d);w=min(max(w,0),1);return w*a+(1-w)*b,w
cur,_=best_convex2(D["proj_aug"],D["u2net_ks"],t); res=cur-t

def decomp(res, well):
    s=pd.Series(res); m=s.groupby(well).transform("mean")
    btw=m.values; wth=res-btw
    return btw,wth
btw,wth=decomp(res,well)
ss_tot=(res**2).mean(); ss_btw=(btw**2).mean(); ss_wth=(wth**2).mean()
print(f"current blend residual: total ms={ss_tot:.3f} (RMSE {np.sqrt(ss_tot):.3f})")
print(f"  between-well (level): {ss_btw:.3f}  ({100*ss_btw/ss_tot:.1f}%)  RMSE {np.sqrt(ss_btw):.3f}")
print(f"  within-well (shape) : {ss_wth:.3f}  ({100*ss_wth/ss_tot:.1f}%)  RMSE {np.sqrt(ss_wth):.3f}")

# Decompose each arm's residual the same way; report between/within RMSE per arm
print("\nper-arm residual decomposition (RMSE between / within):")
for nm in ["proj_aug","u2net_ks","hgb_top50","hgb_likpf"]:
    r=D[nm]-t; b,w=decomp(r,well)
    print(f"  {nm:12s}: total {H.rmse(D[nm],t):6.3f} | between {np.sqrt((b**2).mean()):6.3f} | within {np.sqrt((w**2).mean()):6.3f}")

# residual-corr decomposed: between-corr and within-corr between proj_aug and u2net residuals
ra=D["proj_aug"]-t; rb=D["u2net_ks"]-t
ba,wa=decomp(ra,well); bb,wb=decomp(rb,well)
def corr(x,y):return np.dot(x,y)/np.sqrt(np.dot(x,x)*np.dot(y,y))
print(f"\nproj_aug vs u2net residual corr: total={corr(ra,rb):.3f} between={corr(ba,bb):.3f} within={corr(wa,wb):.3f}")

# If a hypothetical arm predicted ONLY per-well level perfectly (oracle level), what's the floor?
# Replace blend's between component with the oracle (target between is just per-well mean of target-cur? no:
# perfect level means res_between->0). Floor if between fully removed:
floor_no_between=np.sqrt(ss_wth)
print(f"\nORACLE: if a new arm perfectly fixed the per-well LEVEL (between) of the blend -> RMSE {floor_no_between:.3f}")
print(f"   (that's the absolute ceiling of any 'group-datum/level-offset' arm: {np.sqrt(ss_tot)-floor_no_between:.3f} ft)")

# But exp105 says level is ~irreducible leak-free (OOS R^2~0.16). Realistic level-arm captures sqrt(0.16):
for r2 in [0.16,0.30,0.50]:
    # removing fraction r2 of between variance
    rem=ss_btw*(1-r2)+ss_wth
    print(f"   realistic level-arm capturing R^2={r2:.2f} of between var -> RMSE {np.sqrt(rem):.3f} (Δ {np.sqrt(rem)-np.sqrt(ss_tot):+.3f})")
