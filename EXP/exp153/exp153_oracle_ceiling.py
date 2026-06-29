"""Oracle ceiling for formation-classification reframe.
If we KNEW the true formation at each eval point and predicted its typewell-band midpoint,
what RMSE? This bounds the discretization. Also: within-formation residual spread."""
import sys, os, numpy as np, pandas as pd
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT,"EXP/exp152")); import harness as H
D = H.load()
well=D["well"]; target=D["target"]
print("persistence sanity:", H.rmse(0*target, target))

# Need per-eval-point: true TVT, last-known TVT(PS), and the typewell formation bands.
# True TVT = target + TVT_PS. We reconstruct TVT_PS per well from the horizontal csv.
FORMS=['ANCC','ASTNU','ASTNL','EGFDU','EGFDL','LTHL','LTGT','LBHL','MNSS','BUDA']

# Build per-well: eval-zone true TVT, TVT_PS, and which formation each true TVT falls in
# using the typewell Geology bands (leak-free: typewell is given for test too).
rows=[]
uw = pd.unique(well)
# map well -> index ranges in the aligned arrays
order_idx = {w:np.where(well==w)[0] for w in uw}

def tw_bands(wid):
    tw=pd.read_csv(f"{ROOT}/input/train/{wid}__typewell.csv")
    g=tw.dropna(subset=['Geology'])
    bands=[]
    for name,grp in g.groupby('Geology',sort=False):
        bands.append((name, grp.TVT.min(), grp.TVT.max(), grp.TVT.mean(), grp.TVT.median()))
    return bands

# For oracle: need true TVT per eval point. target = TVT_true - TVT_PS.
# Reconstruct TVT_PS: last non-nan TVT_input. Load per well.
oracle_mid=np.zeros(len(target)); oracle_band_lo=np.zeros(len(target)); oracle_band_hi=np.zeros(len(target))
true_form=np.empty(len(target),dtype=object)
tvt_ps_arr=np.zeros(len(target))
for w in uw:
    idx=order_idx[w]
    hw=pd.read_csv(f"{ROOT}/input/train/{w}__horizontal_well.csv")
    # eval rows = TVT_input nan
    tvt_ps = hw['TVT_input'].dropna().iloc[-1]
    tvt_ps_arr[idx]=tvt_ps
    tvt_true = target[idx] + tvt_ps   # true TVT at eval points
    bands=tw_bands(w)
    # assign formation by band membership
    for j,t in zip(idx, tvt_true):
        assigned=None
        for (nm,lo,hi,mid,med) in bands:
            if lo-0.25 <= t <= hi+0.25:
                assigned=(nm,lo,hi,mid,med); break
        if assigned is None:
            # nearest band by midpoint
            assigned=min(bands,key=lambda b:abs(b[3]-t))
        nm,lo,hi,mid,med=assigned
        oracle_mid[j]=mid; oracle_band_lo[j]=lo; oracle_band_hi[j]=hi; true_form[j]=nm

np.savez(f"{ROOT}/EXP/exp153/oracle_cache.npz",
         oracle_mid=oracle_mid, oracle_band_lo=oracle_band_lo, oracle_band_hi=oracle_band_hi,
         true_form=true_form.astype('U8'), tvt_ps=tvt_ps_arr)

# Oracle predictions in DELTA space
true_tvt = target + tvt_ps_arr
pred_mid_delta = oracle_mid - tvt_ps_arr
print("\n=== ORACLE formation known ===")
print("predict band-midpoint:", H.rmse(pred_mid_delta, target))
# clamp to band but center on true? band-center vs persistence-within-band
# best constant within band given oracle formation = mean true within (well,formation)
df=pd.DataFrame({'w':well,'f':true_form,'tt':true_tvt,'ps':tvt_ps_arr})
df['grp_mean']=df.groupby(['w','f'])['tt'].transform('mean')
print("predict per-well per-formation MEAN true (ultimate oracle):", H.rmse(df['grp_mean'].values-tvt_ps_arr, target))
df['gmean_all']=df.groupby('f')['tt'].transform('mean')

# formation distribution in eval zone
print("\neval-zone formation distribution:")
vc=pd.Series(true_form).value_counts()
print((vc/len(true_form)).round(4).to_string())

# within EGFDL spread
for f in ['EGFDL','ASTNL','ANCC']:
    m=true_form==f
    if m.sum()>0:
        print(f"  {f}: true TVT std within formation (pooled)={np.std(true_tvt[m]):.2f}  band width median?")
