"""Leak-free practical formation predictor.
Predict formation at each eval point WITHOUT true TVT. Evidence:
 (a) geosteer prior: bit stays in PS formation (delta=0 = persistence) -> the trivial classifier
 (b) GR matching to typewell: assign eval GR to the typewell TVT/formation with closest GR
     (this is exactly the continuous matching that floors at dominance~1.10 -> relocated, not removed)
Compare honest CV.
"""
import sys, os, numpy as np, pandas as pd
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT,"EXP/exp152")); import harness as H
D=H.load(); well=D["well"]; target=D["target"]
c=np.load(f"{ROOT}/EXP/exp153/oracle_cache.npz",allow_pickle=True)
true_form=c["true_form"]; tvt_ps=c["tvt_ps"]
uw=pd.unique(well); order_idx={w:np.where(well==w)[0] for w in uw}

# (a) trivial geosteer classifier: predict PS formation everywhere -> delta=0 = persistence
print("(a) trivial 'stay in PS formation' classifier -> persistence:", H.rmse(0*target,target))

# (b) GR-match classifier: for each eval point, find typewell TVT whose GR is closest to eval GR
#     RESTRICTED to a search window around PS (else absolute-positioning catastrophe).
#     pred TVT = matched typewell TVT ; delta = matched - TVT_PS
pred_gr=np.zeros(len(target))
form_pred=np.empty(len(target),dtype=object)
WIN=40.0  # ft search window around PS in typewell coords (geosteer prior)
for w in uw:
    idx=order_idx[w]; ps=tvt_ps[idx][0]
    hw=pd.read_csv(f"{ROOT}/input/train/{w}__horizontal_well.csv")
    ev=hw[hw['TVT_input'].isna()].reset_index(drop=True)
    tw=pd.read_csv(f"{ROOT}/input/train/{w}__typewell.csv").dropna(subset=['GR'])
    twT=tw['TVT'].values; twG=tw['GR'].values
    # restrict typewell to window around ps
    sel=(twT>=ps-WIN)&(twT<=ps+WIN)
    if sel.sum()<3: sel=np.ones(len(twT),bool)
    cT=twT[sel]; cG=twG[sel]
    eg=ev['GR'].values
    for k,j in enumerate(idx):
        g=eg[k]
        if np.isnan(g):
            pred_gr[j]=0.0  # persistence fallback (delta 0)
        else:
            mi=np.argmin(np.abs(cG-g))
            pred_gr[j]=cT[mi]-ps
print("(b) GR-match in +-{:.0f}ft window, delta=matchedTVT-PS:".format(WIN), H.rmse(pred_gr,target))
# shrink toward persistence
for a in [0.0,0.1,0.2,0.3,0.5]:
    print(f"    shrink a={a}: ", H.rmse(a*pred_gr, target))
