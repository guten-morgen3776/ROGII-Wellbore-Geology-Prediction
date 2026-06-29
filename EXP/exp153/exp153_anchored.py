"""Properly anchored formation reframe.
The level offset is killed by anchoring to TVT_PS. So predict in DELTA = TVT - TVT_PS.
If bit is in formation F at eval, and at PS it was in formation F_PS, the TVT change is
roughly (band position of F) - (band position of F_PS) in TYPEWELL coords.
This converts absolute level wall into a RELATIVE formation-crossing problem.

Oracle-formation version (anchored): predict delta = tw_pos(F_eval) - tw_pos(F_PS)
where tw_pos = band midpoint OR the typewell TVT where bit-GR best matches.
"""
import sys, os, numpy as np, pandas as pd
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT,"EXP/exp152")); import harness as H
D=H.load(); well=D["well"]; target=D["target"]
c=np.load(f"{ROOT}/EXP/exp153/oracle_cache.npz",allow_pickle=True)
true_form=c["true_form"]; tvt_ps=c["tvt_ps"]; omid=c["oracle_mid"]
uw=pd.unique(well); order_idx={w:np.where(well==w)[0] for w in uw}

# For each well: formation at PS (from typewell band containing TVT_PS), and band midpoints
FORMS_ALL=set(true_form.tolist())
pred_anchor=np.zeros(len(target))
ps_form=np.empty(len(target),dtype=object)
for w in uw:
    idx=order_idx[w]; ps=tvt_ps[idx][0]
    tw=pd.read_csv(f"{ROOT}/input/train/{w}__typewell.csv")
    g=tw.dropna(subset=['Geology'])
    bands={nm:(grp.TVT.min(),grp.TVT.max(),grp.TVT.mean()) for nm,grp in g.groupby('Geology',sort=False)}
    # PS formation
    psf=None
    for nm,(lo,hi,mid) in bands.items():
        if lo-0.25<=ps<=hi+0.25: psf=nm;break
    if psf is None: psf=min(bands,items() if False else bands, key=lambda nm:abs(bands[nm][2]-ps))
    ps_form[idx]=psf
    psmid = bands.get(psf,(ps,ps,ps))[2]
    # anchored oracle delta = (eval formation midpoint) - (PS formation midpoint), but shift so PS-form anchors to ps
    for j in idx:
        ef=true_form[j]
        emid=bands.get(ef,(omid[j],omid[j],omid[j]))[2]
        pred_anchor[j]= (emid - psmid)   # relative band shift

print("persistence:",H.rmse(0*target,target))
print("ORACLE anchored band-midpoint-diff:",H.rmse(pred_anchor,target))

# How often does eval formation == PS formation? (then anchored delta=0 = persistence)
same=(true_form==ps_form)
print("frac eval formation == PS formation:", same.mean())
print("  among SAME: persistence rmse:", H.rmse(np.zeros(same.sum()), target[same]))
print("  among DIFF: persistence rmse:", H.rmse(np.zeros((~same).sum()), target[~same]))
print("  among DIFF: anchored oracle rmse:", H.rmse(pred_anchor[~same], target[~same]))
print("  n same/diff:", same.sum(), (~same).sum())
