"""Faster re-run of null/rank controls (vectorized lag sweep, cached gmaps).
(A) self vs partner(30/120) vs random other group.
(C) rank of SELF group among ALL coverage>=0.9 groups (leave-own-out).
"""
import pandas as pd, numpy as np, pickle, sys

m=pd.read_csv('EXP/exp112/master.csv')
with open('EXP/exp114/profiles.pkl','rb') as f:
    well_prof,grp_prof=pickle.load(f)
members={g:m[m['grp']==g]['case'].tolist() for g in m['grp'].unique()}
RECIP=[(1,7),(3,13),(13,16),(9,26),(3,6),(11,14),(0,30),(15,40),(28,36),(14,37)]
PAIRS=[]
for a,b in RECIP: PAIRS+=[(a,b),(b,a)]
allg=sorted(grp_prof.keys())

def snap(x): return np.round(np.asarray(x)*2)/2
TW={}
for c in m['case']:
    df=pd.read_csv(f'input/train/{c}__typewell.csv'); df['b']=snap(df['TVT'].values)
    TW[c]=df[['b','GR']].dropna()

def build_grp(g,excl=None):
    parts=[TW[c] for c in members[g] if c!=excl]
    allr=pd.concat(parts); gr=allr.groupby('b')['GR'].mean()
    # return as int-key dict on 0.5 grid: key = round(tvt*2)
    keys=np.round(gr.index.values*2).astype(np.int64)
    return keys, gr.values, gr.index.values.min(), gr.index.values.max()

FULL={g:build_grp(g) for g in allg}

def best_corr(wkeys, wg, gkeys, gg, max_lag=30.0, minov=100):
    """wkeys/gkeys are int half-ft grid indices. Sweep integer lags."""
    gmap={k:v for k,v in zip(gkeys,gg)}
    nl=int(round(max_lag/0.5)); best=-2.0
    for L in range(-nl,nl+1):
        xs=[];ys=[]
        for k,v in zip(wkeys,wg):
            gv=gmap.get(k+L)
            if gv is not None and np.isfinite(v) and np.isfinite(gv):
                xs.append(v);ys.append(gv)
        if len(xs)>=minov:
            xs=np.asarray(xs);ys=np.asarray(ys)
            if xs.std()>1e-9 and ys.std()>1e-9:
                r=np.corrcoef(xs,ys)[0,1]
                if r>best:best=r
    return best

def cov(wt,lo,hi):
    return float(np.mean((wt>=lo)&(wt<=hi)))

# precompute well keys
WK={}
for c,(wt,wg) in well_prof.items():
    WK[c]=(np.round(np.asarray(wt)*2).astype(np.int64), np.asarray(wg), np.asarray(wt))

rng=np.random.default_rng(1)
rowsA=[]; rowsC=[]
selfwells=set()
for sg,pg in PAIRS:
    for c in members[sg]:
        if c not in well_prof: continue
        selfwells.add((c,sg,pg))

for i,(c,sg,pg) in enumerate(sorted(selfwells)):
    wk,wg,wt=WK[c]
    sk,sgv,slo,shi=build_grp(sg,excl=c)
    r_self=best_corr(wk,wg,sk,sgv)
    pk,pgv,plo,phi=FULL[pg]
    r_p30=best_corr(wk,wg,pk,pgv,max_lag=30)
    r_p120=best_corr(wk,wg,pk,pgv,max_lag=120)
    cand=[g for g in allg if g!=sg and g!=pg and cov(wt,FULL[g][2],FULL[g][3])>=0.9]
    rrand=np.nan
    if cand:
        gp=int(rng.choice(cand)); gk,gv,glo,ghi=FULL[gp]; rrand=best_corr(wk,wg,gk,gv)
    rowsA.append(dict(case=c,sg=sg,pg=pg,r_self=r_self,r_part30=r_p30,
                      r_part120=r_p120,r_rand=rrand,
                      cov_self=cov(wt,slo,shi),cov_part=cov(wt,plo,phi)))
    # (C) rank among all groups cov>=0.9
    scores={}
    for g in allg:
        if g==sg:
            gk,gv,glo,ghi=sk,sgv,slo,shi
        else:
            gk,gv,glo,ghi=FULL[g]
        if cov(wt,glo,ghi)>=0.9:
            rr=best_corr(wk,wg,gk,gv)
            if rr>-2: scores[g]=rr
    if sg in scores and len(scores)>=2:
        order=sorted(scores,key=scores.get,reverse=True)
        rank=order.index(sg)
        rowsC.append(dict(case=c,sg=sg,n_cand=len(scores),rank_self=rank,
                          is_argmax=int(rank==0),top3=int(rank<3),
                          r_self=scores[sg],r_best=scores[order[0]]))
    if (i+1)%50==0:
        print(f"...{i+1}/{len(selfwells)} done",flush=True)

A=pd.DataFrame(rowsA); C=pd.DataFrame(rowsC)
A.to_csv('EXP/exp115/_null_A.csv',index=False); C.to_csv('EXP/exp115/_rank_C.csv',index=False)
v=A.dropna(subset=['r_self','r_part30'])
print("\n=== (A) self vs partner vs random ===")
print("n=%d median r_self=%.4f r_part30=%.4f r_part120=%.4f"%(len(v),v.r_self.median(),v.r_part30.median(),v.r_part120.median()))
vr=A.dropna(subset=['r_rand'])
print("median r_random=%.4f (n=%d)"%(vr.r_rand.median(),len(vr)))
print("frac self>part30=%.4f  self>part120=%.4f  self>random=%.4f"%((v.r_self>v.r_part30).mean(),(v.r_self>v.r_part120).mean(),(vr.r_self>vr.r_rand).mean()))
print("\n=== (C) rank of SELF among all cov>=0.9 groups ===")
print("n=%d median_ncand=%.0f frac_self_argmax=%.4f frac_top3=%.4f median_rank=%.1f"%(len(C),C.n_cand.median(),C.is_argmax.mean(),C.top3.mean(),C.rank_self.median()))
print("DONE_OK")
