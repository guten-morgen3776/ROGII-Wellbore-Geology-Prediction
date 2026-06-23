"""
Additional adversarial controls on the self>partner claim:
 (A) NULL baseline: correlate each reciprocal-pair well against a RANDOM other
     group (not self, not partner) with coverage>=0.9. If 'self' just beats a
     specific weak partner but ties random groups, the claim is weak. We want
     self >> both partner AND random.
 (B) Lag-cap sensitivity: re-run partner with a WIDE lag window (+/-120ft) in
     case partner only matches at a big TVT shift (different formation depth).
 (C) Best-of-all-groups: for each well, rank ALL 54 groups by best-lag corr
     (coverage>=0.9). Is the SELF group the argmax / top-k?
"""
import pandas as pd, numpy as np, pickle
from scipy.stats import spearmanr

m=pd.read_csv('EXP/exp112/master.csv')
with open('EXP/exp114/profiles.pkl','rb') as f:
    well_prof,grp_prof=pickle.load(f)
members={g:m[m['grp']==g]['case'].tolist() for g in m['grp'].unique()}
grp_of=dict(zip(m['case'],m['grp']))
RECIP=[(1,7),(3,13),(13,16),(9,26),(3,6),(11,14),(0,30),(15,40),(28,36),(14,37)]
PAIRS=[]
for a,b in RECIP: PAIRS+=[(a,b),(b,a)]
allg=sorted(grp_prof.keys())

def snap(x): return np.round(np.asarray(x)*2)/2
TW={}
for c in m['case']:
    df=pd.read_csv(f'input/train/{c}__typewell.csv'); df['b']=snap(df['TVT'].values)
    TW[c]=df[['b','GR']].dropna()
GP={}  # leave-own-out aware via excl; precompute full profiles, excl rebuild cheap
def build_grp(g,excl=None):
    parts=[TW[c] for c in members[g] if c!=excl]
    allr=pd.concat(parts); gr=allr.groupby('b')['GR'].mean()
    return gr.index.values, gr.values
FULL={g:build_grp(g) for g in allg}

def coverage(wt,gt):
    if gt is None or len(gt)==0: return 0.0
    return float(np.mean((wt>=gt.min())&(wt<=gt.max())))

def best_corr(wt,wg,gt,gg,max_lag=30.0,minov=100):
    gmap=dict(zip(np.round(gt,2),gg)); step=0.5; nl=int(round(max_lag/step))
    best=-2; wt_r=np.round(wt,2)
    for L in range(-nl,nl+1):
        xt=np.round(wt_r+L*step,2); xs=[];ys=[]
        for t,v in zip(xt,wg):
            gv=gmap.get(t)
            if gv is not None and np.isfinite(v) and np.isfinite(gv):
                xs.append(v);ys.append(gv)
        if len(xs)>=minov:
            xs=np.array(xs);ys=np.array(ys)
            if xs.std()>1e-9 and ys.std()>1e-9:
                r=np.corrcoef(xs,ys)[0,1]
                if r>best: best=r
    return best

rng=np.random.default_rng(1)
rowsA=[]; rowsC=[]
for sg,pg in PAIRS:
    for c in members[sg]:
        if c not in well_prof: continue
        wt,wg=well_prof[c]
        st,sgp=build_grp(sg,excl=c)
        r_self=best_corr(wt,wg,st,sgp)
        # (B) wide-lag partner
        pt,pgp=FULL[pg]
        r_part30=best_corr(wt,wg,pt,pgp,max_lag=30)
        r_part120=best_corr(wt,wg,pt,pgp,max_lag=120)
        # (A) random other groups with coverage>=0.9
        cand=[g for g in allg if g!=sg and g!=pg and coverage(wt,FULL[g][0])>=0.9]
        rrand=np.nan
        if cand:
            gpick=rng.choice(cand)
            gt,gg=FULL[gpick]; rrand=best_corr(wt,wg,gt,gg)
        rowsA.append(dict(case=c,sg=sg,pg=pg,r_self=r_self,
                          r_part30=r_part30,r_part120=r_part120,r_rand=rrand,
                          cov_self=coverage(wt,st),cov_part=coverage(wt,pt)))
        # (C) rank self among ALL groups with coverage>=0.9
        scores={}
        for g in allg:
            gt,gg=build_grp(g,excl=c) if g==sg else FULL[g]
            if coverage(wt,gt)>=0.9:
                rr=best_corr(wt,wg,gt,gg)
                if rr>-2: scores[g]=rr
        if sg in scores and len(scores)>=2:
            order=sorted(scores,key=scores.get,reverse=True)
            rank=order.index(sg)  # 0=best
            rowsC.append(dict(case=c,sg=sg,n_cand=len(scores),rank_self=rank,
                              is_argmax=int(rank==0),top3=int(rank<3),
                              r_self=scores[sg],r_best=scores[order[0]]))

A=pd.DataFrame(rowsA); C=pd.DataFrame(rowsC)
A.to_csv('EXP/exp115/_null_A.csv',index=False); C.to_csv('EXP/exp115/_rank_C.csv',index=False)

print("=== (A) self vs partner vs RANDOM other group (cov>=0.9 where applicable) ===")
v=A.dropna(subset=['r_self','r_part30'])
print(f" n={len(v)}")
print(f" median r_self     = {v['r_self'].median():.4f}")
print(f" median r_part(30) = {v['r_part30'].median():.4f}")
print(f" median r_part(120)= {v['r_part120'].median():.4f}  (wide lag cap)")
vr=A.dropna(subset=['r_rand'])
print(f" median r_random   = {vr['r_rand'].median():.4f}  (n={len(vr)})")
print(f" frac self>part(120) = {(v['r_self']>v['r_part120']).mean():.4f}")
print(f" frac self>random    = {(vr['r_self']>vr['r_rand']).mean():.4f}")

print("\n=== (C) rank of SELF group among ALL coverage>=0.9 groups ===")
print(f" n wells = {len(C)}")
print(f" median n candidate groups = {C['n_cand'].median():.0f}")
print(f" frac SELF is argmax (best of all) = {C['is_argmax'].mean():.4f}")
print(f" frac SELF in top-3               = {C['top3'].mean():.4f}")
print(f" median rank_self (0=best)        = {C['rank_self'].median():.0f}")
