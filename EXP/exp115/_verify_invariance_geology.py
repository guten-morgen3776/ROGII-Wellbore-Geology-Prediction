"""
(i) Confirm the self>partner correlation gap is scale/offset invariant (not a
    GR-calibration / level-offset effect):
      - Pearson is invariant to affine GR rescale by construction; we verify by
        applying a random per-group affine transform to typewell GR and checking
        the self-minus-partner gap is unchanged.
      - Also compute Spearman (rank) version: invariant to ANY monotone GR mapping.
(ii) Geology control: for each reciprocal pair, check whether the two groups have
     DIFFERENT formation labels at the same TVT (the structural claim). Uses the
     typewell 'Geology' column.
"""
import pandas as pd, numpy as np, pickle
from scipy.stats import spearmanr

m = pd.read_csv('EXP/exp112/master.csv')
with open('EXP/exp114/profiles.pkl','rb') as f:
    well_prof, grp_prof = pickle.load(f)
members = {g: m[m['grp']==g]['case'].tolist() for g in m['grp'].unique()}
RECIP = [(1,7),(3,13),(13,16),(9,26),(3,6),(11,14),(0,30),(15,40),(28,36),(14,37)]

def snap(x): return np.round(np.asarray(x)*2)/2
TW={}
GEO={}
for c in m['case']:
    df=pd.read_csv(f'input/train/{c}__typewell.csv')
    df['b']=snap(df['TVT'].values)
    TW[c]=df[['b','GR']].dropna()
    GEO[c]=df[['b','Geology']].dropna()

def build_grp(g, excl=None, affine=None):
    parts=[TW[c] for c in members[g] if c!=excl]
    allr=pd.concat(parts)
    gr=allr.groupby('b')['GR'].mean()
    if affine is not None:
        a,b=affine; gr = a*gr + b
    return gr.index.values, gr.values

def best_corr(wt,wg,gt,gg,method='pearson',max_lag=30.0,minov=100):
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
                r = np.corrcoef(xs,ys)[0,1] if method=='pearson' else spearmanr(xs,ys).correlation
                if r>best: best=r
    return best

# ---- (i) invariance test: pearson vs pearson-with-affine vs spearman ----
rng=np.random.default_rng(0)
PAIRS=[]
for a,b in RECIP: PAIRS+=[(a,b),(b,a)]
rows=[]
# affine per group (random a>0, b)
aff={g:(float(rng.uniform(0.3,3.0)), float(rng.uniform(-50,50))) for g in members}
for sg,pg in PAIRS:
    for c in members[sg]:
        if c not in well_prof: continue
        wt,wg=well_prof[c]
        st,sg_p=build_grp(sg,excl=c); pt,pg_p=build_grp(pg,excl=c)
        st2,sg2=build_grp(sg,excl=c,affine=aff[sg]); pt2,pg2=build_grp(pg,excl=c,affine=aff[pg])
        rs=best_corr(wt,wg,st,sg_p); rp=best_corr(wt,wg,pt,pg_p)
        rs_a=best_corr(wt,wg,st2,sg2); rp_a=best_corr(wt,wg,pt2,pg2)
        rs_sp=best_corr(wt,wg,st,sg_p,method='spearman'); rp_sp=best_corr(wt,wg,pt,pg_p,method='spearman')
        rows.append(dict(case=c,sg=sg,pg=pg,
            gap_pearson=rs-rp, gap_affine=rs_a-rp_a, gap_spear=rs_sp-rp_sp,
            rs=rs,rp=rp))
R=pd.DataFrame(rows).dropna()
print("=== (i) SCALE/OFFSET INVARIANCE ===")
print(f"median gap pearson       = {R['gap_pearson'].median():.4f}")
print(f"median gap pearson+affine = {R['gap_affine'].median():.4f}  (should equal pearson)")
print(f"median gap SPEARMAN(rank) = {R['gap_spear'].median():.4f}  (monotone-invariant)")
print(f"max |pearson - affine| over wells = {(R['gap_pearson']-R['gap_affine']).abs().max():.2e}")
print(f"frac self>part pearson  = {(R['rs']>R['rp']).mean():.3f}")

# ---- (ii) Geology control: do reciprocal groups differ in formation at same TVT? ----
print("\n=== (ii) GEOLOGY at same TVT for reciprocal pairs ===")
def grp_geology(g):
    # majority formation per snapped TVT bin across members
    parts=[GEO[c] for c in members[g] if len(GEO[c])>0]
    if not parts: return {}
    allr=pd.concat(parts)
    out={}
    for b,sub in allr.groupby('b'):
        out[b]=sub['Geology'].mode().iloc[0]
    return out
for a,bp in RECIP:
    ga=grp_geology(a); gb=grp_geology(bp)
    shared=sorted(set(ga)&set(gb))
    if not shared:
        print(f" pair ({a},{bp}): no shared labeled TVT"); continue
    diff=sum(1 for t in shared if ga[t]!=gb[t])
    print(f" pair ({a},{bp}): shared labeled TVT={len(shared)}, differ formation={diff} ({100*diff/len(shared):.0f}%)")
    # show the label sets
    sa=set(ga[t] for t in shared); sb=set(gb[t] for t in shared)
    print(f"     grp{a} labels={sorted(sa)}")
    print(f"     grp{bp} labels={sorted(sb)}")
