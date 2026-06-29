"""
exp152 leak audit — re-derive the U2Net (exp144) ⊕ stack (exp119) blend with a CLEAN
(CONSIST-only gate) stack arm, and quantify the optimism in the published 7.977.

The published blend uses harness D["proj_aug"] = 8.1512 which is the full-FEATS-gate
(surface-leaked) stack arm. The deployed/clean CONSIST-only gate gives proj ~8.236 (base UK).
Here we reconstruct the clean CONSIST-only stack OOF directly from exp041 combiner machinery
(exactly remeasure_cleancv.py recipe), then blend with the exp144 U2Net OOF and report the
leak-corrected honest CV at the *same* in-sample-best and nested-CV protocols the headline used.
"""
import os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp041"))
sys.path.insert(0, os.path.join(ROOT, "EXP/exp094"))
sys.path.insert(0, os.path.join(ROOT, "EXP/exp152"))
import combiner as C, postproc as PP
import harness as H

CONSIST = ["sel_mean","uk_mean","sel_absmean","uk_absmean","sel_std","uk_std","seedstd_mean",
           "seedstd_max","seedstd_p90","disagree_rms","sel_uk_corr","sel_minus_uk_mean"]
GBDT = dict(max_depth=3,max_leaf_nodes=15,learning_rate=0.05,max_iter=250,
            l2_regularization=1.0,min_samples_leaf=25,random_state=0)

def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

# ---- load exp119 bundle (same arrays as remeasure_cleancv.py) ----
b = np.load(os.path.join(ROOT,"EXP/exp093/analysis_bundle.npz"), allow_pickle=True)
well = b["well"].astype(str); tgt = b["target"].astype(np.float64)
sel = b["sel"].astype(np.float64); uk = b["uk"].astype(np.float64)
sub75 = b["sub75"].astype(np.float64)
ss = np.load(os.path.join(ROOT,"EXP/exp034/exp034_components.npz"), allow_pickle=True)["sel_seed_std"].astype(np.float64)
pdf = pq.read_table(os.path.join(ROOT,"EXP/exp059/sub1_features.parquet"), columns=["well","md_since","dz"]).to_pandas()
md = pdf["md_since"].to_numpy(np.float64); dz = pdf["dz"].to_numpy(np.float64)

def pooled(d): return float(np.sqrt(np.mean((d-tgt)**2)))

# ---- build per-well gate features (CONSIST only) + oracle a/b + folds ----
df = pd.DataFrame({"well":well,"s":sel,"u":uk,"t":tgt,"ss":ss})
df["s2"]=df.s**2; df["u2"]=df.u**2; df["su"]=df.s*df.u; df["st"]=df.s*df.t; df["ut"]=df.u*df.t; df["t2"]=df.t**2
g = df.groupby("well", sort=False)
st = g.agg(Sss=("s2","sum"),Suu=("u2","sum"),Ssu=("su","sum"),Sst=("st","sum"),Sut=("ut","sum"),Stt=("t2","sum"),
          n=("t","size"),sel_mean=("s","mean"),uk_mean=("u","mean"),sel_absmean=("s",lambda x:np.mean(np.abs(x))),
          uk_absmean=("u",lambda x:np.mean(np.abs(x))),sel_std=("s","std"),uk_std=("u","std"),
          seedstd_mean=("ss","mean"),seedstd_max=("ss","max"),seedstd_p90=("ss",lambda x:np.percentile(x,90))).reset_index()
st["disagree_rms"]=np.sqrt(np.maximum((st.Sss-2*st.Ssu+st.Suu)/st.n,0))
cov=st.Ssu/st.n-st.sel_mean*st.uk_mean
st["sel_uk_corr"]=cov/(st.sel_std*st.uk_std+1e-9); st["sel_minus_uk_mean"]=st.sel_mean-st.uk_mean
grp=pd.read_csv(C.GRP)[["wid","typewell_group"]]
st=st.merge(grp,left_on="well",right_on="wid",how="left")
gmap=dict(zip(st.well, st.typewell_group.fillna(-1).astype(int)))
for c in CONSIST: st[c]=pd.to_numeric(st[c],errors="coerce")
st[CONSIST]=st[CONSIST].fillna(st[CONSIST].median())
ab=np.array([C.oracle_ab(st.iloc[i]) for i in range(len(st))]); st["a_star"]=ab[:,0]; st["b_star"]=ab[:,1]
fmap=C.make_folds(st,gmap,"tw")

def d41_consist():
    X=st[CONSIST].values; folds=np.array([fmap[w] for w in st.well])
    a_pred=np.zeros(len(st)); b_pred=np.zeros(len(st))
    for f in range(5):
        tr=folds!=f; te=folds==f; ga,gb=C.global_ab(st[tr]); wts=st.n.values[tr]
        ma=HistGradientBoostingRegressor(**GBDT).fit(X[tr],st.a_star.values[tr],sample_weight=wts)
        mb=HistGradientBoostingRegressor(**GBDT).fit(X[tr],st.b_star.values[tr],sample_weight=wts)
        a_pred[te]=ga+0.5*(ma.predict(X[te])-ga); b_pred[te]=gb+0.5*(mb.predict(X[te])-gb)
    aw=dict(zip(st.well,a_pred)); bw=dict(zip(st.well,b_pred))
    apt=np.array([aw[w] for w in well]); bpt=np.array([bw[w] for w in well])
    return apt*sel+bpt*uk

log("reconstructing CONSIST-only (clean) gate d41 ...")
d41c = d41_consist()
e075c = 0.85*d41c + 0.15*sub75
projc = PP.projection(e075c, well, md, dz, deg=4, raw_w=0.45)
log(f"  clean d41={pooled(d41c):.4f} (expect 8.3962)  e075={pooled(e075c):.4f}  proj={pooled(projc):.4f} (expect 8.2360)")

# ---- align clean stack to harness order & build U2Net arm ----
D = H.load()
assert np.all(well == D["well"]), "align fail"
t = D["target"]; wellH = D["well"]; group = D["group"]
u2 = D["u2net_ks"]
stack_leak = D["proj_aug"]      # published leaked stack (8.1512)
stack_clean = projc             # clean CONSIST-only base-UK stack (8.2360)

def r(p): return H.rmse(p, t)
log(f"\narms:  u2net={r(u2):.4f}  stack_leak(proj_aug)={r(stack_leak):.4f}  stack_clean(proj CONSIST)={r(stack_clean):.4f}")

def insample_blend(stack):
    ws=np.linspace(0,1,101); es=[r(w*stack+(1-w)*u2) for w in ws]
    i=int(np.argmin(es)); return ws[i], es[i]

def nested_blend(stack, seeds=(0,1,2)):
    outs=[]
    for seed in seeds:
        folds=H.well_folds(wellH,group,5,seed); pred=np.zeros_like(t)
        for k in range(5):
            tr=folds!=k; te=folds==k
            wl=np.linspace(0,1,101); el=[np.mean((w*stack[tr]+(1-w)*u2[tr]-t[tr])**2) for w in wl]
            wk=wl[int(np.argmin(el))]; pred[te]=wk*stack[te]+(1-wk)*u2[te]
        outs.append(r(pred))
    return outs

log("\n=== headline blend re-derived ===")
for name, stack in [("LEAKED stack (published)", stack_leak), ("CLEAN stack (CONSIST)", stack_clean)]:
    w,e=insample_blend(stack); nc=nested_blend(stack)
    log(f"  {name:26s}: in-sample w={w:.2f} RMSE={e:.4f} | nested-CV={[round(x,4) for x in nc]}")

# corr between arms
log(f"\nresid corr stack_leak vs u2net = {np.corrcoef(stack_leak-t, u2-t)[0,1]:.4f}")
log(f"resid corr stack_clean vs u2net = {np.corrcoef(stack_clean-t, u2-t)[0,1]:.4f}")
