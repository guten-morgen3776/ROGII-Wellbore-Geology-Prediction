"""Deeper leak/robustness probes for the tamed-dense gain."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
CAP, BLEND_L = 100.0, 40000.0

z = np.load(ROOT / "EXP/exp034/exp034_components.npz", allow_pickle=True)
sel = z["sel_delta"].astype(np.float64); uk = z["uk_delta"].astype(np.float64)
d = pd.read_parquet(ROOT / "EXP/exp038/method_preds.parquet")
y = d["target"].to_numpy(np.float64); well = d["well"].to_numpy().astype(str)
dd = d["m__tvt_dense50_d"].to_numpy(np.float64)
dense_rmse = d["dense_rmse"].to_numpy(np.float64); dxy = d["dxy"].to_numpy(np.float64)
damp = np.clip(1.0-(dense_rmse-3.0)/20.0,0.2,1.0); blend=np.exp(-dxy/BLEND_L)
tamed = damp*blend*np.clip(dd,-CAP,CAP)

gdf = pd.read_csv(ROOT/"EDA/typewell_groups.csv").drop_duplicates("case")
grp = pd.Series(well).map(gdf.set_index("case")["typewell_group"]).fillna(-1).to_numpy()

def pooled(p): return float(np.sqrt(np.mean((np.asarray(p,np.float64)-y)**2)))
Xb=np.c_[sel,uk]; Xt=np.c_[sel,uk,tamed]

def gcv(X, mask=None):
    if mask is None: mask=np.ones(len(y),bool)
    yy=y[mask]; Xm=X[mask]; gm=grp[mask]
    oof=np.zeros_like(yy)
    for tr,va in GroupKFold(n_splits=5).split(Xm,yy,groups=gm):
        coef,*_=np.linalg.lstsq(Xm[tr],yy[tr],rcond=None); oof[va]=Xm[va]@coef
    return float(np.sqrt(np.mean((oof-yy)**2)))

# ---- jackknife: drop one group at a time, re-measure gain
print("="*70); print("JACKKNIFE: drop one typewell_group, recompute 5-fold gain"); print("="*70)
groups = sorted(pd.unique(grp[grp!=-1]))
full_gain = gcv(Xt)-gcv(Xb)
print(f"  full gain = {full_gain:+.4f}")
jk=[]
for gid in groups:
    m = grp!=gid
    g = gcv(Xt,m)-gcv(Xb,m)
    jk.append((gid, int((grp==gid).sum()), g))
jk=pd.DataFrame(jk,columns=["grp","n","gain"]).sort_values("gain")
print("  gains when dropping each group (most-attenuating drop first = group was most helpful):")
print(jk.head(5).to_string(index=False))
print("  (drops that make gain MORE negative = group was hurting):")
print(jk.tail(5).to_string(index=False))
print(f"  jackknife gain: min={jk.gain.min():+.4f} max={jk.gain.max():+.4f} "
      f"mean={jk.gain.mean():+.4f} std={jk.gain.std():.4f}")
print(f"  #drops where gain flips POSITIVE (no longer helps): {(jk.gain>0).sum()} / {len(jk)}")

# ---- worst case: drop the single most-helped group (33) AND its big contributors
print("\n  Drop the most-influential group (33) -> gain:",
      f"{gcv(Xt, grp!=33)-gcv(Xb, grp!=33):+.4f}")
print("  Drop groups {33,22} -> gain:",
      f"{gcv(Xt, ~np.isin(grp,[33,22]))-gcv(Xb, ~np.isin(grp,[33,22])):+.4f}")

# ---- per-fold gain breakdown for default split (is the gain spread or 1 fold?)
print("\n" + "="*70); print("PER-FOLD gain (default 5-fold GroupKFold)"); print("="*70)
gkf=list(GroupKFold(n_splits=5).split(Xb,y,groups=grp))
def oof_pred(X):
    oof=np.zeros_like(y)
    for tr,va in gkf:
        coef,*_=np.linalg.lstsq(X[tr],y[tr],rcond=None); oof[va]=X[va]@coef
    return oof
ob=oof_pred(Xb); ot=oof_pred(Xt)
for i,(tr,va) in enumerate(gkf):
    rb=np.sqrt(np.mean((ob[va]-y[va])**2)); rt=np.sqrt(np.mean((ot[va]-y[va])**2))
    print(f"  fold{i}: n={len(va):>7} base={rb:.4f} tamed={rt:.4f} gain={rt-rb:+.4f}")

# ---- bootstrap CI over wells (resample wells, pooled OOF residuals fixed from default CV)
print("\n" + "="*70); print("BOOTSTRAP over wells of the OOF-residual pooled-RMSE gain"); print("="*70)
wells_u = pd.unique(well)
# precompute per-well sse for base & tamed from default OOF
dfw = pd.DataFrame({"well":well,"se_b":(ob-y)**2,"se_t":(ot-y)**2})
per = dfw.groupby("well").agg(n=("se_b","size"),sse_b=("se_b","sum"),sse_t=("se_t","sum"))
rng=np.random.default_rng(0); boots=[]
for _ in range(2000):
    samp = per.sample(n=len(per), replace=True, random_state=rng.integers(1<<31))
    rb=np.sqrt(samp.sse_b.sum()/samp.n.sum()); rt=np.sqrt(samp.sse_t.sum()/samp.n.sum())
    boots.append(rt-rb)
boots=np.array(boots)
print(f"  point gain={ot.std()*0+ (np.sqrt(per.sse_t.sum()/per.n.sum())-np.sqrt(per.sse_b.sum()/per.n.sum())):+.4f}")
print(f"  bootstrap mean={boots.mean():+.4f}  2.5%={np.percentile(boots,2.5):+.4f}  "
      f"97.5%={np.percentile(boots,97.5):+.4f}")
print(f"  P(gain>=0 i.e. NO improvement) = {(boots>=0).mean():.3%}")

# ---- block bootstrap over GROUPS (more honest given typewell dedup)
print("\n  Block-bootstrap over typewell_groups:")
dfg = dfw.copy(); dfg["grp"]=grp
perg = dfg[dfg.grp!=-1].groupby("grp").agg(n=("se_b","size"),sse_b=("se_b","sum"),sse_t=("se_t","sum"))
bg=[]
for _ in range(5000):
    s=perg.sample(n=len(perg),replace=True,random_state=rng.integers(1<<31))
    bg.append(np.sqrt(s.sse_t.sum()/s.n.sum())-np.sqrt(s.sse_b.sum()/s.n.sum()))
bg=np.array(bg)
print(f"  group-block bootstrap mean={bg.mean():+.4f}  2.5%={np.percentile(bg,2.5):+.4f}  "
      f"97.5%={np.percentile(bg,97.5):+.4f}")
print(f"  P(gain>=0) = {(bg>=0).mean():.3%}")
