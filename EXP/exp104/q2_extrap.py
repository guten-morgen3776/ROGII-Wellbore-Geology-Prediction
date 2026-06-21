import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

np.set_printoptions(suppress=True)
OUT = "EXP/exp104"

P = np.load(f"{OUT}/exp104_point.npz", allow_pickle=True)
h = P["h"]; eucl = P["eucl"]; md = P["md_from_ps"]
err_raw = P["err_raw"]; err_fin = P["err_fin"]; err_flat = P["err_flat"]
drift_raw = P["drift_raw"]; drift_fin = P["drift_fin"]; drift_true = P["drift_true"]
wid = P["wid"]
W = pd.read_pickle(f"{OUT}/exp104_well.pkl")

def rmse(x): return float(np.sqrt(np.mean(x**2)))
def pct(x, q): return float(np.percentile(x, q))

# ---------- restrict to extrapolation points ----------
ex = h > 0
n_all = len(h); n_ex = int(ex.sum())
print("="*70)
print(f"TOTAL eval points={n_all:,}  extrapolation(h>0)={n_ex:,} ({100*n_ex/n_all:.1f}%)")
print(f"pooled RMSE ALL: flat={rmse(err_flat):.3f} raw={rmse(err_raw):.3f} fin={rmse(err_fin):.3f}")
print(f"pooled RMSE EXTRAP: flat={rmse(err_flat[ex]):.3f} raw={rmse(err_raw[ex]):.3f} fin={rmse(err_fin[ex]):.3f}")

# attach per-well feats to points
wf = W[["frac_extrap","rmse_fin","dip_pred","dip_true","nbR","align","knerr_min"]].copy()
wf["absdip"] = wf["dip_pred"].abs()
# map
idx = pd.Index(W.index)
pos = idx.get_indexer(wid)  # position of each point's well
absdip_p = wf["absdip"].values[pos][ex]
nbR_p = wf["nbR"].values[pos][ex]
align_p = wf["align"].values[pos][ex]
knerr_p = wf["knerr_min"].values[pos][ex]

# ============ Q1: is all extrapolation bad? =============
ae = np.abs(err_fin[ex])
print("\n"+"="*70)
print("Q1  |err_fin| distribution over EXTRAP points (ft)")
for q in [25,50,75,90,95,99]:
    print(f"  p{q:02d} = {pct(ae,q):6.2f}")
print(f"  mean(MAE)={ae.mean():.3f}")
for thr in [3,5,10]:
    print(f"  frac |err_fin|<{thr}ft = {100*np.mean(ae<thr):.1f}%")
print(f"  frac |err_fin|>20ft (catastrophic) = {100*np.mean(ae>20):.1f}%")
# baseline flat on same extrap points
af = np.abs(err_flat[ex])
print(f"  [flat] frac<5ft={100*np.mean(af<5):.1f}%  mean MAE={af.mean():.3f}")

# ============ Q2: which leak-free predictors separate good/bad =====
print("\n"+"="*70)
print("Q2  point-level predictors among EXTRAP points")
good = ae < 5  # label
feats = {
    "h(extrap dist)": h[ex],
    "eucl": eucl[ex],
    "md_from_ps": md[ex],
    "|dip_pred|": absdip_p,
    "nbR": nbR_p,
    "align": align_p,
    "knerr_min": knerr_p,
}
print(f"  base rate good(|err|<5)={100*good.mean():.1f}%  (n={n_ex:,})")
# correlation of each feature with |err_fin| and with good label; AUC-style separation
from numpy import corrcoef
rank = []
for name, fv in feats.items():
    m = np.isfinite(fv)
    c_mae = corrcoef(fv[m], ae[m])[0,1]
    # mann-whitney-ish: mean feature in good vs bad
    g = fv[good & m]; b = fv[(~good) & m]
    # separation = standardized mean diff (signed); good minus bad
    sd = np.std(fv[m]) + 1e-9
    smd = (g.mean()-b.mean())/sd
    rank.append((name, c_mae, smd, g.mean(), b.mean()))
rank.sort(key=lambda r: -abs(r[1]))
print("  feature              corr(|err|)  stdMeanDiff(good-bad)   mean_good  mean_bad")
for name,c,smd,gm,bm in rank:
    print(f"  {name:18s}  {c:+8.3f}     {smd:+8.3f}            {gm:9.3f} {bm:9.3f}")

# binned MAE contrasts (the quantified ones requested)
def contrast(fv, label):
    m=np.isfinite(fv)
    lo=np.percentile(fv[m],25); hi=np.percentile(fv[m],75)
    mae_lo=np.abs(err_fin[ex][m & (fv<=lo)]).mean()
    mae_hi=np.abs(err_fin[ex][m & (fv>=hi)]).mean()
    print(f"  {label}: MAE low(<=p25={lo:.3g})={mae_lo:.2f}  high(>=p75={hi:.3g})={mae_hi:.2f}")
print("  -- binned contrasts --")
contrast(absdip_p, "|dip_pred|")
contrast(h[ex], "h")
contrast(knerr_p, "knerr_min")
# align hard bins
mae_toward = np.abs(err_fin[ex][align_p>0.5]).mean()
mae_away   = np.abs(err_fin[ex][align_p<-0.5]).mean()
g_toward = 100*np.mean(ae[align_p>0.5]<5); g_away=100*np.mean(ae[align_p<-0.5]<5)
print(f"  align>0.5 (toward nbrs): MAE={mae_toward:.2f} good%={g_toward:.1f}  | align<-0.5 (away): MAE={mae_away:.2f} good%={g_away:.1f}")
# nbR hard bins (one-sidedness)
mae_surr=np.abs(err_fin[ex][nbR_p<0.3]).mean(); mae_one=np.abs(err_fin[ex][nbR_p>0.7]).mean()
print(f"  nbR<0.3 (surrounded): MAE={mae_surr:.2f}  | nbR>0.7 (one-sided): MAE={mae_one:.2f}")

# ============ Q3: simple leak-free model ============
print("\n"+"="*70)
print("Q3  models for the conditions of good extrapolation")
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, r2_score

# point-level: predict good with leak-free feats, grouped by well
Xp = np.column_stack([h[ex], eucl[ex], md[ex], absdip_p, nbR_p, align_p, knerr_p])
fnames = ["h","eucl","md_from_ps","|dip_pred|","nbR","align","knerr_min"]
mfin = np.all(np.isfinite(Xp),axis=1)
Xp=Xp[mfin]; yp=good[mfin].astype(int); grp=wid[ex][mfin]
# subsample for speed but keep groups
gkf=GroupKFold(n_splits=5)
dt=DecisionTreeClassifier(max_depth=4, min_samples_leaf=2000, random_state=0)
oof=cross_val_predict(dt, Xp, yp, cv=gkf, groups=grp, method="predict_proba")[:,1]
auc=roc_auc_score(yp,oof)
dt.fit(Xp,yp)
print(f"  point-level GOOD classifier (depth4 tree, 5fold GroupKF by well): AUC={auc:.3f}")
imp=sorted(zip(fnames,dt.feature_importances_),key=lambda x:-x[1])
print("  importances:", ", ".join(f"{n}={v:.2f}" for n,v in imp))

# per-well regression of rmse_fin among extrap-heavy wells
EW = W[W["frac_extrap"]>0.3].copy()
EW["absdip"]=EW["dip_pred"].abs()
Xw_cols=["frac_extrap","mean_h","p90_h","max_h","absdip","nbR","align","knerr_min","knerr_wmean"]
Xw=EW[Xw_cols].values; yw=EW["rmse_fin"].values
mw=np.all(np.isfinite(Xw),axis=1); Xw=Xw[mw]; yw=yw[mw]
print(f"  extrap-heavy wells (frac_extrap>0.3): n={len(yw)}  rmse_fin med={np.median(yw):.2f} mean={yw.mean():.2f}")
rt=DecisionTreeRegressor(max_depth=3,min_samples_leaf=15,random_state=0)
from sklearn.model_selection import KFold, cross_val_predict as cvp
kf=KFold(5,shuffle=True,random_state=0)
oofw=cvp(rt,Xw,yw,cv=kf)
print(f"  per-well rmse_fin tree CV R2={r2_score(yw,oofw):.3f}")
rt.fit(Xw,yw)
impw=sorted(zip(Xw_cols,rt.feature_importances_),key=lambda x:-x[1])
print("  well-reg importances:", ", ".join(f"{n}={v:.2f}" for n,v in impw))
# also correlation of each well feat with rmse_fin
print("  per-well corr(feat, rmse_fin):")
for c in Xw_cols:
    cc=np.corrcoef(EW[c].values[mw], yw)[0,1]
    print(f"    {c:14s} {cc:+.3f}")

# ============ Q4: signed diagnosis ============
print("\n"+"="*70)
print("Q4  signed mechanism in EXTRAP region")
er=err_raw[ex]; dr=drift_raw[ex]; dt_=drift_true[ex]; hh=h[ex]
print(f"  corr(err_raw, drift_raw)   = {np.corrcoef(er,dr)[0,1]:+.3f}  (high+ => error caused by predicted drift = dip overshoot)")
print(f"  corr(|err_raw|, h)         = {np.corrcoef(np.abs(er),hh)[0,1]:+.3f}")
print(f"  corr(drift_raw, drift_true)= {np.corrcoef(dr,dt_)[0,1]:+.3f}  (does predicted dip match truth?)")
print(f"  mean drift_raw={dr.mean():+.2f} mean drift_true={dt_.mean():+.2f}  -> overshoot ratio={dr.mean()/(dt_.mean()+1e-9):.2f}")
print(f"  std drift_raw={dr.std():.2f} std drift_true={dt_.std():.2f}")
# overshoot specifically: |drift_raw|>|drift_true| and same sign
samesign=np.sign(dr)==np.sign(dt_)
overshoot=samesign & (np.abs(dr)>np.abs(dt_))
print(f"  frac predicted-drift overshoots truth (same sign,|raw|>|true|)={100*overshoot.mean():.1f}%")
print(f"  frac predicted-drift wrong sign vs truth={100*np.mean(~samesign):.1f}%")

# damp help or hurt by h band
print("  --- |err_raw| vs |err_fin| by h band (does damp help?) ---")
bands=[(0,200),(200,500),(500,1000),(1000,2000),(2000,1e9)]
band_lbl=[]; band_raw=[]; band_fin=[]; band_flat=[]
for a,b in bands:
    m=(hh>=a)&(hh<b)
    if m.sum()==0: continue
    mr=np.abs(er[m]).mean(); mf=np.abs(err_fin[ex][m]).mean(); mfl=np.abs(err_flat[ex][m]).mean()
    band_lbl.append(f"{a}-{b if b<1e9 else 'inf'}"); band_raw.append(mr); band_fin.append(mf); band_flat.append(mfl)
    helps="damp HELPS" if mf<mr else "damp HURTS"
    print(f"  h[{a:>5}-{str(int(b) if b<1e9 else 'inf'):>5}] n={m.sum():>8,} MAE raw={mr:6.2f} fin={mf:6.2f} flat={mfl:6.2f}  {helps}")

# bad-extrap subset signed
bad = ae>=10
print(f"  [BAD extrap |err_fin|>=10ft, n={bad.sum():,}] mean err_raw={er[bad].mean():+.2f} mean drift_raw={dr[bad].mean():+.2f} mean drift_true={dt_[bad].mean():+.2f}")
print(f"   corr(err_raw,drift_raw) in BAD={np.corrcoef(er[bad],dr[bad])[0,1]:+.3f}")

# ============================ FIGURE ============================
fig,axs=plt.subplots(2,3,figsize=(17,10))

# (a) hist of |err_fin| extrap
ax=axs[0,0]
ax.hist(np.clip(ae,0,40),bins=60,color="steelblue",alpha=.8)
ax.axvline(5,color="r",ls="--",label="5ft (good)")
ax.set_title(f"(a) |err_fin| 外挿点 (good<5ft={100*np.mean(ae<5):.0f}%)")
ax.set_xlabel("|err_fin| ft"); ax.set_ylabel("count"); ax.legend()

# (b) binned MAE vs |dip_pred|
ax=axs[0,1]
for fv,lab,col in [(absdip_p,"|dip_pred|","C0"),(knerr_p/ (np.nanmax(knerr_p)),"knerr_min(norm)","C1")]:
    pass
# decile MAE vs |dip_pred| and good%
q=np.linspace(0,100,11)
edges=np.percentile(absdip_p,q)
xc=[];m_mae=[];m_good=[]
for i in range(10):
    mm=(absdip_p>=edges[i])&(absdip_p<=edges[i+1])
    if mm.sum()==0: continue
    xc.append(absdip_p[mm].mean()); m_mae.append(ae[mm].mean()); m_good.append(100*np.mean(ae[mm]<5))
ax.plot(xc,m_mae,"o-",color="C3",label="MAE_fin")
ax.set_xlabel("|dip_pred| (ft/ft)"); ax.set_ylabel("MAE_fin ft",color="C3")
ax2=ax.twinx(); ax2.plot(xc,m_good,"s--",color="C2",label="good%"); ax2.set_ylabel("good%",color="C2")
ax.set_title("(b) |dip_pred| が good/bad を分離")

# (c) align bins
ax=axs[0,2]
abins=[(-1.01,-0.5),(-0.5,0),(0,0.5),(0.5,1.01)]
xl=[];mv=[];gv=[]
for a,b in abins:
    mm=(align_p>a)&(align_p<=b)
    if mm.sum()==0: continue
    xl.append(f"{a:.1f}~{b:.1f}"); mv.append(ae[mm].mean()); gv.append(100*np.mean(ae[mm]<5))
x=np.arange(len(xl))
ax.bar(x-0.2,mv,0.4,color="C3",label="MAE_fin")
ax.set_xticks(x); ax.set_xticklabels(xl); ax.set_ylabel("MAE_fin",color="C3")
ax2=ax.twinx(); ax2.bar(x+0.2,gv,0.4,color="C2",label="good%"); ax2.set_ylabel("good%",color="C2")
ax.set_title("(c) align(隣接井へ向かう=+)")

# (d) damp help/hurt by h band
ax=axs[1,0]
x=np.arange(len(band_lbl))
ax.plot(x,band_raw,"o-",label="raw")
ax.plot(x,band_fin,"s-",label="final(damped)")
ax.plot(x,band_flat,"^--",label="flat/persist")
ax.set_xticks(x); ax.set_xticklabels(band_lbl,rotation=30)
ax.set_xlabel("h band (ft)"); ax.set_ylabel("MAE ft"); ax.legend()
ax.set_title("(d) hバンド別 MAE: dampは遠方を救う")

# (e) err_raw vs drift_raw (dip overshoot)
ax=axs[1,1]
ss=np.random.RandomState(0).choice(len(er),min(40000,len(er)),replace=False)
ax.scatter(dr[ss],er[ss],s=2,alpha=.15,color="navy")
lim=np.percentile(np.abs(dr),99)
ax.plot([-lim,lim],[-lim,lim],"r--",label="y=x (pure overshoot)")
ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim)
ax.set_xlabel("drift_raw (予測した構造変化)"); ax.set_ylabel("err_raw (signed)")
ax.set_title(f"(e) overshoot: corr={np.corrcoef(er,dr)[0,1]:+.2f}"); ax.legend()

# (f) per-well rmse_fin vs absdip among extrap-heavy
ax=axs[1,2]
sc=ax.scatter(EW["absdip"].values[mw], yw, c=EW["frac_extrap"].values[mw],
              cmap="viridis", s=25)
ax.set_xlabel("|dip_pred| (well)"); ax.set_ylabel("rmse_fin (well)")
ax.set_title(f"(f) 外挿主体井 n={len(yw)} (色=frac_extrap)")
plt.colorbar(sc,ax=ax,label="frac_extrap")

plt.tight_layout()
plt.savefig(f"{OUT}/q2_extrap.png",dpi=110)
print("\nsaved figure ->",f"{OUT}/q2_extrap.png")
