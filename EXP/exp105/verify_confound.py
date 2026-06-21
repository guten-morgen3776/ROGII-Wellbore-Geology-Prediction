"""
Adversarial verification of CLAIM:
 "Most intrinsic difficulty is irreducible leak-free: oracle rmse_flat predicts
  rmse_fin far better than any leak-free model, and leak-free recovery of rmse_flat
  runs almost entirely through max_absdrift_pred."

Skeptic stance + CONFOUND lens. Independent implementation:
 - different CV (GroupKFold + repeated shuffled-group KFold, multiple seeds)
 - oracle rmse_flat -> rmse_fin (OOS) vs leak-free GBR -> rmse_fin
 - leak-free -> rmse_flat (OOS); is it ALL max_absdrift_pred? (single-feat vs drop-feat)
 - CONFOUND (i): is max_absdrift_pred a distance/extrap proxy? partial spearman
        of max_absdrift_pred~rmse_flat controlling for frac_extrap/h/dist.
 - CONFOUND (iii): drop top groups; is oracle edge or recovery driven by a few groups?
 - leakage check: confirm max_absdrift_pred is genuinely leak-free (UK-PREDICTED).
"""
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from scipy.stats import spearmanr, pearsonr, rankdata

w = pd.read_pickle("EXP/exp105/exp105_well.pkl")
w["gain"] = w["rmse_fin"] - w["rmse_flat"]

LEAK = ["knerr_min","knerr_wmean","knerr_spread","knerr_nforms",
        "frac_extrap","mean_h","max_h","p90_h","h_start","h_end","md_cross0",
        "dip_pred","max_absdrift_pred","mean_drift_pred",
        "nbR","align","nbdist_mean","nb_maxgap_deg","nb_area_log","nb_spread","reach_ratio",
        "n_eval","md_len","well_len","n_known","md_known_len","anchor_tvt","z_range_eval",
        "gr_tw_rmse_known","gr_tw_corr_known","gr_tw_cov","group_size"]
X = w[LEAK].astype(float).values
groups = w["tw_group"].values
fin = w["rmse_fin"].values.astype(float)
flat = w["rmse_flat"].values.astype(float)

def gbr():
    return GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.03,
                                     subsample=0.8, random_state=0)

def grouped_folds(seed):
    # shuffle group order then GroupKFold-like: assign whole groups to 5 folds
    gids = np.unique(groups)
    rs = np.random.RandomState(seed); rs.shuffle(gids)
    fold_of = {}
    for i,g in enumerate(gids): fold_of[g] = i % 5
    fa = np.array([fold_of[g] for g in groups])
    return [(np.where(fa!=k)[0], np.where(fa==k)[0]) for k in range(5)]

def oos_pred_X(Xmat, y, folds):
    pred = np.full(len(y), np.nan)
    for tr,te in folds:
        m=gbr(); m.fit(Xmat[tr], y[tr]); pred[te]=m.predict(Xmat[te])
    return pred

def oos_pred_linear(xvec, y, folds):
    pred=np.full(len(y),np.nan)
    for tr,te in folds:
        a,b=np.polyfit(xvec[tr], y[tr],1); pred[te]=a*xvec[te]+b
    return pred

print("="*72)
print("PART A: reproduce headline numbers across multiple grouped CV seeds")
print("="*72)
seeds=[0,1,2,3,4]
for label in ["fin_oracle_flat","fin_leakfree","flat_leakfree"]:
    r2s=[]
    for s in seeds:
        f=grouped_folds(s)
        if label=="fin_oracle_flat":
            p=oos_pred_linear(flat, fin, f); r2s.append(r2_score(fin,p))
        elif label=="fin_leakfree":
            p=oos_pred_X(X, fin, f); r2s.append(r2_score(fin,p))
        else:
            p=oos_pred_X(X, flat, f); r2s.append(r2_score(flat,p))
    print(f"  {label:18s} OOS R2 = {np.mean(r2s):+.4f}  (per-seed {[f'{x:+.3f}' for x in r2s]})")

# default GroupKFold(5) for headline (matches analyst harness)
gkf=GroupKFold(5); fkf=list(gkf.split(X,groups=groups))
p_orac=oos_pred_linear(flat,fin,fkf); r2_orac=r2_score(fin,p_orac)
p_lf=oos_pred_X(X,fin,fkf); r2_lf=r2_score(fin,p_lf)
p_flat=oos_pred_X(X,flat,fkf); r2_flatrec=r2_score(flat,p_flat)
print(f"\n  [GroupKFold default] oracle->fin={r2_orac:+.4f}  leakfree->fin={r2_lf:+.4f}  leakfree->flat={r2_flatrec:+.4f}")
print(f"  analyst said: 0.435 / 0.156 / 0.412")

print("\n"+"="*72)
print("PART B: is recovery of rmse_flat 'almost entirely' max_absdrift_pred?")
print("="*72)
# single-feature OOS recovery of flat, and drop-that-feature
key="max_absdrift_pred"; kj=LEAK.index(key)
p_single=oos_pred_X(X[:,[kj]], flat, fkf); r2_single=r2_score(flat,p_single)
Xdrop=np.delete(X, kj, axis=1); p_drop=oos_pred_X(Xdrop, flat, fkf); r2_drop=r2_score(flat,p_drop)
print(f"  full leakfree -> flat OOS R2          = {r2_flatrec:+.4f}")
print(f"  max_absdrift_pred ALONE -> flat OOS R2= {r2_single:+.4f}")
print(f"  DROP max_absdrift_pred -> flat OOS R2 = {r2_drop:+.4f}  (loss {r2_flatrec-r2_drop:+.4f})")
print(f"  Spearman(max_absdrift_pred, rmse_flat)= {spearmanr(w[key],flat).correlation:+.4f}")
# also top spearman features
print("  top-6 |spearman| leak-free vs rmse_flat:")
sp=[(c, spearmanr(w[c],flat).correlation) for c in LEAK]
for c,v in sorted(sp,key=lambda t:-abs(t[1]))[:6]:
    print(f"    {c:20s} {v:+.4f}")

print("\n"+"="*72)
print("PART C: CONFOUND (i) -- is max_absdrift_pred a distance/extrapolation proxy?")
print("="*72)
def pspear(a,b,c):
    # partial spearman of a,b controlling c
    ra,rb,rc=rankdata(a),rankdata(b),rankdata(c)
    ra=ra-pearsonr(ra,rc)[0]*(np.std(ra)/np.std(rc))*(rc-rc.mean()) # crude; use residualization
    # proper residualization on ranks
    rc1=np.c_[np.ones(len(rc)),rankdata(c)]
    bA=np.linalg.lstsq(rc1,rankdata(a),rcond=None)[0]; resA=rankdata(a)-rc1@bA
    bB=np.linalg.lstsq(rc1,rankdata(b),rcond=None)[0]; resB=rankdata(b)-rc1@bB
    return pearsonr(resA,resB)[0]
mad=w["max_absdrift_pred"].values.astype(float)
for ctrl in ["frac_extrap","mean_h","max_h","p90_h","nbdist_mean","reach_ratio","md_len","n_eval"]:
    raw=spearmanr(mad,flat).correlation
    par=pspear(mad,flat,w[ctrl].values.astype(float))
    print(f"  spearman(mad,flat)={raw:+.3f}  | control {ctrl:14s} -> partial={par:+.3f}")
# correlation of mad with the distance/extrap family
print("\n  max_absdrift_pred vs distance/extrap features (spearman):")
for c in ["frac_extrap","mean_h","max_h","p90_h","nbdist_mean","reach_ratio","md_len"]:
    print(f"    {c:14s} {spearmanr(mad,w[c]).correlation:+.3f}")

print("\n"+"="*72)
print("PART D: CONFOUND (iii) -- drop top groups; few-group artifact?")
print("="*72)
# rank groups by total SSE contribution to rmse_fin^2*n_eval; drop top-k groups, recompute oracle edge
g_sse = w.groupby("tw_group").apply(lambda d:(d["rmse_fin"]**2*d["n_eval"]).sum())
top_groups = g_sse.sort_values(ascending=False).index.tolist()
for k in [0,1,3,5]:
    drop=set(top_groups[:k]); keep=~w["tw_group"].isin(drop)
    idx=np.where(keep.values)[0]
    sub_groups=groups[idx]; sub_X=X[idx]; sub_fin=fin[idx]; sub_flat=flat[idx]
    gkf2=GroupKFold(5); f2=list(gkf2.split(sub_X,groups=sub_groups))
    def oosX(Xm,y):
        pr=np.full(len(y),np.nan)
        for tr,te in f2:
            m=gbr();m.fit(Xm[tr],y[tr]);pr[te]=m.predict(Xm[te])
        return pr
    def oosL(xv,y):
        pr=np.full(len(y),np.nan)
        for tr,te in f2:
            a,b=np.polyfit(xv[tr],y[tr],1);pr[te]=a*xv[te]+b
        return pr
    ro=r2_score(sub_fin,oosL(sub_flat,sub_fin))
    rl=r2_score(sub_fin,oosX(sub_X,sub_fin))
    rf=r2_score(sub_flat,oosX(sub_X,sub_flat))
    print(f"  drop top-{k} groups (n={len(idx)}): oracle->fin={ro:+.3f}  leakfree->fin={rl:+.3f}  leakfree->flat={rf:+.3f}  edge(orac-lf)={ro-rl:+.3f}")

print("\n"+"="*72)
print("PART E: leakage check -- is max_absdrift_pred genuinely leak-free?")
print("="*72)
# It is UK's PREDICTED drift (no eval truth). Sanity: how related to ORACLE drift_frac / err_trend?
for o in ["drift_frac","err_trend","err_bias","scatter_frac","level_frac"]:
    print(f"  spearman(max_absdrift_pred, {o:11s}) = {spearmanr(mad,w[o]).correlation:+.3f}")
print("  (these are diagnostic only; max_absdrift_pred uses NO eval TVT by construction)")
print("\nDONE")
