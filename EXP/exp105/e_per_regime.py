import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

np.random.seed(0)
w = pd.read_pickle('EXP/exp105/exp105_well.pkl')

LEAKFREE = ['knerr_min','knerr_wmean','knerr_spread','knerr_nforms','frac_extrap',
 'mean_h','max_h','p90_h','h_start','h_end','md_cross0','dip_pred','max_absdrift_pred',
 'mean_drift_pred','nbR','align','nbdist_mean','nb_maxgap_deg','nb_area_log','nb_spread',
 'reach_ratio','n_eval','md_len','well_len','n_known','md_known_len','anchor_tvt',
 'z_range_eval','gr_tw_rmse_known','gr_tw_corr_known','gr_tw_cov','group_size']
# derived absolute dip
w['absdip'] = w['dip_pred'].abs()
TARGET = 'rmse_fin'
groups_all = w['tw_group'].values

def oos_perm_importance(df, feats, target, n_rep=5):
    """GroupKFold OOS R2 + permutation importance (drop in OOS R2)."""
    X = df[feats].fillna(df[feats].median()).values
    y = df[target].values
    g = df['tw_group'].values
    nsplit = min(5, df['tw_group'].nunique())
    gkf = GroupKFold(n_splits=nsplit)
    oof = np.zeros(len(y))
    perm_drops = {f: [] for f in feats}
    for tr, te in gkf.split(X, y, g):
        m = HistGradientBoostingRegressor(max_depth=3, max_iter=200,
                                          learning_rate=0.05, random_state=0)
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        oof[te] = pred
        base = np.mean((y[te]-pred)**2)
        rng = np.random.RandomState(1)
        for j,f in enumerate(feats):
            drops=[]
            for _ in range(n_rep):
                Xp = X[te].copy()
                Xp[:,j] = rng.permutation(Xp[:,j])
                drops.append(np.mean((y[te]-m.predict(Xp))**2)-base)
            perm_drops[f].append(np.mean(drops))
    ss_res = np.sum((y-oof)**2)
    ss_tot = np.sum((y-y.mean())**2)
    oos_r2 = 1 - ss_res/ss_tot
    imp = {f: np.mean(v) for f,v in perm_drops.items()}
    return oos_r2, imp

def single_feature_auc(df, feats, good_mask, bad_mask):
    """OOS-style single-feature AUC for distinguishing good(1)/bad(0). Spearman sign-aligned."""
    sub = df[good_mask|bad_mask].copy()
    lab = good_mask[good_mask|bad_mask].astype(int).values  # 1=good
    res={}
    for f in feats:
        x = sub[f].fillna(sub[f].median()).values
        if np.std(x)<1e-12:
            res[f]=(0.5,np.nan,np.nan); continue
        try:
            a = roc_auc_score(lab, x)
        except Exception:
            a=0.5
        a = max(a, 1-a)  # report discriminative power magnitude
        med_good = np.median(df.loc[good_mask, f].dropna())
        med_bad = np.median(df.loc[bad_mask, f].dropna())
        res[f]=(a, med_good, med_bad)
    return res

print("="*70)
print("REGIME SPLIT")
interior = w[w['frac_extrap']<0.1].copy()
extrap   = w[w['frac_extrap']>0.3].copy()
print(f"INTERIOR (frac_extrap<0.1): n={len(interior)}  rmse_fin med={interior.rmse_fin.median():.2f} mean={interior.rmse_fin.mean():.2f}")
print(f"EXTRAP   (frac_extrap>0.3): n={len(extrap)}    rmse_fin med={extrap.rmse_fin.median():.2f} mean={extrap.rmse_fin.mean():.2f}")
print(f"middle (0.1-0.3): n={len(w)-len(interior)-len(extrap)}")

# ---------- PART 1: Spearman + OOS perm importance per regime ----------
print("\n"+"="*70)
print("PART 1: discriminator by regime")
results={}
for name, sub in [('INTERIOR',interior),('EXTRAP',extrap)]:
    feats=[f for f in LEAKFREE if sub[f].std()>1e-9]
    # spearman
    sp={}
    for f in feats:
        r,_=spearmanr(sub[f], sub[TARGET], nan_policy='omit')
        sp[f]=r
    sp_sorted=sorted(sp.items(), key=lambda kv:-abs(kv[1]))
    oos_r2, imp = oos_perm_importance(sub, feats, TARGET)
    imp_sorted=sorted(imp.items(), key=lambda kv:-kv[1])
    results[name]=dict(spearman=sp, imp=imp, oos_r2=oos_r2,
                       sp_sorted=sp_sorted, imp_sorted=imp_sorted, feats=feats)
    print(f"\n--- {name} (n={len(sub)}) OOS GroupKFold R2={oos_r2:.3f} ---")
    print(" top |Spearman| with rmse_fin:")
    for f,r in sp_sorted[:8]:
        print(f"   {f:20s} rho={r:+.3f}")
    print(" top OOS permutation importance (delta MSE):")
    for f,d in imp_sorted[:8]:
        print(f"   {f:20s} dMSE={d:+.3f}")

# ---------- PART 2: EXTRAP good vs bad profile ----------
print("\n"+"="*70)
print("PART 2: EXTRAP-heavy good (bottom tercile rmse_fin) vs bad (top tercile)")
PROF = ['knerr_min','absdip','max_absdrift_pred','align','nb_maxgap_deg','reach_ratio','gr_tw_rmse_known']
def tercile_masks(sub):
    q1,q2 = sub[TARGET].quantile([1/3,2/3])
    good = sub[TARGET]<=q1
    bad  = sub[TARGET]>=q2
    return good,bad,q1,q2
eg, eb, eq1, eq2 = tercile_masks(extrap)
print(f"good rmse_fin<= {eq1:.2f} (n={eg.sum()}), bad rmse_fin>= {eq2:.2f} (n={eb.sum()})")
auc_ex = single_feature_auc(extrap, PROF, eg, eb)
print(f"{'feature':22s}{'med_good':>10s}{'med_bad':>10s}{'AUC':>8s}")
for f in PROF:
    a,mg,mb=auc_ex[f]
    print(f"{f:22s}{mg:10.3f}{mb:10.3f}{a:8.3f}")

# ---------- PART 3: INTERIOR good vs bad ----------
print("\n"+"="*70)
print("PART 3: INTERIOR good vs bad (terciles)")
ig, ib, iq1, iq2 = tercile_masks(interior)
print(f"good rmse_fin<= {iq1:.2f} (n={ig.sum()}), bad rmse_fin>= {iq2:.2f} (n={ib.sum()})")
auc_in = single_feature_auc(interior, PROF, ig, ib)
print(f"{'feature':22s}{'med_good':>10s}{'med_bad':>10s}{'AUC':>8s}")
for f in PROF:
    a,mg,mb=auc_in[f]
    print(f"{f:22s}{mg:10.3f}{mb:10.3f}{a:8.3f}")

# ---------- PART 4: 2D leak-free rule for "UK-reliable / good well" ----------
print("\n"+"="*70)
print("PART 4: 2D leak-free rule for GOOD well (rmse_fin < global median)")
# define good across full set; search threshold on candidate pairs via GroupKFold OOS
gmed = w[TARGET].median()
w['is_good'] = (w[TARGET] < gmed).astype(int)
print(f"global median rmse_fin={gmed:.2f}; good rate={w.is_good.mean():.3f}")

def eval_rule_oos(df, fa, fb, ta, tb, good_when=('lt','lt')):
    """OOS via GroupKFold: pick thresholds on TRAIN folds (quantile grid), eval precision/recall on test.
       Here we instead just fix thresholds = train-fold medians and measure OOS prec/rec for declaring good."""
    g=df['tw_group'].values
    gkf=GroupKFold(n_splits=5)
    tp=fp=fn=tn=0
    for tr,te in gkf.split(df,df['is_good'],g):
        trd=df.iloc[tr]; ted=df.iloc[te]
        thA = trd[fa].quantile(ta); thB = trd[fb].quantile(tb)
        opA = (lambda x: x< thA) if good_when[0]=='lt' else (lambda x: x> thA)
        opB = (lambda x: x< thB) if good_when[1]=='lt' else (lambda x: x> thB)
        pred_good = opA(ted[fa].values) & opB(ted[fb].values)
        truth = ted['is_good'].values.astype(bool)
        tp+=np.sum(pred_good&truth); fp+=np.sum(pred_good&~truth)
        fn+=np.sum(~pred_good&truth); tn+=np.sum(~pred_good&~truth)
    prec = tp/(tp+fp) if tp+fp else 0
    rec  = tp/(tp+fn) if tp+fn else 0
    cov  = (tp+fp)/(tp+fp+fn+tn)
    return prec,rec,cov

# candidate rules: knerr_min low + various geometry low
cands = [
    ('knerr_min','absdip',0.5,0.5,('lt','lt')),
    ('knerr_min','reach_ratio',0.5,0.5,('lt','lt')),
    ('knerr_min','frac_extrap',0.5,0.5,('lt','lt')),
    ('knerr_min','nb_maxgap_deg',0.5,0.5,('lt','lt')),
    ('knerr_min','max_absdrift_pred',0.5,0.5,('lt','lt')),
    ('knerr_min','gr_tw_rmse_known',0.5,0.5,('lt','lt')),
    ('knerr_min','reach_ratio',0.4,0.6,('lt','lt')),
    ('knerr_min','absdip',0.6,0.6,('lt','lt')),
]
print(f"{'ruleA':16s}{'ruleB':18s}{'qA':>5s}{'qB':>5s}{'prec':>7s}{'rec':>7s}{'cov':>7s}")
best=None
for fa,fb,ta,tb,gw in cands:
    p,r,c=eval_rule_oos(w,fa,fb,ta,tb,gw)
    print(f"{fa:16s}{fb:18s}{ta:5.2f}{tb:5.2f}{p:7.3f}{r:7.3f}{c:7.3f}")
    if best is None or p>best[0]:
        best=(p,r,c,fa,fb,ta,tb)
print(f"\nBEST precision rule: {best[3]}<q{best[5]} & {best[4]}<q{best[6]} -> prec={best[0]:.3f} rec={best[1]:.3f} cov={best[2]:.3f}")
# single knerr baseline for comparison
def eval_single(df,f,t):
    g=df['tw_group'].values; gkf=GroupKFold(5); tp=fp=fn=0
    for tr,te in gkf.split(df,df['is_good'],g):
        th=df.iloc[tr][f].quantile(t)
        pg=df.iloc[te][f].values<th; tr_=df.iloc[te]['is_good'].values.astype(bool)
        tp+=np.sum(pg&tr_); fp+=np.sum(pg&~tr_); fn+=np.sum(~pg&tr_)
    return tp/(tp+fp), tp/(tp+fn)
ps,rs=eval_single(w,'knerr_min',0.5)
print(f"single knerr_min<median: prec={ps:.3f} rec={rs:.3f}  (base good rate={w.is_good.mean():.3f})")

# ============ FIGURE ============
fig,axs=plt.subplots(2,3,figsize=(16,10))

# (0,0) regime rmse distributions
ax=axs[0,0]
ax.hist(interior.rmse_fin,bins=40,alpha=0.6,label=f'INTERIOR n={len(interior)}',density=True)
ax.hist(extrap.rmse_fin,bins=40,alpha=0.6,label=f'EXTRAP n={len(extrap)}',density=True)
ax.axvline(interior.rmse_fin.median(),color='C0',ls='--')
ax.axvline(extrap.rmse_fin.median(),color='C1',ls='--')
ax.set_title('rmse_fin 分布 (regime別)'); ax.set_xlabel('rmse_fin'); ax.legend(); ax.set_xlim(0,40)

# (0,1) top spearman per regime
ax=axs[0,1]
topf=[f for f,_ in results['EXTRAP']['sp_sorted'][:7]]
xi=np.arange(len(topf))
ax.barh(xi-0.2,[abs(results['INTERIOR']['spearman'].get(f,0)) for f in topf],0.4,label='INTERIOR')
ax.barh(xi+0.2,[abs(results['EXTRAP']['spearman'].get(f,0)) for f in topf],0.4,label='EXTRAP')
ax.set_yticks(xi); ax.set_yticklabels(topf,fontsize=8); ax.invert_yaxis()
ax.set_title('|Spearman| vs rmse_fin (上位=EXTRAP順)'); ax.legend(); ax.set_xlabel('|rho|')

# (0,2) OOS perm importance per regime
ax=axs[0,2]
ax.barh(xi-0.2,[results['INTERIOR']['imp'].get(f,0) for f in topf],0.4,label='INTERIOR')
ax.barh(xi+0.2,[results['EXTRAP']['imp'].get(f,0) for f in topf],0.4,label='EXTRAP')
ax.set_yticks(xi); ax.set_yticklabels(topf,fontsize=8); ax.invert_yaxis()
ax.set_title(f'OOS perm imp (dMSE)\nINT R2={results["INTERIOR"]["oos_r2"]:.2f} EXT R2={results["EXTRAP"]["oos_r2"]:.2f}')
ax.legend(); ax.set_xlabel('dMSE')

# (1,0) EXTRAP good vs bad AUC
ax=axs[1,0]
yi=np.arange(len(PROF))
ax.barh(yi,[auc_ex[f][0] for f in PROF],color='C1')
ax.axvline(0.5,color='k',ls=':')
ax.set_yticks(yi); ax.set_yticklabels(PROF,fontsize=8); ax.invert_yaxis()
ax.set_xlim(0.4,1.0); ax.set_title('EXTRAP: 単一特徴AUC (good vs bad)'); ax.set_xlabel('AUC')

# (1,1) INTERIOR good vs bad AUC
ax=axs[1,1]
ax.barh(yi,[auc_in[f][0] for f in PROF],color='C0')
ax.axvline(0.5,color='k',ls=':')
ax.set_yticks(yi); ax.set_yticklabels(PROF,fontsize=8); ax.invert_yaxis()
ax.set_xlim(0.4,1.0); ax.set_title('INTERIOR: 単一特徴AUC (good vs bad)'); ax.set_xlabel('AUC')

# (1,2) 2D scatter best rule
ax=axs[1,2]
fa,fb=best[3],best[4]
sc=ax.scatter(w[fa],w[fb],c=w.rmse_fin,s=14,cmap='RdYlGn_r',vmin=2,vmax=20)
thA=w[fa].quantile(best[5]); thB=w[fb].quantile(best[6])
ax.axvline(thA,color='b',ls='--'); ax.axhline(thB,color='b',ls='--')
ax.set_xlabel(fa); ax.set_ylabel(fb)
ax.set_title(f'2Dルール: {fa}<{thA:.1f} & {fb}<{thB:.2f}\nOOS prec={best[0]:.2f} rec={best[1]:.2f}')
plt.colorbar(sc,ax=ax,label='rmse_fin')
if fb in ('reach_ratio',): ax.set_ylim(0,w[fb].quantile(0.97))

plt.tight_layout()
plt.savefig('EXP/exp105/e_per_regime.png',dpi=110)
print("\nsaved figure EXP/exp105/e_per_regime.png")
