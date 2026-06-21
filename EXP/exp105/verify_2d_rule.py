import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

df = pd.read_pickle('EXP/exp105/exp105_well.pkl')
groups = df['tw_group'].values
y_good = (df['rmse_fin'].values < np.median(df['rmse_fin'].values)).astype(int)  # global-median target
print("global median rmse_fin", np.median(df['rmse_fin'].values), "base rate good", y_good.mean())

def eval_rule(rule_fn, n_splits=5, seeds=(0,1,2,3,4)):
    # Use GroupShuffleSplit-style repeated CV via shuffling group order into k folds
    res = []
    for sd in seeds:
        rng = np.random.RandomState(sd)
        uniq = np.unique(groups)
        rng.shuffle(uniq)
        # assign groups to folds
        fold_of_group = {g: i % n_splits for i,g in enumerate(uniq)}
        fold = np.array([fold_of_group[g] for g in groups])
        tp=fp=fn=tn=0
        pred_all = np.zeros(len(df), dtype=int)
        for f in range(n_splits):
            tr = fold!=f; te = fold==f
            pred = rule_fn(df, tr, te)  # returns boolean prediction on te
            pred_all[te]=pred.astype(int)
            yt = y_good[te]
            tp += int(((pred==1)&(yt==1)).sum())
            fp += int(((pred==1)&(yt==0)).sum())
            fn += int(((pred==0)&(yt==1)).sum())
        prec = tp/(tp+fp) if (tp+fp)>0 else float('nan')
        rec = tp/(tp+fn) if (tp+fn)>0 else float('nan')
        res.append((prec,rec, (pred_all==1).mean()))
    res=np.array(res)
    return res

def rule_2d(df, tr, te):
    kt = np.quantile(df['knerr_min'].values[tr], 0.5)
    dt = np.quantile(df['max_absdrift_pred'].values[tr], 0.5)
    return (df['knerr_min'].values[te] < kt) & (df['max_absdrift_pred'].values[te] < dt)

def rule_knerr(df, tr, te):
    kt = np.quantile(df['knerr_min'].values[tr], 0.5)
    return df['knerr_min'].values[te] < kt

r2 = eval_rule(rule_2d)
rk = eval_rule(rule_knerr)
print("\n2D rule (knerr_min<med & drift<med): per-seed [prec,rec,flagfrac]")
print(np.round(r2,4))
print("2D mean prec %.4f rec %.4f (std prec %.4f rec %.4f)"%(r2[:,0].mean(),r2[:,1].mean(),r2[:,0].std(),r2[:,1].std()))
print("\nknerr-only rule: per-seed [prec,rec,flagfrac]")
print(np.round(rk,4))
print("knerr mean prec %.4f rec %.4f (std prec %.4f rec %.4f)"%(rk[:,0].mean(),rk[:,1].mean(),rk[:,0].std(),rk[:,1].std()))

# Also: does 2D really beat knerr on precision while sacrificing recall? compare per-seed
print("\nper-seed: 2D prec - knerr prec:", np.round(r2[:,0]-rk[:,0],4))
print("per-seed: 2D rec - knerr rec:", np.round(r2[:,1]-rk[:,1],4))

# matched-precision check: tune knerr threshold to match 2D's flag fraction, compare recall
def rule_knerr_q(q):
    def f(df,tr,te):
        kt = np.quantile(df['knerr_min'].values[tr], q)
        return df['knerr_min'].values[te] < kt
    return f
# 2D flags ~ what fraction? use its mean flagfrac
ff = r2[:,2].mean()
print("\n2D mean flag fraction", round(ff,4))
rkq = eval_rule(rule_knerr_q(ff))
print("knerr at matched flag-frac q=%.3f: prec %.4f rec %.4f"%(ff, rkq[:,0].mean(), rkq[:,1].mean()))

# LENS extra: is drift adding signal, or is it correlated with knerr (redundant)?
print("\ncorr(knerr_min, max_absdrift_pred) =", round(df['knerr_min'].corr(df['max_absdrift_pred']),4))
print("spearman =", round(df['knerr_min'].corr(df['max_absdrift_pred'],method='spearman'),4))

# figure
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib
fig,ax=plt.subplots(1,2,figsize=(12,5))
good=y_good==1
ax[0].scatter(df['knerr_min'][~good], df['max_absdrift_pred'][~good], s=8, c='tab:red', alpha=.4, label='bad (rmse_fin>=med)')
ax[0].scatter(df['knerr_min'][good], df['max_absdrift_pred'][good], s=8, c='tab:blue', alpha=.4, label='good')
km=df['knerr_min'].median(); dm=df['max_absdrift_pred'].median()
ax[0].axvline(km,c='k',ls='--'); ax[0].axhline(dm,c='k',ls='--')
ax[0].set_xlim(0,40); ax[0].set_ylim(0,80)
ax[0].set_xlabel('knerr_min'); ax[0].set_ylabel('max_absdrift_pred'); ax[0].legend(); ax[0].set_title('2D rule quadrant (lower-left=flag reliable)')
labels=['2D rule','knerr@matched\nflag-frac','knerr@median']
precs=[r2[:,0].mean(), rkq[:,0].mean(), rk[:,0].mean()]
recs=[r2[:,1].mean(), rkq[:,1].mean(), rk[:,1].mean()]
x=np.arange(3); w=0.35
ax[1].bar(x-w/2,precs,w,label='OOS precision')
ax[1].bar(x+w/2,recs,w,label='OOS recall')
ax[1].axhline(0.499,c='gray',ls=':',label='base rate')
ax[1].set_xticks(x); ax[1].set_xticklabels(labels); ax[1].legend(); ax[1].set_ylim(0,0.8)
ax[1].set_title('OOS precision/recall (5-fold, mean of 5 seeds)')
plt.tight_layout(); plt.savefig('EXP/exp105/verify_2d_rule.png',dpi=110)
print("saved fig")
