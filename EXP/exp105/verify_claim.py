import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score, roc_curve
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import japanize_matplotlib

df = pd.read_pickle('EXP/exp105/exp105_well.pkl')
ORACLE = {'rmse_raw','rmse_fin','rmse_flat','err_bias','err_trend','err_scatter',
          'err_lin_r2','level_frac','drift_frac','scatter_frac'}
FEATS = [c for c in df.columns if c not in ORACLE and c != 'tw_group']
print("n feats:", len(FEATS)); print(FEATS)
groups = df.tw_group.values
gkf = GroupKFold(n_splits=5)

def oof_pred(X, y):
    oof = np.full(len(y), np.nan); base = np.full(len(y), np.nan)
    for tr, te in gkf.split(X, y, groups):
        m = HistGradientBoostingRegressor(random_state=0)
        m.fit(X[tr], y[tr]); oof[te] = m.predict(X[te]); base[te] = y[tr].mean()
    return oof, base

X = df[FEATS].values
results = {}
def run_target(name, y):
    oof, base = oof_pred(X, y)
    r2_model = r2_score(y, oof); r2_base = r2_score(y, base)
    results[name] = r2_model
    print(f"{name:18s} OOS R2(model)={r2_model:+.4f}  R2(perfold-mean)={r2_base:+.4f}")
    return oof

level_ft2 = df.level_frac.values * df.rmse_fin.values**2
run_target('level_ft2', level_ft2)
run_target('level_frac', df.level_frac.values)
run_target('err_bias', df.err_bias.values)
oof_logrmse = run_target('log_rmse_fin', np.log(df.rmse_fin.values))

cat = (df.rmse_fin.values > 20).astype(int)
print("n catastrophic (>20):", cat.sum(), "of", len(cat))
auc = roc_auc_score(cat, oof_logrmse)
print(f"catastrophic AUC (OOF log-rmse) = {auc:.4f}")

print("\n===== CONFOUND LENS =====")
for tgt in ['frac_extrap','mean_h','max_h']:
    cors = []
    for f in FEATS:
        if f==tgt: continue
        r,_ = spearmanr(df[f], df[tgt]); cors.append((abs(r), f, r))
    cors.sort(reverse=True)
    print(f"\nTop feats ~ {tgt}:")
    for a,f,r in cors[:5]: print(f"   {f:18s} spearman={r:+.3f}")

print("\nORACLE in FEATS?", [c for c in FEATS if c in ORACLE])

grp_cat = df.groupby('tw_group').apply(lambda g:(g.rmse_fin>20).sum())
top_cat_groups = grp_cat.sort_values(ascending=False).head(3).index.tolist()
print("\nTop-3 cat groups:", top_cat_groups, "cover",
      int(grp_cat.loc[top_cat_groups].sum()), "of", int(cat.sum()))
mask = ~df.tw_group.isin(top_cat_groups)
auc_drop = roc_auc_score(cat[mask.values], oof_logrmse[mask.values])
print(f"AUC after dropping top-3 cat groups = {auc_drop:.4f} (n={mask.sum()}, n_cat={cat[mask.values].sum()})")

auc_fe = roc_auc_score(cat, df.frac_extrap.values)
auc_kn = roc_auc_score(cat, df.knerr_wmean.values)
print(f"AUC frac_extrap ALONE = {auc_fe:.4f}")
print(f"AUC knerr_wmean ALONE = {auc_kn:.4f}")

def resid(y, x):
    x1 = np.c_[np.ones_like(x), x]
    b,_,_,_ = np.linalg.lstsq(x1, y, rcond=None); return y - x1@b
oof_res = resid(oof_logrmse, df.frac_extrap.values)
auc_res = roc_auc_score(cat, oof_res)
print(f"AUC OOF-log-rmse RESIDUALIZED on frac_extrap = {auc_res:.4f}")

FEATS_nk = [f for f in FEATS if not f.startswith('knerr')]
oof2,_ = oof_pred(df[FEATS_nk].values, np.log(df.rmse_fin.values))
print(f"\nlog_rmse OOS R2 WITHOUT knerr = {r2_score(np.log(df.rmse_fin.values), oof2):+.4f}")
print(f"catastrophic AUC WITHOUT knerr = {roc_auc_score(cat, oof2):.4f}")

fig, ax = plt.subplots(1,2, figsize=(12,4.5))
labels = ['level_ft2','level_frac','err_bias','log_rmse_fin']
vals = [results[l] for l in labels]
ax[0].bar(range(len(labels)), vals, color=['#c33' if v<0.02 else '#3a3' for v in vals])
ax[0].axhline(0, color='k', lw=.8)
ax[0].set_xticks(range(len(labels))); ax[0].set_xticklabels(labels, rotation=20)
ax[0].set_ylabel('OOS R2 (GroupKFold tw_group)')
ax[0].set_title('誤差タイプ/オフセットは学習不能、rmseは弱学習可')
for name, sc in [('full', oof_logrmse), ('frac_extrap', df.frac_extrap.values),
                 ('resid|frac_extrap', oof_res), ('no-knerr', oof2)]:
    fpr,tpr,_ = roc_curve(cat, sc); a = roc_auc_score(cat, sc)
    ax[1].plot(fpr,tpr,label=f'{name} AUC={a:.3f}')
ax[1].plot([0,1],[0,1],'k--',lw=.6)
ax[1].set_xlabel('FPR'); ax[1].set_ylabel('TPR'); ax[1].legend(fontsize=8)
ax[1].set_title('catastrophic (rmse>20) flaggability')
plt.tight_layout(); plt.savefig('EXP/exp105/verify_claim.png', dpi=110)
print("\nsaved fig")
