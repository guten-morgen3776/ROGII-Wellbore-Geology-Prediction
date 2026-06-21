"""
exp105 a_errtype: WHAT KIND OF ERROR makes a well bad?
Decompose per-well MSE into level / drift / scatter and contrast GOOD vs BAD wells.
All "what predicts bad" claims (part 4 tail) use GroupKFold(tw_group) OOS.
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

w = pd.read_pickle("EXP/exp105/exp105_well.pkl")
N = len(w)
print(f"N wells = {N}")

# per-well MSE and absolute ft^2 contributions of each component
mse = w["rmse_fin"] ** 2
w = w.assign(
    mse=mse,
    level_ft2=mse * w["level_frac"],
    drift_ft2=mse * w["drift_frac"],
    scatter_ft2=mse * w["scatter_frac"],
)

# ---- global pooled SSE share (n_eval-weighted = matches pooled RMSE) ----
n = w["n_eval"].values
sse_level = (w["level_ft2"] * n).sum()
sse_drift = (w["drift_ft2"] * n).sum()
sse_scatter = (w["scatter_ft2"] * n).sum()
sse_tot = sse_level + sse_drift + sse_scatter
print("\n=== GLOBAL pooled SSE share (n_eval weighted) ===")
print(f"level   {sse_level/sse_tot:.3f}")
print(f"drift   {sse_drift/sse_tot:.3f}")
print(f"scatter {sse_scatter/sse_tot:.3f}")
print("=== GLOBAL per-well-mean fraction (unweighted) ===")
print(f"level   {w['level_frac'].mean():.3f}")
print(f"drift   {w['drift_frac'].mean():.3f}")
print(f"scatter {w['scatter_frac'].mean():.3f}")

# ---------------- PART 1: GOOD vs BAD groups ----------------
q1, q2 = w["rmse_fin"].quantile([1/3, 2/3])
grp = pd.Series(index=w.index, dtype=object)
grp[w["rmse_fin"] <= q1] = "GOOD(bot tercile)"
grp[(w["rmse_fin"] > q1) & (w["rmse_fin"] <= q2)] = "MID"
grp[w["rmse_fin"] > q2] = "BAD(top tercile)"
w["grp"] = grp
catastro = w[w["rmse_fin"] > 20]

print(f"\n=== terciles: q1={q1:.2f} q2={q2:.2f} ftRMSE ===")
print(f"catastrophic (rmse_fin>20): {len(catastro)} wells")

def summ(d, name):
    nn = d["n_eval"].sum()
    print(f"\n--- {name} (n_wells={len(d)}) ---")
    print(f" rmse_fin mean {d['rmse_fin'].mean():6.2f}")
    print(f" mean frac : level {d['level_frac'].mean():.3f}  drift {d['drift_frac'].mean():.3f}  scatter {d['scatter_frac'].mean():.3f}")
    # SSE share within group (n-weighted)
    sl = (d['level_ft2']*d['n_eval']).sum(); dr=(d['drift_ft2']*d['n_eval']).sum(); sc=(d['scatter_ft2']*d['n_eval']).sum()
    t = sl+dr+sc
    print(f" SSE share : level {sl/t:.3f}  drift {dr/t:.3f}  scatter {sc/t:.3f}")
    print(f" mean ft^2 : level {d['level_ft2'].mean():6.1f}  drift {d['drift_ft2'].mean():6.1f}  scatter {d['scatter_ft2'].mean():6.1f}")

for g in ["GOOD(bot tercile)", "MID", "BAD(top tercile)"]:
    summ(w[w["grp"] == g], g)
summ(catastro, "CATASTROPHIC rmse_fin>20")

# fraction of TOTAL pooled SSE in BAD tercile and catastrophic
bad = w[w["grp"] == "BAD(top tercile)"]
sse_all = (w["mse"]*w["n_eval"]).sum()
print(f"\nBAD tercile share of total pooled SSE: {(bad['mse']*bad['n_eval']).sum()/sse_all:.3f}")
print(f"Catastrophic(>20) share of total pooled SSE: {(catastro['mse']*catastro['n_eval']).sum()/sse_all:.3f}  ({len(catastro)/N*100:.1f}% of wells)")

# ---------------- PART 2: interior vs extrapolation ----------------
interior = w[w["frac_extrap"] < 0.1]
extrap = w[w["frac_extrap"] > 0.3]
print("\n=== PART 2: interior (frac_extrap<0.1) vs extrap (>0.3) ===")
for d, nm in [(interior, "INTERIOR <0.1"), (extrap, "EXTRAP >0.3")]:
    sl = (d['level_ft2']*d['n_eval']).sum(); dr=(d['drift_ft2']*d['n_eval']).sum(); sc=(d['scatter_ft2']*d['n_eval']).sum(); t=sl+dr+sc
    print(f" {nm} (n={len(d)}) rmse {d['rmse_fin'].mean():.2f} | mean frac level {d['level_frac'].mean():.3f} drift {d['drift_frac'].mean():.3f} scatter {d['scatter_frac'].mean():.3f} | SSE share level {sl/t:.3f} drift {dr/t:.3f} scatter {sc/t:.3f}")

# ---------------- PART 3: err_bias sign/magnitude, err_trend ----------------
print("\n=== PART 3: err_bias (signed, +=UK too deep? check sign convention) ===")
eb = w["err_bias"]
print(f" err_bias mean {eb.mean():.3f}  median {eb.median():.3f}  std {eb.std():.3f}")
print(f" frac err_bias>0 : {(eb>0).mean():.3f}   |err_bias|>5ft : {(eb.abs()>5).mean():.3f}")
print(f" err_trend mean {w['err_trend'].mean():.5f} median {w['err_trend'].median():.5f} std {w['err_trend'].std():.5f}")
# "could a constant per-well correction fix it": how much SSE removed if we subtract per-well mean = scatter+drift remains
# i.e. level component is exactly the removable-by-constant part
removable = (w['level_ft2']*w['n_eval']).sum()/sse_all
print(f" Pooled SSE removable by oracle per-well constant (=level frac): {removable:.3f}")
# but sign unpredictable? correlate err_bias with leak-free signals OOS later
print(f" corr(err_bias, anchor_tvt) = {np.corrcoef(w['err_bias'], w['anchor_tvt'])[0,1]:.3f}")

# ---------------- PART 4: tie to exp002 + OOS test of tail predictability ----------------
print("\n=== PART 4: exp002 level-offset std ===")
# level offset magnitude per well = sqrt(level_ft2) signed by err_bias direction; exp002 said std~12.7
level_off = np.sqrt(w['level_ft2']) * np.sign(w['err_bias'])
print(f" per-well level-offset (signed) std = {level_off.std():.2f} ft  (exp002 ~12.7)")
print(f"   in BAD tercile std = {(np.sqrt(bad['level_ft2'])*np.sign(bad['err_bias'])).std():.2f} ft")
print(f"   in GOOD tercile std = {(np.sqrt(w[w['grp']=='GOOD(bot tercile)']['level_ft2'])*np.sign(w[w['grp']=='GOOD(bot tercile)']['err_bias'])).std():.2f} ft")

# OOS: can leak-free features predict catastrophic (rmse_fin>20)? and predict level_ft2?
LEAK = ["knerr_min","knerr_wmean","knerr_spread","knerr_nforms","frac_extrap","mean_h","max_h","p90_h",
        "h_start","h_end","md_cross0","dip_pred","max_absdrift_pred","mean_drift_pred","nbR","align",
        "nbdist_mean","nb_maxgap_deg","nb_area_log","nb_spread","reach_ratio","n_eval","md_len","well_len",
        "n_known","md_known_len","anchor_tvt","z_range_eval","gr_tw_rmse_known","gr_tw_corr_known","gr_tw_cov","group_size"]
X = w[LEAK].values
groups = w["tw_group"].values
gkf = GroupKFold(n_splits=5)

def oos_r2(y):
    oof = np.zeros(len(y))
    for tr, te in gkf.split(X, y, groups):
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=4, random_state=0)
        m.fit(X[tr], y[tr]); oof[te] = m.predict(X[te])
    base = np.full(len(y), np.nan)
    for tr, te in gkf.split(X, y, groups):
        base[te] = y[tr].mean()
    return r2_score(y, oof), r2_score(y, base)

print("\n=== OOS GroupKFold(tw_group) — can leak-free features predict error TYPE/MAGNITUDE? ===")
for tname, yv in [("log rmse_fin", np.log(w['rmse_fin'].values)),
                  ("level_ft2", w['level_ft2'].values),
                  ("level_frac", w['level_frac'].values),
                  ("err_bias", w['err_bias'].values)]:
    r2, rb = oos_r2(yv)
    print(f" {tname:14s} OOS R2 = {r2:+.3f}  (mean-baseline R2 {rb:+.3f})")

# classification of catastrophic via OOS regressor on log rmse, AUC
from sklearn.metrics import roc_auc_score
y_cat = (w['rmse_fin'].values > 20).astype(int)
oof_log = np.zeros(N)
for tr, te in gkf.split(X, np.log(w['rmse_fin'].values), groups):
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=4, random_state=0)
    m.fit(X[tr], np.log(w['rmse_fin'].values)[tr]); oof_log[te]=m.predict(X[te])
print(f" catastrophic(>20) detect via OOS predicted-rmse: AUC = {roc_auc_score(y_cat, oof_log):.3f}  ({y_cat.sum()} positives)")

# ---------------- FIGURE ----------------
fig, ax = plt.subplots(2, 3, figsize=(16, 9))

# (0,0) stacked bar mean frac by group
gs = ["GOOD(bot tercile)","MID","BAD(top tercile)"]
labs = ["GOOD\n下位1/3","MID","BAD\n上位1/3","暴走\n>20ft"]
L=[w[w['grp']==g]['level_frac'].mean() for g in gs]+[catastro['level_frac'].mean()]
D=[w[w['grp']==g]['drift_frac'].mean() for g in gs]+[catastro['drift_frac'].mean()]
S=[w[w['grp']==g]['scatter_frac'].mean() for g in gs]+[catastro['scatter_frac'].mean()]
xx=np.arange(4)
ax[0,0].bar(xx,L,label='level(offset)',color='#d62728')
ax[0,0].bar(xx,D,bottom=L,label='drift(傾き)',color='#1f77b4')
ax[0,0].bar(xx,S,bottom=np.array(L)+np.array(D),label='scatter(雑音)',color='#2ca02c')
ax[0,0].set_xticks(xx); ax[0,0].set_xticklabels(labs); ax[0,0].set_ylabel('平均 MSE fraction')
ax[0,0].set_title('誤差タイプ構成: GOOD→BAD で level が支配'); ax[0,0].legend(fontsize=8)

# (0,1) absolute ft^2 mean by group
ax[0,1].bar(xx,[w[w['grp']==g]['level_ft2'].mean() for g in gs]+[catastro['level_ft2'].mean()],label='level',color='#d62728')
ax[0,1].bar(xx,[w[w['grp']==g]['drift_ft2'].mean() for g in gs]+[catastro['drift_ft2'].mean()],
            bottom=[w[w['grp']==g]['level_ft2'].mean() for g in gs]+[catastro['level_ft2'].mean()],label='drift',color='#1f77b4')
b2=np.array([w[w['grp']==g]['level_ft2'].mean() for g in gs]+[catastro['level_ft2'].mean()])+np.array([w[w['grp']==g]['drift_ft2'].mean() for g in gs]+[catastro['drift_ft2'].mean()])
ax[0,1].bar(xx,[w[w['grp']==g]['scatter_ft2'].mean() for g in gs]+[catastro['scatter_ft2'].mean()],bottom=b2,label='scatter',color='#2ca02c')
ax[0,1].set_xticks(xx); ax[0,1].set_xticklabels(labs); ax[0,1].set_ylabel('平均 ft$^2$ 寄与')
ax[0,1].set_title('絶対誤差(ft$^2$): 悪化は level が爆発'); ax[0,1].legend(fontsize=8)

# (0,2) err_bias hist
ax[0,2].hist(eb, bins=60, color='#888', edgecolor='k', lw=.3)
ax[0,2].axvline(0,color='r',ls='--'); ax[0,2].axvline(eb.median(),color='b',ls=':')
ax[0,2].set_title(f'err_bias(符号付): med {eb.median():.2f} std {eb.std():.1f}\n両側対称=定数補正では消せない')
ax[0,2].set_xlabel('err_bias (ft)')

# (1,0) interior vs extrap frac
ax[1,0].bar([0,1],[interior['level_frac'].mean(),extrap['level_frac'].mean()],color='#d62728',label='level')
ax[1,0].bar([0,1],[interior['drift_frac'].mean(),extrap['drift_frac'].mean()],bottom=[interior['level_frac'].mean(),extrap['level_frac'].mean()],color='#1f77b4',label='drift')
b3=[interior['level_frac'].mean()+interior['drift_frac'].mean(),extrap['level_frac'].mean()+extrap['drift_frac'].mean()]
ax[1,0].bar([0,1],[interior['scatter_frac'].mean(),extrap['scatter_frac'].mean()],bottom=b3,color='#2ca02c',label='scatter')
ax[1,0].set_xticks([0,1]); ax[1,0].set_xticklabels(['内挿\n<0.1','外挿\n>0.3'])
ax[1,0].set_title('内挿 vs 外挿 の誤差タイプ'); ax[1,0].legend(fontsize=8); ax[1,0].set_ylabel('平均 fraction')

# (1,1) level_frac vs rmse_fin scatter
ax[1,1].scatter(w['rmse_fin'],w['level_frac'],s=8,alpha=.4,c=w['frac_extrap'],cmap='viridis')
ax[1,1].set_xlabel('rmse_fin (ft)'); ax[1,1].set_ylabel('level_frac')
ax[1,1].set_title('悪い井ほど level_frac 高い (色=frac_extrap)')
cb=plt.colorbar(ax[1,1].collections[0],ax=ax[1,1]); cb.set_label('frac_extrap',fontsize=8)

# (1,2) signed level offset hist
ax[1,2].hist(level_off, bins=60, color='#c44', edgecolor='k', lw=.3)
ax[1,2].set_title(f'井別 level offset(符号付)\nstd={level_off.std():.1f}ft (exp002≈12.7)')
ax[1,2].set_xlabel('level offset (ft)')

plt.tight_layout()
plt.savefig("EXP/exp105/a_errtype.png", dpi=110)
print("\nsaved EXP/exp105/a_errtype.png")
