import numpy as np, pandas as pd
from scipy import stats

df = pd.read_csv("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv")

def sp(a,b,d=df):
    m=d[[a,b]].dropna(); return stats.spearmanr(m[a],m[b]).correlation

# ---- recheck harm addback pct of gain, two definitions ----
harm = df[df["pf_minus_pers"]>0]
# definition A: gain = total SSE reduction (sum n*(pers^2-pf^2)) ; addback = sum over harm of n*(pf^2-pers^2)
gain = np.sum(df["n_eval"].values*(df["persist_rmse"].values**2 - df["pf_rmse"].values**2))
addback = np.sum(harm["n_eval"].values*(harm["pf_rmse"].values**2 - harm["persist_rmse"].values**2))
print("DEF-A gain (SSE):", gain)
print("DEF-A addback (SSE):", addback)
print("DEF-A addback_pct_of_gain (SSE):", 100*addback/gain)

# definition B: gain measured in RMSE units? pooled pers - pooled pf, then addback as RMSE contribution? unlikely.
# definition C: gain = sum over benefit wells only of n*(pers^2-pf^2)
benefit = df[df["pf_minus_pers"]<=0]
gain_C = np.sum(benefit["n_eval"].values*(benefit["persist_rmse"].values**2 - benefit["pf_rmse"].values**2))
print("DEF-C gain (benefit-only SSE):", gain_C)
print("DEF-C addback_pct (addback/benefit_gain):", 100*addback/gain_C)

# ---- top50 damage frac divergent ----
dmg = df["n_eval"].values*(df["pf_rmse"].values**2 - df["persist_rmse"].values**2)
df2=df.copy(); df2["dmg"]=dmg
top50 = df2.sort_values("dmg",ascending=False).head(50)
print("\ntop50 damage: frac with frac_seed_div>0:", np.mean(top50["frac_seed_div"]>0))
# maybe they used >some threshold or pf_seed-based 'divergent'
print("top50 damage: frac with frac_seed_div>0.1:", np.mean(top50["frac_seed_div"]>0.1))
print("top50 damage: frac with pf_rmse>30:", np.mean(top50["pf_rmse"]>30))

# ---- divergent share recompute on positive-dmg pool with different div thresholds ----
pos = df2[df2["dmg"]>0]; tot=pos["dmg"].sum()
for thr in [0.0, 0.1]:
    sh = pos[pos["frac_seed_div"]>thr]["dmg"].sum()/tot
    print(f"divergent (frac_seed_div>{thr}) share of positive SSE damage:", sh)

# ---- KEY ADVERSARIAL: is frac_seed_div just difficulty in disguise? ----
print("\n=== is frac_seed_div a difficulty proxy? ===")
print("spearman(frac_seed_div,persist_rmse):", sp("frac_seed_div","persist_rmse"))
print("spearman(frac_seed_div,gr_match_oracle):", sp("frac_seed_div","gr_match_oracle"))
print("spearman(frac_seed_div,pos_extrap_rmse):", sp("frac_seed_div","pos_extrap_rmse"))
print("spearman(frac_seed_div,gs):", sp("frac_seed_div","gs"))
print("frac wells with frac_seed_div>0:", np.mean(df["frac_seed_div"]>0))
print("frac wells with frac_seed_div==0:", np.mean(df["frac_seed_div"]==0))

# ---- ADVERSARIAL: frac_seed_div predicts pf_rmse but is it endogenous (mechanically tied to outcome)? ----
# frac_seed_div = fraction of seeds >30ft. pf_rmse is the ensemble. The ensemble can be good even if seeds diverge.
# Check: pf_seed_med vs pf_rmse to see if div is independent info
print("\nspearman(pf_seed_med, pf_rmse):", sp("pf_seed_med","pf_rmse"))
print("spearman(frac_seed_div, pf_seed_max):", sp("frac_seed_div","pf_seed_max"))

# ---- M2 fairer test: use pos_lin_r2 directly (poor fit = low r2) and pos_lin_resid ----
print("\n=== M2 alternative metrics (partial, control persist+md) ===")
def rankresid(y,X):
    yr=stats.rankdata(y); Xr=np.column_stack([stats.rankdata(X[:,j]) for j in range(X.shape[1])])
    Xr=np.column_stack([np.ones(len(yr)),Xr]); b,*_=np.linalg.lstsq(Xr,yr,rcond=None); return yr-Xr@b
def partial_sp(target,var,ctrls,d=df):
    sub=d[[target,var]+ctrls].dropna()
    return stats.pearsonr(rankresid(sub[target].values,sub[ctrls].values),
                          rankresid(sub[var].values,sub[ctrls].values))[0]
ctrls=["persist_rmse","eval_md_len"]
for c in ["pos_lin_r2","pos_lin_resid","pos_range_eval","dip_known"]:
    print(f"  partial pf_minus_pers ~ {c}: {partial_sp('pf_minus_pers',c,ctrls):.4f}")

# ---- M1 vs M2 on the RAW pf_rmse (no suppressor), partial controlling persist only ----
print("\n=== partial pf_rmse ~ mechanism (control persist_rmse only) ===")
for c in ["frac_seed_div","gr_match_oracle","pos_extrap_rmse","dip_mismatch","gs","gr_nan_frac_ev","pos_lin_r2"]:
    print(f"  {c}: {partial_sp('pf_rmse',c,['persist_rmse']):.4f}")
