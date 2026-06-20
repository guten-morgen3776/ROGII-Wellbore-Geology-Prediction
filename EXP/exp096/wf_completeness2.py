import numpy as np
import pandas as pd
from scipy import stats

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 50)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")

CSV = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv"
df = pd.read_csv(CSV)
N = len(df)

def z(s): return (s - s.mean())/s.std(ddof=0)

# -------- Is pf_seed_max just a re-statement of divergence (collinear)? --------
print("="*90)
print("Probe: pf_seed_max vs frac_seed_div (is pf_seed_max a NEW mechanism or same divergence?)")
print("="*90)
print(f"spearman(pf_seed_max, frac_seed_div) = {stats.spearmanr(df.pf_seed_max, df.frac_seed_div).correlation:.4f}")
print(f"pearson (pf_seed_max, frac_seed_div) = {stats.pearsonr(df.pf_seed_max, df.frac_seed_div)[0]:.4f}")
print(f"spearman(pf_seed_max, pf_seed_med)   = {stats.spearmanr(df.pf_seed_max, df.pf_seed_med).correlation:.4f}")
print(f"spearman(pf_seed_max, pf_rmse)       = {stats.spearmanr(df.pf_seed_max, df.pf_rmse).correlation:.4f}")
# pf_seed_max>30 but frac_seed_div small => one-off bad seed not caught by >30 threshold count
oneoff = df[(df.pf_seed_max>30) & (df.frac_seed_div<=0.1)]
print(f"\nwells with pf_seed_max>30 but frac_seed_div<=0.1 : {len(oneoff)}")
print("  -> these are 'a single seed blew up but <10% did' => same divergence mechanism, threshold artifact")

# -------- The CORE tension: bottom-tercile-both-good wells that BEAT persist? --------
# In (b) we saw 27/89 both-good wells have pf_minus_pers>0 but with frac_seed_div==0 ALL of them.
# So even non-divergent, non-GR-broken, non-prior-drift wells can be hurt. WHY?
print("\n" + "="*90)
print("CORE: both-good, NON-divergent (frac_div==0) wells where PF still loses to persistence")
print("="*90)
t33_gr  = df.gr_match_oracle.quantile(1/3)
t33_pos = df.pos_extrap_rmse.quantile(1/3)
core = df[(df.gr_match_oracle<=t33_gr)&(df.pos_extrap_rmse<=t33_pos)&(df.frac_seed_div==0)&(df.pf_minus_pers>0)].copy()
print(f"count = {len(core)}")
# what's the typical pf vs persist here? These have LOW persist (easy wells) but PF adds variance.
print(f"  mean persist_rmse = {core.persist_rmse.mean():.3f}  (these are EASY wells)")
print(f"  mean pf_rmse      = {core.pf_rmse.mean():.3f}")
print(f"  mean pf_minus_pers= {core.pf_minus_pers.mean():.3f}")
print(f"  mean pf_seed_max  = {core.pf_seed_max.mean():.3f}  (single-seed tail still wanders 10-23ft, just <30 threshold)")
print(f"  mean gr_nan_frac  = {core.gr_nan_frac_ev.mean():.3f}")
# correlation of pf_minus_pers within these easy both-good wells
print("\n Within these wells, what predicts pf_minus_pers (the harm)?")
for c in ["pf_seed_max","persist_rmse","gr_nan_frac_ev","eval_md_len","pos_range_eval","pos_lin_resid","gs"]:
    sp = stats.spearmanr(core.pf_minus_pers, core[c]).correlation
    print(f"   spearman pf_minus_pers ~ {c:16s} = {sp:.4f}")

# Decompose: pf harm strongly tied to LOW persist (easy well) => regression-to-noise
print("\n KEY: harm vs how-easy-the-well-is. Sort ALL wells by persist_rmse into bins, mean pf_minus_pers:")
df["persist_bin"] = pd.qcut(df.persist_rmse, 5, labels=["P1 easy","P2","P3","P4","P5 hard"])
g = df.groupby("persist_bin", observed=True).agg(
    n=("wid","size"),
    mean_persist=("persist_rmse","mean"),
    mean_pf=("pf_rmse","mean"),
    mean_pf_minus=("pf_minus_pers","mean"),
    frac_pf_worse=("pf_minus_pers", lambda s:(s>0).mean()),
    mean_seedmax=("pf_seed_max","mean"),
).round(3)
print(g.to_string())
print("\n -> If easy wells (low persist) are systematically HURT by PF, that's a 4th mode:")
print("    'PF over-moves on easy wells' = variance-injection / mean-reversion harm, independent of M1/M2.")

# -------- Quantify the 4th mode: pf_minus_pers ~ (-persist) controlling for the 3 --------
print("\n" + "="*90)
print("Regression: pf_minus_pers ~ {gr, pos, div, persist_rmse}  (does persist add signal for HARM?)")
print("="*90)
y = df.pf_minus_pers.values
X3 = np.column_stack([np.ones(N), z(df.gr_match_oracle), z(df.pos_extrap_rmse), z(df.frac_seed_div)])
b3,*_=np.linalg.lstsq(X3,y,rcond=None); r3=y-X3@b3; sst=np.sum((y-y.mean())**2)
print(f"R2 pf_minus_pers ~ {{gr,pos,div}}            = {1-np.sum(r3**2)/sst:.4f}")
X4 = np.column_stack([X3, z(df.persist_rmse)])
b4,*_=np.linalg.lstsq(X4,y,rcond=None); r4=y-X4@b4
print(f"R2 pf_minus_pers ~ {{gr,pos,div,persist}}    = {1-np.sum(r4**2)/sst:.4f}   (beta_persist={b4[4]:.3f})")
X5 = np.column_stack([X4, z(df.pf_seed_max)])
b5,*_=np.linalg.lstsq(X5,y,rcond=None); r5=y-X5@b5
print(f"R2  + pf_seed_max                           = {1-np.sum(r5**2)/sst:.4f}   (beta_seedmax={b5[5]:.3f})")

# -------- Final: full model R2 for pf_rmse with seed_max included vs not --------
print("\n" + "="*90)
print("Full pf_rmse models")
print("="*90)
y=df.pf_rmse.values; sst=np.sum((y-y.mean())**2)
def r2(cols):
    Xm=np.column_stack([np.ones(N)]+[z(df[c]) for c in cols])
    b,*_=np.linalg.lstsq(Xm,y,rcond=None); r=y-Xm@b
    return 1-np.sum(r**2)/sst
print(f"R2 {{gr}}                       = {r2(['gr_match_oracle']):.4f}")
print(f"R2 {{pos}}                      = {r2(['pos_extrap_rmse']):.4f}")
print(f"R2 {{gr,pos}}  (M1+M2 only)     = {r2(['gr_match_oracle','pos_extrap_rmse']):.4f}")
print(f"R2 {{div}}                      = {r2(['frac_seed_div']):.4f}")
print(f"R2 {{gr,pos,div}}               = {r2(['gr_match_oracle','pos_extrap_rmse','frac_seed_div']):.4f}")
print(f"R2 {{gr,pos,div,seedmax}}       = {r2(['gr_match_oracle','pos_extrap_rmse','frac_seed_div','pf_seed_max']):.4f}")
print(f"R2 {{seedmax}} alone            = {r2(['pf_seed_max']):.4f}")
