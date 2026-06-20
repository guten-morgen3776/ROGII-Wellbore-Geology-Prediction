#!/usr/bin/env python
"""Follow-up: the pf_minus_pers vs persist_rmse mechanical link, and
a better PF-specific-harm target that is NOT mechanically anti-correlated
with difficulty. Test whether mechanisms predict harm once that is fixed."""
import numpy as np
import pandas as pd
from scipy import stats

CSV = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv"
df = pd.read_csv(CSV)

def sp(a, b, d=None):
    d = df if d is None else d
    m = d[[a, b]].dropna()
    r, p = stats.spearmanr(m[a], m[b])
    return r, p

# WHY pf_minus_pers ~ persist_rmse = -0.66 :
# easy wells (low persist) -> PF can only do worse (floor); hard wells -> PF rescues.
# This is partly MECHANICAL (regression to a common pf scale). Show it:
print("pf_minus_pers = pf - persist. Decompose:")
print(f"  spearman(pf_rmse,   persist_rmse) = {sp('pf_rmse','persist_rmse')[0]:+.4f}")
print(f"  spearman(pf_minus_pers, persist)  = {sp('pf_minus_pers','persist_rmse')[0]:+.4f}")
print(f"  spearman(pf_minus_pers, pf_rmse)  = {sp('pf_minus_pers','pf_rmse')[0]:+.4f}")

# RATIO harm metric (scale-free): pf/persist. >1 = PF worse.
df["pf_ratio"] = df["pf_rmse"] / df["persist_rmse"]
print(f"\npf_ratio>1 (PF worse): {(df['pf_ratio']>1).mean():.4f}")
print("spearman(pf_ratio, X) -- harm relative to difficulty:")
for c in ["gr_match_oracle","pos_extrap_rmse","dip_mismatch","frac_seed_div",
          "eval_md_len","gs","pos_lin_resid","pos_lin_r2","persist_rmse","pos_range_eval"]:
    r,p = sp("pf_ratio", c)
    print(f"   pf_ratio ~ {c:18s}: {r:+.4f}  (p={p:.2e})")

# log ratio (symmetric)
df["log_ratio"] = np.log(df["pf_rmse"]) - np.log(df["persist_rmse"])
print("\nspearman(log_ratio, X):")
for c in ["gr_match_oracle","pos_extrap_rmse","dip_mismatch","frac_seed_div","persist_rmse"]:
    r,p = sp("log_ratio", c)
    print(f"   log_ratio ~ {c:18s}: {r:+.4f}  (p={p:.2e})")

# WHERE does the POOLED damage actually live? sum of squared-error contributions.
# pooled gain/loss in SSE terms (weighted): n_eval*(pf^2 - persist^2)
df["sse_delta"] = df["n_eval"] * (df["pf_rmse"]**2 - df["persist_rmse"]**2)
total = df["sse_delta"].sum()
harm_wells = df[df["pf_minus_pers"]>0]
help_wells = df[df["pf_minus_pers"]<=0]
print(f"\nPooled SSE delta (pf - persist): total={total:.3e}")
print(f"  harm wells (n={len(harm_wells)}) contribute +{harm_wells['sse_delta'].sum():.3e}")
print(f"  help wells (n={len(help_wells)}) contribute {help_wells['sse_delta'].sum():.3e}")
print(f"  => net improvement dominated by help wells; harm wells add back "
      f"{harm_wells['sse_delta'].sum()/abs(help_wells['sse_delta'].sum())*100:.1f}% of the gain")

# Among HARM wells, what fraction of total positive damage do divergent wells cause?
hw = harm_wells.copy()
hw_div = hw[hw["frac_seed_div"]>0]
print(f"\nWithin harm wells: {len(hw_div)}/{len(hw)} have seed divergence; "
      f"they cause {hw_div['sse_delta'].sum()/hw['sse_delta'].sum()*100:.1f}% of positive SSE damage")

# Top-20 worst PF-harm wells: what do they look like?
print("\nTop-15 worst PF-harm wells (by sse_delta), mechanism profile:")
cols = ["wid","persist_rmse","pf_rmse","pf_minus_pers","frac_seed_div",
        "gr_match_oracle","pos_extrap_rmse","pos_lin_r2","pf_seed_max"]
top = df.sort_values("sse_delta", ascending=False).head(15)[cols]
with pd.option_context("display.width",200,"display.max_columns",20):
    print(top.to_string(index=False))

# Of the worst harm wells, what share diverge?
print(f"\nTop-50 sse_delta wells: frac with seed divergence = "
      f"{(df.sort_values('sse_delta',ascending=False).head(50)['frac_seed_div']>0).mean():.4f}")
print(f"Top-50 sse_delta wells: mean gr_match_oracle = "
      f"{df.sort_values('sse_delta',ascending=False).head(50)['gr_match_oracle'].mean():.2f} "
      f"vs global mean {df['gr_match_oracle'].mean():.2f}")

# Logistic-ish: does frac_seed_div / gr_match_oracle predict BEING a harm well?
from numpy import isfinite
df["is_harm"] = (df["pf_minus_pers"]>0).astype(int)
print("\nPoint-biserial (spearman) of is_harm vs mechanisms (controlling difficulty matters):")
for c in ["frac_seed_div","gr_match_oracle","pos_extrap_rmse","persist_rmse","pos_lin_r2"]:
    r,p = sp("is_harm", c)
    print(f"   is_harm ~ {c:18s}: {r:+.4f}  (p={p:.2e})")

# partial: is_harm ~ frac_seed_div | persist_rmse
def partial_spearman(target, x, controls):
    cols = [target, x] + controls
    m = df[cols].dropna()
    R = m.rank()
    def resid_of(col):
        Y = R[col].values
        X = np.column_stack([R[c].values for c in controls] + [np.ones(len(R))])
        b,*_ = np.linalg.lstsq(X, Y, rcond=None)
        return Y - X @ b
    rr,pp = stats.pearsonr(resid_of(target), resid_of(x))
    return rr,pp
print("\nPartial spearman is_harm ~ X | persist_rmse:")
for x in ["frac_seed_div","gr_match_oracle","pos_extrap_rmse"]:
    rr,pp = partial_spearman("is_harm", x, ["persist_rmse"])
    print(f"   is_harm ~ {x:18s} | persist: {rr:+.4f}  (p={pp:.2e})")
