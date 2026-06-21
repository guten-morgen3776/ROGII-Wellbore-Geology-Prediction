#!/usr/bin/env python3
"""
Re-run the LIVE PF trace on a few wells and confirm the dip_vs_gr_well.csv values
(rmse, dip_mag, med_gsens, sum_abs_motion, decomp_resid) are reproducible from the
actual particle filter, and that the EXACT decomposition |final E| == |Σmotion+Σpull|
holds at the trajectory level. This guards against the table being stale/fabricated.
"""
import sys
import numpy as np
import pandas as pd

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, f"{ROOT}/EXP/exp097")
sys.path.insert(0, f"{ROOT}/viz/PF_viz")
from dip_vs_gr import traced, process  # reuse exact trace logic
from micro import setup

df = pd.read_csv(f"{ROOT}/EXP/exp097/dip_vs_gr_well.csv")

# pick 3 of each mode
picks = []
for m in ["good", "easy_over", "diverge"]:
    picks += list(df[df["mode"] == m]["wid"].head(3))

print(f"{'wid':<12}{'mode':<10}{'rmse_csv':>9}{'rmse_re':>9}{'dip_csv':>9}{'dip_re':>9}"
      f"{'gs_csv':>8}{'gs_re':>8}{'resid_re':>9}")
maxresid = 0.0
for wid in picks:
    row = df[df["wid"] == wid].iloc[0]
    out = process((wid, row["mode"]))
    if out is None:
        print(f"{wid:<12} SETUP FAILED")
        continue
    agg, _ = out
    # decomposition identity at trajectory level
    resid = agg["decomp_resid"]
    maxresid = max(maxresid, abs(resid))
    print(f"{wid:<12}{row['mode']:<10}{row['rmse']:>9.2f}{agg['rmse']:>9.2f}"
          f"{row['mean_abs_diperr']:>9.4f}{agg['mean_abs_diperr']:>9.4f}"
          f"{row['med_gsens']:>8.3f}{agg['med_gsens']:>8.3f}{resid:>9.4f}")

print(f"\nmax |decomp_resid| over rechecked wells = {maxresid:.4f} ft")
print("(diverge uses worst-of-6 seeds; small RNG-path differences possible but the")
print(" decomposition identity must hold exactly per trajectory.)")
