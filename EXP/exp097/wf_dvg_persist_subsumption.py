#!/usr/bin/env python
"""exp097: nail down whether 'difficulty (persist_rmse) is SUBSUMED by motion' holds.

Prior verdict claims partial(persist, pf_rmse | motion) ~= -0.01 => difficulty adds
nothing once dip-error is known. But raw-OLS gave +0.42. Which is right, and does the
'subsumption' claim survive?

We dissect:
 (a) the rank vs raw discrepancy source (nonlinearity / tail leverage)
 (b) symmetric partials on BOTH outcomes with BOTH metric scales
 (c) variance-partitioning via OLS R^2 (does adding persist to a motion-only model
     improve fit, and vice versa?) -- the cleanest 'who subsumes whom' test.
 (d) worst-well ranking already showed persist wins; quantify lift overlap.
"""
import numpy as np
import pandas as pd
from scipy import stats

BASE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
dvg = pd.read_csv(f"{BASE}/EXP/exp097/dip_vs_gr_well.csv")
wm = pd.read_csv(f"{BASE}/EXP/exp096/well_metrics.csv")
m = dvg.merge(wm[["wid", "pf_rmse", "persist_rmse", "pos_range_eval"]], on="wid")
print(f"n={len(m)}")

def r2(y, X):
    X = np.column_stack([np.ones(len(y))] + [X[c].values for c in X.columns]) if isinstance(X, pd.DataFrame) else X
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = np.sum((y - pred)**2); ss_tot = np.sum((y - y.mean())**2)
    return 1 - ss_res/ss_tot

print("\n=== (c) variance partition: incremental R^2 (raw and log outcome) ===")
for outcome in ["pf_rmse", "rmse"]:
    for scale in ["raw", "log"]:
        y = np.log(m[outcome].values) if scale == "log" else m[outcome].values
        r2_m = r2(y, m[["sum_abs_motion"]])
        r2_p = r2(y, m[["persist_rmse"]])
        r2_mp = r2(y, m[["sum_abs_motion", "persist_rmse"]])
        inc_p = r2_mp - r2_m   # persist adds on top of motion
        inc_m = r2_mp - r2_p   # motion adds on top of persist
        print(f"  {outcome:8s}[{scale}]: R2(motion)={r2_m:.3f} R2(persist)={r2_p:.3f} R2(both)={r2_mp:.3f}"
              f"  | persist adds {inc_p:+.3f}, motion adds {inc_m:+.3f}")

print("\n=== (a) rank vs raw partial, both outcomes, both directions ===")
def prank(x, y, z):
    rx, ry, rz = (stats.rankdata(m[c]) for c in (x, y, z))
    rxy=np.corrcoef(rx,ry)[0,1]; rxz=np.corrcoef(rx,rz)[0,1]; ryz=np.corrcoef(ry,rz)[0,1]
    return (rxy-rxz*ryz)/np.sqrt((1-rxz**2)*(1-ryz**2))
def praw(x, y, z, log=False):
    Y = np.log(m[y]) if log else m[y].values
    Z = np.column_stack([np.ones(len(m)), m[z].values])
    ex = m[x].values - Z@np.linalg.lstsq(Z, m[x].values, rcond=None)[0]
    ey = Y - Z@np.linalg.lstsq(Z, Y, rcond=None)[0]
    return stats.pearsonr(ex, ey)[0]
for out in ["pf_rmse", "rmse"]:
    print(f"  -- {out} --")
    print(f"    persist|motion: rank={prank('persist_rmse',out,'sum_abs_motion'):+.3f} "
          f"raw={praw('persist_rmse',out,'sum_abs_motion'):+.3f} "
          f"rawlog={praw('persist_rmse',out,'sum_abs_motion',log=True):+.3f}")
    print(f"    motion|persist: rank={prank('sum_abs_motion',out,'persist_rmse'):+.3f} "
          f"raw={praw('sum_abs_motion',out,'persist_rmse'):+.3f} "
          f"rawlog={praw('sum_abs_motion',out,'persist_rmse',log=True):+.3f}")

print("\n=== (b) why rank disagrees with raw: persist_rmse vs pf_rmse shape ===")
# Is the rank-null an artifact of persist_rmse being a near-monotone transform of
# something motion already captures? check raw vs rank corr of persist with motion.
print(f"  spearman(persist, motion)={stats.spearmanr(m.persist_rmse, m.sum_abs_motion)[0]:+.3f}"
      f"  pearson(persist, motion)={stats.pearsonr(m.persist_rmse, m.sum_abs_motion)[0]:+.3f}")
print(f"  spearman(persist, pf_rmse)={stats.spearmanr(m.persist_rmse, m.pf_rmse)[0]:+.3f}"
      f"  pearson(persist, pf_rmse)={stats.pearsonr(m.persist_rmse, m.pf_rmse)[0]:+.3f}")

print("\n=== verdict-relevant summary ===")
print("If incremental R^2 'persist adds' is sizeable on RAW pf_rmse, the claim that")
print("difficulty is FULLY subsumed by dip-error is too strong; both contribute.")
