#!/usr/bin/env python
"""ADVERSARIAL VERIFY of claim:
 "Error onset does NOT coincide with leaving the convex hull; most wells break
  away while still interpolating, ~2760ft before hull exit."
Analyst stats: corr(md_cross0,breakaway_md)=0.223; median(breakaway-hullexit)=-2760;
  67.7% break before exit; 3.7% coincident within 200ft; frcExt flat ~0.19.

INDEPENDENT RECOMPUTE -- DIFFERENT METHOD:
 * Build per-well sorted-by-md arrays directly (not via the analyst's cumsum-roll
   offset which has a subtle md alignment).
 * breakaway via TWO alternative detectors:
     (B1) ROLL=50ft window, thr=max(4, 2.0*first100)  (diff window+mult than 75/1.5/5)
     (B2) first md where |err_fin| ENTERS-and-STAYS: rolling-100ft mean > 6ft AND
          stays > base for the rest (persistence of breakaway) -- a change-point flavour.
 * hull-exit: recompute md_cross0 MYSELF from raw h>0 per well (do not trust pkl col),
   then cross-check vs pkl md_cross0.
 * correlation: Pearson + Spearman; diff distribution medians/p25/p75; frac before/after.
 * frcExt by band recomputed point-pooled.
"""
import numpy as np, pandas as pd

PT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp104/exp104_point.npz"
WL = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp104/exp104_well.pkl"

P = np.load(PT, allow_pickle=True)
md   = P["md_from_ps"].astype(np.float64)
h    = P["h"].astype(np.float64)
e_fin= P["err_fin"].astype(np.float64)
wid  = P["wid"].astype(str)
W = pd.read_pickle(WL)
N = len(md)
print(f"N pts={N:,}  wells={W.shape[0]}")

# group indices per well
order = np.argsort(wid, kind="stable")
wid_s = wid[order]; md_s = md[order]; h_s = h[order]; ef_s = e_fin[order]
uniq, starts = np.unique(wid_s, return_index=True)
starts = list(starts) + [len(wid_s)]

def roll_mean_md(x, y, win_ft):
    """rolling mean of y over a md-window of win_ft, evaluated AT each point i
    using points within [x_i-win, x_i]. x must be sorted asc. returns array same len."""
    out = np.empty(len(x))
    lo = 0
    csum = np.cumsum(np.insert(y, 0, 0))
    for i in range(len(x)):
        while x[i] - x[lo] > win_ft:
            lo += 1
        out[i] = (csum[i+1] - csum[lo]) / (i - lo + 1)
    return out

myc0 = {}     # my recomputed md_cross0
brk_B1 = {}
brk_B2 = {}
first100 = {}
for k, w in enumerate(uniq):
    s, t = starts[k], starts[k+1]
    x = md_s[s:t]; yh = h_s[s:t]; ye = np.abs(ef_s[s:t])
    o = np.argsort(x)
    x = x[o]; yh = yh[o]; ye = ye[o]
    n = len(x)
    # ---- hull exit: first md with h>0
    ex = np.where(yh > 0)[0]
    myc0[w] = x[ex[0]] if len(ex) else -1.0
    if n < 50:
        brk_B1[w] = np.nan; brk_B2[w] = np.nan; continue
    base = ye[:min(100, n)].mean()
    first100[w] = base
    # ---- B1: ROLL=50ft window, thr=max(4, 2*base)
    rm50 = roll_mean_md(x, ye, 50.0)
    thr1 = max(4.0, 2.0*base)
    i1 = np.where(rm50 > thr1)[0]
    brk_B1[w] = x[i1[0]] if len(i1) else np.nan
    # ---- B2: change-point flavour. rolling-100 mean > 6 AND stays elevated after
    rm100 = roll_mean_md(x, ye, 100.0)
    cand = np.where(rm100 > 6.0)[0]
    bk2 = np.nan
    for ci in cand:
        # require it to stay > 0.8*rm100[ci] (not a transient spike) for rest
        tail = rm100[ci:]
        if np.median(tail) > 0.8*rm100[ci]*0.5 and tail.mean() > 4.0:
            bk2 = x[ci]; break
    brk_B2[w] = bk2

W2 = W.copy()
W2["myc0"]   = pd.Series(myc0)
W2["b1"]     = pd.Series(brk_B1)
W2["b2"]     = pd.Series(brk_B2)

# sanity: my md_cross0 vs pkl md_cross0
both_c = W2[(W2["md_cross0"]>0) & (W2["myc0"]>0)]
print(f"\nmd_cross0 (pkl) vs my recompute: corr={np.corrcoef(both_c['md_cross0'],both_c['myc0'])[0,1]:.4f} "
      f"max|diff|={(both_c['md_cross0']-both_c['myc0']).abs().max():.1f}ft  (should be ~0)")
print(f"  wells exit hull: pkl={ (W2['md_cross0']>0).sum() }  mine={ (W2['myc0']>0).sum() }")

for tag, col in [("B1(50ft,2x,4)", "b1"), ("B2(changepoint)", "b2")]:
    bk = W2.dropna(subset=[col])
    print(f"\n===== detector {tag}: breaks={len(bk)} / {len(W2)} =====")
    print(f"  breakaway_md median={bk[col].median():.0f} p25={bk[col].quantile(.25):.0f} p75={bk[col].quantile(.75):.0f}")
    both = W2[(W2["myc0"]>0) & W2[col].notna()].copy()
    print(f"  wells BOTH exit-hull AND break: {len(both)}")
    if len(both) > 5:
        r  = np.corrcoef(both["myc0"], both[col])[0,1]
        rs = both[["myc0",col]].corr(method="spearman").iloc[0,1]
        diff = both[col] - both["myc0"]
        print(f"  corr(md_cross0,breakaway)={r:.3f}  spearman={rs:.3f}")
        print(f"  (breakaway - hull_exit): median={diff.median():+.0f}  mean={diff.mean():+.0f}  "
              f"p25={diff.quantile(.25):+.0f} p75={diff.quantile(.75):+.0f}")
        print(f"  frac break BEFORE exit (diff<0)={np.mean(diff<0):.3f}  AFTER={np.mean(diff>0):.3f}  "
              f"coincident|diff|<=200={np.mean(np.abs(diff)<=200):.3f}")

# ---- frcExt across md bands (point-pooled, 500ft bins -- coarser than analyst 100ft)
print("\n===== frac_extrap by md band (500ft bins, point-pooled) =====")
edges = np.arange(0, 3501, 500)
for b in range(len(edges)-1):
    m = (md>=edges[b]) & (md<edges[b+1])
    if m.sum()==0: continue
    print(f"  {edges[b]:5.0f}-{edges[b+1]:<5.0f}  n={m.sum():>9,}  frcExt={np.mean(h[m]>0):.3f}  |err_fin|={np.mean(np.abs(e_fin[m])):.2f}")
print(f"  overall frcExt={np.mean(h>0):.3f}")
