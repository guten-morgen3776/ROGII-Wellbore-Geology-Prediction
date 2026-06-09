"""
Second pass: interpret the template-match D* signal.
Loads _verify_tmatch_Dstar.npz (computed by _verify_tmatch.py).

Questions:
 (1) GLOBAL-beta vs PER-WELL-beta ceiling: if per-well in-sample regression of e on D* (each well its
     own slope+intercept) reduces RMSE a lot but the single global beta does not, the signal is
     real-but-sign/scale-inconsistent across wells => NOT transferable (LSTM can't learn it leak-free).
 (2) per-well-DEMEANED D*: does removing the per-well mean of D* (a free constant) change the
     transferable corr? (the constant is the bulk-shift part that lin2 already half-owns.)
 (3) sign agreement: among wells, what fraction have corr(e,D*)>0 with the SAME sign the global
     regression would exploit, and how big is the |corr| for the strong ones.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
z = np.load(HERE / "exp036b_implied.npz", allow_pickle=True)
bounds = [(str(w), int(a), int(b)) for w, a, b in z["bounds"]]
e = z["e"].astype(np.float64)
M = len(e)
base = float(np.sqrt(np.mean(e ** 2)))
dz = np.load(HERE / "_verify_tmatch_Dstar.npz")


def pooled(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def per_well_ceiling(x):
    """Each well: e -= (a*x+b) in-sample (OLS). Returns pooled RMSE of residual + sign stats."""
    ec = e.copy()
    slopes = []
    for wid, a, b in bounds:
        if b - a < 50:
            continue
        xa = x[a:b].astype(np.float64)
        ea = e[a:b]
        m = np.isfinite(xa)
        if m.sum() < 30 or np.std(xa[m]) < 1e-9:
            continue
        X = np.column_stack([xa[m], np.ones(m.sum())])
        coef, *_ = np.linalg.lstsq(X, ea[m], rcond=None)
        slopes.append(coef[0])
        pred = np.zeros(b - a)
        pred[m] = X @ coef
        ec[a:b] = ea - pred
    slopes = np.array(slopes)
    return pooled(ec), slopes


def global_beta_demeaned(x):
    """Single global slope on per-well-demeaned (x,e). Removes free per-well constants from BOTH."""
    xc = np.full(M, np.nan)
    ec = np.full(M, np.nan)
    for wid, a, b in bounds:
        if b - a < 50:
            continue
        xa = x[a:b].astype(np.float64)
        m = np.isfinite(xa)
        if m.sum() < 30 or np.std(xa[m]) < 1e-9:
            continue
        xc[a:b] = xa - np.nanmean(xa)
        ec[a:b] = e[a:b] - np.mean(e[a:b])
    mm = np.isfinite(xc) & np.isfinite(ec)
    den = float(np.sum(xc[mm] ** 2))
    beta = float(np.sum(xc[mm] * ec[mm]) / den) if den > 1e-9 else 0.0
    pred = np.zeros(M)
    pred[mm] = beta * xc[mm]
    # residual only over usable region; report on full e with pred=0 elsewhere
    full = e.copy()
    full[mm] = e[mm] - pred[mm]
    return pooled(full), beta


print(f"=== base lin2 residual = {base:.4f} ===\n")
print(f"{'feature':>12} | {'global-β demean RMSE':>20} | {'per-well ceiling RMSE':>21} | {'+slope%':>8} | {'median slope':>12}")
for key in sorted(dz.files):
    x = dz[key].astype(np.float64)
    r_gd, beta = global_beta_demeaned(x)
    r_ceil, slopes = per_well_ceiling(x)
    print(f"{key:>12} | {r_gd:>14.4f} (β{beta:+.3f}) | {r_ceil:>21.4f} | "
          f"{np.mean(slopes > 0):>8.1%} | {np.median(slopes):>+12.4f}")

print("\nInterpretation:")
print(" - global-β demean RMSE  : the LEAK-FREE transferable reduction (single slope, per-well const removed).")
print(" - per-well ceiling RMSE : in-sample per-well slope+intercept (LEAKY upper bound; what a perfect")
print("                           per-well-adapted model could do IF sign were knowable).")
print(" - +slope%               : fraction of wells whose own best slope is positive (sign consistency).")
print("   If per-well ceiling << global-β but +slope% ~50%, signal is real but sign-scrambled = non-transferable.")
