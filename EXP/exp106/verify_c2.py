"""
Independent verification of CLAIM C2-crosswell:
"nugget origin = cross-well inconsistency: two DIFFERENT wells within ~75ft
disagree on formation-top depth by RMS ~15ft (semivariance ~110-120 at <75ft lag),
implying per-well unpredictable sigma ~10ft."

DIFFERENT method than the original script:
 - use ALL wells (not 150 random sample)
 - finer near-lag bins (0-25,25-50,50-75,75-100,...) to populate <75ft
 - rebuild cross-well empirical semivariogram BOTH raw and with LOCAL-PLANE
   DETRENDING (fit a plane to each well's own cloud, subtract, then compare
   the residual formation-top values across wells at matching XY).
 - cross-check: also compute it on the FULL surface (-Z+form) to be safe.
 - reconcile RMS-diff at <75ft against nugget c0=61.7 (sqrt=7.85ft) and against
   the implied per-well sigma = sqrt(c0/2) if nugget is two-well measurement noise.
"""
import glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
DOM = "EGFDL"
STEP = 20  # match exp021 STEP for cloud subsampling? check below

# match exp021 STEP
sys.path.insert(0, str(ROOT / "EXP" / "exp021"))
import exp021_offset_uk as E
STEP = E.STEP
print(f"[cfg] exp021 STEP={STEP}")

files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
print(f"[cfg] n wells={len(files)}")

# Build per-well clouds: X, Y, form(EGFDL), surf(-Z+form)
Xs, Ys, Vform, Vsurf, Wid = [], [], [], [], []
# also store per-well plane-detrended form residual
Vform_dt = []
for wi, f in enumerate(files):
    df = pd.read_csv(f, usecols=["X", "Y", "Z", DOM])
    df = df.dropna(subset=["X", "Y", "Z", DOM])
    ds = df.iloc[::STEP]
    x = ds.X.values.astype(float); y = ds.Y.values.astype(float)
    form = ds[DOM].values.astype(float)
    surf = -ds.Z.values.astype(float) + form
    n = len(x)
    if n < 5:
        continue
    # local plane fit on this well's own (x,y)->form, subtract
    A = np.c_[np.ones(n), x - x.mean(), y - y.mean()]
    try:
        coef, *_ = np.linalg.lstsq(A, form, rcond=None)
        form_dt = form - A @ coef
    except Exception:
        form_dt = form - form.mean()
    Xs.append(x); Ys.append(y); Vform.append(form); Vsurf.append(surf)
    Vform_dt.append(form_dt); Wid.append(np.full(n, wi))

Xs = np.concatenate(Xs); Ys = np.concatenate(Ys)
Vform = np.concatenate(Vform); Vsurf = np.concatenate(Vsurf)
Vform_dt = np.concatenate(Vform_dt); Wid = np.concatenate(Wid)
print(f"[cfg] total cloud points={len(Xs)}")

tree = cKDTree(np.c_[Xs, Ys])

def crosswell_svario(values, label, rmax=400, finebins=None):
    """empirical cross-well semivariogram, different-well pairs only."""
    if finebins is None:
        finebins = np.array([0, 25, 50, 75, 100, 150, 200, 300, 400], float)
    pairs = tree.query_pairs(r=rmax, output_type="ndarray")
    diffw = Wid[pairs[:, 0]] != Wid[pairs[:, 1]]
    pairs = pairs[diffw]
    hh = np.hypot(Xs[pairs[:, 0]] - Xs[pairs[:, 1]],
                  Ys[pairs[:, 0]] - Ys[pairs[:, 1]])
    gg = 0.5 * (values[pairs[:, 0]] - values[pairs[:, 1]]) ** 2
    idx = np.digitize(hh, finebins) - 1
    print(f"\n[{label}] cross-well semivariogram (different wells only), all {len(files)} wells")
    rows = []
    for b in range(len(finebins) - 1):
        mb = idx == b
        if mb.sum() > 0:
            semiv = float(gg[mb].mean())
            # also robust (Cressie-Hawkins-ish via median of |diff|)
            med_abs = float(np.median(np.abs(values[pairs[:, 0]][mb] - values[pairs[:, 1]][mb])))
            rmsd = float(np.sqrt(semiv * 2))
            lag = 0.5 * (finebins[b] + finebins[b + 1])
            rows.append((lag, semiv, rmsd, med_abs, int(mb.sum())))
            print(f"  lag {finebins[b]:5.0f}-{finebins[b+1]:5.0f} (mid {lag:5.0f})  "
                  f"gamma={semiv:8.1f}  RMSdiff={rmsd:7.2f}ft  medAbs={med_abs:6.2f}  pairs={mb.sum()}")
    return rows

# 1) raw form
r_raw = crosswell_svario(Vform, "RAW form(EGFDL)")
# 2) plane-detrended form (removes large-scale dip, isolates true near-zero-lag disagreement)
r_dt = crosswell_svario(Vform_dt, "PLANE-DETRENDED form")
# 3) full surface -Z+form
r_surf = crosswell_svario(Vsurf, "RAW surface (-Z+form)")

# Per-well-weighted alternative for the <75ft bin: avoid one dense well dominating.
def perwell_weighted_nearbin(values, rmax=75):
    pairs = tree.query_pairs(r=rmax, output_type="ndarray")
    diffw = Wid[pairs[:, 0]] != Wid[pairs[:, 1]]
    pairs = pairs[diffw]
    gg = 0.5 * (values[pairs[:, 0]] - values[pairs[:, 1]]) ** 2
    # weight each pair by 1 / (count of pairs involving the well-pair)
    wp = np.minimum(Wid[pairs[:, 0]], Wid[pairs[:, 1]]) * 100000 + \
         np.maximum(Wid[pairs[:, 0]], Wid[pairs[:, 1]])
    uniq, inv, cnt = np.unique(wp, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]
    semiv_w = float(np.sum(gg * w) / np.sum(w))
    semiv_pool = float(gg.mean())
    n_wellpairs = len(uniq)
    return semiv_pool, semiv_w, len(gg), n_wellpairs

sp, sw, npair, nwp = perwell_weighted_nearbin(Vform, 75)
print(f"\n[<75ft, RAW form] pooled gamma={sp:.1f} (RMSdiff={np.sqrt(2*sp):.2f}ft) | "
      f"well-pair-weighted gamma={sw:.1f} (RMSdiff={np.sqrt(2*sw):.2f}ft) | "
      f"pairs={npair} from {nwp} distinct well-pairs")
spd, swd, npd, nwpd = perwell_weighted_nearbin(Vform_dt, 75)
print(f"[<75ft, DETREND ] pooled gamma={spd:.1f} (RMSdiff={np.sqrt(2*spd):.2f}ft) | "
      f"well-pair-weighted gamma={swd:.1f} (RMSdiff={np.sqrt(2*swd):.2f}ft) | "
      f"pairs={npd} from {nwpd} distinct well-pairs")

# Reconcile vs nugget
c0 = 61.7
print(f"\n[reconcile] variogram nugget c0={c0} sqrt(c0)={np.sqrt(c0):.2f}ft")
print(f"   If nugget = cross-well disagreement, gamma(0+) should ~= c0={c0}.")
print(f"   Claim says gamma <75ft ~ 110-120, RMSdiff ~15ft, per-well sigma~10ft.")
print(f"   (per-well sigma from gamma: sigma = sqrt(gamma) since gamma=0.5*E[(a-b)^2]=sigma^2 if a,b iid)")
