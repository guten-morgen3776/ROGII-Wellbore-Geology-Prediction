"""
C2-crosswell verification with CONFOUND lens.
Claim: two DIFFERENT wells within ~75ft disagree on formation-top depth by
RMS ~15ft (semivariance ~110-120 at <75ft lag), implying per-well sigma ~10ft.
Nugget fit: c0=61.7 -> sqrt(2*c0)=11.1ft RMS, sqrt(c0)=7.85ft.

CONFOUND: cross_well_nugget() uses RAW formation values (no detrend) despite its
docstring. The fitted nugget (c0=61.7) is on LOCALLY-PLANE-DETRENDED residuals.
Regional dip means two wells 75ft apart in (X,Y) sit at different surface depths.
We test raw vs detrended, and whether small-lag bins are well-dominated.
"""
import sys, glob
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E
from scipy.spatial import cKDTree

ROOT = HERE.parents[1]; INPUT = ROOT / "input"
DOM = "EGFDL"
rng = np.random.default_rng(0)

files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
print(f"train files: {len(files)}")
ref, cloud, clouds = E.build_reference(files)

# Build pooled point cloud (ALL wells, formation EGFDL) with well id
wells = list(clouds.keys())
Xs, Ys, Vs, Ws = [], [], [], []
for i, w in enumerate(wells):
    c = clouds[w]; v = c[DOM]; mm = np.isfinite(v)
    Xs.append(c["X"][mm]); Ys.append(c["Y"][mm]); Vs.append(v[mm]); Ws.append(np.full(mm.sum(), i))
Xs = np.concatenate(Xs); Ys = np.concatenate(Ys); Vs = np.concatenate(Vs); Ws = np.concatenate(Ws)
print(f"pooled pts: {len(Xs)} from {len(wells)} wells")

tree = cKDTree(np.c_[Xs, Ys])

def crosswell_sv(detrend_radius=None, label=""):
    """Cross-well semivariance in small lag bins.
    detrend_radius: if set, subtract a local plane fit (within this radius, per point's
    well-neighborhood) -- approximated by global per-well plane removal is wrong, so we
    do a proper local-plane detrend over the WHOLE pooled cloud using a moving regional
    trend (low-order global plane on X,Y) as a first cut, AND a finer local one."""
    bins = np.array([0, 25, 50, 75, 100, 150, 250, 500, 1000], float)
    # collect close cross-well pairs up to 1000ft
    pairs = tree.query_pairs(r=1000, output_type="ndarray")
    diffw = Ws[pairs[:, 0]] != Ws[pairs[:, 1]]
    pairs = pairs[diffw]
    if len(pairs) > 4_000_000:
        pairs = pairs[rng.choice(len(pairs), 4_000_000, replace=False)]
    i0, i1 = pairs[:, 0], pairs[:, 1]
    hh = np.hypot(Xs[i0] - Xs[i1], Ys[i0] - Ys[i1])
    V = Vs
    gg = 0.5 * (V[i0] - V[i1]) ** 2
    idx = np.digitize(hh, bins) - 1
    print(f"\n--- {label} ({len(pairs)} cross-well pairs <=1000ft) ---")
    for b in range(len(bins) - 1):
        mb = idx == b
        if mb.sum() > 50:
            sv = gg[mb].mean(); rms = np.sqrt(2 * sv)
            print(f"  lag {bins[b]:4.0f}-{bins[b+1]:4.0f}ft  gamma={sv:7.1f}  RMSdiff={rms:6.2f}ft  pairs={mb.sum()}")
    return pairs, hh, gg, idx, bins

# ---- A) RAW (no detrend), exactly what cross_well_nugget does ----
pairs, hh, gg, idx, bins = crosswell_sv(label="RAW (regional dip INCLUDED)")

# ---- B) DETREND by global plane on (X,Y) over the WHOLE cloud (removes basin dip) ----
A = np.c_[Xs - Xs.mean(), Ys - Ys.mean(), np.ones(len(Xs))]
coef, *_ = np.linalg.lstsq(A, Vs, rcond=None)
resid_g = Vs - A @ coef
Vg = resid_g
gg_g = 0.5 * (Vg[pairs[:, 0]] - Vg[pairs[:, 1]]) ** 2
print(f"\n--- B) GLOBAL plane detrend (single plane whole basin) ---")
print(f"  global plane slope: dV/dX={coef[0]*1000:.3f} per 1000ft, dV/dY={coef[1]*1000:.3f} per 1000ft; resid std={resid_g.std():.2f}")
for b in range(len(bins) - 1):
    mb = idx == b
    if mb.sum() > 50:
        sv = gg_g[mb].mean(); rms = np.sqrt(2 * sv)
        print(f"  lag {bins[b]:4.0f}-{bins[b+1]:4.0f}ft  gamma={sv:7.1f}  RMSdiff={rms:6.2f}ft  pairs={mb.sum()}")

# ---- C) LOCAL plane detrend (the variogram-fit preprocessing): per K=4-neighbor cloud ----
# Replicate fit_global_variograms exactly: for sampled anchor wells, gather K nearest
# wells' clouds, fit local plane, compute residual variogram, but keep CROSS-WELL only.
print("\n--- C) LOCAL plane detrend per K=4 neighbor group (variogram-fit style), CROSS-WELL pairs only ---")
K = 4
sample = rng.choice(ref.index.values, size=min(150, len(ref)), replace=False)
bins2 = np.array([0, 25, 50, 75, 100, 150, 250, 500, 1000], float)
acc_sum = np.zeros(len(bins2) - 1); acc_cnt = np.zeros(len(bins2) - 1, int)
for w in sample:
    tx, ty = ref.at[w, "mx"], ref.at[w, "my"]
    oth = ref.drop(index=w)
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = oth.index.values[np.argsort(dd)[:K]]
    Xc = np.concatenate([clouds[n]["X"] for n in nbw])
    Yc = np.concatenate([clouds[n]["Y"] for n in nbw])
    Wc = np.concatenate([np.full(len(clouds[n]["X"]), j) for j, n in enumerate(nbw)])
    v = np.concatenate([clouds[n][DOM] for n in nbw])
    m = np.isfinite(v)
    Xc, Yc, vc, Wc = Xc[m], Yc[m], v[m], Wc[m]
    if len(Xc) < 50:
        continue
    Apl = np.c_[Xc, Yc, np.ones(len(Xc))]
    cf, *_ = np.linalg.lstsq(Apl, vc, rcond=None)
    r = vc - Apl @ cf
    iu, ju = np.triu_indices(len(Xc), k=1)
    if len(iu) > 400_000:
        pick = rng.choice(len(iu), 400_000, replace=False); iu, ju = iu[pick], ju[pick]
    cross = Wc[iu] != Wc[ju]
    iu, ju = iu[cross], ju[cross]
    h = np.hypot(Xc[iu] - Xc[ju], Yc[iu] - Yc[ju])
    sv = 0.5 * (r[iu] - r[ju]) ** 2
    di = np.digitize(h, bins2) - 1
    for b in range(len(bins2) - 1):
        mb = di == b
        if mb.sum():
            acc_sum[b] += sv[mb].sum(); acc_cnt[b] += int(mb.sum())
for b in range(len(bins2) - 1):
    if acc_cnt[b] > 50:
        sv = acc_sum[b] / acc_cnt[b]; rms = np.sqrt(2 * sv)
        print(f"  lag {bins2[b]:4.0f}-{bins2[b+1]:4.0f}ft  gamma={sv:7.1f}  RMSdiff={rms:6.2f}ft  pairs={acc_cnt[b]}")

# ---- D) CONFOUND check: is the <75ft bin dominated by a few wells? ----
print("\n--- D) Is the <75ft RAW cross-well bin dominated by few wells/pairs? ---")
small = idx <= 2  # lag 0-75ft
sp = pairs[small]
w0 = Ws[sp[:, 0]]; w1 = Ws[sp[:, 1]]
allw = np.concatenate([w0, w1])
uniq, cnts = np.unique(allw, return_counts=True)
order = np.argsort(cnts)[::-1]
tot = cnts.sum()
print(f"  <75ft cross-well pairs: {small.sum()}, distinct wells involved: {len(uniq)}")
print(f"  top-5 wells share of pair-endpoints: {cnts[order[:5]].sum()/tot*100:.1f}%")
print(f"  top-20 wells share: {cnts[order[:20]].sum()/tot*100:.1f}%")
# semivariance excluding top wells
gg_small = gg[small]
topset = set(uniq[order[:20]].tolist())
keep = ~np.isin(w0, list(topset)) & ~np.isin(w1, list(topset))
if keep.sum() > 50:
    print(f"  RAW gamma <75ft excluding top-20 wells: {gg_small[keep].mean():.1f} (vs all {gg_small.mean():.1f})")

# ---- E) reconcile: what RMS does the FITTED nugget c0=61.7 predict? ----
print("\n--- E) reconcile with fitted nugget ---")
print(f"  fitted c0(nugget)=61.7 -> RMS cross-well at 0 lag = sqrt(2*61.7) = {np.sqrt(2*61.7):.2f}ft")
print(f"  sqrt(c0) (per-well sigma if nugget were pure measurement) = {np.sqrt(61.7):.2f}ft")
