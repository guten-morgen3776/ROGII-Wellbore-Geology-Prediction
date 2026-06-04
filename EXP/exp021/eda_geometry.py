"""
exp021 — Part 0: offset point-cloud geometry EDA.

Goal: measure the spatial facts that determine whether/which kriging can help and
how to bin variograms:
  - well spacing (target -> K nearest offset wells), spatial extent
  - horizontal-section azimuths (does the cloud sample directions evenly?)
  - formation depth variation: across wells (trend) vs along a well (within)
  - **detrended residual structure**: after removing a 1st-order plane (per
    K-neighbour cloud, per formation), how big is the residual std vs the trend?
    If residuals ~ pure noise => kriging (OK/UK) cannot beat the plane.

Mirrors exp004's reference construction so numbers are directly comparable.
"""
from __future__ import annotations
import glob, os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "input"
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
STEP = 25
K = 3

files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
print(f"train wells: {len(files)}")

# --- build reference exactly like exp004 ---
recs = []
clouds = {}  # w -> dict(X,Y, form arrays)
for f in files:
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
    rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
    for c in FORMS:
        rec[c] = df[c].median()
    recs.append(rec)
    ds = df.iloc[::STEP]
    clouds[w] = {"X": ds.X.values, "Y": ds.Y.values,
                 **{c: ds[c].values for c in FORMS}}
ref = pd.DataFrame(recs).set_index("w")
print(f"\nspatial extent: X [{ref.mx.min():.0f}, {ref.mx.max():.0f}] "
      f"span {ref.mx.max()-ref.mx.min():.0f} ft;  "
      f"Y [{ref.my.min():.0f}, {ref.my.max():.0f}] span {ref.my.max()-ref.my.min():.0f} ft")

# --- well spacing: target -> nearest neighbours ---
mx, my = ref.mx.values, ref.my.values
d1, d3, dk = [], [], []
for i in range(len(ref)):
    dd = np.sort(np.hypot(mx - mx[i], my - my[i]))
    d1.append(dd[1]); d3.append(dd[3] if len(dd) > 3 else dd[-1])
print("\n[well spacing] dist to nearest offset well (ft): "
      f"median={np.median(d1):.0f}  p10={np.percentile(d1,10):.0f}  p90={np.percentile(d1,90):.0f}")
print("[well spacing] dist to 3rd-nearest (K=3 edge) (ft): "
      f"median={np.median(d3):.0f}  p10={np.percentile(d3,10):.0f}  p90={np.percentile(d3,90):.0f}")

# --- horizontal-section azimuth per well (PCA major axis of its XY cloud) ---
azis = []
for w, cl in clouds.items():
    X, Y = cl["X"], cl["Y"]
    if len(X) < 5:
        continue
    C = np.cov(np.c_[X - X.mean(), Y - Y.mean()].T)
    evals, evecs = np.linalg.eigh(C)
    v = evecs[:, -1]
    az = np.degrees(np.arctan2(v[1], v[0])) % 180.0  # 0..180 (undirected)
    azis.append(az)
azis = np.array(azis)
hist, edges = np.histogram(azis, bins=12, range=(0, 180))
print("\n[azimuth] horizontal-section orientations (deg, undirected, PCA major axis):")
for h, e0, e1 in zip(hist, edges[:-1], edges[1:]):
    print(f"   {e0:3.0f}-{e1:3.0f}: {h:4d}  {'#'*int(40*h/hist.max())}")
print(f"   -> {'STRONGLY ALIGNED' if hist.max()/hist.sum()>0.35 else 'spread'}; "
      f"this biases *directional* variograms (pairs concentrate along well azimuths).")

# --- trend vs within-well variation, and detrended residual size ---
# For a sample of target wells, replicate exp004's K=3 cloud and 1st-order plane,
# then measure residual std (the part kriging could model) vs trend slope magnitude.
rng = np.random.default_rng(0)
sample = rng.choice(ref.index.values, size=min(150, len(ref)), replace=False)
res_std = {c: [] for c in FORMS}        # std of residual after plane fit (ft)
trend_amp = {c: [] for c in FORMS}      # plane variation across the cloud (ft)
within_std = {c: [] for c in FORMS}     # per-well std of formation depth (ft)
for w in sample:
    tx, ty = ref.at[w, "mx"], ref.at[w, "my"]
    oth = ref.drop(index=w)
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = oth.index.values[np.argsort(dd)[:K]]
    nX = np.concatenate([clouds[n]["X"] for n in nbw])
    nY = np.concatenate([clouds[n]["Y"] for n in nbw])
    for c in FORMS:
        fv = np.concatenate([clouds[n][c] for n in nbw])
        m = np.isfinite(fv)
        if m.sum() < 10:
            continue
        A = np.c_[nX[m], nY[m], np.ones(m.sum())]
        coef, *_ = np.linalg.lstsq(A, fv[m], rcond=None)
        fit = A @ coef
        res_std[c].append(np.std(fv[m] - fit))
        trend_amp[c].append(np.ptp(fit))
        for n in nbw:
            ww = clouds[n][c]
            ww = ww[np.isfinite(ww)]
            if len(ww) > 2:
                within_std[c].append(np.std(ww))

print("\n[structure] per-formation, over sampled K=3 clouds (ft):")
print(f"   {'form':6s} {'plane_resid_std':>16s} {'trend_amp(ptp)':>16s} {'resid/amp':>10s} {'within_well_std':>16s}")
for c in FORMS:
    rs = np.median(res_std[c]); ta = np.median(trend_amp[c]); ws = np.median(within_std[c])
    print(f"   {c:6s} {rs:16.2f} {ta:16.2f} {rs/ta:10.3f} {ws:16.2f}")
print("\n  resid/amp small => trend dominates (UK natural). resid_std large & spatially")
print("  structured => kriging can add; if resid ~ white noise => kriging ~ plane.")
