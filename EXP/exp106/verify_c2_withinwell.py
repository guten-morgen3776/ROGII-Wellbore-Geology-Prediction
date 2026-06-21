"""
C2 lens part 2: is the small-lag disagreement CROSS-WELL specific (the claim's
'two DIFFERENT wells disagree'), or do SAME-well points at the same lag disagree
just as much? If within-well gamma ~ cross-well gamma at small lag, then the
'cross-well inconsistency' framing is wrong: it's just surface variability /
roughness sampled at small lag, not a per-well registration offset.

Also: the fitted nugget c0=61.7 comes from the exponential model fit over ALL lags.
Compare to raw empirical small-lag gamma (all pairs, within+cross).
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
ref, cloud, clouds = E.build_reference(files)
wells = list(clouds.keys())
Xs, Ys, Vs, Ws = [], [], [], []
for i, w in enumerate(wells):
    c = clouds[w]; v = c[DOM]; mm = np.isfinite(v)
    Xs.append(c["X"][mm]); Ys.append(c["Y"][mm]); Vs.append(v[mm]); Ws.append(np.full(mm.sum(), i))
Xs = np.concatenate(Xs); Ys = np.concatenate(Ys); Vs = np.concatenate(Vs); Ws = np.concatenate(Ws)
tree = cKDTree(np.c_[Xs, Ys])
pairs = tree.query_pairs(r=200, output_type="ndarray")
i0, i1 = pairs[:, 0], pairs[:, 1]
hh = np.hypot(Xs[i0] - Xs[i1], Ys[i0] - Ys[i1])
gg = 0.5 * (Vs[i0] - Vs[i1]) ** 2
same = Ws[i0] == Ws[i1]
bins = np.array([0, 25, 50, 75, 100, 150, 200], float)
idx = np.digitize(hh, bins) - 1
print("lag-bin     within-well_gamma(RMS)    cross-well_gamma(RMS)")
for b in range(len(bins) - 1):
    mb = idx == b
    ms = mb & same; mc = mb & (~same)
    sw = gg[ms].mean() if ms.sum() > 30 else np.nan
    sc = gg[mc].mean() if mc.sum() > 30 else np.nan
    print(f"  {bins[b]:3.0f}-{bins[b+1]:3.0f}ft   within={sw:7.1f}({np.sqrt(2*sw):5.2f}ft, n={ms.sum()})   "
          f"cross={sc:7.1f}({np.sqrt(2*sc):5.2f}ft, n={mc.sum()})")

# Same-well, very short lag (consecutive 5ft-step downsampled points along a well):
# this is pure within-surface variability at ~5-15ft, the true 'nugget-ish' floor.
print("\nSame-well short-lag (true surface micro-variability):")
ms2 = same & (hh < 25)
print(f"  same-well <25ft: gamma={gg[ms2].mean():.1f}  RMS={np.sqrt(2*gg[ms2].mean()):.2f}ft  n={ms2.sum()}")
