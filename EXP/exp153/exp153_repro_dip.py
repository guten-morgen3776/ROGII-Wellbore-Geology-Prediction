"""
exp153 step1: Reproduce exp116's clean dip formula honest CV (~12.15) from scratch,
aligned to the shared harness target/well ordering, in DELTA space.

Formula (exp116, confirmed):
  pred_delta(MD) = -c * ( dZ(MD) - b_drill * dN(MD) )
    dZ = Z(MD) - Z(PS)         known vertical change (eval zone)
    dN = MD - MD_PS            along-hole displacement since PS  (=md_since)
    b_drill = neighbor-estimated structural dip projected on drilling azimuth (leak-free, LOO)
    c = shrinkage (~0.6)
  TVT_pred = TVT_PS + pred_delta.

We rebuild b_am1 per well from train (leak: only used as NEIGHBOR reference for OTHER wells),
estimate b_drill by LOO azimuth projection (K neighbors), and evaluate pooled honest RMSE
against harness target.
"""
import os, glob, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp152")); import harness as H
TRAIN = os.path.join(ROOT, "input/train")

D = H.load()
well = D["well"]; target = D["target"]; md_since = D["md_since"]; dz = D["dz"]
# per-well eval slices in harness order
uniq, first_idx = np.unique(well, return_index=True)
order = np.argsort(first_idx)
cases_h = uniq[order]                          # wells in harness block order
# build index map: for each well, contiguous slice
slices = {}
start = 0
# well is contiguous in harness; find boundaries
bnd = np.where(well[1:] != well[:-1])[0] + 1
seg_start = np.concatenate([[0], bnd]); seg_end = np.concatenate([bnd, [len(well)]])
for s, e in zip(seg_start, seg_end):
    slices[well[s]] = (s, e)

# exp116 per-well reference table (azimuth, PS xy, b_am1) — rebuild b_am1 ourselves for faithfulness
ref = pd.read_csv(os.path.join(ROOT, "EXP/exp116/well_features.csv")).set_index("case")
az = np.radians(ref["azimuth"].values)
U_all = np.c_[np.sin(az), np.cos(az)]
PSxy = ref[["ps_x", "ps_y"]].values
cidx = {c: i for i, c in enumerate(ref.index.to_numpy())}

# rebuild per-well b_am1 from train horizontal CSVs (eval-zone optimal dip; leak-free as NEIGHBOR ref)
Wb = {}
for f in sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))):
    case = os.path.basename(f).split("__")[0]
    if case not in cidx: continue
    df = pd.read_csv(f)
    md, Z, TVT, TI = df["MD"].values, df["Z"].values, df["TVT"].values, df["TVT_input"].values
    known = ~np.isnan(TI); ev = ~known
    if ev.sum() == 0 or known.sum() < 20: continue
    ps = np.where(known)[0][-1]
    dZl = Z[ev] - Z[ps]; dNl = md[ev] - md[ps]; dtvt = TVT[ev] - TVT[ps]
    b_am1 = float(np.sum(dNl * (dtvt + dZl)) / np.sum(dNl * dNl))
    Wb[case] = b_am1

cases = [c for c in cases_h if c in Wb]
pos = PSxy[[cidx[c] for c in cases]]
U = U_all[[cidx[c] for c in cases]]
b_am1 = np.array([Wb[c] for c in cases])
tree = cKDTree(pos)
N = len(cases)
print("n wells", N)

def estimate_bdrill(K):
    b_drill = np.empty(N)
    for i in range(N):
        d, nn = tree.query(pos[i], k=K + 1)
        nb = np.array([j for j in nn if j != i][:K])
        dd = np.hypot(*(pos[nb] - pos[i]).T)
        w = 1.0 / np.maximum(dd, 1.0) ** 2; w /= w.sum()
        Uw = U[nb] * np.sqrt(w)[:, None]; bw = b_am1[nb] * np.sqrt(w)
        Dvec, *_ = np.linalg.lstsq(Uw, bw, rcond=None)
        b_drill[i] = Dvec @ U[i]
    return b_drill

def predict(c, K, bd):
    pred = np.zeros(len(target))
    for i, case in enumerate(cases):
        s, e = slices[case]
        # dz, md_since for this well
        dZ_w = dz[s:e]; dN_w = md_since[s:e]
        pred[s:e] = -c * (dZ_w - bd[i] * dN_w)
    return pred

# sanity persistence
print("persist", H.rmse(np.zeros_like(target), target))

best = (1e9, None)
for K in [16, 30, 50, 80]:
    bd = estimate_bdrill(K)
    for c in [0.4, 0.5, 0.55, 0.6, 0.65]:
        pred = predict(c, K, bd)
        r = H.rmse(pred, target)
        if r < best[0]: best = (r, (K, c), bd)
        if c in (0.5, 0.6):
            print(f"  K={K} c={c}: {r:.4f}")
print("BEST dip-only:", best[0], best[1])
np.savez(os.path.join(ROOT, "EXP/exp153/dip_cache.npz"),
         bd=best[2], cases=np.array(cases), c=best[1][1], K=best[1][0])
