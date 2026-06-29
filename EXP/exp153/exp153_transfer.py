"""
exp153 step5: transfer screen of the best CLEAN formula = dip(12.15) + neighbor-level IDW(kap=0.3)=12.08.
Check it is diffuse (median per-well improvement, fraction improved, worst-K exclusion) vs persistence
and vs dip-only -> expected ~1:1 LB transfer like exp116.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp152")); import harness as H
TRAIN = os.path.join(ROOT, "input/train")
D = H.load()
well = D["well"]; target = D["target"]; md_since = D["md_since"]; dz = D["dz"]
bnd = np.where(well[1:] != well[:-1])[0] + 1
seg_start = np.concatenate([[0], bnd]); seg_end = np.concatenate([bnd, [len(well)]])
slices = {well[s]: (s, e) for s, e in zip(seg_start, seg_end)}

dipz = np.load(os.path.join(ROOT, "EXP/exp153/dip_cache.npz"), allow_pickle=True)
cases = list(dipz["cases"]); bd = dipz["bd"]; c0 = float(dipz["c"])
bd_map = {cs: bd[i] for i, cs in enumerate(cases)}
dip_pred = np.zeros(len(target))
for case in cases:
    s, e = slices[case]
    dip_pred[s:e] = -c0 * (dz[s:e] - bd_map[case] * md_since[s:e])

ref = pd.read_csv(os.path.join(ROOT, "EXP/exp116/well_features.csv")).set_index("case")
PSxy = ref[["ps_x", "ps_y"]].values
cidx = {c: i for i, c in enumerate(ref.index.to_numpy())}

def loadlev(case):
    df = pd.read_csv(os.path.join(TRAIN, f"{case}__horizontal_well.csv"))
    TI = df["TVT_input"].values; known = ~np.isnan(TI); ev = ~known
    ps = np.where(known)[0][-1]
    return float(np.nanmean(df["TVT"].values[ev]) - df["TVT"].values[ps])

pos = PSxy[[cidx[c] for c in cases]]; tree = cKDTree(pos)
lev = np.array([loadlev(c) for c in cases]); N = len(cases)
K = 16
lv = np.empty(N)
for i in range(N):
    d, nn = tree.query(pos[i], k=K + 1)
    nb = np.array([j for j in nn if j != i][:K])
    dd = np.hypot(*(pos[nb] - pos[i]).T)
    w = 1.0 / np.maximum(dd, 1.0) ** 2; w /= w.sum()
    lv[i] = np.sum(w * lev[nb])
lv_map = {cases[i]: lv[i] for i in range(N)}

pred = dip_pred.copy()
for case in cases:
    s, e = slices[case]; pred[s:e] += 0.3 * lv_map[case]

zero = np.zeros_like(target)
print("persistence       ", H.rmse(zero, target))
print("dip-only          ", H.rmse(dip_pred, target))
print("dip+nbr-level(0.3) ", H.rmse(pred, target))
print()
print("--- diffuse screen: formula vs persistence ---")
sc = H.diffuse_screen(pred, zero, target, well)
for k, v in sc.items(): print(f"  {k}: {v}")
print("--- diffuse screen: formula vs dip-only ---")
sc2 = H.diffuse_screen(pred, dip_pred, target, well)
for k, v in sc2.items(): print(f"  {k}: {v}")
