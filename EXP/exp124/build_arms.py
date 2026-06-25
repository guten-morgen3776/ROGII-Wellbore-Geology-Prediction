"""
exp124 foundation — assemble the 4 leak-free arms aligned to the 3,783,989 eval points
used by exp119_oof.npz, plus leak-free per-point features and the typewell-5-fold id.

Arms (all in delta-from-last frame: pred_delta = TVT_pred - TVT_at_PS):
  pf     : selector-PF        = exp034_components.npz['sel_delta']        (RMSE 10.586)
  uk     : offset-UK augment  = exp119/uk_aug_aligned.npz['uk_aug']       (RMSE 10.622, exp119 production UK)
  uk_base: offset-UK k4       = exp034_components.npz['uk_delta']         (RMSE 10.641)
  hgb    : pruned single HGB  = exp075/oof_combined_top50.npz['d_sub1']   (RMSE 10.406)
  e116   : structural-dip drift (this script, leak-free LOO) = -c*(dz - b_drill*md_since)  (RMSE ~12.15 @c=0.6)

e116 derivation (exp116/neighbor_ab_final.py, drift-only / kap=0):
  per eval point: pred_delta = -c*(dZ - b_drill_well * dN),  dZ=Z_eval-Z_PS, dN=MD_eval-MD_PS
  dZ == baseline_cache['dz'],  dN == baseline_cache['md_since']  (verified by RMSE match)
  b_drill_well : ONE leak-free scalar per well = D . u_self, where dip vector D is solved
                 from the K=80 nearest NEIGHBOR wells' b_am1 (eval-optimal dip, LEGITIMATELY
                 known for train neighbors), IDW-weighted, LOO (self excluded). Test-usable:
                 at test the neighbors are the 773 train wells.

Leak-free per-point features stored for blending:
  md_since (=dN, known), dz (=dZ, known Z everywhere), seed_std (PF 64-seed dispersion).

All arrays aligned to exp119_oof.npz order (well-sorted, within-well original MD order).
"""
import os, glob
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
E034 = os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz")
E119O = os.path.join(ROOT, "EXP", "exp119", "exp119_oof.npz")
E119U = os.path.join(ROOT, "EXP", "exp119", "uk_aug_aligned.npz")
E119B = os.path.join(ROOT, "EXP", "exp119", "baseline_cache.npz")
E075 = os.path.join(ROOT, "EXP", "exp075", "oof_combined_top50.npz")
WF = os.path.join(ROOT, "EXP", "exp116", "well_features.csv")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arms.npz")

K_NEIGH = 80
C_E116 = 0.6

# ---------------- load aligned arrays ----------------
c34 = np.load(E034, allow_pickle=True)
o = np.load(E119O, allow_pickle=True)
u = np.load(E119U, allow_pickle=True)
b = np.load(E119B, allow_pickle=True)
h = np.load(E075)

well = o["well"]
target = o["target"].astype(np.float64)
group = o["group"].astype(np.int64)
assert np.array_equal(c34["well"], well), "exp034 order mismatch"
assert np.array_equal(u["well"], well), "uk_aug order mismatch"
assert np.array_equal(b["well"], well), "baseline_cache order mismatch"
assert np.allclose(c34["target"].astype(np.float64), target), "target mismatch"

pf = c34["sel_delta"].astype(np.float64)
uk_base = c34["uk_delta"].astype(np.float64)
uk = u["uk_aug"].astype(np.float64)
seed_std = c34["sel_seed_std"].astype(np.float64)
hgb = h["d_sub1"].astype(np.float64)
md_since = b["md_since"].astype(np.float64)
dz = b["dz"].astype(np.float64)
assert len(hgb) == len(well), "hgb length mismatch"

# ---------------- compute b_drill per well (exp116 drift, leak-free LOO) ----------------
ref = pd.read_csv(WF).set_index("case")
az = np.radians(ref["azimuth"].values)
U_all = np.c_[np.sin(az), np.cos(az)]
PSxy = ref[["ps_x", "ps_y"]].values
cidx = {cc: i for i, cc in enumerate(ref.index.to_numpy())}

# per-well b_am1 (eval-optimal dip; legitimately known for a neighbor) from train CSVs
b_am1 = {}
for f in sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))):
    case = os.path.basename(f).split("__")[0]
    if case not in cidx:
        continue
    df = pd.read_csv(f)
    md, Z, TVT, TI = df["MD"].values, df["Z"].values, df["TVT"].values, df["TVT_input"].values
    known = ~np.isnan(TI); ev = ~known
    if ev.sum() == 0 or known.sum() < 20:
        continue
    ps = np.where(known)[0][-1]
    dZ = Z[ev] - Z[ps]; dN = md[ev] - md[ps]
    dtvt = TVT[ev] - TVT[ps]
    b_am1[case] = float(np.sum(dN * (dtvt + dZ)) / np.sum(dN * dN))

cases = [cc for cc in ref.index.to_numpy() if cc in b_am1]
ci = {cc: i for i, cc in enumerate(cases)}
pos = PSxy[[cidx[cc] for cc in cases]]
Uw = U_all[[cidx[cc] for cc in cases]]
bvals = np.array([b_am1[cc] for cc in cases])
tree = cKDTree(pos)
N = len(cases)

b_drill = np.empty(N)
for i in range(N):
    d, nn = tree.query(pos[i], k=K_NEIGH + 1)
    nb = np.array([j for j in nn if j != i][:K_NEIGH])
    dd = np.hypot(*(pos[nb] - pos[i]).T)
    w = 1.0 / np.maximum(dd, 1.0) ** 2; w /= w.sum()
    A = Uw[nb] * np.sqrt(w)[:, None]
    yv = bvals[nb] * np.sqrt(w)
    D, *_ = np.linalg.lstsq(A, yv, rcond=None)
    b_drill[i] = D @ Uw[i]

bdrill_pt = np.array([b_drill[ci[w]] if w in ci else 0.0 for w in well])
e116 = -C_E116 * (dz - bdrill_pt * md_since)
e116_raw = -(dz - bdrill_pt * md_since)  # c=1 raw drift signal (blend can rescale)

# ---------------- typewell-5-fold (exp041 protocol: group-rank % 5) ----------------
K = 5
groups_sorted = sorted(set(int(g) for g in group))
gfold = {g: i % K for i, g in enumerate(groups_sorted)}
fold = np.array([gfold[int(g)] for g in group], dtype=np.int64)

# ---------------- sanity / leak checks ----------------
def rmse(p):
    return float(np.sqrt(np.mean((p - target) ** 2)))

checks = {
    "flat(last)=0": rmse(np.zeros_like(target)),
    "pf": rmse(pf), "uk_base": rmse(uk_base), "uk_aug": rmse(uk),
    "hgb": rmse(hgb), "e116(c0.6)": rmse(e116), "e116_raw(c1)": rmse(e116_raw),
}
print("=== standalone RMSE (delta frame) ===")
for k, v in checks.items():
    print(f"  {k:16s} {v:.4f}")
print(f"n points = {len(target):,}   n wells = {len(set(well.tolist()))}   n groups = {len(groups_sorted)}   folds = {sorted(set(fold))}")
print(f"fold sizes (points): {np.bincount(fold)}")

assert abs(checks["flat(last)=0"] - 15.9099) < 1e-3, "flat persistence sanity failed (aggregation bug)"
assert abs(checks["pf"] - 10.5862) < 1e-2
assert abs(checks["uk_base"] - 10.6414) < 1e-2
assert abs(checks["uk_aug"] - 10.6218) < 1e-2
assert abs(checks["hgb"] - 10.4059) < 1e-2
assert 12.0 < checks["e116(c0.6)"] < 12.35, f"e116 RMSE out of expected band: {checks['e116(c0.6)']}"

np.savez_compressed(
    OUT, well=well, group=group, fold=fold, target=target,
    pf=pf, uk=uk, uk_base=uk_base, hgb=hgb, e116=e116, e116_raw=e116_raw,
    seed_std=seed_std, md_since=md_since, dz=dz,
)
print(f"\nsaved {OUT}")
