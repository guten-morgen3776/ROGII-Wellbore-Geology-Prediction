"""
Robustness of the e116 per-step marginal across 4 well-fold seeds.
Re-derive a typewell-group 5-fold under several seeds (permute group->fold rank),
and recompute the per-bin / parametric e116 marginal (+proj). Quantify thin-tail vs stable.
"""
import numpy as np
import harness as H

a = H.load_arms()
t = a["target"]; well = a["well"]; group = a["group"].astype(int)
md = a["md_since"].astype(float); dz = a["dz"].astype(float)
A = {k: a[k].astype(float) for k in ["pf", "uk", "hgb", "e116"]}

EDGES = np.array([0, 50, 150, 400, 1000, np.inf])
def bin_of(mdv):
    b = np.searchsorted(EDGES, mdv, side="right") - 1
    return np.clip(b, 0, len(EDGES) - 2)
bins = bin_of(md)
nb = len(EDGES) - 1

def md_basis(mdv):
    x = mdv
    def logi(c, s): return 1.0 / (1.0 + np.exp(-(x - c) / s))
    return np.c_[np.ones_like(x), logi(75, 40), logi(250, 120), logi(700, 300)]

def make_fold(seed):
    """typewell-group 5-fold = rank of group (permuted by seed) % 5, broadcast to points."""
    ug = np.unique(group)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(ug))
    grank = {g: perm[i] for i, g in enumerate(ug)}
    gfold = {g: grank[g] % 5 for g in ug}
    return np.array([gfold[g] for g in group])

def proj_rmse(pred):
    return H.rmse(H.project(pred, well, md, dz), t)

def perbin_lin(arm_names, pt_fold, ridge=1e-6):
    k = len(arm_names)
    X = np.c_[[A[nm] for nm in arm_names]].T
    pred = np.zeros(len(t))
    for f in sorted(set(pt_fold)):
        tr = pt_fold != f; te = pt_fold == f
        for b in range(nb):
            trb = tr & (bins == b); teb = te & (bins == b)
            if teb.sum() == 0: continue
            if trb.sum() < k + 2: trb = tr
            Xb = np.c_[X[trb], np.ones(trb.sum())]; yb = t[trb]
            M = Xb.T @ Xb + ridge * np.trace(Xb.T @ Xb) / Xb.shape[1] * np.eye(Xb.shape[1])
            w = np.linalg.solve(M, Xb.T @ yb)
            pred[te & (bins == b)] = np.c_[X[teb], np.ones(teb.sum())] @ w
    return pred

def param(arm_names, pt_fold, ridge=1e-4):
    PHI = md_basis(md); nbasis = PHI.shape[1]
    cols = []
    for nm in arm_names:
        for bi in range(nbasis): cols.append(A[nm] * PHI[:, bi])
    for bi in range(nbasis): cols.append(PHI[:, bi])
    D = np.c_[cols].T
    pred = np.zeros(len(t))
    for f in sorted(set(pt_fold)):
        tr = pt_fold != f; te = pt_fold == f
        Dt = D[tr]; M = Dt.T @ Dt; M += ridge * np.trace(M) / M.shape[0] * np.eye(M.shape[0])
        w = np.linalg.solve(M, Dt.T @ t[tr]); pred[te] = D[te] @ w
    return pred

print("Robustness of e116 per-step marginal (+proj) across well-fold seeds")
print("seed | perbin: w/o    with    delta  | param: w/o    with    delta")
deltas_pb = []; deltas_pm = []
for seed in [0, 1, 2, 3]:
    ff = make_fold(seed)
    p3 = proj_rmse(perbin_lin(["pf", "uk", "hgb"], ff))
    p4 = proj_rmse(perbin_lin(["pf", "uk", "hgb", "e116"], ff))
    q3 = proj_rmse(param(["pf", "uk", "hgb"], ff))
    q4 = proj_rmse(param(["pf", "uk", "hgb", "e116"], ff))
    deltas_pb.append(p4 - p3); deltas_pm.append(q4 - q3)
    print(f"  {seed}  | {p3:.4f} {p4:.4f} {p4-p3:+.4f} | {q3:.4f} {q4:.4f} {q4-q3:+.4f}")

dpb = np.array(deltas_pb); dpm = np.array(deltas_pm)
print(f"\nperbin delta: mean {dpb.mean():+.4f} std {dpb.std():.4f}  all<0: {(dpb<0).all()}  ({(dpb<0).sum()}/4 seeds help)")
print(f"param  delta: mean {dpm.mean():+.4f} std {dpm.std():.4f}  all<0: {(dpm<0).all()}  ({(dpm<0).sum()}/4 seeds help)")
print(f"\nConclusion: e116 per-step marginal is {'STABLE (all seeds, tiny std)' if (dpb<0).all() and dpb.std()<0.005 else 'thin/noisy'}")
print(f"Magnitude ~{abs(dpb.mean()):.4f}ft — far below the 8.2364->8.1814 gap (0.055ft) from gating hgb jointly.")
