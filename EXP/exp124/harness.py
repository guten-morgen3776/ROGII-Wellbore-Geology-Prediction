"""
exp124 shared harness — leak-free blend evaluation over the 4 arms.

All predictions are in delta-from-last frame. Pooled RMSE over 3,783,989 eval points
== official 773-well CV (flat persistence = 15.9099 sanity).

Honest protocol: typewell-5-fold (group-rank % 5). Any fitted meta-parameter
(linear weights, ridge alpha, per-well gate, per-step weights, GBDT stacker) is fit
on 4 folds and predicts the held-out fold (OOF), then pooled. Arm values are themselves
leak-free LOO/OOF, so per-point arm features never see their own target.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp094"))
import postproc as PP  # projection / savgol, leak-free, delta space

ARM_NAMES = ["pf", "uk", "hgb", "e116"]


def load_arms():
    d = np.load(os.path.join(HERE, "arms.npz"), allow_pickle=True)
    return {k: d[k] for k in d.files}


def rmse(pred, target):
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(target)) ** 2)))


def pooled_rmse_masked(pred, target, mask):
    e = (np.asarray(pred)[mask] - np.asarray(target)[mask])
    return float(np.sqrt(np.mean(e * e)))


# ---------- well-block helpers (arrays are well-contiguous, MD-ascending) ----------
def well_bounds(well):
    return PP.well_bounds(well)


def project(pred_delta, well, md_since, dz, **kw):
    """exp094 robust projection in delta space (deterministic, leak-free)."""
    return PP.projection(np.asarray(pred_delta, float), well, md_since, dz, **kw)


def savgol(pred_delta, well, **kw):
    return PP.savgol_blend(np.asarray(pred_delta, float), well, **kw)


# ---------- per-well aggregation ----------
def well_index(well):
    """Return (uniq_wells, first_idx, inverse) for a well-contiguous array."""
    uniq, first, inv, counts = np.unique(well, return_index=True, return_inverse=True, return_counts=True)
    order = np.argsort(first)
    # keep original block order
    uniq = uniq[order]
    remap = {u: i for i, u in enumerate(uniq)}
    inv2 = np.array([remap[w] for w in well])
    return uniq, inv2


def per_well_fold(well, fold):
    uniq, inv = well_index(well)
    wf = np.zeros(len(uniq), dtype=int)
    for i in range(len(well)):
        wf[inv[i]] = fold[i]
    return uniq, inv, wf


# ---------- oracle / linear-algebra blend helpers ----------
def fit_linear_oof(X, target, fold, nonneg=False, intercept=False):
    """Per-fold least squares: fit weights on fold!=f, predict fold==f. X: (n, k) arm matrix.
    Returns OOF prediction and per-fold weights."""
    from scipy.optimize import nnls
    n, k = X.shape
    pred = np.zeros(n)
    Wts = []
    if intercept:
        X = np.c_[X, np.ones(n)]
    for f in sorted(set(fold)):
        tr = fold != f; te = fold == f
        A = X[tr]; y = target[tr]
        if nonneg:
            w, _ = nnls(A, y)
        else:
            w, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred[te] = X[te] @ w
        Wts.append(w)
    return pred, np.array(Wts)


if __name__ == "__main__":
    a = load_arms()
    t = a["target"]
    print("arms loaded:", {k: a[k].shape for k in a})
    for nm in ["pf", "uk", "hgb", "e116"]:
        print(f"  {nm}: RMSE {rmse(a[nm], t):.4f}")
