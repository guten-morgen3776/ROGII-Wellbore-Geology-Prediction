"""
exp124 — generalized N-arm GATED combiner (exp041 architecture, leak-free, clean CONSIST features).

For arms x_1..x_k (delta frame), per well:
  oracle joint weights  w* = argmin_w || X w - t ||^2   (ridge-regularized, clipped)
  gate: per typewell-fold, HGB regresses each w_i* from LEAK-FREE per-well features,
        shrink predicted weight toward per-fold global LS weight by lambda.
  pred_pt = sum_i w_i(well) * x_i(pt)

Leak-free per-well gate features (CONSIST, arm-derived only):
  per arm:  mean, absmean, std
  per pair: disagree_rms (= rms(x_i - x_j)), corr
  PF seed_std: mean, max, p90
No well_features / no eval-TVT. Test-computable from arm predictions + PF seed dispersion.

Honest CV: typewell 5-fold (group-rank % 5). Pooled SSE via per-well sufficient statistics
is exact; per-point OOF prediction is also returned for the projection post-proc.
"""
import numpy as np
import pandas as pd
from itertools import combinations
from sklearn.ensemble import HistGradientBoostingRegressor

GBDT_KW = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250,
               l2_regularization=1.0, min_samples_leaf=25, random_state=0)


def per_well_stats(arms_pt, target, well, seed_std, arm_names):
    """Return per-well DataFrame: sufficient stats S_ij, S_it, Stt, n, plus CONSIST features.
    arms_pt: dict name->point array. Returns (st_df, uniq_wells, inv) with block order preserved."""
    uniq, first = np.unique(well, return_index=True)
    order = np.argsort(first)
    uniq = uniq[order]
    remap = {u: i for i, u in enumerate(uniq)}
    inv = np.fromiter((remap[w] for w in well), dtype=np.int64, count=len(well))
    nW = len(uniq)
    k = len(arm_names)
    X = np.c_[[arms_pt[a] for a in arm_names]].T  # (n,k)
    t = target

    # sufficient stats via bincount
    n = np.bincount(inv, minlength=nW).astype(np.float64)
    Sij = np.zeros((nW, k, k))
    Sit = np.zeros((nW, k))
    for i in range(k):
        Sit[:, i] = np.bincount(inv, weights=X[:, i] * t, minlength=nW)
        for j in range(i, k):
            v = np.bincount(inv, weights=X[:, i] * X[:, j], minlength=nW)
            Sij[:, i, j] = v; Sij[:, j, i] = v
    Stt = np.bincount(inv, weights=t * t, minlength=nW)

    feat = {"well": uniq, "n": n}
    means = np.zeros((nW, k))
    for i, a in enumerate(arm_names):
        m = np.bincount(inv, weights=X[:, i], minlength=nW) / n
        am = np.bincount(inv, weights=np.abs(X[:, i]), minlength=nW) / n
        sq = np.bincount(inv, weights=X[:, i] ** 2, minlength=nW) / n
        sd = np.sqrt(np.maximum(sq - m * m, 0))
        means[:, i] = m
        feat[f"{a}_mean"] = m; feat[f"{a}_absmean"] = am; feat[f"{a}_std"] = sd
    for i, j in combinations(range(k), 2):
        ai, aj = arm_names[i], arm_names[j]
        dr = np.sqrt(np.maximum((Sij[:, i, i] - 2 * Sij[:, i, j] + Sij[:, j, j]) / n, 0))
        cov = Sij[:, i, j] / n - means[:, i] * means[:, j]
        sdi = np.sqrt(np.maximum(Sij[:, i, i] / n - means[:, i] ** 2, 0))
        sdj = np.sqrt(np.maximum(Sij[:, j, j] / n - means[:, j] ** 2, 0))
        feat[f"{ai}_{aj}_disagree"] = dr
        feat[f"{ai}_{aj}_corr"] = cov / (sdi * sdj + 1e-9)
    ssm = np.bincount(inv, weights=seed_std, minlength=nW) / n
    feat["seedstd_mean"] = ssm
    # max / p90 of seed_std per well
    ss_max = np.zeros(nW); ss_p90 = np.zeros(nW)
    order2 = np.argsort(inv, kind="stable")
    inv_s = inv[order2]; ss_s = seed_std[order2]
    bnd = np.searchsorted(inv_s, np.arange(nW + 1))
    for wi in range(nW):
        seg = ss_s[bnd[wi]:bnd[wi + 1]]
        if len(seg):
            ss_max[wi] = seg.max(); ss_p90[wi] = np.percentile(seg, 90)
    feat["seedstd_max"] = ss_max; feat["seedstd_p90"] = ss_p90

    st = pd.DataFrame(feat)
    return st, Sij, Sit, Stt, uniq, inv


def oracle_weights(Sij, Sit, ridge=1e-3, lo=-0.5, hi=2.0):
    nW, k, _ = Sij.shape
    W = np.zeros((nW, k))
    for w in range(nW):
        M = Sij[w].copy()
        M = M + ridge * (np.trace(M) / k + 1e-9) * np.eye(k)
        try:
            W[w] = np.linalg.solve(M, Sit[w])
        except np.linalg.LinAlgError:
            W[w] = 0.0
    return np.clip(W, lo, hi)


def global_weights(Sij, Sit, idx):
    k = Sij.shape[1]
    M = Sij[idx].sum(0) + 1e-6 * np.eye(k)
    rhs = Sit[idx].sum(0)
    return np.linalg.solve(M, rhs)


def sse_from_weights(Sij, Sit, Stt, W):
    """exact pooled SSE for per-well weight matrix W (nW,k)."""
    # SSE_w = w^T S w - 2 w^T Sit + Stt
    quad = np.einsum("wi,wij,wj->w", W, Sij, W)
    lin = np.einsum("wi,wi->w", W, Sit)
    return quad - 2 * lin + Stt


CONSIST_EXCLUDE = {"well", "n"}


def gate_oof(st, Sij, Sit, Stt, well_fold, arm_names, lam=0.5, feats=None, gbdt_kw=None):
    """OOF gated weights. Returns (Wpred (nW,k), pooled_rmse, per_well_sse)."""
    gbdt_kw = gbdt_kw or GBDT_KW
    if feats is None:
        feats = [c for c in st.columns if c not in CONSIST_EXCLUDE]
    k = len(arm_names)
    Worac = oracle_weights(Sij, Sit)
    X = st[feats].values
    nW = len(st)
    Wpred = np.zeros((nW, k))
    nw = st["n"].values
    for f in sorted(set(well_fold)):
        tr = well_fold != f; te = well_fold == f
        gw = global_weights(Sij, Sit, np.where(tr)[0])
        for i in range(k):
            m = HistGradientBoostingRegressor(**gbdt_kw).fit(X[tr], Worac[tr, i], sample_weight=nw[tr])
            Wpred[te, i] = gw[i] + lam * (m.predict(X[te]) - gw[i])
    sse = sse_from_weights(Sij, Sit, Stt, Wpred)
    rmse = float(np.sqrt(sse.sum() / nw.sum()))
    return Wpred, rmse, sse


def predict_points(Wpred, arms_pt, inv, arm_names):
    """per-point OOF prediction from per-well weights."""
    X = np.c_[[arms_pt[a] for a in arm_names]].T
    Wpt = Wpred[inv]
    return np.einsum("ni,ni->n", Wpt, X)
