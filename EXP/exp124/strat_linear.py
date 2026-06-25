"""
STRATEGY A — LINEAR / CONVEX / NNLS + RESIDUALIZATION  (exp124)

Settle whether ANY linear combination (incl. e116) beats the linear baseline,
and whether e116 carries signal ORTHOGONAL to uk that a linear blend can use.

All arms are leak-free OOF/LOO. Meta-weights are fit per typewell-5-fold (OOF).
Pooled RMSE over 3,783,989 points == official 773 CV.
flat persistence delta=0 -> 15.9099 (sanity).
"""
import os, sys, json
import numpy as np
from scipy.optimize import nnls

import harness as H

OUT = os.path.dirname(os.path.abspath(__file__))


def per_fold_linear(X, target, fold, mode="ls", ridge=0.0):
    """Fit weights on fold!=f, predict fold==f.  mode in {ls, nnls, simplex}."""
    n, k = X.shape
    pred = np.zeros(n)
    Wts = []
    for f in sorted(set(fold)):
        tr = fold != f; te = fold == f
        A = X[tr]; y = target[tr]
        if mode == "ls":
            if ridge > 0:
                M = A.T @ A + ridge * np.eye(k)
                w = np.linalg.solve(M, A.T @ y)
            else:
                w, *_ = np.linalg.lstsq(A, y, rcond=None)
        elif mode == "nnls":
            w, _ = nnls(A, y)
        elif mode == "simplex":
            w = _simplex_fit(A, y)
        else:
            raise ValueError(mode)
        pred[te] = X[te] @ w
        Wts.append(w)
    return pred, np.array(Wts)


def _simplex_fit(A, y, iters=4000, lr=None):
    """Convex weights summing to 1, nonneg. Projected gradient on the simplex."""
    k = A.shape[1]
    w = np.full(k, 1.0 / k)
    AtA = A.T @ A / len(A)
    Aty = A.T @ y / len(A)
    L = np.linalg.eigvalsh(AtA).max()
    step = 1.0 / (L + 1e-9)
    for _ in range(iters):
        g = AtA @ w - Aty
        w = _proj_simplex(w - step * g)
    return w


def _proj_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    rho = np.nonzero(u - css / (np.arange(len(v)) + 1) > 0)[0][-1]
    theta = css[rho] / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def residualize_oof(col, basis_cols, X_all, names, fold):
    """Per fold: regress `col` on `basis_cols` (train), residual = col - prediction.
    Returns OOF residual column aligned to all points. Leak-free (fit on train fold)."""
    n = X_all.shape[0]
    bidx = [names.index(b) for b in basis_cols]
    cidx = names.index(col)
    resid = np.zeros(n)
    B = X_all[:, bidx]
    c = X_all[:, cidx]
    for f in sorted(set(fold)):
        tr = fold != f; te = fold == f
        Bt = np.c_[B[tr], np.ones(tr.sum())]
        w, *_ = np.linalg.lstsq(Bt, c[tr], rcond=None)
        Be = np.c_[B[te], np.ones(te.sum())]
        resid[te] = c[te] - Be @ w
    return resid


def main():
    a = H.load_arms()
    well = a["well"]; fold = a["fold"]; t = a["target"]
    md_since = a["md_since"]; dz = a["dz"]

    # sanity
    flat = H.rmse(np.zeros_like(t), t)
    print(f"SANITY flat={flat:.4f}  (must be 15.9099)")
    for nm in ["pf", "uk", "hgb", "e116"]:
        print(f"  arm {nm}: {H.rmse(a[nm], t):.4f}")

    def proj_rmse(pred):
        pp = H.project(pred, well, md_since, dz)
        return H.rmse(pred, t), H.rmse(pp, t), pp

    names = ["pf", "uk", "hgb", "e116", "uk_base", "e116_raw"]
    cols = {nm: a[nm] for nm in names}

    rows = []
    results = {}

    def run_subset(subset, mode="ls", ridge=0.0, tag=None, extra_cols=None):
        X = np.c_[[cols[s] for s in subset]].T
        if extra_cols is not None:
            X = np.c_[X, extra_cols]
        pred, W = per_fold_linear(X, t, fold, mode=mode, ridge=ridge)
        pre, post, pp = proj_rmse(pred)
        name = tag or f"{mode}{'+r' if ridge else ''}{{{','.join(subset)}}}"
        wmean = W.mean(0)
        rows.append((name, pre, post, np.round(wmean, 3).tolist()))
        results[name] = dict(pre=pre, post=post, wmean=wmean.tolist(), pred=pred, pp=pp)
        print(f"  {name:42s} pre={pre:.4f} post={post:.4f}  w~{np.round(wmean,3)}")
        return pred, pp, pre, post

    # ---- 1. global linear OOF, all subsets of the 4 main arms ----
    print("\n[1] OOF global linear (LS, no intercept) — all 2^4-1 subsets of {pf,uk,hgb,e116}")
    from itertools import combinations
    base4 = ["pf", "uk", "hgb", "e116"]
    best_subset = None; best_post = 1e9
    for r in range(1, 5):
        for sub in combinations(base4, r):
            _, _, pre, post = run_subset(list(sub))
            if post < best_post:
                best_post = post; best_subset = list(sub)

    # variants with uk_base / e116_raw swaps
    print("\n[1b] variants: swap uk->uk_base, e116->e116_raw")
    run_subset(["pf", "uk_base", "hgb"])
    run_subset(["pf", "uk_base", "hgb", "e116"])
    run_subset(["pf", "uk", "hgb", "e116_raw"])
    run_subset(["pf", "uk_base", "hgb", "e116_raw"])

    # ---- 2. convex/simplex + NNLS + ridge ----
    print("\n[2] convex(simplex) / NNLS / ridge on {pf,uk,hgb} and {pf,uk,hgb,e116}")
    run_subset(["pf", "uk", "hgb"], mode="nnls", tag="nnls{pf,uk,hgb}")
    run_subset(["pf", "uk", "hgb", "e116"], mode="nnls", tag="nnls{pf,uk,hgb,e116}")
    run_subset(["pf", "uk", "hgb"], mode="simplex", tag="simplex{pf,uk,hgb}")
    run_subset(["pf", "uk", "hgb", "e116"], mode="simplex", tag="simplex{pf,uk,hgb,e116}")
    for rg in [1e2, 1e3, 1e4]:
        run_subset(["pf", "uk", "hgb", "e116"], mode="ls", ridge=rg, tag=f"ridge{rg:g}{{4arm}}")

    # ---- 3. RESIDUALIZATION: is the UK-orthogonal part of e116 useful? ----
    print("\n[3] residualization — e116_resid (orthogonal to uk / to {pf,uk,hgb})")
    Xall = np.c_[[cols[s] for s in names]].T
    e116_resid_uk = residualize_oof("e116", ["uk"], Xall, names, fold)
    e116_resid_all = residualize_oof("e116", ["pf", "uk", "hgb"], Xall, names, fold)
    e116raw_resid_uk = residualize_oof("e116_raw", ["uk"], Xall, names, fold)
    e116raw_resid_all = residualize_oof("e116_raw", ["pf", "uk", "hgb"], Xall, names, fold)

    print(f"  e116_resid_uk  std={e116_resid_uk.std():.4f}  corr_w_target={np.corrcoef(e116_resid_uk,t)[0,1]:.4f}")
    print(f"  e116_resid_all std={e116_resid_all.std():.4f}  corr_w_target={np.corrcoef(e116_resid_all,t)[0,1]:.4f}")

    # baseline {pf,uk,hgb} for marginal reference
    _, _, _, post_puh = run_subset(["pf", "uk", "hgb"], tag="REF{pf,uk,hgb}")

    run_subset(["pf", "uk", "hgb"], tag="resid e116|uk  +{pf,uk,hgb}", extra_cols=e116_resid_uk[:, None])
    run_subset(["pf", "uk", "hgb"], tag="resid e116|all +{pf,uk,hgb}", extra_cols=e116_resid_all[:, None])
    run_subset(["pf", "uk", "hgb"], tag="resid e116raw|uk +{pf,uk,hgb}", extra_cols=e116raw_resid_uk[:, None])
    run_subset(["pf", "uk", "hgb"], tag="resid e116raw|all+{pf,uk,hgb}", extra_cols=e116raw_resid_all[:, None])

    # ---- 4. best-subset summary post-proj ----
    print("\n[4] BEST leak-free linear config (post-proj):")
    best_name = min(results, key=lambda k: results[k]["post"])
    print(f"  BEST = {best_name}  post={results[best_name]['post']:.4f}")

    # e116 marginal in linear: best 4arm-subset post vs best non-e116 subset post
    with_e = min((results[k]["post"] for k in results if "e116" in k and "raw" not in k), default=1e9)
    no_e = min((results[k]["post"] for k in results if "e116" not in k))
    print(f"  best WITH e116={with_e:.4f}  best WITHOUT e116={no_e:.4f}  marginal(with-without)={with_e-no_e:+.4f}")

    # ---- 5. robustness: best subset under 4 random well-fold seeds ----
    print("\n[5] robustness of BEST subset under 4 random well-fold reassignments")
    # reproduce the best main-arm subset (from results-with-pred)
    best_main = best_subset  # from step1
    Xb = np.c_[[cols[s] for s in best_main]].T
    uniq, inv = H.well_index(well)
    nW = len(uniq)
    spreads = []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        wf = rng.integers(0, 5, size=nW)
        fold_s = wf[inv]
        pred_s, _ = per_fold_linear(Xb, t, fold_s, mode="ls")
        _, post_s, _ = proj_rmse(pred_s)
        spreads.append(post_s)
        print(f"  seed {seed}: best-subset {best_main} post={post_s:.4f}")
    print(f"  spread: mean={np.mean(spreads):.4f} std={np.std(spreads):.4f} min={min(spreads):.4f} max={max(spreads):.4f}")

    # save best leak-free OOF delta
    best_pred = results[best_name]["pred"]
    np.save(os.path.join(OUT, "strat_linear_best.npy"), best_pred.astype(np.float32))
    print(f"\nSaved strat_linear_best.npy  (config={best_name}, pre={results[best_name]['pre']:.4f} post={results[best_name]['post']:.4f})")

    # compact table
    print("\n==== KEY TABLE (config | pre | post) ====")
    for nm, pre, post, w in rows:
        print(f"{nm:42s} | {pre:.4f} | {post:.4f}")

    summary = dict(
        flat=flat,
        best_name=best_name,
        best_pre=results[best_name]["pre"], best_post=results[best_name]["post"],
        with_e=with_e, no_e=no_e, e116_marginal=with_e - no_e,
        robust_mean=float(np.mean(spreads)), robust_std=float(np.std(spreads)),
        robust_min=float(min(spreads)), robust_max=float(max(spreads)),
        rows=[(nm, pre, post) for nm, pre, post, w in rows],
    )
    with open(os.path.join(OUT, "strat_linear_summary.json"), "w") as fjs:
        json.dump(summary, fjs, indent=2)


if __name__ == "__main__":
    main()
