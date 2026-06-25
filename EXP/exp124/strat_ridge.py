"""
STRATEGY B — Regularized per-point linear stack (Ridge / Lasso / ElasticNet).

Question: does a regularized linear meta-learner with engineered (leak-free) features
beat plain LS, and can it use e116 / interactions without overfitting?

Protocol (STRICT leak discipline):
  - Outer OOF = typewell 5-fold (fold array). Meta-learner fit on 4 folds, predicts held-out.
  - alpha chosen by NESTED inner-fold CV inside the train folds (never on full data / never on
    the held-out outer fold).
  - StandardScaler fit on TRAIN folds only.
  - Features are all the 4 arms + leak-free engineered (md_since, dz, seed_std, products,
    arm*md interactions). All test-computable.
  - Compare feature sets and with/without e116. Report e116 coefficient.
  - Robustness across 4 well-fold seeds (re-derive folds by reshuffling group->fold map).
"""
import os, sys, time
import numpy as np
import harness as H
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler

t0 = time.time()
a = H.load_arms()
target = a["target"].astype(np.float64)
well = a["well"]
fold = a["fold"].astype(int)
group = a["group"].astype(int)
md = a["md_since"].astype(np.float64)
dz = a["dz"].astype(np.float64)
ss = a["seed_std"].astype(np.float64)
pf, uk, hgb, e116 = (a[k].astype(np.float64) for k in ["pf", "uk", "hgb", "e116"])

print("SANITY flat=", H.rmse(np.zeros_like(target), target), " hgb=", H.rmse(hgb, target))

# ----- feature builders (all leak-free, test-computable) -----
md_s = md / 1000.0           # scale for numeric stability (pre-standardize anyway)
md_s2 = md_s ** 2

def build_features(spec, with_e116):
    """spec in {'arms','arms_inter','arms_md','arms_full'}."""
    cols = [("pf", pf), ("uk", uk), ("hgb", hgb)]
    if with_e116:
        cols.append(("e116", e116))
    if spec in ("arms_inter", "arms_full"):
        # pairwise products among arms
        cols += [("pf*uk", pf * uk), ("pf*hgb", pf * hgb), ("uk*hgb", uk * hgb)]
        if with_e116:
            cols += [("pf*e116", pf * e116), ("uk*e116", uk * e116), ("hgb*e116", hgb * e116)]
    if spec in ("arms_md", "arms_full"):
        cols += [("md", md_s), ("md2", md_s2), ("dz", dz), ("seed_std", ss)]
        # arm * md_since interactions
        cols += [("pf*md", pf * md_s), ("uk*md", uk * md_s), ("hgb*md", hgb * md_s)]
        if with_e116:
            cols += [("e116*md", e116 * md_s)]
    names = [c[0] for c in cols]
    X = np.column_stack([c[1] for c in cols])
    return X, names

# ----- nested-CV alpha-selected regularized linear OOF -----
ALPHAS = np.array([0.001, 0.01, 0.1, 1.0, 10.0, 100.0])

def inner_folds_from_groups(tr_groups, n_inner=3, seed=0):
    """Split TRAIN groups into n_inner inner folds by group (group-coherent, no leak)."""
    ug = np.unique(tr_groups)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(ug))
    ifold_of_group = {g: (perm[i] % n_inner) for i, g in enumerate(ug)}
    return ifold_of_group

def make_model(kind, alpha):
    if kind == "ridge":
        return Ridge(alpha=alpha, fit_intercept=True)
    if kind == "lasso":
        return Lasso(alpha=alpha, fit_intercept=True, max_iter=20000, tol=1e-3)
    if kind == "enet":
        return ElasticNet(alpha=alpha, l1_ratio=0.5, fit_intercept=True, max_iter=20000, tol=1e-3)
    raise ValueError

def run_oof(X, kind, fold_arr, group_arr):
    """Outer OOF with nested-CV alpha selection. Returns (oof_pred, chosen_alphas, coefs_per_fold)."""
    n = X.shape[0]
    oof = np.zeros(n)
    chosen = []
    coefs = []
    for f in sorted(set(fold_arr)):
        tr = fold_arr != f
        te = fold_arr == f
        Xtr, ytr, gtr = X[tr], target[tr], group_arr[tr]
        # inner CV for alpha
        ifmap = inner_folds_from_groups(gtr, n_inner=3, seed=0)
        ifold = np.array([ifmap[g] for g in gtr])
        best_alpha, best_err = None, np.inf
        for alpha in ALPHAS:
            errs = []
            for inf in sorted(set(ifold)):
                itr = ifold != inf
                ite = ifold == inf
                sc = StandardScaler().fit(Xtr[itr])
                m = make_model(kind, alpha).fit(sc.transform(Xtr[itr]), ytr[itr])
                p = m.predict(sc.transform(Xtr[ite]))
                errs.append(np.sum((p - ytr[ite]) ** 2))
                _ = ite  # count
            # pooled inner rmse
            tot_n = len(ytr)
            err = np.sqrt(np.sum(errs) / tot_n)
            if err < best_err:
                best_err, best_alpha = err, alpha
        # refit on full train fold with best alpha, fit scaler on TRAIN only
        sc = StandardScaler().fit(Xtr)
        m = make_model(kind, best_alpha).fit(sc.transform(Xtr), ytr)
        oof[te] = m.predict(sc.transform(X[te]))
        chosen.append(best_alpha)
        coefs.append((sc, m))
    return oof, chosen, coefs

# ----- plain LS baseline (no reg, intercept) via harness for comparison -----
def plain_ls(X):
    oof, _ = H.fit_linear_oof(X, target, fold, nonneg=False, intercept=True)
    return oof

def eval_pred(name, oof):
    pre = H.rmse(oof, target)
    post = H.rmse(H.project(oof, well, md, dz), target)
    print(f"  {name:32s} pre={pre:.4f}  post={post:.4f}")
    return pre, post

print("\n=== Plain LS (harness, intercept) baselines ===")
results = {}
for spec in ["arms", "arms_md", "arms_full"]:
    for w116 in [False, True]:
        X, nm = build_features(spec, w116)
        pre, post = eval_pred(f"LS {spec} e116={w116}", plain_ls(X))
        results[("LS", spec, w116)] = (pre, post, None)

print("\n=== Regularized (nested-CV alpha) ===")
configs = [("ridge", "arms", False), ("ridge", "arms", True),
           ("ridge", "arms_inter", False), ("ridge", "arms_inter", True),
           ("ridge", "arms_md", False), ("ridge", "arms_md", True),
           ("ridge", "arms_full", False), ("ridge", "arms_full", True),
           ("lasso", "arms_full", True),
           ("enet", "arms_full", True)]

best = None
for kind, spec, w116 in configs:
    X, nm = build_features(spec, w116)
    oof, chosen, coefs = run_oof(X, kind, fold, group)
    pre, post = eval_pred(f"{kind} {spec} e116={w116}", oof)
    # e116 coef (averaged over folds, on standardized scale)
    e116coef = None
    if w116 and "e116" in nm:
        ei = nm.index("e116")
        e116coef = float(np.mean([m.coef_[ei] for (sc, m) in coefs]))
    results[(kind, spec, w116)] = (pre, post, chosen)
    if e116coef is not None:
        print(f"      alpha(per-fold)={chosen}  e116_std_coef={e116coef:+.4f}")
    else:
        print(f"      alpha(per-fold)={chosen}")
    if best is None or post < best[0]:
        best = (post, pre, f"{kind}|{spec}|e116={w116}", oof.copy(), chosen)

print("\n=== BEST regularized config ===")
print(f"  {best[2]}  pre={best[1]:.4f}  post={best[0]:.4f}  alphas={best[4]}")

# ----- e116 marginal: best spec with vs without e116 (post-proj) -----
print("\n=== e116 marginal (ridge arms_full, with vs without) ===")
Xn, _ = build_features("arms_full", False)
Xy, _ = build_features("arms_full", True)
oof_no, _, _ = run_oof(Xn, "ridge", fold, group)
oof_yes, _, _ = run_oof(Xy, "ridge", fold, group)
post_no = H.rmse(H.project(oof_no, well, md, dz), target)
post_yes = H.rmse(H.project(oof_yes, well, md, dz), target)
print(f"  ridge arms_full no-e116 post={post_no:.4f}  with-e116 post={post_yes:.4f}  marginal={post_yes-post_no:+.4f}")

# ----- Robustness across 4 well-fold seeds -----
print("\n=== Robustness across 4 well-fold seeds (best config) ===")
bkind, bspec, be116 = best[2].split("|")
be116 = be116.split("=")[1] == "True"
Xb, _ = build_features(bspec, be116)

# group->fold reshuffle (group-rank%5 with different group ordering seeds)
uniq_g = np.unique(group)
posts = []
for seed in range(4):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(uniq_g))
    gf = {g: (perm[i] % 5) for i, g in enumerate(uniq_g)}
    fold_s = np.array([gf[g] for g in group])
    oof_s, _, _ = run_oof(Xb, bkind, fold_s, group)
    post_s = H.rmse(H.project(oof_s, well, md, dz), target)
    posts.append(post_s)
    print(f"  seed {seed}: post={post_s:.4f}")
posts = np.array(posts)
print(f"  mean={posts.mean():.4f}  std={posts.std():.4f}  min={posts.min():.4f}  max={posts.max():.4f}")

# ----- save best OOF -----
np.save(os.path.join(H.HERE, "strat_ridge_best.npy"), best[3])
print(f"\nsaved strat_ridge_best.npy  ({time.time()-t0:.0f}s)")
