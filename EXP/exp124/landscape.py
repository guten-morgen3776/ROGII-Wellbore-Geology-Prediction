"""exp124 — first-pass landscape: error correlations, oracle bounds, OOF global linear blends,
and reproduction of the production blend (validate ~8.25 pre-proj / ~8.18-8.23 post-proj).
Answers: is there real headroom, and does e116 add anything beyond {pf,uk,hgb}?"""
import numpy as np
import harness as H

a = H.load_arms()
t = a["target"]; well = a["well"]; fold = a["fold"]; md = a["md_since"]; dz = a["dz"]
arms = {k: a[k] for k in ["pf", "uk", "hgb", "e116"]}
names = list(arms.keys())
E = {k: arms[k] - t for k in names}  # errors

print("=" * 70)
print("STANDALONE (delta) RMSE")
for k in names:
    print(f"  {k:6s} {H.rmse(arms[k], t):.4f}")
print(f"  flat   {H.rmse(np.zeros_like(t), t):.4f}")

print("\nERROR CORRELATION MATRIX (pooled, point-level)")
print("        " + "  ".join(f"{n:>6s}" for n in names))
for i in names:
    row = "  ".join(f"{np.corrcoef(E[i], E[j])[0,1]:6.3f}" for j in names)
    print(f"  {i:6s} {row}")

# ---------- ORACLE: best fixed convex/linear weights (in-sample upper bound) ----------
def best_fixed(subset, nonneg=True, simplex=False):
    from scipy.optimize import minimize, nnls
    X = np.c_[[arms[k] for k in subset]].T
    if simplex:
        k = X.shape[1]
        def obj(w):
            p = X @ w
            return np.mean((p - t) ** 2)
        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
        bnds = [(0, 1)] * k
        r = minimize(obj, np.ones(k) / k, bounds=bnds, constraints=cons, method="SLSQP")
        w = r.x
    elif nonneg:
        w, _ = nnls(X, t)
    else:
        w, *_ = np.linalg.lstsq(X, t, rcond=None)
    return H.rmse(X @ w, t), w

print("\nORACLE fixed-weight (in-sample, unconstrained LS)")
for sub in [["pf", "uk", "hgb"], ["pf", "uk", "hgb", "e116"]]:
    r, w = best_fixed(sub, nonneg=False)
    print(f"  {'+'.join(sub):20s} RMSE {r:.4f}  w={np.round(w,3)}")

# ---------- OOF global linear (honest) ----------
print("\nOOF global-linear (typewell 5-fold, unconstrained LS)")
for sub in [["pf"], ["uk"], ["hgb"], ["pf", "uk"], ["pf", "uk", "hgb"], ["pf", "uk", "hgb", "e116"], ["uk", "hgb", "e116"], ["pf", "hgb", "e116"], ["pf", "uk", "e116"]]:
    X = np.c_[[arms[k] for k in sub]].T
    pred, W = H.fit_linear_oof(X, t, fold, nonneg=False)
    print(f"  {'+'.join(sub):24s} RMSE {H.rmse(pred, t):.4f}  meanW={np.round(W.mean(0),3)}")

# with intercept
print("\nOOF global-linear + intercept")
for sub in [["pf", "uk", "hgb"], ["pf", "uk", "hgb", "e116"]]:
    X = np.c_[[arms[k] for k in sub]].T
    pred, W = H.fit_linear_oof(X, t, fold, nonneg=False, intercept=True)
    print(f"  {'+'.join(sub):24s} RMSE {H.rmse(pred, t):.4f}")

# ---------- per-well oracle (upper bound for any per-well gating) ----------
print("\nPER-WELL ORACLE (in-sample best linear weights per well) — gating ceiling")
uniq, inv = H.well_index(well)
def perwell_oracle(subset):
    X = np.c_[[arms[k] for k in subset]].T
    sse = 0.0; n = 0
    for wi in range(len(uniq)):
        m = inv == wi
        Xi = X[m]; yi = t[m]
        w, *_ = np.linalg.lstsq(Xi, yi, rcond=None)
        p = Xi @ w
        sse += np.sum((p - yi) ** 2); n += m.sum()
    return float(np.sqrt(sse / n))
for sub in [["pf", "uk", "hgb"], ["pf", "uk", "hgb", "e116"]]:
    print(f"  {'+'.join(sub):24s} RMSE {perwell_oracle(sub):.4f}")

# ---------- reproduce production blend + projection ----------
print("\nPRODUCTION reproduction (validate harness)")
import numpy as np
o = np.load("../exp119/exp119_oof.npz", allow_pickle=True)
bc = np.load("../exp119/baseline_cache.npz", allow_pickle=True)
d41_base = o["d41_base"]
blend_prod = 0.85 * d41_base + 0.15 * arms["hgb"]
print(f"  blend_base (0.85 d41 + 0.15 hgb)   RMSE {H.rmse(blend_prod, t):.4f}  (exp expect 8.258)")
proj_prod = H.project(blend_prod, well, md, dz)
print(f"  + projection                       RMSE {H.rmse(proj_prod, t):.4f}  (exp119 proj_base 8.182)")

# apply projection to the OOF 4-arm linear, to compare apples-to-apples
X3 = np.c_[[arms[k] for k in ["pf", "uk", "hgb"]]].T
p3, _ = H.fit_linear_oof(X3, t, fold)
X4 = np.c_[[arms[k] for k in ["pf", "uk", "hgb", "e116"]]].T
p4, _ = H.fit_linear_oof(X4, t, fold)
print(f"  OOF-lin 3-arm + projection         RMSE {H.rmse(H.project(p3, well, md, dz), t):.4f}")
print(f"  OOF-lin 4-arm + projection         RMSE {H.rmse(H.project(p4, well, md, dz), t):.4f}")
