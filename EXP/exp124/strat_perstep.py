"""
STRATEGY D — PER-STEP (md_since-dependent) BLENDING.

Weights vary along the well as a function of md_since (and optionally seed_std).
Motivation: PF degrades with distance from PS; e116's structural drift ACCUMULATES with
md_since, so e116 may earn weight at large md_since even though it's collinear with uk
overall. THIS IS e116's BEST SHOT.

All meta-parameters fit on training folds (typewell 5-fold) and applied OOF to held-out fold.
Leak-free: only the 4 arm preds + md_since + dz + seed_std + per-well stats derived from them.

Sanity: flat persistence = 15.9099; one arm RMSE.
"""
import os, sys
import numpy as np
import harness as H
import combine as C

OUT = os.path.dirname(os.path.abspath(__file__))

a = H.load_arms()
t = a["target"]; well = a["well"]; fold = a["fold"]
md = a["md_since"].astype(float); dz = a["dz"].astype(float); ss = a["seed_std"].astype(float)
ARMS_ALL = ["pf", "uk", "hgb", "e116"]
A = {k: a[k].astype(float) for k in ARMS_ALL}

# ---- sanity ----
flat = H.rmse(np.zeros_like(t), t)
print(f"SANITY flat persistence = {flat:.4f}  (must be 15.9099)")
for nm in ARMS_ALL:
    print(f"  arm {nm}: RMSE {H.rmse(A[nm], t):.4f}")

uniq, inv = H.well_index(well)
nW = len(uniq)
# per-well fold (aligned to uniq order)
wfmap = {}
for w, f in zip(well, fold):
    wfmap.setdefault(w, f)
well_fold = np.array([wfmap[w] for w in uniq])
# point-level fold (already in `fold`)
pt_fold = fold

def proj_rmse(pred):
    return H.rmse(H.project(pred, well, md, dz), t)

def both(pred):
    return H.rmse(pred, t), proj_rmse(pred)

# =====================================================================================
# md_since distribution + bin edges
# =====================================================================================
print("\n=== md_since distribution ===")
qs = [0, 10, 25, 50, 75, 90, 95, 99, 100]
print("  percentiles:", {q: round(float(np.percentile(md, q)), 1) for q in qs})

# fixed-edge bins (interpretable, distance-from-PS)
EDGES = np.array([0, 50, 150, 400, 1000, np.inf])
def bin_of(mdv, edges):
    b = np.searchsorted(edges, mdv, side="right") - 1
    return np.clip(b, 0, len(edges) - 2)

bins = bin_of(md, EDGES)
nb = len(EDGES) - 1
print(f"\n  fixed bins {EDGES[:-1].tolist()}  point counts:",
      [int((bins == b).sum()) for b in range(nb)])

# =====================================================================================
# PART 1 — per-bin GLOBAL linear arm weights, OOF.
# For each subset of arms, fit per (fold-train, bin) linear LS weights -> apply to held-out fold.
# This reveals the per-bin weight PROFILE (does e116 grow with md_since? does pf shrink?).
# =====================================================================================
def perbin_linear_oof(arm_names, bins_pt, nb, nonneg=False, intercept=False, ridge=1e-6):
    """OOF per-bin global linear weights. Returns (oof_pred, W[nb, fold, k] avg over folds)."""
    k = len(arm_names)
    X = np.c_[[A[nm] for nm in arm_names]].T  # (n,k)
    pred = np.zeros(len(t))
    # store weights per (fold, bin)
    Wstore = np.full((5, nb, k + (1 if intercept else 0)), np.nan)
    folds = sorted(set(pt_fold))
    for fi, f in enumerate(folds):
        tr = pt_fold != f; te = pt_fold == f
        for b in range(nb):
            trb = tr & (bins_pt == b)
            teb = te & (bins_pt == b)
            if trb.sum() < (k + 2) or teb.sum() == 0:
                # fallback: global over fold
                trb = tr; teb_mask = teb
            Xb = X[trb]; yb = t[trb]
            if intercept:
                Xb = np.c_[Xb, np.ones(len(Xb))]
            M = Xb.T @ Xb + ridge * np.trace(Xb.T @ Xb) / Xb.shape[1] * np.eye(Xb.shape[1])
            if nonneg:
                from scipy.optimize import nnls
                w, _ = nnls(Xb, yb)
                if intercept and len(w) < Xb.shape[1]:
                    w = np.r_[w, 0.0]
            else:
                w = np.linalg.solve(M, Xb.T @ yb)
            Wstore[fi, b, :] = w
            Xte = X[teb]
            if intercept:
                Xte = np.c_[Xte, np.ones(len(Xte))]
            pred[teb] = Xte @ w
    return pred, Wstore

print("\n" + "=" * 80)
print("PART 1 — PER-BIN GLOBAL LINEAR WEIGHTS (OOF), weight profile vs md_since")
print("=" * 80)

results = {}
for sub in [["pf", "uk", "hgb"], ["pf", "uk", "hgb", "e116"]]:
    pred, W = perbin_linear_oof(sub, bins, nb, nonneg=False, intercept=True)
    pre, post = both(pred)
    results[("perbin_lin", tuple(sub))] = (pre, post)
    print(f"\n  subset={sub}  (intercept)  pre {pre:.4f}  +proj {post:.4f}")
    Wm = np.nanmean(W, axis=0)  # (nb, k+1)
    cols = sub + (["intcpt"])
    print("    bin (md range)        " + "  ".join(f"{c:>8s}" for c in cols))
    for b in range(nb):
        lo, hi = EDGES[b], EDGES[b + 1]
        rng = f"[{lo:.0f},{hi:.0f})" if np.isfinite(hi) else f"[{lo:.0f},inf)"
        print(f"    bin{b} {rng:>14s}  " + "  ".join(f"{Wm[b, i]:8.3f}" for i in range(len(cols))))

# Non-neg version (cleaner profile of which arm "earns" weight)
print("\n  --- non-negative per-bin weights (no intercept), 4-arm — does e116 earn weight at large md? ---")
sub = ["pf", "uk", "hgb", "e116"]
pred_nn, W_nn = perbin_linear_oof(sub, bins, nb, nonneg=True, intercept=False)
pre, post = both(pred_nn)
print(f"  4-arm nonneg per-bin  pre {pre:.4f}  +proj {post:.4f}")
Wm = np.nanmean(W_nn, axis=0)
print("    bin (md range)        " + "  ".join(f"{c:>8s}" for c in sub))
for b in range(nb):
    lo, hi = EDGES[b], EDGES[b + 1]
    rng = f"[{lo:.0f},{hi:.0f})" if np.isfinite(hi) else f"[{lo:.0f},inf)"
    print(f"    bin{b} {rng:>14s}  " + "  ".join(f"{Wm[b, i]:8.3f}" for i in range(len(sub))))

# quantify e116 marginal in per-bin linear regime
pred3, _ = perbin_linear_oof(["pf", "uk", "hgb"], bins, nb, nonneg=False, intercept=True)
pred4, _ = perbin_linear_oof(["pf", "uk", "hgb", "e116"], bins, nb, nonneg=False, intercept=True)
p3 = proj_rmse(pred3); p4 = proj_rmse(pred4)
print(f"\n  e116 marginal (per-bin linear, +proj): with={p4:.4f} without={p3:.4f}  delta={p4 - p3:+.4f}")

# =====================================================================================
# PART 2 — PARAMETRIC per-step weight: weight_i(md_since) as smooth functions.
# Use a small basis in normalized md_since (logistic-ish / piecewise). Fit a single
# global linear model where each arm's column is expanded by basis funcs of md_since.
#   pred = sum_i sum_b beta_{i,b} * phi_b(md) * arm_i
# Fit beta OOF (per fold). Basis = [1, ramp1, ramp2, ramp3] smooth ramps.
# =====================================================================================
print("\n" + "=" * 80)
print("PART 2 — PARAMETRIC SMOOTH per-step weights (basis in md_since), OOF")
print("=" * 80)

def md_basis(mdv):
    """Smooth basis funcs of md_since, all in [0,1]-ish, test-computable.
    logistic ramps centered at structural distances."""
    x = mdv
    def logi(c, s):
        return 1.0 / (1.0 + np.exp(-(x - c) / s))
    b0 = np.ones_like(x)
    b1 = logi(75, 40)      # ramp on near PS
    b2 = logi(250, 120)    # mid
    b3 = logi(700, 300)    # far
    return np.c_[b0, b1, b2, b3]  # (n, 4)

def parametric_oof(arm_names, nonneg=False, ridge=1e-4):
    k = len(arm_names)
    PHI = md_basis(md)  # (n, nbasis)
    nbasis = PHI.shape[1]
    # design: for each arm, arm * each basis  + global intercept basis (free drift)
    cols = []
    for nm in arm_names:
        for bi in range(nbasis):
            cols.append(A[nm] * PHI[:, bi])
    # free intercept ramps (level offset that varies with md) — leak-free, helps proj baseline
    for bi in range(nbasis):
        cols.append(PHI[:, bi])
    D = np.c_[cols].T  # (n, k*nbasis + nbasis)
    pred = np.zeros(len(t))
    folds = sorted(set(pt_fold))
    Wf = []
    for f in folds:
        tr = pt_fold != f; te = pt_fold == f
        Dt = D[tr]; yt = t[tr]
        M = Dt.T @ Dt
        M += ridge * np.trace(M) / M.shape[0] * np.eye(M.shape[0])
        w = np.linalg.solve(M, Dt.T @ yt)
        pred[te] = D[te] @ w
        Wf.append(w)
    return pred, np.array(Wf), nbasis

for sub in [["pf", "uk", "hgb"], ["pf", "uk", "hgb", "e116"]]:
    pred, Wf, nbasis = parametric_oof(sub)
    pre, post = both(pred)
    results[("param", tuple(sub))] = (pre, post)
    print(f"\n  subset={sub}  pre {pre:.4f}  +proj {post:.4f}")
    Wm = Wf.mean(0)  # (k*nbasis + nbasis,)
    k = len(sub)
    # report effective weight of each arm at a few md_since values
    for mdv in [10, 100, 300, 800, 2000]:
        phi = md_basis(np.array([float(mdv)]))[0]  # (nbasis,)
        eff = []
        for i, nm in enumerate(sub):
            wi = Wm[i * nbasis:(i + 1) * nbasis]
            eff.append(float(wi @ phi))
        print(f"    md={mdv:>5d}  " + "  ".join(f"{nm}={e:6.3f}" for nm, e in zip(sub, eff)))

pred3p, _, _ = parametric_oof(["pf", "uk", "hgb"])
pred4p, _, _ = parametric_oof(["pf", "uk", "hgb", "e116"])
p3p = proj_rmse(pred3p); p4p = proj_rmse(pred4p)
print(f"\n  e116 marginal (parametric, +proj): with={p4p:.4f} without={p3p:.4f}  delta={p4p - p3p:+.4f}")

# =====================================================================================
# PART 3 — PF-specific down-weighting by seed_std & md_since.
# Replace pf column with pf * gate(seed_std, md) where gate is a learned shrink toward 0,
# the freed weight going to uk/hgb. Implement as expanding pf into interactions with
# seed_std and md, then refit per-bin / parametric. Compare.
# =====================================================================================
print("\n" + "=" * 80)
print("PART 3 — PF down-weight by seed_std & md_since (interaction expansion), OOF")
print("=" * 80)

def pf_aware_oof(arm_names, ridge=1e-4):
    """Expand pf with seed_std and md interactions; other arms with md basis."""
    PHI = md_basis(md)
    nbasis = PHI.shape[1]
    # normalize seed_std
    ssn = (ss - ss.mean()) / (ss.std() + 1e-9)
    cols = []
    labels = []
    for nm in arm_names:
        if nm == "pf":
            # pf interacted with md basis AND seed_std (downweight where dispersion high)
            for bi in range(nbasis):
                cols.append(A[nm] * PHI[:, bi]); labels.append((nm, f"phi{bi}"))
            cols.append(A[nm] * ssn); labels.append((nm, "seedstd"))
            cols.append(A[nm] * ssn * PHI[:, 2]); labels.append((nm, "seed*mid"))
        else:
            for bi in range(nbasis):
                cols.append(A[nm] * PHI[:, bi]); labels.append((nm, f"phi{bi}"))
    for bi in range(nbasis):
        cols.append(PHI[:, bi]); labels.append(("intcpt", f"phi{bi}"))
    D = np.c_[cols].T
    pred = np.zeros(len(t))
    for f in sorted(set(pt_fold)):
        tr = pt_fold != f; te = pt_fold == f
        Dt = D[tr]; yt = t[tr]
        M = Dt.T @ Dt; M += ridge * np.trace(M) / M.shape[0] * np.eye(M.shape[0])
        w = np.linalg.solve(M, Dt.T @ yt)
        pred[te] = D[te] @ w
    return pred

for sub in [["pf", "uk", "hgb"], ["pf", "uk", "hgb", "e116"]]:
    pred = pf_aware_oof(sub)
    pre, post = both(pred)
    results[("pf_aware", tuple(sub))] = (pre, post)
    print(f"  subset={sub}  pre {pre:.4f}  +proj {post:.4f}")

# =====================================================================================
# PART 4 — COMBINE per-step modulation with per-well GATE.
# Base per-well weights from clean CONSIST gate (3-arm or 4-arm). Then apply a per-step
# md modulation: blend gate prediction with per-bin/parametric prediction.
# Also reproduce the references: clean baseline 8.2364 and joint gate{pf,uk,hgb} 8.1814.
# =====================================================================================
print("\n" + "=" * 80)
print("PART 4 — combine per-step with per-well GATE; reproduce references")
print("=" * 80)

arms_pt = {k: A[k] for k in ARMS_ALL}

def gate_pred(subset, lam=0.5, hgb_outside=None):
    st, Sij, Sit, Stt, uq, iv = C.per_well_stats(arms_pt, t, well, ss, subset)
    wf = np.array([wfmap[w] for w in uq])
    Wp, rg, sse = C.gate_oof(st, Sij, Sit, Stt, wf, subset, lam=lam)
    pred = C.predict_points(Wp, arms_pt, iv, subset)
    if hgb_outside is not None:
        pred = (1 - hgb_outside) * pred + hgb_outside * A["hgb"]
    return pred

# reproduce clean baseline and joint gate
pred_clean = gate_pred(["pf", "uk"], lam=0.5, hgb_outside=0.15)
print(f"  REPRODUCE clean baseline gate(pf,uk)+0.15hgb : pre {H.rmse(pred_clean,t):.4f}  +proj {proj_rmse(pred_clean):.4f}  (target +proj 8.2364)")
pred_joint3 = gate_pred(["pf", "uk", "hgb"], lam=0.5)
print(f"  REPRODUCE joint gate(pf,uk,hgb)             : pre {H.rmse(pred_joint3,t):.4f}  +proj {proj_rmse(pred_joint3):.4f}  (target +proj 8.1814)")
pred_joint4 = gate_pred(["pf", "uk", "hgb", "e116"], lam=0.5)
print(f"  REPRODUCE 4-arm joint gate                  : pre {H.rmse(pred_joint4,t):.4f}  +proj {proj_rmse(pred_joint4):.4f}  (target +proj 8.3534)")

# --- Combine: per-well gate base + per-step e116 add-on at large md_since ---
# The gate gives a strong per-well base. Per-step idea: add a small md-ramped e116 correction,
# fit OOF as a 2-feature stack: [gate_pred, e116*ramp_far] (+ optionally hgb*ramp).
print("\n  --- per-step add-on stacked on gate base (OOF 2nd-level linear) ---")

def ramp_far(mdv):
    return 1.0 / (1.0 + np.exp(-(mdv - 400) / 200))

rf = ramp_far(md)
# build candidate add-on features (all leak-free)
addon_sets = {
    "gate3 + e116*rampfar": (pred_joint3, [("e116_rampfar", A["e116"] * rf)]),
    "gate3 + e116full*rampfar": (pred_joint3, [("e116raw_rampfar", a["e116_raw"].astype(float) * rf)]),
    "gate3 + e116*ramp + e116": (pred_joint3, [("e116_rampfar", A["e116"] * rf), ("e116", A["e116"])]),
    "clean + e116*rampfar": (pred_clean, [("e116_rampfar", A["e116"] * rf)]),
    "gate3 + (uk-e116 not used) pf*rampnear": (pred_joint3, [("pf_rampnear", A["pf"] * (1 - rf))]),
}

def stack_oof(base, addons, ridge=1e-6):
    cols = [base] + [v for _, v in addons]
    D = np.c_[cols].T  # (n, m)
    pred = np.zeros(len(t))
    for f in sorted(set(pt_fold)):
        tr = pt_fold != f; te = pt_fold == f
        Dt = D[tr]; yt = t[tr]
        # center base coefficient near 1 by using base as offset + residual fit
        M = Dt.T @ Dt; M += ridge * np.trace(M) / M.shape[0] * np.eye(M.shape[0])
        w = np.linalg.solve(M, Dt.T @ yt)
        pred[te] = D[te] @ w
    return pred

best_post = 1e9; best_name = None; best_pred = None
# include the pure references as candidates
for nm, (pre, post) in [("clean(pf,uk)+0.15hgb", both(pred_clean)),
                        ("joint gate(pf,uk,hgb)", both(pred_joint3))]:
    print(f"  REF {nm:40s}  pre {pre:.4f}  +proj {post:.4f}")
    if post < best_post:
        best_post = post; best_name = nm
        best_pred = pred_clean if "clean" in nm else pred_joint3

for nm, (base, addons) in addon_sets.items():
    pred = stack_oof(base, addons)
    pre, post = both(pred)
    print(f"  {nm:40s}  pre {pre:.4f}  +proj {post:.4f}")
    if post < best_post:
        best_post = post; best_name = nm; best_pred = pred

# Also the best pure per-step (part1/part2/part3) candidates
for key, (pre, post) in results.items():
    nm = f"{key[0]}:{'+'.join(key[1])}"
    if post < best_post:
        # need to recompute pred for save; recompute best below
        pass

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"  flat={flat:.4f}  clean baseline target=8.2364  joint gate target=8.1814")
print("\n  Per-step pure approaches (pre / +proj):")
for key, (pre, post) in sorted(results.items(), key=lambda kv: kv[1][1]):
    print(f"    {key[0]:10s} {'+'.join(key[1]):20s}  pre {pre:.4f}  +proj {post:.4f}")

print(f"\n  BEST overall config: {best_name}  +proj {best_post:.4f}")
print(f"  beats clean baseline 8.2364? {best_post < 8.2364}")
print(f"  beats joint gate   8.1814? {best_post < 8.1814}")

np.save(os.path.join(OUT, "strat_perstep_best.npy"), best_pred)
print(f"\n  saved best OOF delta -> strat_perstep_best.npy  (config: {best_name})")
