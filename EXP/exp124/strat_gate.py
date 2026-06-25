"""
STRATEGY C — per-well gated combiner (exp124).

Confirm/refute preliminary best joint gate{pf,uk,hgb}+proj=8.1814 (clean, leak-free).
Find best leak-free gate. Determine definitively whether e116 can EVER help the gate.

All gate features are arm-derived per-well statistics (means/absmeans/stds, pairwise
disagree/corr, PF seed_std aggregates) + optionally mean md_since/dz aggregates.
NONE read eval-zone TVT. Oracle weights are FIT TARGETS only (regressed OOF per fold).
Leak-free confirmed.
"""
import numpy as np, pandas as pd
import harness as H, combine as C

a = H.load_arms()
t = a["target"]; well = a["well"]; fold = a["fold"]
md = a["md_since"]; dz = a["dz"]; ss = a["seed_std"]

# sanity
flat = H.rmse(np.zeros_like(t), t)
print(f"SANITY flat={flat:.4f} (must be 15.9099)  pf={H.rmse(a['pf'],t):.4f}  hgb={H.rmse(a['hgb'],t):.4f}")

ALL_PT = {k: a[k] for k in ["pf", "uk", "hgb", "e116", "e116_raw"]}


def well_fold_of(st_well):
    wf_map = {}
    for w, f in zip(well, fold):
        wf_map.setdefault(w, f)
    return np.array([wf_map[w] for w in st_well])


def add_md_feats(st, arms_pt_subset, inv):
    """add leak-free per-well md_since/dz aggregates (test-computable)."""
    nW = len(st)
    n = np.bincount(inv, minlength=nW).astype(float)
    md_mean = np.bincount(inv, weights=md, minlength=nW) / n
    md_max = np.zeros(nW); dz_mean = np.bincount(inv, weights=dz, minlength=nW) / n
    dz_abs = np.bincount(inv, weights=np.abs(dz), minlength=nW) / n
    order = np.argsort(inv, kind="stable")
    inv_s = inv[order]; md_s = md[order]
    bnd = np.searchsorted(inv_s, np.arange(nW + 1))
    for wi in range(nW):
        seg = md_s[bnd[wi]:bnd[wi + 1]]
        if len(seg): md_max[wi] = seg.max()
    st = st.copy()
    st["md_mean"] = md_mean; st["md_max"] = md_max
    st["dz_mean"] = dz_mean; st["dz_abs"] = dz_abs
    return st


def run(subset, lam=0.5, hgb_outside=None, gbdt_kw=None, feats_extra=False,
        e116_resid=False, clip=None, tag="", arms_override=None):
    """Run a gate config. Returns (r_pre, r_post, pred_post_delta)."""
    arms_pt = arms_override if arms_override is not None else {k: ALL_PT[k] for k in subset}
    st, Sij, Sit, Stt, uniq, inv = C.per_well_stats(arms_pt, t, well, ss, subset)
    if feats_extra:
        st = add_md_feats(st, arms_pt, inv)
    wf = well_fold_of(uniq)
    feats = [c for c in st.columns if c not in C.CONSIST_EXCLUDE]
    Wp, _, _ = C.gate_oof(st, Sij, Sit, Stt, wf, subset, lam=lam,
                          feats=feats, gbdt_kw=gbdt_kw)
    if clip is not None:
        Wp = np.clip(Wp, clip[0], clip[1])
        sse = C.sse_from_weights(Sij, Sit, Stt, Wp)
    pred = C.predict_points(Wp, arms_pt, inv, subset)
    if hgb_outside is not None:
        pred = (1 - hgb_outside) * pred + hgb_outside * ALL_PT["hgb"]
    r_pre = H.rmse(pred, t)
    proj = H.project(pred, well, md, dz)
    r_post = H.rmse(proj, t)
    print(f"  [{tag:34s}] lam{lam:<4} pre {r_pre:.4f}  +proj {r_post:.4f}")
    return r_pre, r_post, proj


# ============================================================
print("\n=== STEP 1: reproduce baselines ===")
run(["pf", "uk"], hgb_outside=0.15, tag="prod gate{pf,uk}+0.15hgb")  # expect 8.2364
run(["pf", "uk", "hgb"], tag="joint gate{pf,uk,hgb}")                # expect 8.1814

# ============================================================
print("\n=== STEP 2: lambda sweep over structures ===")
LAMS = [0.0, 0.2, 0.3, 0.5, 0.7, 1.0]
results = {}


def sweep(subset, tag, **kw):
    best = (None, 1e9, None)
    for lam in LAMS:
        rp, rpo, proj = run(subset, lam=lam, tag=f"{tag} lam={lam}", **kw)
        if rpo < best[1]:
            best = (lam, rpo, proj)
    results[tag] = best
    print(f"   >> BEST {tag}: lam={best[0]} post={best[1]:.4f}")
    return best


print("-- A: {pf,uk,hgb} joint --")
sweep(["pf", "uk", "hgb"], "A:{pf,uk,hgb}")

print("-- B: {pf,uk,hgb,e116} joint --")
sweep(["pf", "uk", "hgb", "e116"], "B:{pf,uk,hgb,e116}")

print("-- C: {pf,uk,e116}+0.15hgb outside --")
sweep(["pf", "uk", "e116"], "C:{pf,uk,e116}+0.15hgb", hgb_outside=0.15)

print("-- D: {pf,uk,e116} joint +0.15 hgb_outside vs {pf,uk,e116,hgb} --")
# D = gate {pf,uk,e116} jointly then add hgb outside (same as C); also test hgb_outside on 4-arm
sweep(["pf", "uk", "hgb", "e116"], "D:{pf,uk,hgb,e116}+0", )


# ============================================================
print("\n=== STEP 2b: e116-as-residual (residualize e116 vs uk per fold) ===")
# Build e116_resid arm: per typewell fold, regress e116 on uk (+intercept), take residual.
# This removes the collinear part so the gate sees only the orthogonal structural-dip signal.
def build_resid_arm(base_name="uk", which="e116"):
    e = ALL_PT[which].copy(); u = ALL_PT[base_name]
    resid = np.zeros_like(e)
    for f in sorted(set(fold)):
        tr = fold != f; te = fold == f
        A = np.c_[u[tr], np.ones(tr.sum())]
        coef, *_ = np.linalg.lstsq(A, e[tr], rcond=None)
        resid[te] = e[te] - (coef[0] * u[te] + coef[1])
    return resid

e116_resid = build_resid_arm("uk", "e116")
ALL_PT["e116r"] = e116_resid
print(f"  e116r standalone RMSE={H.rmse(e116_resid,t):.4f} (residual, not a predictor itself)")
# gate {pf,uk,hgb,e116r}: e116r is orthogonal to uk
arms_pt = {"pf": ALL_PT["pf"], "uk": ALL_PT["uk"], "hgb": ALL_PT["hgb"], "e116r": e116_resid}
sweep(["pf", "uk", "hgb", "e116r"], "E:{pf,uk,hgb,e116resid}", arms_override=arms_pt)

# also e116_raw (c=1 raw drift, gate can rescale)
arms_pt2 = {"pf": ALL_PT["pf"], "uk": ALL_PT["uk"], "hgb": ALL_PT["hgb"], "e116_raw": ALL_PT["e116_raw"]}
sweep(["pf", "uk", "hgb", "e116_raw"], "F:{pf,uk,hgb,e116raw}", arms_override=arms_pt2)


# ============================================================
print("\n=== STEP 3: GBDT hyperparams + clip + md feats on best structure {pf,uk,hgb} ===")
base_best = results["A:{pf,uk,hgb}"][1]
best_overall = ("A_default", base_best, results["A:{pf,uk,hgb}"][2], 0.5)

HP_GRID = [
    dict(max_depth=2, max_leaf_nodes=7,  learning_rate=0.05, max_iter=250, l2_regularization=1.0, min_samples_leaf=40, random_state=0),
    dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250, l2_regularization=1.0, min_samples_leaf=25, random_state=0),  # default
    dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.03, max_iter=400, l2_regularization=2.0, min_samples_leaf=40, random_state=0),
    dict(max_depth=4, max_leaf_nodes=31, learning_rate=0.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=20, random_state=0),
]
for hi, hp in enumerate(HP_GRID):
    for lam in [0.3, 0.5, 0.7]:
        rp, rpo, proj = run(["pf", "uk", "hgb"], lam=lam, gbdt_kw=hp,
                            tag=f"hp{hi} lam{lam}")
        if rpo < best_overall[1]:
            best_overall = (f"hp{hi}_lam{lam}", rpo, proj, lam)

print("\n-- md/dz per-well feats added to {pf,uk,hgb} --")
for lam in [0.3, 0.5, 0.7]:
    rp, rpo, proj = run(["pf", "uk", "hgb"], lam=lam, feats_extra=True, tag=f"+mdfeats lam{lam}")
    if rpo < best_overall[1]:
        best_overall = (f"mdfeats_lam{lam}", rpo, proj, lam)

print("\n-- weight clip ranges on {pf,uk,hgb} --")
for clip in [(-0.2, 1.2), (0.0, 1.0), (-0.5, 1.5)]:
    for lam in [0.5]:
        rp, rpo, proj = run(["pf", "uk", "hgb"], lam=lam, clip=clip, tag=f"clip{clip} lam{lam}")
        if rpo < best_overall[1]:
            best_overall = (f"clip{clip}_lam{lam}", rpo, proj, lam)

print(f"\n=== BEST OVERALL: {best_overall[0]} post={best_overall[1]:.4f} (lam={best_overall[3]}) ===")

# ============================================================
print("\n=== STEP 4: e116 marginal at best lambda for each structure ===")
# Compare {pf,uk,hgb} vs {pf,uk,hgb,e116} at matched lambda (best of A)
lamA = results["A:{pf,uk,hgb}"][0]
_, r3, _ = run(["pf", "uk", "hgb"], lam=lamA, tag="e116-margin base{pf,uk,hgb}")
_, r4, _ = run(["pf", "uk", "hgb", "e116"], lam=lamA, tag="e116-margin +e116")
print(f"   e116 marginal (4arm - 3arm) at lam={lamA}: {r4 - r3:+.4f}  (negative=helps)")
# best-of-each
e116_marg_best = results["B:{pf,uk,hgb,e116}"][1] - results["A:{pf,uk,hgb}"][1]
print(f"   e116 marginal (best B - best A): {e116_marg_best:+.4f}")
# residual version best
e116_marg_resid = results["E:{pf,uk,hgb,e116resid}"][1] - results["A:{pf,uk,hgb}"][1]
print(f"   e116resid marginal (best E - best A): {e116_marg_resid:+.4f}")

# Save best
np.save("strat_gate_best.npy", best_overall[2])
print(f"\nSAVED strat_gate_best.npy  rmse={best_overall[1]:.4f}")
print(f"clean baseline 8.2364   best={best_overall[1]:.4f}  gain={8.2364-best_overall[1]:+.4f}")

# stash for robustness step
import pickle
with open("/tmp/strat_gate_state.pkl", "wb") as f:
    pickle.dump(dict(best=best_overall, results=results, lamA=lamA), f)
