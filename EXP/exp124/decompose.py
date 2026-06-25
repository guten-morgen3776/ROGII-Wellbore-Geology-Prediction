"""Decompose the winner: separate (joint-HGB gating) from (shallow-gate regularization),
sweep lambda honestly over tw-fold + 3 well-fold seeds, confirm e116 negative, pick ship config."""
import numpy as np, harness as H, combine as C

a = H.load_arms()
t = a["target"]; well = a["well"]; fold_tw = a["fold"]; md = a["md_since"]; dz = a["dz"]; ss = a["seed_std"]
arms_pt = {k: a[k] for k in ["pf", "uk", "hgb", "e116"]}

GBDT_DEFAULT = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250, l2_regularization=1.0, min_samples_leaf=25, random_state=0)
GBDT_SHALLOW = dict(max_depth=2, max_leaf_nodes=7, learning_rate=0.05, max_iter=250, l2_regularization=1.0, min_samples_leaf=40, random_state=0)

def well_fold_map(uniq, fold_arr):
    wf = {}
    for w, f in zip(well, fold_arr):
        wf.setdefault(w, f)
    return np.array([wf[w] for w in uniq])

def random_well_fold(seed, K=5):
    uniqw = np.array(sorted(set(well.tolist())))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniqw))
    fmap = {uniqw[perm[i]]: i % K for i in range(len(uniqw))}
    return np.array([fmap[w] for w in well])

def run_gate(subset, gbdt, lam, fold_arr, hgb_outside=None):
    st, Sij, Sit, Stt, uniq, inv = C.per_well_stats(arms_pt, t, well, ss, subset)
    wf = well_fold_map(uniq, fold_arr)
    Wp, _, _ = C.gate_oof(st, Sij, Sit, Stt, wf, subset, lam=lam, gbdt_kw=gbdt)
    pred = C.predict_points(Wp, arms_pt, inv, subset)
    if hgb_outside is not None:
        pred = (1 - hgb_outside) * pred + hgb_outside * arms_pt["hgb"]
    return H.rmse(H.project(pred, well, md, dz), t)

print("Baselines (tw-fold, +proj):  clean prod gate{pf,uk}+0.15hgb default lam0.5 =",
      round(run_gate(["pf","uk"], GBDT_DEFAULT, 0.5, fold_tw, hgb_outside=0.15), 4))

print("\n=== LEVER DECOMPOSITION (tw-fold, +proj) ===")
print(f"  {'config':52s} {'tw':>8s}")
configs = [
    ("gate{pf,uk}+0.15hgb  DEFAULT lam0.5 (PRODUCTION)", ["pf","uk"], GBDT_DEFAULT, 0.5, 0.15),
    ("gate{pf,uk}+0.15hgb  SHALLOW lam0.5", ["pf","uk"], GBDT_SHALLOW, 0.5, 0.15),
    ("gate{pf,uk}+0.15hgb  SHALLOW lam0.7", ["pf","uk"], GBDT_SHALLOW, 0.7, 0.15),
    ("joint gate{pf,uk,hgb} DEFAULT lam0.5", ["pf","uk","hgb"], GBDT_DEFAULT, 0.5, None),
    ("joint gate{pf,uk,hgb} SHALLOW lam0.5", ["pf","uk","hgb"], GBDT_SHALLOW, 0.5, None),
    ("joint gate{pf,uk,hgb} SHALLOW lam0.7", ["pf","uk","hgb"], GBDT_SHALLOW, 0.7, None),
    ("joint gate{pf,uk,hgb,e116} SHALLOW lam0.5", ["pf","uk","hgb","e116"], GBDT_SHALLOW, 0.5, None),
    ("joint gate{pf,uk,hgb,e116} SHALLOW lam0.7", ["pf","uk","hgb","e116"], GBDT_SHALLOW, 0.7, None),
]
for name, sub, gb, lam, ho in configs:
    print(f"  {name:52s} {run_gate(sub, gb, lam, fold_tw, hgb_outside=ho):8.4f}")

print("\n=== LAMBDA SWEEP joint gate{pf,uk,hgb} SHALLOW: tw + 3 well-fold seeds ===")
seeds = {"tw": fold_tw, "wf0": random_well_fold(0), "wf1": random_well_fold(1), "wf2": random_well_fold(2)}
print(f"  {'lam':>5s}  " + "  ".join(f"{k:>8s}" for k in seeds) + "   mean(wf)")
for lam in [0.3, 0.5, 0.7, 1.0]:
    vals = {k: run_gate(["pf","uk","hgb"], GBDT_SHALLOW, lam, fa) for k, fa in seeds.items()}
    wfmean = np.mean([vals["wf0"], vals["wf1"], vals["wf2"]])
    print(f"  {lam:5.1f}  " + "  ".join(f"{vals[k]:8.4f}" for k in seeds) + f"   {wfmean:8.4f}")

print("\n=== e116 marginal at joint-gate SHALLOW lam0.5 (tw + wf mean) ===")
for sub in [["pf","uk","hgb"], ["pf","uk","hgb","e116"]]:
    vtw = run_gate(sub, GBDT_SHALLOW, 0.5, fold_tw)
    vwf = np.mean([run_gate(sub, GBDT_SHALLOW, 0.5, random_well_fold(s)) for s in range(3)])
    print(f"  {'+'.join(sub):22s}  tw={vtw:.4f}  wf_mean={vwf:.4f}")
