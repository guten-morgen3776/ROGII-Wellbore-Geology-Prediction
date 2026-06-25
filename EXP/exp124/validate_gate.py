"""Validate the generalized gate vs production, then core 3-arm vs 4-arm gate comparison (pre/post proj)."""
import numpy as np, harness as H, combine as C

a = H.load_arms()
t = a["target"]; well = a["well"]; fold = a["fold"]; md = a["md_since"]; dz = a["dz"]; ss = a["seed_std"]
arms_pt = {k: a[k] for k in ["pf", "uk", "hgb", "e116"]}

def well_fold_of(st_well):
    # map each well to its fold (well-constant)
    wf_map = {}
    for w, f in zip(well, fold):
        wf_map.setdefault(w, f)
    return np.array([wf_map[w] for w in st_well])

def run(subset, lam=0.5, hgb_outside=None, tag=""):
    st, Sij, Sit, Stt, uniq, inv = C.per_well_stats(arms_pt, t, well, ss, subset)
    wf = well_fold_of(uniq)
    Wp, rmse_gate, sse = C.gate_oof(st, Sij, Sit, Stt, wf, subset, lam=lam)
    pred = C.predict_points(Wp, arms_pt, inv, subset)
    if hgb_outside is not None:
        pred = (1 - hgb_outside) * pred + hgb_outside * arms_pt["hgb"]
    r_pre = H.rmse(pred, t)
    r_post = H.rmse(H.project(pred, well, md, dz), t)
    print(f"  gate[{'+'.join(subset):16s}]{('+%.2fhgb'%hgb_outside) if hgb_outside else '':9s} lam{lam}  pre {r_pre:.4f}  +proj {r_post:.4f}")
    return r_pre, r_post

print("=== validate: reproduce production structure (gate pf,uk + 0.15 hgb outside) ===")
run(["pf", "uk"], hgb_outside=0.15, tag="prod-like")
print("  (production blend_base=8.2582 pre / proj_base~8.19; clean CONSIST gate expected ~8.23-8.27)")

print("\n=== joint gate over arm subsets ===")
for sub in [["pf", "uk"], ["pf", "uk", "hgb"], ["pf", "uk", "e116"], ["pf", "uk", "hgb", "e116"]]:
    run(sub)

print("\n=== production-structure with e116 inside the structural gate (+0.15 hgb outside) ===")
run(["pf", "uk"], hgb_outside=0.15)
run(["pf", "uk", "e116"], hgb_outside=0.15)
run(["pf", "uk", "hgb", "e116"], hgb_outside=0.0)

print("\n=== lambda sweep on 4-arm joint gate ===")
for lam in [0.0, 0.3, 0.5, 0.7, 1.0]:
    run(["pf", "uk", "hgb", "e116"], lam=lam)
