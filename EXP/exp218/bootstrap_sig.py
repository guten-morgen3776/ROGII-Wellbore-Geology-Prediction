"""Bootstrap significance of CB vs HGB (honest CV) on aug_top30 / aug_top50 / top50+exp195+pf.
Well-level and typewell-group-level block bootstrap on per-well SSE (pooled RMSE difference)."""
import os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp071")); import exp071_run as E

d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
tgt = d["target"].astype(np.float64); well = d["well"].astype(str)
aw, bw, group_map, fmap_tw, _ = E.build_exp041_oof()

# per-well aggregation indices
uw, inv = np.unique(well, return_inverse=True)
nwell = len(uw)
npts = np.bincount(inv).astype(np.float64)
grp = np.array([group_map.get(w, -1) for w in uw])

def per_well_sse(d_sub1):
    e2 = (d_sub1 - tgt) ** 2
    return np.bincount(inv, weights=e2, minlength=nwell)

def load(tag, name):
    if tag == "hgb":
        CACHE = {"aug_top30": os.path.join(ROOT, "EXP", "exp202", "oof_aug_top30.npz"),
                 "aug_top50": os.path.join(ROOT, "EXP", "exp202", "oof_aug_top50.npz"),
                 "top50+exp195+pf": os.path.join(ROOT, "EXP", "exp202", "oof_top50+exp195+pf.npz")}
        return np.load(CACHE[name])["d_sub1"]
    return np.load(os.path.join(HERE, f"oof_{tag}__{name}.npz"))["d_sub1"]

def pooled_from_sse(sse):
    return np.sqrt(sse.sum() / npts.sum())

def boot(sse_a, sse_b, unit, B=4000, seed=0):
    """unit='well' or 'group'. Δ = pooled(a) - pooled(b) (a=CB). Negative = CB better."""
    rng = np.random.default_rng(seed)
    if unit == "well":
        keys = np.arange(nwell)
        base_a, base_b, base_n = sse_a, sse_b, npts
    else:
        gids = np.unique(grp)
        # aggregate sse/npts per group
        gmap = {g: i for i, g in enumerate(gids)}
        gidx = np.array([gmap[g] for g in grp])
        base_a = np.bincount(gidx, weights=sse_a)
        base_b = np.bincount(gidx, weights=sse_b)
        base_n = np.bincount(gidx, weights=npts)
        keys = np.arange(len(gids))
    n = len(keys)
    diffs = np.empty(B)
    for i in range(B):
        s = rng.integers(0, n, n)
        ra = np.sqrt(base_a[s].sum() / base_n[s].sum())
        rb = np.sqrt(base_b[s].sum() / base_n[s].sum())
        diffs[i] = ra - rb
    p_better = float(np.mean(diffs < 0))
    ci = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
    return p_better, ci

print(f"{'config':17} {'CB pp':>8} {'HGB pp':>8} {'Δ':>8} | {'well:P(CB<HGB)':>14} {'CI95':>20} | {'grp:P':>7} {'CI95':>20}")
for name in ["aug_top30", "aug_top50", "top50+exp195+pf"]:
    sse_cb = per_well_sse(load("cb", name))
    sse_hgb = per_well_sse(load("hgb", name))
    pcb, phgb = pooled_from_sse(sse_cb), pooled_from_sse(sse_hgb)
    pw, ciw = boot(sse_cb, sse_hgb, "well")
    pg, cig = boot(sse_cb, sse_hgb, "group")
    print(f"{name:17} {pcb:8.4f} {phgb:8.4f} {pcb-phgb:+8.4f} | "
          f"{pw:14.3f} [{ciw[0]:+.3f},{ciw[1]:+.3f}] | {pg:7.3f} [{cig[0]:+.3f},{cig[1]:+.3f}]")
