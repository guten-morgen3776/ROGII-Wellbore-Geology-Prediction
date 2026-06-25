"""
Robustness + nested-CV honesty check for the best gate config found in strat_gate.py:
  best = joint gate{pf,uk,hgb}, shallow GBDT (depth2/leaf7/msl40), lam=0.7, +proj = 8.0354.

Checks:
 (1) Nested-CV honesty: pick (hp,lam) on inner folds (tune on train-of-train, never full data),
     predict outer fold. Confirms the shallow-tree win is not a full-data tuning leak.
 (2) Fold-seed robustness: refit OOF under 5 random WELL-fold seeds + the tw-fold; RMSE spread.
 (3) Per-well bootstrap of pooled-SSE gain vs clean baseline 8.2364: P(gain>0), thin-tail check.
"""
import numpy as np, pandas as pd
import harness as H, combine as C

a = H.load_arms()
t = a["target"]; well = a["well"]; fold = a["fold"]; md = a["md_since"]; dz = a["dz"]; ss = a["seed_std"]
ALL = {k: a[k] for k in ["pf", "uk", "hgb", "e116"]}
SUB = ["pf", "uk", "hgb"]
arms = {k: ALL[k] for k in SUB}

HP0 = dict(max_depth=2, max_leaf_nodes=7, learning_rate=0.05, max_iter=250,
           l2_regularization=1.0, min_samples_leaf=40, random_state=0)
HP_DEF = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250,
              l2_regularization=1.0, min_samples_leaf=25, random_state=0)
HP1 = dict(max_depth=1, max_leaf_nodes=3, learning_rate=0.05, max_iter=200,
           l2_regularization=2.0, min_samples_leaf=60, random_state=0)

flat = H.rmse(np.zeros_like(t), t)
print(f"SANITY flat={flat:.4f}")

# precompute per-well stats once (features are fold-independent)
st, Sij, Sit, Stt, uniq, inv = C.per_well_stats(arms, t, well, ss, SUB)
FEATS = [c for c in st.columns if c not in C.CONSIST_EXCLUDE]
nw = st["n"].values
Worac = C.oracle_weights(Sij, Sit)
X = st[FEATS].values
nW = len(uniq)

# map each well -> tw fold
wfmap = {}; [wfmap.setdefault(w, f) for w, f in zip(well, fold)]
tw_fold = np.array([wfmap[w] for w in uniq])

from sklearn.ensemble import HistGradientBoostingRegressor


def gate_with_foldarr(well_fold, lam, hp):
    """OOF gate using an arbitrary per-well fold assignment; returns pooled post-proj rmse + proj pred + per-well sse."""
    k = len(SUB)
    Wpred = np.zeros((nW, k))
    for f in sorted(set(well_fold)):
        tr = well_fold != f; te = well_fold == f
        gw = C.global_weights(Sij, Sit, np.where(tr)[0])
        for i in range(k):
            m = HistGradientBoostingRegressor(**hp).fit(X[tr], Worac[tr, i], sample_weight=nw[tr])
            Wpred[te, i] = gw[i] + lam * (m.predict(X[te]) - gw[i])
    pred = C.predict_points(Wpred, arms, inv, SUB)
    proj = H.project(pred, well, md, dz)
    sse = C.sse_from_weights(Sij, Sit, Stt, Wpred)  # PRE-proj per-well sse
    return H.rmse(proj, t), proj, Wpred


# ---------------------------------------------------------------
print("\n=== (1) NESTED-CV honesty: tune (hp,lam) on inner folds, predict outer ===")
# For each outer tw-fold, on the TRAIN wells only, do an inner 4-fold split (by group-rank within train)
# to pick the best (hp,lam); then fit on all train wells and predict outer fold. Pool.
HP_CANDS = [("def", HP_DEF), ("hp0", HP0), ("hp1", HP1)]
LAM_CANDS = [0.3, 0.5, 0.7, 0.9]
k = len(SUB)

# group ids per well for inner split
grpmap = {}; [grpmap.setdefault(w, g) for w, g in zip(well, a["group"])]
well_grp = np.array([grpmap[w] for w in uniq])

Wpred_nested = np.zeros((nW, k))
picks = []
for of in sorted(set(tw_fold)):
    out_te = tw_fold == of
    tr_idx = np.where(~out_te)[0]
    # inner folds: rank groups within train, %4
    g_tr = well_grp[tr_idx]
    uq = np.unique(g_tr); rank = {g: i for i, g in enumerate(uq)}
    inner_fold_tr = np.array([rank[g] % 4 for g in g_tr])
    # evaluate each (hp,lam) by inner OOF pooled sse over train wells
    best = (None, None, 1e18)
    for hpn, hp in HP_CANDS:
        for lam in LAM_CANDS:
            Wi = np.zeros((len(tr_idx), k))
            for inf in range(4):
                itr = inner_fold_tr != inf; ite = inner_fold_tr == inf
                gi = tr_idx[itr]; ge = tr_idx[ite]
                gw = C.global_weights(Sij, Sit, gi)
                for ci in range(k):
                    m = HistGradientBoostingRegressor(**hp).fit(X[gi], Worac[gi, ci], sample_weight=nw[gi])
                    Wi[ite, ci] = gw[ci] + lam * (m.predict(X[ge]) - gw[ci])
            sse = C.sse_from_weights(Sij[tr_idx], Sit[tr_idx], Stt[tr_idx], Wi).sum()
            if sse < best[2]:
                best = (hpn, lam, sse, hp)
    hpn, lam, _, hp = best
    picks.append((of, hpn, lam))
    # refit on all train wells, predict outer
    gw = C.global_weights(Sij, Sit, tr_idx)
    oi = np.where(out_te)[0]
    for ci in range(k):
        m = HistGradientBoostingRegressor(**hp).fit(X[tr_idx], Worac[tr_idx, ci], sample_weight=nw[tr_idx])
        Wpred_nested[oi, ci] = gw[ci] + lam * (m.predict(X[oi]) - gw[ci])

pred_n = C.predict_points(Wpred_nested, arms, inv, SUB)
proj_n = H.project(pred_n, well, md, dz)
print("  inner picks per outer fold (fold, hp, lam):", picks)
print(f"  NESTED-CV post-proj RMSE = {H.rmse(proj_n, t):.4f}  (vs fixed-hp0 8.0354, baseline 8.2364)")

# ---------------------------------------------------------------
print("\n=== (2) fold-seed robustness (best fixed config hp0 lam0.7) ===")
rmses = {}
r_tw, proj_best, Wp_best = gate_with_foldarr(tw_fold, 0.7, HP0)
rmses["tw"] = r_tw
print(f"  tw-fold (production): {r_tw:.4f}")
rng = np.random.default_rng(0)
seed_vals = []
for s in range(5):
    rr = np.random.default_rng(100 + s)
    rand_fold = rr.integers(0, 5, size=nW)
    r, _, _ = gate_with_foldarr(rand_fold, 0.7, HP0)
    rmses[f"seed{s}"] = r; seed_vals.append(r)
    print(f"  random well-fold seed{s}: {r:.4f}")
print(f"  spread: tw={r_tw:.4f}  rand mean={np.mean(seed_vals):.4f} std={np.std(seed_vals):.4f} "
      f"min={min(seed_vals):.4f} max={max(seed_vals):.4f}")

# ---------------------------------------------------------------
print("\n=== (3) per-well bootstrap of pooled-SSE gain vs clean baseline 8.2364 ===")
# baseline: gate{pf,uk}+0.15hgb+proj
sub2 = ["pf", "uk"]; arms2 = {k: ALL[k] for k in sub2}
st2, Sij2, Sit2, Stt2, uniq2, inv2 = C.per_well_stats(arms2, t, well, ss, sub2)
wf2 = np.array([wfmap[w] for w in uniq2])
Wp2, _, _ = C.gate_oof(st2, Sij2, Sit2, Stt2, wf2, sub2, lam=0.5)
pred2 = C.predict_points(Wp2, arms2, inv2, sub2)
pred2 = 0.85 * pred2 + 0.15 * ALL["hgb"]
proj_base = H.project(pred2, well, md, dz)
print(f"  baseline check post-proj = {H.rmse(proj_base, t):.4f} (expect 8.2364)")

# per-well SSE (post-proj) for best and baseline
def per_well_sse_post(proj):
    e = (proj - t) ** 2
    return np.bincount(inv, weights=e, minlength=nW)

sse_best = per_well_sse_post(proj_best)
sse_base = per_well_sse_post(proj_base)
n_per = np.bincount(inv, minlength=nW)
tot_n = n_per.sum()
gain_well = sse_base - sse_best  # positive => best better on this well
print(f"  pooled: best={np.sqrt(sse_best.sum()/tot_n):.4f}  base={np.sqrt(sse_base.sum()/tot_n):.4f}")
print(f"  total SSE gain={gain_well.sum():.1f}  wells best>base: {(gain_well>0).sum()}/{nW}")
# top contributors
ord_g = np.argsort(-gain_well)
top5 = gain_well[ord_g[:5]].sum()
print(f"  top-5 wells contribute {top5/gain_well.sum()*100:.1f}% of total gain")
print(f"  top-1 {gain_well[ord_g[0]]:.1f}  worst (most hurt) {gain_well[ord_g[-1]]:.1f}")

# bootstrap over wells
rng = np.random.default_rng(7)
B = 2000
pos = 0; gains = np.empty(B)
for b in range(B):
    idx = rng.integers(0, nW, nW)
    g = gain_well[idx].sum()
    gains[b] = g
    if g > 0: pos += 1
print(f"  bootstrap P(gain>0) = {pos/B:.4f}  (B={B})")
print(f"  gain mean={gains.mean():.1f} p2.5={np.percentile(gains,2.5):.1f} p97.5={np.percentile(gains,97.5):.1f}")

# thin-tail: drop top-3 gain wells, does it still beat baseline?
drop = ord_g[:3]
mask = np.ones(nW, bool); mask[drop] = False
rmse_drop = np.sqrt(sse_best[mask].sum() / n_per[mask].sum())
rmse_base_drop = np.sqrt(sse_base[mask].sum() / n_per[mask].sum())
print(f"  drop top-3 gain wells: best={rmse_drop:.4f} base={rmse_base_drop:.4f} "
      f"still-better={rmse_drop<rmse_base_drop}")
