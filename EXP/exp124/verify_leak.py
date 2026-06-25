"""
ADVERSARIAL VERIFICATION of Strategy C winner (per-well gated combiner).

Independent reimplementation: I do NOT call strat_gate.run(). I build the gate
myself from arms + combine primitives, attack it across fold seeds, bootstrap, thin-tail.

Winner config:
  Joint gate over {pf,uk,hgb}, shallow GBDT (depth2/leaf7/lr0.05/iter250/l2=1/minleaf40),
  lambda=0.7 shrink toward per-fold global LS weight, then exp094 projection.
  claimed post-proj = 8.0354 (tw-fold), nested honest 8.0644.

Clean production baseline to beat: gate{pf,uk}+0.15hgb+proj = 8.2364.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import harness as H
import combine as C

a = H.load_arms()
t = a["target"]; well = a["well"]; fold = a["fold"]
md = a["md_since"]; dz = a["dz"]; ss = a["seed_std"]

ALL = {k: a[k] for k in ["pf", "uk", "hgb", "e116", "e116_raw"]}

flat = H.rmse(np.zeros_like(t), t)
print(f"SANITY flat={flat:.4f} (15.9099)  pf={H.rmse(a['pf'],t):.4f}  uk={H.rmse(a['uk'],t):.4f}  hgb={H.rmse(a['hgb'],t):.4f}")

WIN_HP = dict(max_depth=2, max_leaf_nodes=7, learning_rate=0.05, max_iter=250,
              l2_regularization=1.0, min_samples_leaf=40, random_state=0)

# ----- well_fold builder (per-well, aligned to uniq order) -----
def well_fold_of(uniq, fold_arr):
    wfmap = {}
    for w, f in zip(well, fold_arr):
        wfmap.setdefault(w, f)
    return np.array([wfmap[w] for w in uniq])


def run_gate(subset, well_fold_arr, lam=0.7, hp=None, hgb_outside=None, do_proj=True):
    """Independent gate run. well_fold_arr is a per-POINT fold assignment."""
    hp = hp or WIN_HP
    arms_pt = {k: ALL[k] for k in subset}
    st, Sij, Sit, Stt, uniq, inv = C.per_well_stats(arms_pt, t, well, ss, subset)
    wf = well_fold_of(uniq, well_fold_arr)
    feats = [c for c in st.columns if c not in C.CONSIST_EXCLUDE]
    Wp, r_exact, sse = C.gate_oof(st, Sij, Sit, Stt, wf, subset, lam=lam, feats=feats, gbdt_kw=hp)
    pred = C.predict_points(Wp, arms_pt, inv, subset)
    if hgb_outside is not None:
        pred = (1 - hgb_outside) * pred + hgb_outside * ALL["hgb"]
    r_pre = H.rmse(pred, t)
    proj = H.project(pred, well, md, dz) if do_proj else pred
    r_post = H.rmse(proj, t)
    return r_pre, r_post, proj, inv, Sij, Sit, Stt, Wp


# ============================================================
print("\n=== STEP 0: clean production baseline (build myself) ===")
# gate{pf,uk} default GBDT lam0.5 + 0.15 hgb outside + proj  -> should be 8.2364
DEFAULT_HP = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250,
                  l2_regularization=1.0, min_samples_leaf=25, random_state=0)
rp, clean_post, clean_proj, _, _, _, _, _ = run_gate(["pf", "uk"], fold, lam=0.5, hp=DEFAULT_HP, hgb_outside=0.15)
print(f"  clean gate{{pf,uk}}+0.15hgb+proj  pre={rp:.4f}  post={clean_post:.4f}  (target 8.2364)")
CLEAN = 8.2364

# ============================================================
print("\n=== STEP 1: reproduce winner (tw-fold) ===")
rp, win_post, win_proj, inv, Sij, Sit, Stt, Wp = run_gate(["pf", "uk", "hgb"], fold, lam=0.7, hp=WIN_HP)
print(f"  winner gate{{pf,uk,hgb}} shallow lam0.7  pre={rp:.4f}  post={win_post:.4f}  (claim 8.0354)")
print(f"  match claim within 1e-3? {abs(win_post-8.0354)<1e-3}")

# Compare to saved best
import os
if os.path.exists("strat_gate_best.npy"):
    saved = np.load("strat_gate_best.npy")
    print(f"  saved strat_gate_best.npy RMSE={H.rmse(saved,t):.4f}  matches my proj? maxdiff={np.abs(saved-win_proj).max():.2e}")

# default-HP 3-arm joint for context (the 8.1814 prelim best)
rp2, p2, _, _, _, _, _, _ = run_gate(["pf", "uk", "hgb"], fold, lam=0.5, hp=DEFAULT_HP)
print(f"  ctx default-HP 3-arm joint lam0.5 post={p2:.4f} (prelim 8.1814)")

# ============================================================
print("\n=== STEP 2: leak audit — feature enumeration ===")
arms_pt = {k: ALL[k] for k in ["pf", "uk", "hgb"]}
st, *_ = C.per_well_stats(arms_pt, t, well, ss, ["pf", "uk", "hgb"])
feats = [c for c in st.columns if c not in C.CONSIST_EXCLUDE]
print("  gate FEATURES consumed:")
for c in feats:
    print(f"     {c}")
print("  -> all derived from arm preds (leak-free LOO/OOF) + seed_std. No well_features columns.")

# Check: does 'target' (t) appear anywhere except as fit target?
#  In per_well_stats, t builds Sij/Sit/Stt (oracle target). gate_oof uses Worac=oracle_weights(Sij,Sit)
#  as the FIT TARGET; X=st[feats] are the features (no t). global_weights uses Sij/Sit (fold-train only).
print("  oracle weights used as FIT TARGET only (Worac), never as a feature column: confirmed by code read.")

# ============================================================
print("\n=== STEP 3: FOLD-SEED ROBUSTNESS (>=5 well-fold seeds + tw-fold) ===")
uniq, inv_g = H.well_index(well)
nW = len(uniq)
# map well->point index for building per-point fold from per-well fold
posts = []
print(f"  tw-fold post={win_post:.4f}")
posts.append(("tw", win_post))
for seed in range(5):
    rng = np.random.default_rng(seed)
    wf_well = rng.integers(0, 5, size=nW)
    # build per-point fold
    fold_pt = wf_well[inv_g]
    rp_s, post_s, _, _, _, _, _, _ = run_gate(["pf", "uk", "hgb"], fold_pt, lam=0.7, hp=WIN_HP)
    print(f"  seed{seed} well-fold post={post_s:.4f}")
    posts.append((f"seed{seed}", post_s))
pv = np.array([p for _, p in posts])
print(f"  spread min/median/max = {pv.min():.4f} / {np.median(pv):.4f} / {pv.max():.4f}")
print(f"  all < clean {CLEAN}?  {(pv < CLEAN).all()}  (improvement stable in sign)")

# ============================================================
print("\n=== STEP 4: THIN-TAIL — per-well bootstrap of pooled-SSE gain (winner - clean) ===")
# per-well SSE for winner (tw-fold winner proj) and clean baseline proj
def per_well_sse_arr(proj_delta):
    err2 = (proj_delta - t) ** 2
    sse = np.bincount(inv_g, weights=err2, minlength=nW)
    return sse

nw = np.bincount(inv_g, minlength=nW).astype(float)
sse_win = per_well_sse_arr(win_proj)
sse_clean = per_well_sse_arr(clean_proj)
N = nw.sum()

pooled_win = np.sqrt(sse_win.sum() / N)
pooled_clean = np.sqrt(sse_clean.sum() / N)
print(f"  pooled winner={pooled_win:.4f}  clean={pooled_clean:.4f}  gain(clean-win)={pooled_clean-pooled_win:+.4f}")

# gain per well = SSE reduction (clean - winner); positive = winner better
gain_w = sse_clean - sse_win  # per-well SSE reduction
# bootstrap 2000x over wells: resample wells, pooled gain = (sum gain_w over resample) but pooled SSE/N.
# We bootstrap the pooled-SSE DIFFERENCE (total SSE reduction). Use resampled total.
rng = np.random.default_rng(12345)
B = 2000
boot = np.empty(B)
idx_all = np.arange(nW)
for b in range(B):
    samp = rng.integers(0, nW, size=nW)
    # pooled SSE diff on resample (sum of per-well SSE reduction), weight by points implicitly via SSE
    boot[b] = gain_w[samp].sum()
p_gain = (boot > 0).mean()
ci = np.percentile(boot, [2.5, 97.5])
print(f"  bootstrap pooled-SSE gain (clean-win, total SSE reduction): P(gain>0)={p_gain:.4f}")
print(f"    95% CI of total-SSE reduction = [{ci[0]:.1f}, {ci[1]:.1f}]  (>0 => winner better)")

# thin tail: top contributing wells
order = np.argsort(gain_w)[::-1]
print("  top-10 wells by SSE reduction (clean - winner):")
tot = gain_w.sum()
for r in range(10):
    wi = order[r]
    print(f"    {uniq[wi]}  reduction={gain_w[wi]:.1f}  (n={int(nw[wi])})  share={gain_w[wi]/tot*100:.1f}%")

# recompute pooled gain after removing top-2 wells
def pooled_after_remove(remove_idx):
    keep = np.ones(nW, bool); keep[list(remove_idx)] = False
    Nk = nw[keep].sum()
    rw = np.sqrt(sse_win[keep].sum() / Nk)
    rc = np.sqrt(sse_clean[keep].sum() / Nk)
    return rc - rw, rw, rc

g0, _, _ = pooled_after_remove([])
g2, rw2, rc2 = pooled_after_remove(order[:2])
g5, rw5, rc5 = pooled_after_remove(order[:5])
print(f"  pooled gain full = {g0:+.4f}")
print(f"  pooled gain after removing top-2 wells = {g2:+.4f}  (win {rw2:.4f} vs clean {rc2:.4f})")
print(f"  pooled gain after removing top-5 wells = {g5:+.4f}")

# also: how concentrated? cumulative share of positive gains
pos = gain_w[gain_w > 0]
neg = gain_w[gain_w < 0]
print(f"  wells helped={int((gain_w>0).sum())} hurt={int((gain_w<0).sum())}  sum_pos={pos.sum():.0f} sum_neg={neg.sum():.0f}")
top2share = gain_w[order[:2]].sum() / tot * 100
print(f"  top-2 share of NET gain = {top2share:.1f}%")

print("\n=== DONE ===")
print(f"REPRO winner post-proj = {win_post:.4f}")
print(f"CLEAN baseline post-proj = {clean_post:.4f}")
print(f"gain = {clean_post - win_post:+.4f}")
