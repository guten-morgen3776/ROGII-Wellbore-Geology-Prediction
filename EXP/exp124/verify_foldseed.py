"""Fold-seed robustness + thin-tail bootstrap for the winner gate config.

Refit winner OOF under tw-fold + >=5 random WELL-fold seeds. Report post-proj RMSE spread.
Then per-well bootstrap (2000x) of pooled-SSE gain (winner - clean 8.2364).
"""
import numpy as np
import verify_robust as V  # reuse plumbing

t = V.t; well = V.well; nW = V.nW; wf_tw = V.wf_tw
inv = V.inv; nw_pts = V.nw_pts

# clean baseline projection (fixed, tw-fold)
_, clean_post, clean_proj = V.clean_production()
clean_psse_pt = (clean_proj - t) ** 2
print(f"clean post = {clean_post:.4f}")

# Build a random WELL-level 5-fold (each well assigned a fold by hashing rng).
def random_well_fold(seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 5, size=nW)

results = {}
# canonical tw-fold
wpre, wpost, wproj, wpsse = V.run_winner(wf_tw)
results["tw-fold"] = wpost
winner_proj_tw = wproj
print(f"[tw-fold] winner post = {wpost:.4f}")

SEEDS = [1, 2, 3, 7, 11, 42, 123]
posts = []
for s in SEEDS:
    wf = random_well_fold(s)
    _, post, _, _ = V.run_winner(wf)
    results[f"seed{s}"] = post
    posts.append(post)
    print(f"[seed{s:>4}] winner post = {post:.4f}")

allposts = [results["tw-fold"]] + posts
print(f"\nFOLD-SEED SPREAD (winner post-proj): min={min(allposts):.4f} "
      f"median={np.median(allposts):.4f} max={max(allposts):.4f}")
print(f"all > clean 8.2364? {all(p < 8.2364 for p in allposts)}  (sign of gain stable)")

# ---------------- THIN-TAIL: per-well bootstrap of pooled-SSE gain ----------------
# Use canonical tw-fold winner. Per-well SSE for winner and clean.
winner_psse_pt = wpsse  # per-point sq err of winner (tw)
# aggregate per-well sse
w_sse = np.bincount(inv, weights=winner_psse_pt, minlength=nW)
c_sse = np.bincount(inv, weights=clean_psse_pt, minlength=nW)
n_per = nw_pts
N = n_per.sum()

# pooled RMSE check
print(f"\nrecheck pooled: winner {np.sqrt(w_sse.sum()/N):.4f}  clean {np.sqrt(c_sse.sum()/N):.4f}")

# gain in pooled SSE terms: clean_sse - winner_sse (positive = winner better)
per_well_gain = c_sse - w_sse  # SSE reduction per well
print(f"total SSE gain = {per_well_gain.sum():.1f}  (clean_SSE - winner_SSE)")

# bootstrap over wells: resample wells with replacement, recompute pooled RMSE difference
B = 2000
rng = np.random.default_rng(0)
gains_rmse = np.zeros(B)
gain_pos = 0
for b in range(B):
    idx = rng.integers(0, nW, size=nW)
    wsse_b = w_sse[idx].sum(); csse_b = c_sse[idx].sum(); n_b = n_per[idx].sum()
    rmse_w = np.sqrt(wsse_b / n_b); rmse_c = np.sqrt(csse_b / n_b)
    g = rmse_c - rmse_w  # positive = winner better (lower rmse)
    gains_rmse[b] = g
    if g > 0: gain_pos += 1
ci = np.percentile(gains_rmse, [2.5, 97.5])
print(f"\nBOOTSTRAP (2000x, per-well, pooled-RMSE gain = clean - winner):")
print(f"  P(gain>0) = {gain_pos/B:.4f}")
print(f"  mean gain = {gains_rmse.mean():.4f}  95% CI [{ci[0]:.4f}, {ci[1]:.4f}]")

# ---------------- thin-tail: top contributing wells ----------------
order = np.argsort(per_well_gain)[::-1]  # biggest SSE reduction first
print("\nTOP-10 wells by SSE reduction (clean - winner):")
for r in range(10):
    wi = order[r]
    print(f"  {V.uniq[wi]:>12}  n={int(n_per[wi]):5d}  gain_sse={per_well_gain[wi]:11.1f}  "
          f"clean_rmse={np.sqrt(c_sse[wi]/n_per[wi]):6.2f} winner_rmse={np.sqrt(w_sse[wi]/n_per[wi]):6.2f}")

# recompute pooled gain after removing top-2 wells
def pooled_rmse_excl(sse, excl):
    keep = np.ones(nW, bool); keep[excl] = False
    return np.sqrt(sse[keep].sum() / n_per[keep].sum())

for k in [0, 1, 2, 5, 10]:
    excl = order[:k]
    rw = pooled_rmse_excl(w_sse, excl); rc = pooled_rmse_excl(c_sse, excl)
    print(f"after removing top-{k:2d}: winner {rw:.4f}  clean {rc:.4f}  gain {rc-rw:+.4f}")

# also: how many wells does winner HURT vs help?
helped = (per_well_gain > 0).sum(); hurt = (per_well_gain < 0).sum()
print(f"\nwells helped (gain>0): {helped}   hurt (gain<0): {hurt}   tie: {(per_well_gain==0).sum()}")
# concentration: fraction of total gain from top-2, top-5, top-10 (net)
tot = per_well_gain.sum()
for k in [2, 5, 10, 20]:
    print(f"  top-{k} net SSE share of total gain: {per_well_gain[order[:k]].sum()/tot:.3f}")
