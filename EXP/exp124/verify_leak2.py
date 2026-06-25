"""
Part 2: HP-selection optimism check + cleaner bootstrap (per-well SSE diff resampled,
report as RMSE-equivalent), + e116 leak-free confirmation, + nested honest.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import harness as H
import combine as C

a = H.load_arms()
t = a["target"]; well = a["well"]; fold = a["fold"]
md = a["md_since"]; dz = a["dz"]; ss = a["seed_std"]
ALL = {k: a[k] for k in ["pf", "uk", "hgb", "e116", "e116_raw"]}

WIN_HP = dict(max_depth=2, max_leaf_nodes=7, learning_rate=0.05, max_iter=250,
              l2_regularization=1.0, min_samples_leaf=40, random_state=0)
DEF_HP = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250,
              l2_regularization=1.0, min_samples_leaf=25, random_state=0)

def well_fold_of(uniq, fold_arr):
    wfmap = {}
    for w, f in zip(well, fold_arr):
        wfmap.setdefault(w, f)
    return np.array([wfmap[w] for w in uniq])

def run_gate(subset, fold_pt, lam, hp, hgb_outside=None):
    arms_pt = {k: ALL[k] for k in subset}
    st, Sij, Sit, Stt, uniq, inv = C.per_well_stats(arms_pt, t, well, ss, subset)
    wf = well_fold_of(uniq, fold_pt)
    feats = [c for c in st.columns if c not in C.CONSIST_EXCLUDE]
    Wp, _, _ = C.gate_oof(st, Sij, Sit, Stt, wf, subset, lam=lam, feats=feats, gbdt_kw=hp)
    pred = C.predict_points(Wp, arms_pt, inv, subset)
    if hgb_outside is not None:
        pred = (1-hgb_outside)*pred + hgb_outside*ALL["hgb"]
    proj = H.project(pred, well, md, dz)
    return H.rmse(proj, t), proj

print("=== HP/lambda selection optimism (on tw-fold) ===")
# Was the winner HP picked because tw-fold happens to like it? Sweep on tw-fold.
results = {}
for tag, hp in [("shallow", WIN_HP), ("default", DEF_HP)]:
    for lam in [0.3, 0.5, 0.7, 1.0]:
        r, _ = run_gate(["pf","uk","hgb"], fold, lam, hp)
        results[(tag,lam)] = r
        print(f"  tw-fold {tag:8s} lam{lam}: {r:.4f}")
best = min(results, key=results.get)
print(f"  -> tw-fold best HP/lam = {best} @ {results[best]:.4f}")

print("\n=== Same sweep averaged over 5 random well-fold seeds (honest HP selection) ===")
uniq_g, inv_g = H.well_index(well); nW=len(uniq_g)
seed_folds = []
for s in range(5):
    rng = np.random.default_rng(100+s)
    seed_folds.append(rng.integers(0,5,size=nW)[inv_g])
avg = {}
for tag, hp in [("shallow", WIN_HP), ("default", DEF_HP)]:
    for lam in [0.5, 0.7, 1.0]:
        rs = [run_gate(["pf","uk","hgb"], fp, lam, hp)[0] for fp in seed_folds]
        avg[(tag,lam)] = np.mean(rs)
        print(f"  avg5seed {tag:8s} lam{lam}: mean={np.mean(rs):.4f}  (min {min(rs):.4f} max {max(rs):.4f})")
bestavg = min(avg, key=avg.get)
print(f"  -> honest-selected best = {bestavg} @ {avg[bestavg]:.4f}")

print("\n=== e116 leak-free marginal (does it ever help, honest) ===")
for lam in [0.7]:
    r3,_ = run_gate(["pf","uk","hgb"], fold, lam, WIN_HP)
    r4,_ = run_gate(["pf","uk","hgb","e116"], fold, lam, WIN_HP)
    print(f"  tw lam{lam}: 3arm={r3:.4f} 4arm(+e116)={r4:.4f} marginal={r4-r3:+.4f}")

print("\n=== Cleaner per-well bootstrap as RMSE gain (winner - clean) ===")
_, win_proj = run_gate(["pf","uk","hgb"], fold, 0.7, WIN_HP)
_, clean_proj = run_gate(["pf","uk"], fold, 0.5, DEF_HP, hgb_outside=0.15)
nw = np.bincount(inv_g, minlength=nW).astype(float)
e2w = lambda p: np.bincount(inv_g, weights=(p-t)**2, minlength=nW)
sse_win = e2w(win_proj); sse_clean = e2w(clean_proj)
rng = np.random.default_rng(7)
B=2000; boot_gain=np.empty(B)
for b in range(B):
    samp = rng.integers(0,nW,size=nW)
    Nk = nw[samp].sum()
    boot_gain[b] = np.sqrt(sse_clean[samp].sum()/Nk) - np.sqrt(sse_win[samp].sum()/Nk)
print(f"  RMSE-gain (clean-win) P>0={ (boot_gain>0).mean():.4f}  median={np.median(boot_gain):+.4f}  CI95=[{np.percentile(boot_gain,2.5):+.4f},{np.percentile(boot_gain,97.5):+.4f}]")
