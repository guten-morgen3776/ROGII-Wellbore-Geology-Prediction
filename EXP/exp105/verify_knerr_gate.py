"""
Independent adversarial verification of CLAIM:
 "A knerr (or any leak-free) gate to blend UK->persistence is a non-transfer
  mirage: total reachable headroom is tiny and every OOS gate fails to beat
  fixed UK."

DIFFERENT method/slicing than analyst:
 - different fold counts (4,5,8,10) AND multiple fold seeds (shuffled GroupKFold)
 - oracle headroom recomputed independently
 - per-well selection gate via threshold AND learned classifier (regressor on gain too)
 - ALSO a CONTINUOUS per-point soft-blend gate using exp104 point file
   (pred = w_uk*UK + (1-w_uk)*flat per well) -> a genuinely different slicing
   that the analyst said they couldn't do. This is the strongest test of headroom.
 - stability: report mean+/-std of OOS pooled across seeds, flag lucky splits.
"""
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

w = pd.read_pickle("EXP/exp105/exp105_well.pkl")
N = len(w)
groups = w["tw_group"].values
n_eval = w["n_eval"].values.astype(float)
rmse_fin = w["rmse_fin"].values
rmse_flat = w["rmse_flat"].values
sse_uk = rmse_fin**2 * n_eval
sse_flat = rmse_flat**2 * n_eval
tot_ne = n_eval.sum()

def pooled_from_sse(sse):
    return np.sqrt(sse.sum() / tot_ne)

print("="*70)
print(f"N={N}  groups={w['tw_group'].nunique()}  tot_eval_pts={int(tot_ne)}")
print(f"fixed UK            pooled = {pooled_from_sse(sse_uk):.4f}")
print(f"fixed persistence   pooled = {pooled_from_sse(sse_flat):.4f}")

# ---- ORACLE headroom (independent recompute) ----
sse_best = np.minimum(sse_uk, sse_flat)
print(f"oracle per-well min pooled = {pooled_from_sse(sse_best):.4f}")
print(f"  -> headroom vs fixed UK   = {pooled_from_sse(sse_uk)-pooled_from_sse(sse_best):.4f} ft")
print(f"UK beats flat in {100*(sse_uk<sse_flat).mean():.1f}% wells")
excess = (sse_uk[sse_uk>sse_flat]-sse_flat[sse_uk>sse_flat]).sum()
print(f"UK-loss excess SSE = {100*excess/sse_uk.sum():.1f}% of total UK SSE")

# also: oracle soft per-well weight bound? upper bound headroom if we could
# pick BEST convex weight per well using true curves (needs point file) -- below.

LEAKFREE = ["knerr_min","knerr_wmean","knerr_spread","frac_extrap","max_h",
            "p90_h","max_absdrift_pred","mean_drift_pred","dip_pred",
            "nbR","align","nb_maxgap_deg","nb_area_log","reach_ratio",
            "gr_tw_rmse_known","gr_tw_corr_known","group_size","n_eval"]

y_ukbetter = (sse_uk < sse_flat).astype(int)

def make_folds(nsplits, seed):
    """Shuffled group folds: permute group ids then GroupKFold-like assignment."""
    rng = np.random.RandomState(seed)
    uniq = np.array(sorted(set(groups)))
    perm = rng.permutation(uniq)
    fold_of_group = {g: i % nsplits for i, g in enumerate(perm)}
    fold = np.array([fold_of_group[g] for g in groups])
    return fold

def thresh_gate(fold, nsplits):
    sse_pol = np.empty(N)
    for f in range(nsplits):
        te = fold == f; tr = ~te
        kn_tr = w["knerr_min"].values[tr]
        cand = np.quantile(kn_tr, np.linspace(0,1,41))
        best_T, best_s = None, np.inf
        for T in cand:
            s = np.where(kn_tr<=T, sse_uk[tr], sse_flat[tr]).sum()
            if s < best_s: best_s, best_T = s, T
        use_te = w["knerr_min"].values[te] <= best_T
        sse_pol[te] = np.where(use_te, sse_uk[te], sse_flat[te])
    return pooled_from_sse(sse_pol)

def learned_gate(feats, fold, nsplits, seed):
    sse_pol = np.empty(N)
    X = w[feats].values
    for f in range(nsplits):
        te = fold == f; tr = ~te
        if y_ukbetter[tr].min()==y_ukbetter[tr].max():
            # degenerate fold: predict majority
            use = np.full(te.sum(), bool(y_ukbetter[tr][0]))
        else:
            m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                               max_depth=3, random_state=seed)
            m.fit(X[tr], y_ukbetter[tr])
            use = m.predict_proba(X[te])[:,1] >= 0.5
        sse_pol[te] = np.where(use, sse_uk[te], sse_flat[te])
    return pooled_from_sse(sse_pol)

print("\n"+"="*70)
print("[A] OOS gates across fold-counts x seeds (DIFFERENT splits than analyst)")
for nsplits in [4,5,8,10]:
    tg, lk, la = [],[],[]
    for seed in [1,7,13,42,99]:
        fold = make_folds(nsplits, seed)
        tg.append(thresh_gate(fold, nsplits))
        lk.append(learned_gate(["knerr_min","knerr_wmean","knerr_spread"], fold, nsplits, seed))
        la.append(learned_gate(LEAKFREE, fold, nsplits, seed))
    print(f"  k={nsplits:2d}  thresh {np.mean(tg):.4f}+/-{np.std(tg):.4f}  "
          f"knerr-learned {np.mean(lk):.4f}+/-{np.std(lk):.4f}  "
          f"all-lf {np.mean(la):.4f}+/-{np.std(la):.4f}")

# sklearn StratifiedGroupKFold as yet another independent slicing
print("\n[A2] StratifiedGroupKFold (sklearn, stratify on y_ukbetter):")
for nsplits in [5,10]:
    tg,lk,la=[],[],[]
    for seed in [1,7,13]:
        sgkf = StratifiedGroupKFold(n_splits=nsplits, shuffle=True, random_state=seed)
        fold = np.empty(N, int)
        for i,(tr,te) in enumerate(sgkf.split(w, y_ukbetter, groups)):
            fold[te]=i
        tg.append(thresh_gate(fold,nsplits))
        lk.append(learned_gate(["knerr_min","knerr_wmean","knerr_spread"],fold,nsplits,seed))
        la.append(learned_gate(LEAKFREE,fold,nsplits,seed))
    print(f"  k={nsplits:2d}  thresh {np.mean(tg):.4f}  knerr-learned {np.mean(lk):.4f}  all-lf {np.mean(la):.4f}")

# ---- [B] CONTINUOUS soft-blend headroom via point file (analyst couldn't) ----
print("\n"+"="*70, flush=True)
print("[B] CONTINUOUS per-well convex blend UK<->flat using POINT curves", flush=True)
d = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
print("  point cols:", list(d.keys()), flush=True)
err_fin = d["err_fin"].astype(np.float64)
err_flat = d["err_flat"].astype(np.float64)
pwid = d["wid"]
# map wid -> integer code (vectorized)
codes, uniq = pd.factorize(pwid)
G = len(uniq)
diff = err_flat - err_fin
# per-well sums via bincount (fully vectorized)
S_efl_diff = np.bincount(codes, weights=err_flat*diff, minlength=G)
S_diff2    = np.bincount(codes, weights=diff*diff,     minlength=G)
S_uk       = np.bincount(codes, weights=err_fin*err_fin, minlength=G)
S_flat     = np.bincount(codes, weights=err_flat*err_flat, minlength=G)
cnt        = np.bincount(codes, minlength=G).astype(float)
with np.errstate(divide="ignore", invalid="ignore"):
    a = np.where(S_diff2>0, S_efl_diff/S_diff2, 1.0)
a = np.clip(a, 0.0, 1.0)
# blended SSE = sum (a*ef+(1-a)*efl)^2 = a^2*S_uk + 2a(1-a)*S_cross + (1-a)^2*S_flat
S_cross = np.bincount(codes, weights=err_fin*err_flat, minlength=G)
sse_blend = a*a*S_uk + 2*a*(1-a)*S_cross + (1-a)*(1-a)*S_flat
tot = cnt.sum()
print(f"  point-file fixed UK   pooled = {np.sqrt(S_uk.sum()/tot):.4f}", flush=True)
print(f"  point-file fixed flat pooled = {np.sqrt(S_flat.sum()/tot):.4f}", flush=True)
print(f"  ORACLE per-well convex-blend pooled = {np.sqrt(sse_blend.sum()/tot):.4f}", flush=True)
print(f"    (TRUE upper bound of any per-well UK<->flat blend incl. selection)", flush=True)
print(f"  oracle convex headroom vs fixed UK = "
      f"{np.sqrt(S_uk.sum()/tot)-np.sqrt(sse_blend.sum()/tot):.4f} ft", flush=True)
interior = ((a>0.05)&(a<0.95)).mean()
print(f"  wells with interior optimal weight a in (.05,.95): {100*interior:.1f}%", flush=True)
print(f"  wells where a==1 (pure UK best): {100*(a>=0.999).mean():.1f}%", flush=True)
print(f"  wells where a==0 (pure flat best): {100*(a<=0.001).mean():.1f}%", flush=True)
gb = pd.DataFrame({"a":a})  # for figure compat

# ---- FIGURE ----
fig, ax = plt.subplots(1,2, figsize=(13,5))
a=ax[0]
labels=["fixed\nUK","fixed\nflat","thresh\ngate\n(OOS)","knerr-lrn\n(OOS)",
        "all-lf-lrn\n(OOS)","oracle\nselect","oracle\nblend"]
# representative k=5 seed-averaged
folds5=[make_folds(5,s) for s in [1,7,13,42,99]]
tg5=np.mean([thresh_gate(f,5) for f in folds5])
lk5=np.mean([learned_gate(["knerr_min","knerr_wmean","knerr_spread"],f,5,s)
             for f,s in zip(folds5,[1,7,13,42,99])])
la5=np.mean([learned_gate(LEAKFREE,f,5,s) for f,s in zip(folds5,[1,7,13,42,99])])
vals=[pooled_from_sse(sse_uk),pooled_from_sse(sse_flat),tg5,lk5,la5,
      pooled_from_sse(sse_best),np.sqrt(sse_blend.sum()/tot)]
bars=a.bar(labels,vals,color=["C0","C3","C2","C2","C2","gold","orange"])
a.axhline(pooled_from_sse(sse_uk),color="C0",ls=":",label="fixed UK")
for b,v in zip(bars,vals):
    a.text(b.get_x()+b.get_width()/2,v+0.05,f"{v:.3f}",ha="center",fontsize=8)
a.set_ylabel("OOS pooled RMSE (ft)")
a.set_title("Gate policies vs fixed UK (k=5, 5-seed avg)")
a.set_ylim(min(vals)-0.3,max(vals)*1.1); a.legend(fontsize=8); a.grid(alpha=0.3,axis="y")

a=ax[1]
a.hist(gb["a"].values, bins=40, color="C0", alpha=0.8)
a.set_xlabel("per-well optimal convex weight a* (1=pure UK)")
a.set_ylabel("# wells")
a.set_title(f"Optimal UK<->flat blend weight\ninterior(.05-.95)={100*interior:.0f}%, a=1:{100*(gb['a']>=.999).mean():.0f}%")
a.grid(alpha=0.3,axis="y")
plt.tight_layout()
plt.savefig("EXP/exp105/verify_knerr_gate.png", dpi=110)
print("\nsaved EXP/exp105/verify_knerr_gate.png")
