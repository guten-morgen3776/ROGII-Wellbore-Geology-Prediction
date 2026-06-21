"""
SKEPTIC verification of CLAIM:
  "A knerr (or any leak-free) gate to blend UK->persistence is a non-transfer
   mirage: total reachable headroom is tiny and every OOS gate fails to beat
   fixed UK."

Stance: try to REFUTE. Confirm only if my independent computation matches AND
survives the confound lens.

LENS = confound:
 (i)   is knerr secretly an extrapolation/distance proxy -> mislabeled effect?
 (ii)  is any ORACLE feature (rmse_flat/err_*) sneaking in as predictor? (audit)
 (iii) is the OOS gain/loss regression-to-mean or driven by a few groups?
       (drop top groups, repeat CV with many seeds, partial corr)

Approach to attack the CLAIM hardest:
 - reproduce headline pooled numbers (fixed UK, oracle min, OOS gates)
 - the claim has TWO parts: (A) "headroom tiny" (oracle ceiling)
                            (B) "every OOS gate fails"
   To REFUTE I must either find a leak-free OOS gate that BEATS fixed UK,
   or show the headroom is actually large. So I build several honest gates
   and run each over MANY seed/fold partitions; report distribution not 1 draw.
 - Confound audit: partial Spearman knerr~rmse_fin controlling frac_extrap etc.
 - Robustness: drop the worst-contributing groups, re-evaluate ceiling.
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.stats import spearmanr, rankdata
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier

w = pd.read_pickle("EXP/exp105/exp105_well.pkl")
N = len(w)
groups = w["tw_group"].values
n_eval = w["n_eval"].values.astype(float)
tot_ne = n_eval.sum()

sse_uk   = w["rmse_fin"].values**2  * n_eval
sse_flat = w["rmse_flat"].values**2 * n_eval

def pooled(sse):
    return np.sqrt(sse.sum() / tot_ne)

print("=" * 72)
print("REPRODUCE HEADLINE")
print("=" * 72)
fixed_uk   = pooled(sse_uk)
fixed_flat = pooled(sse_flat)
oracle_min = pooled(np.minimum(sse_uk, sse_flat))
print(f"fixed UK            pooled = {fixed_uk:.4f}")
print(f"fixed persistence   pooled = {fixed_flat:.4f}")
print(f"oracle per-well min pooled = {oracle_min:.4f}  (ceiling)")
print(f"headroom (UK - oracle)     = {fixed_uk - oracle_min:.4f} ft")
print(f"UK beats flat per-well     = {100*(sse_uk<sse_flat).mean():.1f}% of wells")
uk_loss_excess = (sse_uk[sse_uk>sse_flat]-sse_flat[sse_uk>sse_flat]).sum()
print(f"UK-loss excess SSE         = {100*uk_loss_excess/sse_uk.sum():.1f}% of total UK SSE")

# ---------------------------------------------------------------
# GATE FORMS (all honest, leak-free). Repeat over many partitions.
# ---------------------------------------------------------------
LEAKFREE = ["knerr_min", "knerr_wmean", "knerr_spread", "knerr_nforms",
            "frac_extrap", "max_h", "p90_h", "max_absdrift_pred",
            "mean_drift_pred", "dip_pred", "nbR", "align", "nb_maxgap_deg",
            "nb_area_log", "reach_ratio", "gr_tw_rmse_known",
            "gr_tw_corr_known", "group_size", "n_eval"]
y_ukbetter = (sse_uk < sse_flat).astype(int)

def gate_threshold(tr, te):
    """tune knerr_min threshold on TRAIN by min train SSE, apply on TEST."""
    kn = w["knerr_min"].values
    cand = np.quantile(kn[tr], np.linspace(0, 1, 81))
    best_T, best_s = cand[-1], np.inf
    for T in cand:
        s = np.where(kn[tr] <= T, sse_uk[tr], sse_flat[tr]).sum()
        if s < best_s:
            best_s, best_T = s, T
    use = kn[te] <= best_T
    return np.where(use, sse_uk[te], sse_flat[te])

def gate_learned(feats):
    def f(tr, te):
        X = w[feats].values
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                           max_depth=3, random_state=0)
        m.fit(X[tr], y_ukbetter[tr])
        use = m.predict_proba(X[te])[:, 1] >= 0.5
        return np.where(use, sse_uk[te], sse_flat[te])
    return f

# A SOFT gate: tune a probability threshold p* on TRAIN to min train SSE
def gate_learned_soft(feats):
    def f(tr, te):
        X = w[feats].values
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                           max_depth=3, random_state=0)
        m.fit(X[tr], y_ukbetter[tr])
        p_tr = m.predict_proba(X[tr])[:, 1]
        p_te = m.predict_proba(X[te])[:, 1]
        cand = np.quantile(p_tr, np.linspace(0, 1, 81))
        best_t, best_s = 0.5, np.inf
        for t in cand:
            s = np.where(p_tr >= t, sse_uk[tr], sse_flat[tr]).sum()
            if s < best_s:
                best_s, best_t = s, t
        use = p_te >= best_t
        return np.where(use, sse_uk[te], sse_flat[te])
    return f

def run_gate(gate_fn, n_splits=5, n_seeds=20):
    """repeat GroupKFold over many seeds, return array of pooled RMSE."""
    out = []
    rng = np.random.default_rng(123)
    uniq = np.unique(groups)
    for s in range(n_seeds):
        # shuffle group->fold assignment
        perm = rng.permutation(uniq)
        fold_of = {g: i % n_splits for i, g in enumerate(perm)}
        fold = np.array([fold_of[g] for g in groups])
        sse_pol = np.empty(N)
        for k in range(n_splits):
            te = np.where(fold == k)[0]
            tr = np.where(fold != k)[0]
            sse_pol[te] = gate_fn(tr, te)
        out.append(pooled(sse_pol))
    return np.array(out)

print("\n" + "=" * 72)
print("OOS GATES over 20 random GroupKFold partitions (mean [min,max])")
print("=" * 72)
gates = {
    "knerr-threshold": gate_threshold,
    "knerr-learned (3)": gate_learned(["knerr_min","knerr_wmean","knerr_spread"]),
    "knerr-learned soft": gate_learned_soft(["knerr_min","knerr_wmean","knerr_spread"]),
    "ALL-leakfree learned": gate_learned(LEAKFREE),
    "ALL-leakfree soft": gate_learned_soft(LEAKFREE),
}
results = {}
for name, fn in gates.items():
    arr = run_gate(fn)
    results[name] = arr
    beats = (arr < fixed_uk).mean()
    print(f"  {name:24s} pooled = {arr.mean():.4f}  "
          f"[{arr.min():.4f},{arr.max():.4f}]  "
          f"beats-fixed-UK in {100*beats:.0f}% of partitions  "
          f"(best draw {arr.min():.4f} vs UK {fixed_uk:.4f})")

# ---------------------------------------------------------------
# CONFOUND (i): is knerr secretly an extrapolation/distance proxy?
# ---------------------------------------------------------------
print("\n" + "=" * 72)
print("CONFOUND (i): knerr vs extrapolation/distance — partial Spearman")
print("=" * 72)
def partial_spearman(x, y, z):
    """Spearman(x,y) controlling for z (rank-residualize both on z)."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    bx = np.polyfit(rz, rx, 1); res_x = rx - np.polyval(bx, rz)
    by = np.polyfit(rz, ry, 1); res_y = ry - np.polyval(by, rz)
    return spearmanr(res_x, res_y)[0]

for prox in ["frac_extrap", "max_h", "p90_h", "reach_ratio", "nbdist_mean",
             "nb_maxgap_deg"]:
    r_raw = spearmanr(w["knerr_min"], w[prox])[0]
    print(f"  Spearman(knerr_min, {prox:14s}) = {r_raw:+.3f}")
r_kf = spearmanr(w["knerr_min"], w["rmse_fin"])[0]
print(f"\n  Spearman(knerr_min, rmse_fin)              = {r_kf:+.3f}")
for prox in ["frac_extrap", "max_h", "reach_ratio"]:
    pr = partial_spearman(w["knerr_min"].values, w["rmse_fin"].values,
                          w[prox].values)
    print(f"  partial  knerr~rmse_fin | {prox:12s}   = {pr:+.3f}")
# also: does knerr predict UK-beats-flat at all, beyond extrap?
r_kfb = spearmanr(w["knerr_min"], y_ukbetter)[0]
print(f"\n  Spearman(knerr_min, UK-beats-flat)         = {r_kfb:+.3f}  "
      "(near 0 => no gating signal => gate cannot help)")

# ---------------------------------------------------------------
# CONFOUND (ii): ORACLE feature audit — confirm no oracle in gate inputs
# ---------------------------------------------------------------
print("\n" + "=" * 72)
print("CONFOUND (ii): ORACLE audit of gate feature list")
print("=" * 72)
ORACLE = {"rmse_raw","rmse_fin","rmse_flat","err_bias","err_trend","err_scatter",
          "err_lin_r2","level_frac","drift_frac","scatter_frac"}
leak = [c for c in LEAKFREE if c in ORACLE]
print(f"  leak-free list length = {len(LEAKFREE)}; oracle leaks in list = {leak}")
print(f"  -> {'CLEAN (no oracle predictor)' if not leak else 'LEAK DETECTED'}")

# ---------------------------------------------------------------
# CONFOUND (iii): regression-to-mean / few groups.
#   (a) headroom contribution by group: is oracle gain from a couple groups?
#   (b) drop top-K contributing groups, recompute ceiling & best OOS gate.
# ---------------------------------------------------------------
print("\n" + "=" * 72)
print("CONFOUND (iii): is the (already-tiny) headroom from a few groups?")
print("=" * 72)
# per-group oracle SSE reduction = sum(sse_uk - min(uk,flat)) over wells in group
gsse_red = pd.Series(sse_uk - np.minimum(sse_uk, sse_flat),
                     index=w.index).groupby(groups).sum()
gsse_red = gsse_red.sort_values(ascending=False)
tot_red = (sse_uk - np.minimum(sse_uk, sse_flat)).sum()
print(f"  total oracle SSE reduction = {tot_red:.3e}")
top3 = gsse_red.head(3)
print(f"  top-3 groups carry {100*top3.sum()/tot_red:.1f}% of oracle reduction:")
for g, v in top3.items():
    print(f"    group {g}: {100*v/tot_red:5.1f}%")

# recompute oracle ceiling and best OOS soft gate after dropping top-3 groups
drop = set(top3.index)
keep = ~np.isin(groups, list(drop))
ne_k = n_eval[keep]; tot_k = ne_k.sum()
def pooled_k(sse): return np.sqrt(sse[keep].sum()/tot_k)
print(f"\n  After dropping top-3 oracle-gain groups (keep {keep.sum()} wells):")
print(f"    fixed UK   pooled = {pooled_k(sse_uk):.4f}")
print(f"    oracle min pooled = {pooled_k(np.minimum(sse_uk,sse_flat)):.4f}")
print(f"    headroom          = {pooled_k(sse_uk)-pooled_k(np.minimum(sse_uk,sse_flat)):.4f} ft")

# best honest OOS gate among the many seeds (most generous to REFUTING)
best_name = min(results, key=lambda k: results[k].min())
print(f"\n  MOST GENEROUS honest gate (best single draw across all gates/seeds):")
print(f"    {best_name}: best={results[best_name].min():.4f}  vs fixed UK {fixed_uk:.4f}")
overall_best = min(arr.min() for arr in results.values())
print(f"    overall best honest OOS draw = {overall_best:.4f}  "
      f"(beats UK by {fixed_uk-overall_best:+.4f} ft)")

# ---------------------------------------------------------------
# FIGURE
# ---------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
a = ax[0]
names = list(results.keys())
data = [results[n] for n in names]
bp = a.boxplot(data, labels=[n.replace(" ", "\n") for n in names],
               showmeans=True)
a.axhline(fixed_uk, color="C0", ls="-", lw=2, label=f"fixed UK {fixed_uk:.3f}")
a.axhline(oracle_min, color="gold", ls="--", lw=2,
          label=f"oracle ceiling {oracle_min:.3f}")
a.set_ylabel("OOS pooled RMSE (ft)")
a.set_title("OOS gates over 20 GroupKFold partitions\n(any box BELOW blue line = refutation)")
a.legend(fontsize=8)
a.grid(alpha=0.3, axis="y")
plt.setp(a.get_xticklabels(), fontsize=7)

a = ax[1]
red_share = (gsse_red / tot_red * 100).head(12)
a.bar(range(len(red_share)), red_share.values, color="C3")
a.set_xlabel("group rank (by oracle SSE reduction)")
a.set_ylabel("% of total oracle headroom")
a.set_title(f"headroom concentration\ntop-3 groups = {100*top3.sum()/tot_red:.0f}% of (tiny) {fixed_uk-oracle_min:.2f}ft headroom")
a.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("EXP/exp105/v_skeptic_gate_headroom.png", dpi=110)
print("\nsaved EXP/exp105/v_skeptic_gate_headroom.png")
