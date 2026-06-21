#!/usr/bin/env python
"""
exp097 — difficulty_circularity test.

Concern: dip-error MAGNITUDE may merely restate intrinsic difficulty (large true dip),
making "dip-error causes PF failure" tautological / non-actionable.

Tests:
(a) spearman(mean_abs_diperr, persist_rmse) and (sum_abs_motion, pos_range_eval)
    -> how much is dip-error == difficulty?
(b) Does dip-error predict rmse BEYOND persist_rmse (partial correlation)?
(c) Reconcile with FIX implication: motion-model/persistence lever vs GR lever.
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

BASE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
W097 = f"{BASE}/EXP/exp097/dip_vs_gr_well.csv"
W096 = f"{BASE}/EXP/exp096/well_metrics.csv"
OUT = f"{BASE}/EXP/exp097"

df97 = pd.read_csv(W097)
df96 = pd.read_csv(W096)

# merge on well id
df = df97.merge(df96, on="wid", how="inner", suffixes=("_97", "_96"))
print(f"merged wells: {len(df)} (df97={len(df97)}, df96 had {len(df96)})")

# corr_eff is not stored in the CSV; reconstruct per its definition:
#   corr_eff = sum_restoring / sum_abs_motion = fraction of dip-drift GR cancelled
df["corr_eff"] = df["sum_restoring"] / df["sum_abs_motion"]

# rmse here = single-seed (worst for diverge, seed0 else) from exp097.
# pf_rmse = 32-seed ensemble RMSE (cleaner outcome) from exp096.
# Use BOTH as outcome to make conclusions robust.

def sp(a, b):
    m = np.isfinite(df[a]) & np.isfinite(df[b])
    r, p = stats.spearmanr(df.loc[m, a], df.loc[m, b])
    return r, p, int(m.sum())

def pearson(a, b):
    m = np.isfinite(df[a]) & np.isfinite(df[b])
    r, p = stats.pearsonr(df.loc[m, a], df.loc[m, b])
    return r, p, int(m.sum())

# rank-based partial correlation: partial(x,y | z) on spearman ranks
def partial_spearman(x, y, z):
    m = np.isfinite(df[x]) & np.isfinite(df[y]) & np.isfinite(df[z])
    sub = df.loc[m, [x, y, z]].copy()
    rx = stats.rankdata(sub[x])
    ry = stats.rankdata(sub[y])
    rz = stats.rankdata(sub[z])
    rxy = np.corrcoef(rx, ry)[0, 1]
    rxz = np.corrcoef(rx, rz)[0, 1]
    ryz = np.corrcoef(ry, rz)[0, 1]
    num = rxy - rxz * ryz
    den = np.sqrt((1 - rxz**2) * (1 - ryz**2))
    pr = num / den if den > 0 else np.nan
    # approx p-value
    n = len(sub)
    dfree = n - 3
    if np.isfinite(pr) and abs(pr) < 1 and dfree > 0:
        t = pr * np.sqrt(dfree / (1 - pr**2))
        p = 2 * stats.t.sf(abs(t), dfree)
    else:
        p = np.nan
    return pr, p, n

print("\n" + "=" * 70)
print("(a) IS dip-error == difficulty?")
print("=" * 70)
# difficulty proxies: persist_rmse (persistence baseline error), pos_range_eval (geometric span)
for x, y in [("mean_abs_diperr", "persist_rmse"),
             ("sum_abs_motion", "pos_range_eval"),
             ("sum_abs_motion", "persist_rmse"),
             ("mean_abs_diperr", "pos_range_eval"),
             ("mean_abs_diperr", "eval_md_len"),
             ("sum_abs_motion", "eval_md_len"),
             ("mean_abs_diperr", "dip_eval_true"),       # actual true dip magnitude in eval
             ("mean_abs_diperr", "dip_mismatch")]:       # |dip_known - dip_eval_true|
    if y == "dip_eval_true":
        df["abs_dip_eval_true"] = df["dip_eval_true"].abs()
        y = "abs_dip_eval_true"
    r, p, n = sp(x, y)
    print(f"  spearman({x:18s}, {y:18s}) = {r:+.3f}  (p={p:.2e}, n={n})")

print("\n" + "=" * 70)
print("(b) Does dip-error predict rmse BEYOND persist_rmse (partial)?")
print("=" * 70)
for outcome in ["rmse", "pf_rmse"]:
    print(f"\n  --- outcome = {outcome} ---")
    for dipvar in ["mean_abs_diperr", "sum_abs_motion"]:
        r0, p0, n0 = sp(dipvar, outcome)
        rp, pp, npn = partial_spearman(dipvar, outcome, "persist_rmse")
        print(f"  spearman({dipvar:16s}, {outcome:9s})         = {r0:+.3f} (p={p0:.2e})")
        print(f"  partial ({dipvar:16s}, {outcome:9s}|persist) = {rp:+.3f} (p={pp:.2e}, n={npn})")
    # also: does persist_rmse predict outcome beyond dip-error? (symmetry check)
    rp2, pp2, n2 = partial_spearman("persist_rmse", outcome, "sum_abs_motion")
    r2, p2, _ = sp("persist_rmse", outcome)
    print(f"  spearman(persist_rmse,    {outcome:9s})           = {r2:+.3f} (p={p2:.2e})")
    print(f"  partial (persist_rmse,    {outcome:9s}|motion)    = {rp2:+.3f} (p={pp2:.2e}, n={n2})")
    # gsens partial for completeness (the GR-incapacity variable)
    rg, pg, ng = partial_spearman("med_gsens", outcome, "sum_abs_motion")
    print(f"  partial (med_gsens,       {outcome:9s}|motion)    = {rg:+.3f} (p={pg:.2e}, n={ng})")

print("\n" + "=" * 70)
print("(c) FIX-implication reconciliation")
print("=" * 70)
# corr_eff = fraction of dip-drift GR cancelled = sum_restoring/sum_abs_motion
# pf_minus_pers = does PF beat persistence?
# Compare dip-error to GR-capacity (med_gsens, corr_eff) as drivers of failure.
df["pf_beats_pers"] = (df["pf_minus_pers"] < 0).astype(int)
for x in ["sum_abs_motion", "mean_abs_diperr", "med_gsens", "corr_eff", "pf_minus_pers"]:
    r, p, n = sp(x, "rmse")
    rens, pens, _ = sp(x, "pf_rmse")
    print(f"  spearman({x:16s}, single-seed rmse) = {r:+.3f}   | vs pf_rmse(ens) = {rens:+.3f}")

# Group medians by mode
print("\n  group medians by mode:")
g = df.groupby("mode").agg(
    n=("wid", "size"),
    persist_rmse=("persist_rmse", "median"),
    mean_abs_diperr=("mean_abs_diperr", "median"),
    sum_abs_motion=("sum_abs_motion", "median"),
    med_gsens=("med_gsens", "median"),
    corr_eff=("corr_eff", "median"),
    rmse=("rmse", "median"),
    pf_rmse=("pf_rmse", "median"),
    pf_minus_pers=("pf_minus_pers", "median"),
)
print(g.to_string())

# Key actionability question: among diverge wells, is the failure attributable to
# (i) dip drift exceeding what GR could ever correct (motion-model lever), or
# (ii) GR sensitivity being too low (GR lever)?
print("\n  diverge-well drill-down (does GR have capacity but motion overwhelms?):")
dv = df[df["mode"] == "diverge"]
print(f"    n diverge = {len(dv)}")
print(f"    median sum_abs_motion (drift accumulated) = {dv['sum_abs_motion'].median():.1f} ft")
print(f"    median |sum_restoring| (drift GR removed)  = {dv['sum_restoring'].abs().median():.1f} ft")
print(f"    median corr_eff (frac cancelled)           = {dv['corr_eff'].median():+.3f}")
print(f"    median med_gsens (GR sensitivity)          = {dv['med_gsens'].median():.3f}")
gd = df[df["mode"] == "good"]
print(f"    good-well median med_gsens                 = {gd['med_gsens'].median():.3f}")
print(f"    -> gsens diverge/good ratio = {dv['med_gsens'].median()/gd['med_gsens'].median():.2f} (≈1 => GR capacity NOT the discriminator)")
print(f"    -> motion diverge/good ratio = {dv['sum_abs_motion'].median()/gd['sum_abs_motion'].median():.2f}")

# Does corr_eff (GR cancellation) separate diverge from good?  (GR-lever test)
r_ce, p_ce, _ = sp("corr_eff", "rmse")
print(f"\n    spearman(corr_eff, rmse) = {r_ce:+.3f} (p={p_ce:.2e})")
print(f"    median corr_eff good={gd['corr_eff'].median():+.3f}  diverge={dv['corr_eff'].median():+.3f}")

# ============= PLOTS =============
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
modes = {"good": "tab:green", "easy_over": "tab:orange", "diverge": "tab:red"}

# 1: dip-error vs difficulty (persist)
ax = axes[0, 0]
for m, c in modes.items():
    s = df[df["mode"] == m]
    ax.scatter(s["persist_rmse"], s["mean_abs_diperr"], c=c, label=m, alpha=0.7, s=30)
r, p, n = sp("mean_abs_diperr", "persist_rmse")
ax.set_xlabel("persist_rmse (difficulty proxy)")
ax.set_ylabel("mean_abs_diperr (dip-error magnitude)")
ax.set_title(f"(a) dip-err vs difficulty\nspearman={r:+.2f}")
ax.legend(fontsize=8)

# 2: sum_abs_motion vs pos_range_eval
ax = axes[0, 1]
for m, c in modes.items():
    s = df[df["mode"] == m]
    ax.scatter(s["pos_range_eval"], s["sum_abs_motion"], c=c, alpha=0.7, s=30)
r, p, n = sp("sum_abs_motion", "pos_range_eval")
ax.set_xlabel("pos_range_eval (geometric span)")
ax.set_ylabel("sum_abs_motion (cum dip drift)")
ax.set_title(f"(a) motion vs span\nspearman={r:+.2f}")

# 3: dip-error vs rmse colored by mode
ax = axes[0, 2]
for m, c in modes.items():
    s = df[df["mode"] == m]
    ax.scatter(s["sum_abs_motion"], s["rmse"], c=c, alpha=0.7, s=30)
r, p, n = sp("sum_abs_motion", "rmse")
ax.set_xlabel("sum_abs_motion")
ax.set_ylabel("rmse (single seed)")
ax.set_title(f"(b) motion vs rmse\nspearman={r:+.2f}")

# 4: partial correlation bar chart
ax = axes[1, 0]
labels, vals = [], []
for outcome in ["rmse", "pf_rmse"]:
    r0, _, _ = sp("sum_abs_motion", outcome)
    rp, _, _ = partial_spearman("sum_abs_motion", outcome, "persist_rmse")
    labels += [f"motion~{outcome}\n(raw)", f"motion~{outcome}\n|persist"]
    vals += [r0, rp]
    rg, _, _ = partial_spearman("med_gsens", outcome, "sum_abs_motion")
    labels += [f"gsens~{outcome}\n|motion"]
    vals += [rg]
colors = ["tab:blue", "tab:cyan", "tab:blue", "tab:cyan", "tab:gray", "tab:gray"]
ax.bar(range(len(vals)), vals, color=colors[:len(vals)])
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=7, rotation=0)
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("spearman / partial")
ax.set_title("(b) dip-err predicts rmse beyond difficulty?")

# 5: gsens by mode (GR capacity flat) vs motion by mode (rises)
ax = axes[1, 1]
order = ["good", "easy_over", "diverge"]
gm = df.groupby("mode")
mot = [gm.get_group(o)["sum_abs_motion"].median() for o in order]
gs = [gm.get_group(o)["med_gsens"].median() for o in order]
ax2 = ax.twinx()
ax.plot(order, mot, "o-", color="tab:red", label="sum_abs_motion (median)")
ax2.plot(order, gs, "s--", color="tab:purple", label="med_gsens (median)")
ax.set_ylabel("sum_abs_motion", color="tab:red")
ax2.set_ylabel("med_gsens", color="tab:purple")
ax.set_title("(c) motion RISES, GR-sens FLAT across modes")

# 6: corr_eff by mode
ax = axes[1, 2]
ce = [gm.get_group(o)["corr_eff"].median() for o in order]
ax.bar(order, ce, color=[modes[o] for o in order])
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("corr_eff (frac dip-drift GR cancelled)")
ax.set_title("(c) GR cancels LESS where it fails\n(but capacity gsens is flat)")

plt.tight_layout()
fig.savefig(f"{OUT}/dvg_difficulty_circularity.png", dpi=110)
print(f"\nsaved {OUT}/dvg_difficulty_circularity.png")

# Save numeric summary for the record
summary = {
    "n_wells": len(df),
    "sp_diperr_persist": sp("mean_abs_diperr", "persist_rmse")[0],
    "sp_motion_posrange": sp("sum_abs_motion", "pos_range_eval")[0],
    "sp_motion_persist": sp("sum_abs_motion", "persist_rmse")[0],
    "sp_diperr_absdipevaltrue": sp("mean_abs_diperr", "abs_dip_eval_true")[0],
    "sp_motion_rmse": sp("sum_abs_motion", "rmse")[0],
    "partial_motion_rmse_given_persist": partial_spearman("sum_abs_motion", "rmse", "persist_rmse")[0],
    "partial_motion_pfrmse_given_persist": partial_spearman("sum_abs_motion", "pf_rmse", "persist_rmse")[0],
    "partial_persist_rmse_given_motion": partial_spearman("persist_rmse", "rmse", "sum_abs_motion")[0],
    "partial_gsens_rmse_given_motion": partial_spearman("med_gsens", "rmse", "sum_abs_motion")[0],
}
print("\nSUMMARY DICT:")
for k, v in summary.items():
    print(f"  {k} = {v:.4f}" if isinstance(v, float) else f"  {k} = {v}")
