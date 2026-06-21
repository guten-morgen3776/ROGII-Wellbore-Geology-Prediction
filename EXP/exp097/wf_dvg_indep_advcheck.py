#!/usr/bin/env python
"""exp097 INDEPENDENT adversarial re-verification (fresh implementation).

Goal: try to REFUTE the verdict "dip-error MAGNITUDE is primary, GR capacity is NOT
the bottleneck". I recompute partials three independent ways and stress the weak
spots:
  (1) cross-method agreement of partial correlations (formula vs residual-regression
      vs OLS-on-ranks), to make sure the headline +0.70/+0.64 isn't a method artifact.
  (2) the ONE place gsens looked non-null: core wells (pf_rmse<q75) gsens=-0.25.
      Is that a real GR-capacity signal that refutes "gsens null", or a confound?
  (3) circularity steelman: mean_abs_diperr is a MEAN per-step dip-error, NOT the
      accumulated error. Confirm it is not mechanically equal to rmse/final_absE the
      way sum_abs_motion partly is. Compare both against the cross-seed ensemble.
  (4) bootstrap CIs on the headline partials so we know they're not fragile.
  (5) does dip-error beat difficulty as a RANKER of the worst wells (top-decile)?
"""
import numpy as np
import pandas as pd
from scipy import stats

BASE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
dvg = pd.read_csv(f"{BASE}/EXP/exp097/dip_vs_gr_well.csv")
wm = pd.read_csv(f"{BASE}/EXP/exp096/well_metrics.csv")
dvg["corr_eff"] = dvg["sum_restoring"] / dvg["sum_abs_motion"]
m = dvg.merge(wm[["wid", "pf_rmse", "persist_rmse", "pf_minus_pers",
                  "pos_range_eval", "eval_md_len", "gs", "gr_match_oracle"]],
              on="wid", how="inner")
print(f"merged n = {len(m)}")
assert len(m) == 133


def sp(a, b, df=m):
    r, p = stats.spearmanr(df[a], df[b]); return r, p


# ---- three independent partial-correlation implementations ----
def partial_formula(x, y, z, df=m):
    rx, ry, rz = (stats.rankdata(df[c]) for c in (x, y, z))
    rxy = np.corrcoef(rx, ry)[0, 1]; rxz = np.corrcoef(rx, rz)[0, 1]; ryz = np.corrcoef(ry, rz)[0, 1]
    return (rxy - rxz * ryz) / np.sqrt((1 - rxz**2) * (1 - ryz**2))

def partial_resid(x, y, zs, df=m):
    zs = [zs] if isinstance(zs, str) else zs
    rx, ry = stats.rankdata(df[x]), stats.rankdata(df[y])
    Z = np.column_stack([np.ones(len(df))] + [stats.rankdata(df[z]) for z in zs])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return stats.pearsonr(ex, ey)[0]

def partial_glm(x, y, zs, df=m):
    # OLS on raw values (not ranks) -- different inferential basis
    zs = [zs] if isinstance(zs, str) else zs
    X = df[x].values; Y = df[y].values
    Z = np.column_stack([np.ones(len(df))] + [df[z].values for z in zs])
    ex = X - Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    ey = Y - Z @ np.linalg.lstsq(Z, Y, rcond=None)[0]
    return stats.pearsonr(ex, ey)[0]

print("\n=== (1) cross-method agreement of headline partials ===")
for (x, y, z, lbl) in [
    ("mean_abs_diperr", "rmse", "persist_rmse", "diperr~rmse|persist"),
    ("sum_abs_motion", "rmse", "persist_rmse", "motion~rmse|persist"),
    ("mean_abs_diperr", "pf_rmse", "persist_rmse", "diperr~pf_rmse|persist"),
    ("persist_rmse", "pf_rmse", "sum_abs_motion", "persist~pf_rmse|motion"),
    ("med_gsens", "pf_rmse", "sum_abs_motion", "gsens~pf_rmse|motion"),
]:
    f = partial_formula(x, y, z); r = partial_resid(x, y, z); g = partial_glm(x, y, z)
    print(f"  {lbl:28s}  formula={f:+.3f}  rankresid={r:+.3f}  rawOLS={g:+.3f}")

print("\n=== (2) gsens 'core wells' refutation probe ===")
# Among non-tail wells gsens~pf_rmse = -0.25 (p~.01). Is GR capacity actually helping?
q75 = m["pf_rmse"].quantile(0.75)
core = m[m["pf_rmse"] < q75]
r0, p0 = stats.spearmanr(core["med_gsens"], core["pf_rmse"])
print(f"  core (pf_rmse<{q75:.1f}, n={len(core)}): spearman(gsens, pf_rmse) = {r0:+.3f} (p={p0:.3f})")
# is it confounded by motion? control motion within core
rp = partial_resid("med_gsens", "pf_rmse", "sum_abs_motion", df=core)
print(f"     partial(gsens, pf_rmse | motion, core)            = {rp:+.3f}")
# also control difficulty
rp2 = partial_resid("med_gsens", "pf_rmse", ["sum_abs_motion", "persist_rmse"], df=core)
print(f"     partial(gsens, pf_rmse | motion, persist, core)   = {rp2:+.3f}")
# does gsens negative also appear on SINGLE-SEED rmse in core? and on full set log?
r1, p1 = stats.spearmanr(core["med_gsens"], core["rmse"])
print(f"     core spearman(gsens, single-seed rmse)            = {r1:+.3f} (p={p1:.3f})")
# Magnitude comparison: even if real in core, how big vs motion in core?
rm, _ = stats.spearmanr(core["sum_abs_motion"], core["pf_rmse"])
rd, _ = stats.spearmanr(core["mean_abs_diperr"], core["pf_rmse"])
print(f"     core: motion {rm:+.3f}, diperr {rd:+.3f}  vs gsens {r0:+.3f}  -> gsens still weakest dip-channel? ")
# Direction check: NEGATIVE gsens~rmse means higher GR sensitivity -> LOWER error
# = GR HELPS. That would SUPPORT a GR lever. Test if it's just collinear w/ low diperr.
rgd, _ = stats.spearmanr(core["med_gsens"], core["mean_abs_diperr"])
print(f"     core spearman(gsens, mean_abs_diperr) = {rgd:+.3f}  (if neg, gsens just rides on low dip-err)")

print("\n=== (3) circularity steelman: is mean_abs_diperr mechanically the error? ===")
# sum_abs_motion is a cumulative drift -> partly mechanical w/ rmse (same seed).
# mean_abs_diperr is a MEAN per-step rate-vs-truth gap, independent of accumulation length.
# Cleanest test: predict the CROSS-SEED ensemble pf_rmse (different realizations).
for v in ["mean_abs_diperr", "sum_abs_motion"]:
    r_same, _ = stats.spearmanr(m[v], m["rmse"])       # same-seed (circular-ish)
    r_ens, _ = stats.spearmanr(m[v], m["pf_rmse"])     # cross-seed ensemble (independent path)
    r_fin, _ = stats.spearmanr(m[v], m["final_absE"])  # the same-seed endpoint
    print(f"  {v:16s}: same-seed rmse {r_same:+.3f} | ENSEMBLE pf_rmse {r_ens:+.3f} | final_absE {r_fin:+.3f}")
# If a metric is purely the accumulated error it would correlate ~1 w/ final_absE and
# drop sharply on the independent ensemble. Report drop.
print("  (small same->ensemble drop = signal is a well property, not a single-path artifact)")

print("\n=== (4) bootstrap 95% CI on headline partials (2000 resamples) ===")
rng = np.random.default_rng(0)
def boot_partial(x, y, z, B=2000):
    n = len(m); out = np.empty(B)
    arr = m[[x, y, z]].values
    for b in range(B):
        idx = rng.integers(0, n, n)
        sub = pd.DataFrame(arr[idx], columns=[x, y, z])
        rx, ry, rz = (stats.rankdata(sub[c]) for c in (x, y, z))
        rxy = np.corrcoef(rx, ry)[0, 1]; rxz = np.corrcoef(rx, rz)[0, 1]; ryz = np.corrcoef(ry, rz)[0, 1]
        den = np.sqrt((1 - rxz**2) * (1 - ryz**2))
        out[b] = (rxy - rxz * ryz) / den if den > 0 else np.nan
    out = out[np.isfinite(out)]
    return np.percentile(out, [2.5, 50, 97.5])
for (x, y, z, lbl) in [
    ("mean_abs_diperr", "rmse", "persist_rmse", "diperr~rmse|persist"),
    ("mean_abs_diperr", "pf_rmse", "persist_rmse", "diperr~pf_rmse|persist"),
    ("persist_rmse", "pf_rmse", "sum_abs_motion", "persist~pf_rmse|motion (should ~0)"),
    ("med_gsens", "pf_rmse", "sum_abs_motion", "gsens~pf_rmse|motion (should ~0)"),
]:
    lo, md, hi = boot_partial(x, y, z)
    print(f"  {lbl:34s}  median={md:+.3f}  CI[{lo:+.3f},{hi:+.3f}]")

print("\n=== (5) top-decile ranking: does dip-error pick the worst wells? ===")
k = max(1, len(m) // 10)
worst = set(m.nlargest(k, "pf_rmse")["wid"])
for v in ["mean_abs_diperr", "sum_abs_motion", "persist_rmse", "med_gsens", "corr_eff", "gr_match_oracle"]:
    asc = (v == "corr_eff")  # low corr_eff = bad
    picked = set(m.nsmallest(k, v)["wid"] if asc else m.nlargest(k, v)["wid"])
    hits = len(picked & worst)
    print(f"  {v:16s}: top-{k} by metric captures {hits}/{k} of worst-{k} pf_rmse wells")
