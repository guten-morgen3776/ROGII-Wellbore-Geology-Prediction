#!/usr/bin/env python
"""
exp097 — TASK: divergence_fundamental
Test claim (a): PF-ensemble divergence is FUNDAMENTAL (likelihood locks the wrong mode)
not ALGORITHMIC (fixable with more particles / more seeds).

(i)  Recompute particle/seed sweep with n_eval-WEIGHTED POOLED RMSE
     (= sqrt(sum(n_eval * rmse^2) / sum(n_eval))) for groups {div>0, div>0.5, ctrl}
     across base / hiN / hiS / bothHi.  Compare with the naive RMS-of-per-well-RMSE.
(ii) Per-well: fraction of divergent wells that improve >20% with hiN or hiS; any subset rescued?
(iii) Does the CONTROL set degrade with more particles/seeds?
Verdict.
"""
import pandas as pd, numpy as np

BASE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp097"
WM   = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv"

sw = pd.read_csv(f"{BASE}/particle_seed_sweep.csv")
wm = pd.read_csv(WM)[["wid", "n_eval", "persist_rmse", "gr_match_oracle",
                      "gs", "pf_rmse", "pos_range_eval", "eval_md_len"]]
df = sw.merge(wm, on="wid", how="left", suffixes=("", "_wm"))
assert df["n_eval"].notna().all(), "n_eval merge incomplete"

# ------------------------------------------------------------------ helpers
def pooled(rmse, n):
    rmse = np.asarray(rmse, float); n = np.asarray(n, float)
    m = np.isfinite(rmse) & np.isfinite(n)
    return float(np.sqrt(np.sum(n[m] * rmse[m] ** 2) / np.sum(n[m])))

def rms_unweighted(rmse):
    rmse = np.asarray(rmse, float); rmse = rmse[np.isfinite(rmse)]
    return float(np.sqrt(np.mean(rmse ** 2)))

# ------------------------------------------------------------------ groups
grp = {
    "div>0":   df[df.frac_seed_div > 0.0],
    "div>0.5": df[df.frac_seed_div > 0.5],
    "ctrl":    df[df.frac_seed_div == 0.0],
}
print("=" * 78)
print("GROUP SIZES")
for k, g in grp.items():
    print(f"  {k:8s}: {len(g)} wells, total n_eval = {int(g.n_eval.sum())}")
print()

# ------------------------------------------------------------------ (i) pooled sweep
print("=" * 78)
print("(i) n_eval-WEIGHTED POOLED RMSE  (cols: base | hiN | hiS | bothHi)")
print("    [in brackets: naive RMS-of-per-well-RMSE for comparison]")
print("-" * 78)
arms = ["base", "hiN", "hiS", "bothHi"]
for k, g in grp.items():
    line = f"  {k:8s}"
    naive = f"          naive "
    for a in arms:
        v = g[a]
        if v.notna().sum() == 0:
            line += f"  {a}=  --   "
            naive += f"  {a}=  --   "
            continue
        gg = g[v.notna()]
        pw = pooled(gg[a], gg.n_eval)
        nw = rms_unweighted(gg[a])
        line  += f"  {a}={pw:7.3f}"
        naive += f"  {a}={nw:7.3f}"
    print(line)
    print(naive)
print()

# delta summary div>0 and div>0.5 (pooled)
print("    DELTAS (pooled, ft):")
for k in ["div>0", "div>0.5"]:
    g = grp[k]
    b = pooled(g.base, g.n_eval)
    n = pooled(g[g.hiN.notna()].hiN, g[g.hiN.notna()].n_eval)
    s = pooled(g[g.hiS.notna()].hiS, g[g.hiS.notna()].n_eval)
    print(f"  {k:8s}: base {b:6.3f} -> hiN {n:6.3f} ({n-b:+.3f}, {100*(n-b)/b:+.1f}%) "
          f"| -> hiS {s:6.3f} ({s-b:+.3f}, {100*(s-b)/b:+.1f}%)")
    if g.bothHi.notna().sum():
        gb = g[g.bothHi.notna()]
        bb = pooled(gb.base, gb.n_eval); bh = pooled(gb.bothHi, gb.n_eval)
        print(f"           bothHi subset (n={len(gb)}): base {bb:6.3f} -> bothHi {bh:6.3f} "
              f"({bh-bb:+.3f}, {100*(bh-bb)/bb:+.1f}%)")
print()

# also the persistence pooled for each group (reference floor)
print("    REFERENCE: pooled persistence RMSE per group")
for k, g in grp.items():
    print(f"  {k:8s}: persist {pooled(g.persist_rmse, g.n_eval):7.3f}  "
          f"base_pf {pooled(g.base, g.n_eval):7.3f}")
print()

# ------------------------------------------------------------------ (ii) per-well rescue
print("=" * 78)
print("(ii) PER-WELL RESCUE on divergent wells (div>0, n=%d)" % len(grp["div>0"]))
print("-" * 78)
dv = grp["div>0"].copy()
dv["imp_hiN"] = (dv.base - dv.hiN) / dv.base            # fractional improvement
dv["imp_hiS"] = (dv.base - dv.hiS) / dv.base
dv["imp_best"] = dv[["imp_hiN", "imp_hiS"]].max(axis=1)
for col, name in [("imp_hiN", "hiN (6.7x particles)"),
                  ("imp_hiS", "hiS (4x seeds)"),
                  ("imp_best", "best of hiN/hiS")]:
    n20 = (dv[col] > 0.20).sum()
    n10 = (dv[col] > 0.10).sum()
    worse = (dv[col] < 0).sum()
    print(f"  {name:24s}: >20% imp = {n20:3d}/{len(dv)} ({100*n20/len(dv):4.1f}%) | "
          f">10% = {n10:3d} | got WORSE = {worse:3d} | median imp = {100*dv[col].median():+5.1f}%")
print()
# subset rescued? wells that go from bad->good AND end below persistence
dv["rescued"] = (dv.imp_best > 0.20) & (np.minimum(dv.hiN, dv.hiS) < dv.persist_rmse)
print(f"  'RESCUED' (>20% improvement AND best-arm RMSE < persistence): "
      f"{dv.rescued.sum()}/{len(dv)}")
# of the truly hard div>0.5
hh = dv[dv.frac_seed_div > 0.5]
print(f"  among div>0.5 (n={len(hh)}): >20% imp best = {(hh.imp_best>0.20).sum()}, "
      f"rescued = {hh.rescued.sum()}")
print()
# characterize: do the (few) rescued wells differ in gr_match_oracle / ambiguity?
print("  Rescued vs non-rescued (divergent) — mean diagnostics:")
for col in ["gr_match_oracle", "persist_rmse", "base", "frac_seed_div", "pos_range_eval"]:
    if col in dv.columns:
        r = dv[dv.rescued][col].mean(); nr = dv[~dv.rescued][col].mean()
        print(f"    {col:18s}: rescued {r:8.3f} | non-rescued {nr:8.3f}")
print()

# ------------------------------------------------------------------ (iii) control degradation
print("=" * 78)
print("(iii) CONTROL set behavior with more compute (n=%d)" % len(grp["ctrl"]))
print("-" * 78)
ct = grp["ctrl"].copy()
for a in ["hiN", "hiS"]:
    d = ct[a] - ct.base
    pw_b = pooled(ct.base, ct.n_eval); pw_a = pooled(ct[a], ct.n_eval)
    print(f"  base->{a}: pooled {pw_b:6.3f} -> {pw_a:6.3f} ({pw_a-pw_b:+.3f}) | "
          f"per-well mean delta {d.mean():+.4f} ft | "
          f"# degraded = {(d>0).sum()}/{len(ct)} | # improved = {(d<0).sum()}")
print()

# ------------------------------------------------------------------ ALGORITHMIC vs FUNDAMENTAL
print("=" * 78)
print("DIAGNOSTIC: does PF base RMSE track GR-correctness (likelihood) on divergent wells?")
print("-" * 78)
# If divergence is FUNDAMENTAL (likelihood locks wrong mode), then base PF error should
# correlate with gr_match_oracle (GR wrong at true TVT) and be ~invariant to compute.
dv2 = grp["div>0"].copy()
for col in ["gr_match_oracle"]:
    r_base = np.corrcoef(dv2[col], dv2.base)[0, 1]
    r_imp  = np.corrcoef(dv2[col], dv2.imp_best if "imp_best" in dv2 else dv.imp_best.values)[0, 1] \
             if "imp_best" in dv2 else np.nan
    print(f"  corr(base_pf , {col}) on divergent = {r_base:+.3f}")
# correlation of compute-improvement with how much GR is wrong
imp_best = dv.set_index("wid").imp_best
dv2 = dv2.set_index("wid")
common = dv2.index.intersection(imp_best.index)
r = np.corrcoef(dv2.loc[common, "gr_match_oracle"], imp_best.loc[common])[0, 1]
print(f"  corr(gr_match_oracle , best compute-improvement) = {r:+.3f}  "
      f"(>0 => GR-wrong wells improve LESS with compute => fundamental)")
print()

print("=" * 78)
print("VERDICT INPUTS (pooled, ft):")
g0 = grp["div>0"]; g5 = grp["div>0.5"]
print(f"  div>0  : base {pooled(g0.base,g0.n_eval):.2f}  hiN {pooled(g0[g0.hiN.notna()].hiN,g0[g0.hiN.notna()].n_eval):.2f}  hiS {pooled(g0[g0.hiS.notna()].hiS,g0[g0.hiS.notna()].n_eval):.2f}  persist {pooled(g0.persist_rmse,g0.n_eval):.2f}")
print(f"  div>0.5: base {pooled(g5.base,g5.n_eval):.2f}  hiN {pooled(g5[g5.hiN.notna()].hiN,g5[g5.hiN.notna()].n_eval):.2f}  hiS {pooled(g5[g5.hiS.notna()].hiS,g5[g5.hiS.notna()].n_eval):.2f}  bothHi {pooled(g5[g5.bothHi.notna()].bothHi,g5[g5.bothHi.notna()].n_eval):.2f}  persist {pooled(g5.persist_rmse,g5.n_eval):.2f}")
print("=" * 78)
