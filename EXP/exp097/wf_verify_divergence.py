#!/usr/bin/env python
"""
ADVERSARIAL VERIFICATION of prior agent's "divergence_fundamental" claims.
Independent reimplementation from raw CSVs. Default skepticism.
"""
import pandas as pd, numpy as np

BASE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp097"
WM = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv"

sw = pd.read_csv(f"{BASE}/particle_seed_sweep.csv")
wm = pd.read_csv(WM)
df = sw.merge(wm[["wid", "n_eval", "persist_rmse", "gr_match_oracle"]], on="wid", how="left")
assert df["n_eval"].notna().all()

def pooled(r, n):
    r = np.asarray(r, float); n = np.asarray(n, float)
    msk = np.isfinite(r) & np.isfinite(n)
    return float(np.sqrt(np.sum(n[msk] * r[msk] ** 2) / np.sum(n[msk])))

def naive(r):
    r = np.asarray(r, float); r = r[np.isfinite(r)]
    return float(np.sqrt(np.mean(r ** 2)))

g0 = df[df.frac_seed_div > 0.0]
g5 = df[df.frac_seed_div > 0.5]
gc = df[df.frac_seed_div == 0.0]
print("sizes: div>0=%d div>0.5=%d ctrl=%d" % (len(g0), len(g5), len(gc)))
print()

print("=== (i) POOLED (n_eval-weighted) RMSE  [naive RMS in brackets] ===")
for name, g in [("div>0", g0), ("div>0.5", g5), ("ctrl", gc)]:
    out = f"  {name:8s} "
    for a in ["base", "hiN", "hiS", "bothHi"]:
        gg = g[g[a].notna()]
        if len(gg) == 0:
            out += f"{a}=--  "
            continue
        out += f"{a}={pooled(gg[a], gg.n_eval):7.3f}[{naive(gg[a]):6.3f}] "
    print(out)
print()

print("=== persistence floor (pooled) ===")
for name, g in [("div>0", g0), ("div>0.5", g5), ("ctrl", gc)]:
    print(f"  {name:8s} persist={pooled(g.persist_rmse, g.n_eval):7.3f}  base={pooled(g.base, g.n_eval):7.3f}")
print()

print("=== improvement % (pooled) ===")
for name, g in [("div>0", g0), ("div>0.5", g5)]:
    b = pooled(g.base, g.n_eval)
    for a in ["hiN", "hiS"]:
        gg = g[g[a].notna()]
        bb = pooled(gg.base, gg.n_eval); aa = pooled(gg[a], gg.n_eval)
        print(f"  {name:8s} {a}: {bb:.3f}->{aa:.3f}  {100*(aa-bb)/bb:+.1f}%")
    gb = g[g.bothHi.notna()]
    if len(gb):
        bb = pooled(gb.base, gb.n_eval); aa = pooled(gb.bothHi, gb.n_eval)
        print(f"  {name:8s} bothHi(n={len(gb)}): {bb:.3f}->{aa:.3f}  {100*(aa-bb)/bb:+.1f}%")
print()

print("=== (ii) per-well rescue (div>0, n=%d) ===" % len(g0))
dv = g0.copy()
dv["imp_hiN"] = (dv.base - dv.hiN) / dv.base
dv["imp_hiS"] = (dv.base - dv.hiS) / dv.base
dv["imp_best"] = dv[["imp_hiN", "imp_hiS"]].max(axis=1)
for c, nm in [("imp_hiN", "hiN"), ("imp_hiS", "hiS"), ("imp_best", "best")]:
    print(f"  {nm:5s}: >20%={int((dv[c]>0.20).sum()):3d} worse={int((dv[c]<0).sum()):3d} median={100*dv[c].median():+.1f}%")
dv["rescued"] = (dv.imp_best > 0.20) & (np.minimum(dv.hiN, dv.hiS) < dv.persist_rmse)
print(f"  RESCUED (>20% AND <persist): {int(dv.rescued.sum())}/{len(dv)}")
hh = dv[dv.frac_seed_div > 0.5]
print(f"  among div>0.5 (n={len(hh)}): >20%={int((hh.imp_best>0.20).sum())} rescued={int(hh.rescued.sum())}")
print("  rescued vs non-rescued means:")
for c in ["gr_match_oracle", "base", "frac_seed_div"]:
    print(f"    {c:16s}: resc={dv[dv.rescued][c].mean():.3f} nonresc={dv[~dv.rescued][c].mean():.3f}")
print()

print("=== (iii) control degradation (n=%d) ===" % len(gc))
ct = gc.copy()
for a in ["hiN", "hiS"]:
    d = ct[a] - ct.base
    print(f"  base->{a}: pooled {pooled(ct.base,ct.n_eval):.3f}->{pooled(ct[a],ct.n_eval):.3f}  "
          f"per-well mean delta {d.mean():+.4f}  degraded={int((d>0).sum())}/{len(ct)}")
print()

print("=== diagnostic correlations (div>0) ===")
print(f"  corr(base, gr_match_oracle) = {np.corrcoef(dv.base, dv.gr_match_oracle)[0,1]:+.3f}")
print(f"  corr(gr_match_oracle, imp_best) = {np.corrcoef(dv.gr_match_oracle, dv.imp_best)[0,1]:+.3f}")
print()

print("=== oracle pick-best-arm (div>0) ===")
# best per well across base/hiN/hiS (and bothHi if present)
def rowbest(r):
    vals = [r["base"], r["hiN"], r["hiS"]]
    if pd.notna(r["bothHi"]):
        vals.append(r["bothHi"])
    return min(vals)
dv["arm_best"] = dv.apply(rowbest, axis=1)
print(f"  base pooled={pooled(dv.base,dv.n_eval):.3f}  oracle-arm pooled={pooled(dv.arm_best,dv.n_eval):.3f}")
print(f"  persist pooled={pooled(dv.persist_rmse,dv.n_eval):.3f}")
gap_closed = (pooled(dv.base,dv.n_eval)-pooled(dv.arm_best,dv.n_eval))/(pooled(dv.base,dv.n_eval)-pooled(dv.persist_rmse,dv.n_eval))
print(f"  gap to persist closed by oracle-arm: {100*gap_closed:.1f}%")
