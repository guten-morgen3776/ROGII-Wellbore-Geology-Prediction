"""
exp038 CORRECTED — faithful taming with per-well damp driven by dense50's OWN
bias-corrected known-zone fit error (dense_fit_err.csv), fixing the damp-scale bug
caught in verification (stored dense_rmse collapsed damp to a constant 0.2).
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CAP, BLEND_L = 100.0, 40000.0

d = pd.read_parquet(HERE / "method_preds.parquet")
fe = pd.read_csv(HERE / "dense_fit_err.csv").set_index("well")["dense_fit_err"]
d["dense_fit_err"] = d["well"].map(fe).to_numpy()

y = d["target"].to_numpy(np.float64)
well = d["well"].to_numpy().astype(str)
dd = d["m__tvt_dense50_d"].to_numpy(np.float64)
cloud = d["m__cloud_comb_d"].to_numpy(np.float64)
dxy = d["dxy"].to_numpy(np.float64)
fit_err = d["dense_fit_err"].to_numpy(np.float64)
dense_rmse_broken = d["dense_rmse"].to_numpy(np.float64)


def pooled(p):
    return float(np.sqrt(np.mean((np.asarray(p, np.float64) - y) ** 2)))


def best_shrink(p):
    p = np.asarray(p, np.float64)
    c = float(np.dot(p, y) / np.dot(p, p))
    return c, pooled(c * p)


damp_faithful = np.clip(1.0 - (fit_err - 3.0) / 20.0, 0.2, 1.0)        # FIXED per-well
damp_broken = np.clip(1.0 - (dense_rmse_broken - 3.0) / 20.0, 0.2, 1.0)  # collapses to 0.2
blend = np.exp(-dxy / BLEND_L)


def tame(cap=CAP, damp=None, use_blend=True):
    w = np.ones_like(dd) if damp is None else damp.copy()
    if use_blend:
        w = w * blend
    return w * np.clip(dd, -cap, cap)


print("=" * 70)
print("DAMP DRIVER CHECK (the bug)")
print("=" * 70)
print(f"  stored dense_rmse : median {np.median(dense_rmse_broken):.1f}  -> damp unique values: "
      f"{np.unique(damp_broken.round(3))}  (collapses to 0.2)")
print(f"  faithful fit_err  : median {np.median(fit_err):.2f}  -> damp mean {damp_faithful.mean():.3f} "
      f"std {damp_faithful.std():.3f}  (cloud best_kn damp mean ~0.56)")

print("\n" + "=" * 70)
print("STANDALONE pooled RMSE (full 773 leak-free)")
print("=" * 70)
print(f"  flat persistence                  {pooled(np.zeros_like(y)):8.4f}")
print(f"  raw dense50 (untamed)             {pooled(dd):8.4f}")
cgs, sgs = best_shrink(dd)
print(f"  dense50 best global shrink        {sgs:8.4f}  (c*={cgs:.3f})")
print(f"  cloud_comb (tamed plane)          {pooled(cloud):8.4f}")
print("  --- taming ablation (BROKEN damp = constant 0.2) ---")
print(f"  cap100 + damp_broken(=0.2)        {pooled(tame(damp=damp_broken, use_blend=False)):8.4f}")
print(f"  cap100 + damp_broken + blend      {pooled(tame(damp=damp_broken, use_blend=True)):8.4f}")
print("  --- taming ablation (FAITHFUL per-well damp) ---")
print(f"  cap100 only                       {pooled(tame(damp=None, use_blend=False)):8.4f}")
print(f"  cap100 + damp                     {pooled(tame(damp=damp_faithful, use_blend=False)):8.4f}")
print(f"  cap100 + blend                    {pooled(tame(damp=None, use_blend=True)):8.4f}")
faith = tame(cap=CAP, damp=damp_faithful, use_blend=True)
print(f"  cap100 + damp + blend ★(faithful) {pooled(faith):8.4f}")

print("\n  CAP sweep under FAITHFUL damp (does cap matter now?):")
for cap in [20, 50, 100, 200, 1e9]:
    lbl = "inf" if cap > 1e8 else f"{cap:g}"
    print(f"    cap={lbl:>4s}  {pooled(tame(cap=cap, damp=damp_faithful, use_blend=True)):8.4f}")

print("\n" + "=" * 70)
print("STACK: does faithful tamed dense add to production lin2 [selPF, UK]?")
print("=" * 70)
comp = np.load(HERE.parent / "exp034" / "exp034_components.npz", allow_pickle=True)
sel = comp["sel_delta"].astype(np.float64); uk = comp["uk_delta"].astype(np.float64)
assert np.array_equal(comp["well"].astype(str), well)
gdf = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv").drop_duplicates("case")
grp = pd.Series(well).map(gdf.set_index("case")["typewell_group"]).fillna(-1).to_numpy()


def gcv(X, n_splits=5):
    X = X if X.ndim > 1 else X.reshape(-1, 1)
    oof = np.zeros_like(y)
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups=grp):
        coef, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
        oof[va] = X[va] @ coef
    return pooled(oof)


base = gcv(np.c_[sel, uk])
g_raw = gcv(np.c_[sel, uk, dd])
g_faith = gcv(np.c_[sel, uk, faith])
g_cloud = gcv(np.c_[sel, uk, cloud])
print(f"  lin2 base [sel, uk]               {base:8.4f}")
print(f"  + raw dense50                     {g_raw:8.4f}   ({g_raw-base:+.4f})")
print(f"  + faithful tamed dense ★          {g_faith:8.4f}   ({g_faith-base:+.4f})")
print(f"  + cloud_comb                      {g_cloud:8.4f}   ({g_cloud-base:+.4f}, redundant w/ UK)")

# bootstrap CI on the lin2 + faithful tamed dense gain (group-block, in-sample combiner)
print("\n  bootstrap CI of the gain (resample typewell groups, 2000x):")
Xb = np.c_[sel, uk]; Xt = np.c_[sel, uk, faith]
cb, *_ = np.linalg.lstsq(Xb, y, rcond=None); base_res2 = (Xb @ cb - y) ** 2
ct, *_ = np.linalg.lstsq(Xt, y, rcond=None); tam_res2 = (Xt @ ct - y) ** 2
gids = np.unique(grp)
gmap = {g: np.where(grp == g)[0] for g in gids}
rng = np.random.default_rng(0)
gains = []
for _ in range(2000):
    pick = rng.choice(gids, size=len(gids), replace=True)
    idx = np.concatenate([gmap[g] for g in pick])
    gains.append(np.sqrt(base_res2[idx].mean()) - np.sqrt(tam_res2[idx].mean()))
gains = np.array(gains)
print(f"    in-sample gain {np.sqrt(base_res2.mean())-np.sqrt(tam_res2.mean()):+.4f}  "
      f"95% CI [{np.percentile(gains,2.5):+.4f}, {np.percentile(gains,97.5):+.4f}]  "
      f"P(no gain)={float((gains<=0).mean()):.2%}")

np.savez(HERE / "preds_faithful.npz", y=y, well=well, dd=dd, cloud=cloud,
         faith=faith, sel=sel, uk=uk, damp_faithful=damp_faithful, fit_err=fit_err)
print("\n[saved] preds_faithful.npz")
