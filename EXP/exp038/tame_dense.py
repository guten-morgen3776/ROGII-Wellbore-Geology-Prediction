"""
exp038 — port cloud_comb's exact taming onto the dense50 offset predictor, measure
single-predictor leak-free 773 CV.

Background (exp033): predictors split into 2 classes by *taming* (cap/damp/dist-blend):
  - tamed   : cloud_comb 12.29 (= same plane mechanism as raw tvtF 46-58, but tamed -> -35ft)
  - untamed : dense50 raw 19.99, best-global-shrink 13.27 (strong core, tail kills it)
exp006/007 only tamed the PLANE; the dense (IDW point-cloud) variant was never tamed.

cloud_comb's taming (verbatim, nbcore.py _predict_all L756-761):
  pred = anchor + clip(pred-anchor, -CP_DRIFT_CAP, +CP_DRIFT_CAP)      # CP_DRIFT_CAP=100
  damp = clip(1 - (best_kn - 3)/20, 0.2, 1.0)                         # per-well, from known-zone fit err
  wgt  = damp * exp(-dist_e / CP_BLEND_L)                             # CP_BLEND_L=40000, dist_e=dxy
  pred = wgt*pred + (1-wgt)*anchor

In delta space (delta = pred - anchor, target already = TVT - last_known_tvt):
  tamed_delta = wgt * clip(dd, -CAP, +CAP)
We drive `damp` from dense's own known-zone fit error meta `dense_rmse` (analog of cloud best_kn),
and `dist_e` from `dxy` (= horizontal dist from anchor; identical definition to cloud's dist_e).

All deltas are leak-free LOO offset predictions from exp008 (self_wid excluded).
"""
import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CAP = 100.0
BLEND_L = 40000.0

d = pd.read_parquet(HERE / "method_preds.parquet")
y = d["target"].to_numpy(np.float64)
well = d["well"].to_numpy()


def pooled(delta):
    delta = np.asarray(delta, np.float64)
    return float(np.sqrt(np.mean((delta - y) ** 2)))


def best_shrink(dd):
    """optimal global scalar c minimizing pooled(c*dd)."""
    dd = np.asarray(dd, np.float64)
    c = float(np.dot(dd, y) / np.dot(dd, dd))   # argmin ||c*dd - y||
    return c, pooled(c * dd)


dd = d["m__tvt_dense50_d"].to_numpy(np.float64)          # raw dense50 delta
cloud = d["m__cloud_comb_d"].to_numpy(np.float64)        # tamed cloud reference
dense_rmse = d["dense_rmse"].to_numpy(np.float64)
dxy = d["dxy"].to_numpy(np.float64)

damp = np.clip(1.0 - (dense_rmse - 3.0) / 20.0, 0.2, 1.0)
blend = np.exp(-dxy / BLEND_L)


def tame(dd, cap=CAP, use_damp=True, use_blend=True):
    capped = np.clip(dd, -cap, cap)
    wgt = np.ones_like(dd)
    if use_damp:
        wgt = wgt * damp
    if use_blend:
        wgt = wgt * blend
    return wgt * capped


print("=" * 64)
print("REFERENCES (full 773 leak-free pooled RMSE)")
print("=" * 64)
print(f"  flat persistence            {pooled(np.zeros_like(y)):8.4f}   (chk 15.9099)")
print(f"  raw dense50 (untamed)       {pooled(dd):8.4f}   (exp033 19.99)")
c, s = best_shrink(dd)
print(f"  dense50 best global shrink  {s:8.4f}   (c*={c:.3f}; exp033 13.27)")
print(f"  cloud_comb (tamed, current) {pooled(cloud):8.4f}   (exp033 12.29)")
print(f"  pf_ancc (ref, from exp033)    14.8200")

print("\n" + "=" * 64)
print("TAMING ABLATION on dense50  (which components matter)")
print("=" * 64)
configs = [
    ("cap100 only",                dict(use_damp=False, use_blend=False)),
    ("cap100 + damp",              dict(use_damp=True,  use_blend=False)),
    ("cap100 + dist-blend",        dict(use_damp=False, use_blend=True)),
    ("cap100 + damp + blend  (= cloud_comb taming) ★", dict(use_damp=True, use_blend=True)),
]
results = {}
for name, kw in configs:
    t = tame(dd, **kw)
    results[name] = t
    cc, ss = best_shrink(t)
    print(f"  {name:48s} {pooled(t):8.4f}   (+best-shrink {ss:.4f})")

headline = results["cap100 + damp + blend  (= cloud_comb taming) ★"]

print("\n" + "=" * 64)
print("CAP sweep (full taming = damp+blend, vary cap)")
print("=" * 64)
for cap in [20, 30, 50, 75, 100, 150, 200, 1e9]:
    t = tame(dd, cap=cap, use_damp=True, use_blend=True)
    lbl = "inf" if cap > 1e8 else f"{cap:g}"
    print(f"  cap={lbl:>4s}   {pooled(t):8.4f}")

print("\n" + "=" * 64)
print("DIVERSITY vs cloud_comb (residual correlation; LOWER = more diverse = better stack material)")
print("=" * 64)
res_cloud = cloud - y
cw, _ = best_shrink(dd)
variants = {
    "raw dense50 (untamed)": dd,
    "dense50 global-shrink": cw * dd,
    "tamed dense (cloud taming) ★": headline,
}
for nm, pred in variants.items():
    rd = pred - y
    pc = np.corrcoef(res_cloud, rd)[0, 1]
    df = pd.DataFrame({"well": well, "rc": res_cloud, "rd": rd})
    pw = df.groupby("well").apply(
        lambda g: np.corrcoef(g.rc, g.rd)[0, 1] if g.rc.std() > 1e-9 and g.rd.std() > 1e-9 else np.nan,
        include_groups=False)
    print(f"  {nm:32s} pooled corr={pc:5.3f}  per-well median={pw.median():5.3f}")
print("  (exp033 reported raw-dense vs cloud per-well residual corr = 0.32)")

print("\n" + "=" * 64)
print("BLEND POTENTIAL: cloud_comb + tamed_dense  (honest typewell-grouped CV)")
print("=" * 64)
gdf = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv").drop_duplicates("case")
g = gdf.set_index("case")["typewell_group"]
grp = pd.Series(well).map(g).fillna(-1).to_numpy()
from sklearn.model_selection import GroupKFold
gkf = GroupKFold(n_splits=5)


def grouped_cv(X):
    """honest typewell-grouped CV of a no-intercept LS combiner on columns of X."""
    X = np.atleast_2d(X) if X.ndim > 1 else X.reshape(-1, 1)
    oof = np.zeros_like(y)
    for tr, va in gkf.split(X, y, groups=grp):
        coef, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
        oof[va] = X[va] @ coef
    coef_all, *_ = np.linalg.lstsq(X, y, rcond=None)
    return pooled(oof), coef_all


cw, _ = best_shrink(dd)
shrunk = cw * dd
print("  CONTROL — cloud alone, with/without optimal rescale:")
print(f"    cloud_comb raw                       {pooled(cloud):8.4f}")
print(f"    cloud_comb + global rescale (CV)     {grouped_cv(cloud)[0]:8.4f}   <- isolates pure rescaling")
print("  BLEND cloud + a 2nd feature (honest grouped CV) — which dense is best stack material?:")
for nm, feat in [("+ raw dense50 (corr0.32, diverse)", dd),
                 ("+ global-shrink dense", shrunk),
                 ("+ tamed dense (cloud taming) ★", headline)]:
    rmse, coef = grouped_cv(np.c_[cloud, feat])
    print(f"    cloud {nm:36s} {rmse:8.4f}   coef=[cloud {coef[0]:.2f}, dense {coef[1]:.2f}]")

print("\n" + "=" * 64)
print("DECISIVE: does dense add to the PRODUCTION stack lin2 (selPF + offset-UK-k4)?")
print("  (offset-UK-k4 is itself an offset predictor -> dense may be redundant)")
print("=" * 64)
comp = np.load(HERE.parent / "exp034" / "exp034_components.npz", allow_pickle=True)
sel = comp["sel_delta"].astype(np.float64)
uk = comp["uk_delta"].astype(np.float64)
assert np.array_equal(comp["well"].astype(str), well.astype(str))
base = np.c_[sel, uk]
print(f"  lin2 base [sel, uk]                       {grouped_cv(base)[0]:8.4f}")
for nm, feat in [("+ raw dense50",        dd),
                 ("+ tamed dense ★",      headline),
                 ("+ cloud_comb",         cloud),
                 ("+ cloud + tamed dense", None)]:
    if feat is None:
        X = np.c_[sel, uk, cloud, headline]
    else:
        X = np.c_[sel, uk, feat]
    rmse, coef = grouped_cv(X)
    cs = ",".join(f"{v:.2f}" for v in coef)
    print(f"  lin2 {nm:24s} {rmse:8.4f}   coef=[{cs}]")

# save key per-row preds for plotting
np.savez(HERE / "preds.npz", y=y, well=well, dd=dd, cloud=cloud, tamed=headline,
         damp=damp, blend=blend, dxy=dxy, dense_rmse=dense_rmse,
         cap_only=results["cap100 only"], sel=sel, uk=uk)
print("\n[saved] preds.npz")
