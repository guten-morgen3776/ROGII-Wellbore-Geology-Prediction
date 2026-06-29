"""
exp152 approx-formula seed (1): GLOBAL robust formula for per-well LEVEL OFFSET
from leak-free per-well covariates, as a tiny correction/feature on the deployed stack.

We test:
  - Does a global (cross-validated) regression of the per-well *mean residual* of the
    deployed stack (proj_aug) onto leak-free covariates recover predictable signal?
  - If applied as a per-well constant correction, does pooled RMSE improve, and is the
    gain DIFFUSE (transfers) or THIN_TAIL?

Leak-free per-well covariates (NO eval-zone TVT used):
  - ps_md, lat_len, n_eval (eval length / lever arm)
  - dip from pre-PS EGFDL slope (leak-free), azimuth, dip*azimuth proj
  - group size, tw_span, tw_n, gr_mean (horizontal), tw_gr_mean
  - z stats, md_since max (lever)
Folds = typewell-group GroupKFold (harness.well_folds) -> no group leakage.
"""
import sys, os, glob
import numpy as np, pandas as pd
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H
ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"

D = H.load()
well = D["well"]; target = D["target"]; group = D["group"]
base = D["proj_aug"]                       # deployed stack OOF (delta)
resid = target - base                      # what the formula must predict (delta residual)

# --------- per-well aggregation ----------
df = pd.DataFrame({"w": well, "g": group, "resid": resid, "md_since": D["md_since"],
                   "dz": D["dz"], "tgt": target, "base": base})
pw = df.groupby("w").agg(
    resid_mean=("resid", "mean"),
    resid_std=("resid", "std"),
    n_eval=("resid", "size"),
    g=("g", "first"),
    maxmd=("md_since", "max"),
    meanmd=("md_since", "mean"),
    dz_mean=("dz", "mean"),
    dz_std=("dz", "std"),
).reset_index()

# --------- leak-free covariates from well_features (drop LEAK cols b_full/dip_deg/a_full/*_lat that use TVT diff) ----------
wf = pd.read_csv(os.path.join(ROOT, "EXP/exp116/well_features.csv"))
# leak-free geometric/GR covariates only:
keep = ["well", "grp", "n", "lat_len", "azimuth", "ps_md",
        "z_heel", "z_toe", "z_mid", "z_min", "z_max",
        "gr_mean", "tw_span", "tw_n", "tw_gr_mean", "tw_tvt_min", "tw_tvt_max"]
wf = wf[keep].rename(columns={"well": "w"})
pw = pw.merge(wf, on="w", how="left")

# --------- leak-free per-well DIP from pre-PS EGFDL slope (azimuth-projected) ----------
# EGFDL is known pre-PS (= TVT_input+Z). dip rate b_lf = slope of EGFDL vs lateral N over pre-PS.
def preps_dip(case):
    h = pd.read_csv(os.path.join(ROOT, f"input/train/{case}__horizontal_well.csv"))
    known = h["TVT_input"].notna().values
    if known.sum() < 30:
        return np.nan, np.nan
    eg = h["EGFDL"].values[known]
    x = h["X"].values[known]; y = h["Y"].values[known]
    md = h["MD"].values[known]
    # lateral distance along trajectory (approx by MD since it's 1ft sampled)
    N = md - md[0]
    # robust slope of EGFDL vs N (this is dip rate projected onto drilling direction)
    A = np.column_stack([N, np.ones_like(N)])
    coef, *_ = np.linalg.lstsq(A, eg, rcond=None)
    return coef[0], np.nanmean(h["GR"].values[known])

dips = {}
for c in pw["w"].values:
    dips[c] = preps_dip(c)
pw["dip_lf"] = [dips[c][0] for c in pw["w"].values]
pw["gr_preps"] = [dips[c][1] for c in pw["w"].values]

# group size
gsize = pw.groupby("grp")["w"].transform("size")
pw["gsize"] = gsize

print("per-well table:", pw.shape)
print("resid_mean stats: mean=%.3f std=%.3f (this std is the per-well LEVEL OFFSET spread)" %
      (pw["resid_mean"].mean(), pw["resid_mean"].std()))

# --------- cross-validated global formula ----------
from sklearn.linear_model import HuberRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

feat_cols = ["lat_len", "azimuth", "ps_md", "n_eval", "z_heel", "z_toe", "z_mid",
             "z_min", "z_max", "gr_mean", "tw_span", "tw_n", "tw_gr_mean",
             "tw_tvt_min", "tw_tvt_max", "dip_lf", "gr_preps", "gsize", "maxmd"]
X = pw[feat_cols].values.astype(float)
# fill nan with column median
col_med = np.nanmedian(X, axis=0)
inds = np.where(np.isnan(X))
X[inds] = np.take(col_med, inds[1])
yoff = pw["resid_mean"].values

# group-fold (same group->same fold)
uniqg = pd.unique(pw["grp"])
rng = np.random.RandomState(0); perm = uniqg.copy(); rng.shuffle(perm)
fold_of = {g: i % 5 for i, g in enumerate(perm)}
gfold = pw["grp"].map(fold_of).values

def cv_pred(model_fn):
    pred = np.zeros(len(pw))
    for k in range(5):
        tr = gfold != k; te = gfold == k
        m = model_fn(); m.fit(X[tr], yoff[tr]); pred[te] = m.predict(X[te])
    return pred

off_huber = cv_pred(lambda: HuberRegressor(max_iter=2000, alpha=1e-3))
off_hgb = cv_pred(lambda: HistGradientBoostingRegressor(max_depth=3, max_iter=200,
                                                        learning_rate=0.05, l2_regularization=1.0))

def r2(p, y):
    ss = ((y - y.mean())**2).sum(); return 1 - ((y - p)**2).sum()/ss

print("\nGLOBAL formula OOS R^2 on per-well level offset (target=resid_mean of proj_aug):")
print("  Huber linear : R2=%.4f corr=%.3f" % (r2(off_huber, yoff), np.corrcoef(off_huber, yoff)[0,1]))
print("  HGB depth3   : R2=%.4f corr=%.3f" % (r2(off_hgb, yoff), np.corrcoef(off_hgb, yoff)[0,1]))

# --------- apply as per-well constant correction & screen transfer ----------
def apply_offset(off_pred):
    omap = dict(zip(pw["w"].values, off_pred))
    corr_vec = np.array([omap[w] for w in well])
    return base + corr_vec

for name, off in [("huber", off_huber), ("hgb", off_hgb)]:
    # damp by a global shrink factor too (since OOS R2 small, full correction may overshoot)
    for damp in (1.0, 0.5):
        predc = apply_offset(off * damp)
        rm = H.rmse(predc, target)
        print(f"\n[{name} x{damp}] pooled RMSE corrected = {rm:.4f} (base proj_aug={H.rmse(base,target):.4f})")
        sc = H.diffuse_screen(predc, base, target, well)
        print("   diffuse_screen:", {k: round(v,4) if isinstance(v,float) else v for k,v in sc.items()})
