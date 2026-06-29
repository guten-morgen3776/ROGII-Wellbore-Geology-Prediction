"""exp152 DECOMPOSITION detours — honest 773 OOF, leak-free (group-fold) for any fitted model.

Ideas:
 E1. Explicit 2-stage: between-well LEVEL model (predict per-well mean error of an arm from
     leak-free per-well features) + within from the arm itself, recombined. Does separating beat joint?
 E2. Residual cascade: model B (GBDT) predicts arm-A's residual on leak-free pointwise features. OOF.
 E3. Target transform: signed-sqrt / Huberized delta blend weight-fit — does loss behave better?
 E4. group-median-relative target reframing (predict relative to group baseline).
All fitted models use group-fold (typewell group) to stay leak-free; report diffuse_screen.
"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import harness as H
from scipy.optimize import nnls

D = H.load(); t = D["target"]; well = D["well"]; group = D["group"]
stack = D["proj_aug"]; u2 = D["u2net_ks"]
bl = 0.65*stack + 0.35*u2
def r(p): return H.rmse(p, t)
folds = H.well_folds(well, group, K=5, seed=0)

print(f"baselines: stack={r(stack):.4f} u2net={r(u2):.4f} blend={r(bl):.4f}\n")

# ---------- per-well aggregation helper
wdf = pd.DataFrame({"w":well,"g":group,"fold":folds})
wells = pd.unique(well)
def per_well(vec):  # mean per well, aligned to `wells`
    return pd.Series(vec).groupby(well).mean().reindex(wells).values

# ============================================================ E1: explicit between-well LEVEL model
# Goal: predict the per-well mean ERROR of the blend (the level offset) from leak-free per-well features.
# If we can shave the between component (6.19) we win directly. Memory says OOS R^2~0.16 for arms.
print("="*70,"\nE1. explicit between-well LEVEL correction (leak-free group-fold GBDT)")
from sklearn.ensemble import HistGradientBoostingRegressor

# leak-free per-well features (no target): geometry + arm-level stats + disagreement
md_since = D["md_since"]; dz = D["dz"]
def well_feat():
    g = pd.DataFrame({"w":well})
    f = pd.DataFrame(index=wells)
    f["bl_mean"]   = per_well(bl)                 # arm's own level (allowed: it's a prediction)
    f["stack_mean"]= per_well(stack)
    f["u2_mean"]   = per_well(u2)
    f["disagree"]  = per_well((stack-u2)**2)**0.5
    f["bl_std"]    = pd.Series(bl).groupby(well).std().reindex(wells).values
    f["md_max"]    = per_well(md_since)
    f["md_std"]    = pd.Series(md_since).groupby(well).std().reindex(wells).values
    f["dz_mean"]   = per_well(dz); f["dz_std"]=pd.Series(dz).groupby(well).std().reindex(wells).values
    f["n"]         = pd.Series(well).groupby(well).size().reindex(wells).values
    return f
F = well_feat()
# target = per-well mean error of blend (what level model would correct)
y_lvl = per_well(bl - t)            # per-well level offset of blend (signed)
wfold = pd.Series(folds).groupby(well).first().reindex(wells).values
pred_lvl = np.zeros(len(wells))
for k in range(5):
    tr = wfold!=k; te = wfold==k
    m = HistGradientBoostingRegressor(max_depth=3, max_iter=300, learning_rate=0.05,
                                      l2_regularization=1.0, random_state=0)
    m.fit(F.values[tr], y_lvl[tr]); pred_lvl[te] = m.predict(F.values[te])
# OOS R^2 of level prediction
ss_res = np.sum((y_lvl-pred_lvl)**2); ss_tot=np.sum((y_lvl-y_lvl.mean())**2)
print(f"  level OOS R^2 = {1-ss_res/ss_tot:.3f}  (corr={np.corrcoef(y_lvl,pred_lvl)[0,1]:.3f})")
lvl_pt = pd.Series(pred_lvl, index=wells).reindex(well).values  # broadcast to points
for shr in [1.0, 0.5, 0.25]:
    corr = bl - shr*lvl_pt
    ds = H.diffuse_screen(corr, bl, t, well)
    print(f"  blend - {shr}*pred_level: RMSE={r(corr):.4f}  median_dw={ds['median_perwell_delta']:+.3f}"
          f" improved={ds['n_improved']} excl50={ds['excl50_gain']:+.3f}")

# ============================================================ E2: residual cascade (pointwise leak-free GBDT)
print("="*70,"\nE2. residual cascade: GBDT predicts blend residual on leak-free pointwise feats")
# leak-free pointwise features: geometry + arm predictions + disagreement + within-well position
pos_in_well = pd.Series(np.arange(len(well))).groupby(well).cumcount().values
wlen = pd.Series(well).map(pd.Series(well).value_counts()).values
Xpt = np.column_stack([
    stack, u2, stack-u2, md_since, dz,
    pos_in_well, pos_in_well/np.maximum(wlen,1),
    pd.Series(stack).groupby(well).transform("mean").values,  # arm level
    pd.Series(u2).groupby(well).transform("mean").values,
])
y_res = bl - t
pred_res = np.zeros_like(t)
for k in range(5):
    tr = folds!=k; te = folds==k
    m = HistGradientBoostingRegressor(max_depth=4, max_iter=200, learning_rate=0.05,
                                      l2_regularization=1.0, random_state=0,
                                      max_bins=255, min_samples_leaf=200)
    m.fit(Xpt[tr], y_res[tr]); pred_res[te] = m.predict(Xpt[te])
print(f"  residual OOS R^2 = {1-np.sum((y_res-pred_res)**2)/np.sum((y_res-y_res.mean())**2):.3f}")
for shr in [1.0,0.5,0.25]:
    casc = bl - shr*pred_res
    ds = H.diffuse_screen(casc, bl, t, well)
    print(f"  blend - {shr}*resid: RMSE={r(casc):.4f}  median_dw={ds['median_perwell_delta']:+.3f}"
          f" improved={ds['n_improved']} excl50={ds['excl50_gain']:+.3f}")

# ============================================================ E3: target transform for blend-weight fit
print("="*70,"\nE3. target transforms — does the weight-fit loss behave better? (eval still pooled RMSE)")
def ssqrt(x): return np.sign(x)*np.sqrt(np.abs(x))
# fit blend weight under Huber / signed-sqrt loss per fold, evaluate pooled RMSE on held
def fit_w_loss(loss):
    pred=np.zeros_like(t)
    for k in range(5):
        tr=folds!=k; te=folds==k
        ws=np.linspace(0,1,101)
        if loss=="rmse":
            el=[np.mean((w*stack[tr]+(1-w)*u2[tr]-t[tr])**2) for w in ws]
        elif loss=="huber":
            d=1.5
            el=[]
            for w in ws:
                e=np.abs(w*stack[tr]+(1-w)*u2[tr]-t[tr])
                el.append(np.mean(np.where(e<d,0.5*e**2,d*(e-0.5*d))))
        elif loss=="ssqrt":
            el=[np.mean((ssqrt(w*stack[tr]+(1-w)*u2[tr])-ssqrt(t[tr]))**2) for w in ws]
        wk=ws[int(np.argmin(el))]; pred[te]=wk*stack[te]+(1-wk)*u2[te]
    return r(pred)
for loss in ["rmse","huber","ssqrt"]:
    print(f"  fit-loss={loss:6s}: pooled RMSE = {fit_w_loss(loss):.4f}")

# ============================================================ E4: group-median-relative reframing
print("="*70,"\nE4. group-median-relative reframing (predict relative to group baseline, leak-free)")
# group baseline = held-out group's... but target leaks. Use per-group mean of ARM (leak-free) as anchor.
# Reframe: blend' = group_anchor + within-deviation. Check if anchoring to group mean of arm helps level.
gdf = pd.DataFrame({"g":group,"bl":bl,"t":t})
# leak-free group anchor: mean blend over OTHER wells in same group (LOO within group)
g_sum = gdf.groupby("g")["bl"].transform("sum"); g_cnt=gdf.groupby("g")["bl"].transform("count")
# point-level LOO group mean (exclude own well's contribution approx by excluding own point set):
wsum = pd.DataFrame({"g":group,"w":well,"bl":bl}).groupby(["g","w"])["bl"].transform("sum")
wcnt = pd.DataFrame({"g":group,"w":well,"bl":bl}).groupby(["g","w"])["bl"].transform("count")
loo_anchor = (g_sum - wsum)/(g_cnt - wcnt).replace(0,np.nan)
loo_anchor = loo_anchor.fillna(g_sum/g_cnt).values
own_level = pd.Series(bl).groupby(well).transform("mean").values
for a in [0.0,0.1,0.2,0.3]:
    # pull each well's level a fraction toward its group's LOO mean
    reframed = bl + a*(loo_anchor - own_level)
    ds=H.diffuse_screen(reframed, bl, t, well)
    print(f"  pull a={a}: RMSE={r(reframed):.4f}  median_dw={ds['median_perwell_delta']:+.3f}"
          f" improved={ds['n_improved']} excl50={ds['excl50_gain']:+.3f}")
