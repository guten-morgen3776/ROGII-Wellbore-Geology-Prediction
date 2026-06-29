"""
exp152 detour: PER-WELL GATED BLEND of the deployed stack (proj_aug, 8.151) and the
exp144 kitchen-sink U2Net arm (u2net_ks, 8.579). Headline global convex blend at
w~=0.65 -> honest CV 7.977. Question: can a LEAK-FREE per-well weight w(well) beat
the global w?

Architecture = exp041 recipe (the design that OVER-TRANSFERRED to LB):
  per-well oracle weight w* = argmin_w || target - ((1-w)*stack + w*u2net) ||^2  (per well)
     -> equivalently the 1-D LS of target onto (u2net - stack) with offset stack.
  GBDT(leak-free consistency features -> w*) fit on TRAIN folds (NESTED-CV).
  shrink predicted weight toward per-fold global w_g by lambda (0.5 = exp041).
  pred = (1-w_shrunk)*stack + w_shrunk*u2net   (per well, broadcast to its points)

DIFFUSE GBDT (exp041 default, NOT shallow) to avoid the exp124 thin-tail trap.
Everything via per-well sufficient statistics so any per-well w gives EXACT pooled SSE.

Leak-free gate features (per well):
  - prediction-consistency of the two arms: means/stds/absmeans/disagree_rms/corr/diff
  - PF diagnostics (pf_diag.pkl): disagree/width/neff/loglik/confidence C per-well stats
  - exp041 CONSIST columns from exp041_train_table.csv (PREDICTION-consistency ONLY:
    seedstd*, disagree_rms, sel_uk_corr, sel/uk mean/std/absmean) -- NO surface/geology.
  - benign leak-free geometry already proven safe in exp041 (md_total, frac_eval, zdip*,
    tortuosity, gr_std_eval, gr_nan_frac, tw_len, etc. -- the consistency-only deployable set
    in exp041 was prediction stats; here we ALSO test adding these as a sensitivity).

Run: PY EXP/exp152/exp152_gated_blend.py
"""
import os, sys, warnings
import numpy as np, pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")
ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp152"))
import harness as H

STACK = "proj_aug"   # 8.151
U2NET = "u2net_ks"   # 8.579

D = H.load()
target = D["target"]; well = D["well"]; group = D["group"]
s = np.asarray(D[STACK], float)   # stack delta pred
u = np.asarray(D[U2NET], float)   # u2net delta pred

print(f"persistence sanity: {H.rmse(np.zeros_like(target), target):.4f}  (need 15.9099)")
print(f"stack({STACK})={H.rmse(s,target):.4f}  u2net({U2NET})={H.rmse(u,target):.4f}")

# ---------------------------------------------------------------- per-well sufficient stats
# blend: p(w) = (1-w)*s + w*u = s + w*(u-s)
# residual r(w) = p - t = (s - t) + w*(u - s).  Let e = s - t (stack resid), g = u - s (gap).
# SSE_w(w) = sum (e + w*g)^2 = See + 2w*Seg + w^2*Sgg     per well
e = s - target
g = u - s
df = pd.DataFrame({"w": well, "e": e, "g": g})
df["ee"] = e * e; df["eg"] = e * g; df["gg"] = g * g
gb = df.groupby("w", sort=False)
ST = gb.agg(See=("ee", "sum"), Seg=("eg", "sum"), Sgg=("gg", "sum"), n=("e", "size")).reset_index()
wids = ST["w"].values
N = ST["n"].values.astype(float)

def sse_w(W):
    """pooled SSE array given per-well weight vector W (len=773)."""
    return ST.See.values + 2 * W * ST.Seg.values + W * W * ST.Sgg.values

def pooled(sse):
    return float(np.sqrt(np.sum(sse) / np.sum(N)))

# per-well oracle weight (unconstrained) and clipped
w_orc = np.where(ST.Sgg.values > 1e-9, -ST.Seg.values / ST.Sgg.values, 0.0)
w_orc_clip = np.clip(w_orc, -0.5, 1.5)

# global optimum weight (single w over all points)
Wg = -np.sum(ST.Seg.values) / np.sum(ST.Sgg.values)
print(f"\n[ceilings] global-w* = {Wg:.4f}  pooled = {pooled(sse_w(np.full(len(ST), Wg))):.4f}")
print(f"[ceilings] per-well oracle (clip[-0.5,1.5]) = {pooled(sse_w(w_orc_clip)):.4f}")
print(f"[ceilings] per-well oracle (unconstrained)  = {pooled(sse_w(w_orc)):.4f}")
# reproduce headline 7.977 at w=0.65
print(f"[ceilings] fixed w=0.65 = {pooled(sse_w(np.full(len(ST),0.65))):.4f}  (headline 7.977)")

# ---------------------------------------------------------------- leak-free gate features
# (1) consistency stats of the two arms (per well)
gst = df.groupby("w", sort=False)
ar = pd.DataFrame({"w": well, "s": s, "u": u})
ag = ar.groupby("w", sort=False)
F = pd.DataFrame({"w": wids})
F = F.merge(ag.agg(s_mean=("s","mean"), u_mean=("u","mean"),
                   s_std=("s","std"), u_std=("u","std"),
                   s_absmean=("s", lambda x: np.mean(np.abs(x))),
                   u_absmean=("u", lambda x: np.mean(np.abs(x)))).reset_index(), on="w")
# disagree (u - s) stats
dg = pd.DataFrame({"w": well, "d": g})
dgg = dg.groupby("w", sort=False)
F = F.merge(dgg.agg(disagree_mean=("d","mean"),
                    disagree_rms=("d", lambda x: np.sqrt(np.mean(x*x))),
                    disagree_std=("d","std")).reset_index(), on="w")
# corr of s,u per well (vectorized via sufficient stats)
cc = pd.DataFrame({"w": well, "s": s, "u": u})
cc["su"] = s*u; cc["s2"]=s*s; cc["u2"]=u*u
cg = cc.groupby("w", sort=False).agg(
    sm=("s","mean"), um=("u","mean"), sum_su=("su","mean"),
    sum_s2=("s2","mean"), sum_u2=("u2","mean")).reset_index()
covv = cg.sum_su - cg.sm*cg.um
vs = np.maximum(cg.sum_s2 - cg.sm**2, 0); vu = np.maximum(cg.sum_u2 - cg.um**2, 0)
cg["su_corr"] = covv / (np.sqrt(vs*vu) + 1e-9)
F = F.merge(cg[["w","su_corr"]], on="w")
F["n"] = N

# (2) PF diagnostics per well (leak-free)
pf = joblib.load(os.path.join(ROOT, "EXP/exp144/pf_diag.pkl"))
rows = []
for w in wids:
    v = pf[w]
    row = {"w": w}
    for key in ("disagree","width","neff","loglik","C"):
        x = v[key]
        x = x[np.isfinite(x)]
        if len(x)==0: x=np.array([0.0])
        row[f"pf_{key}_mean"]=float(np.mean(x))
        row[f"pf_{key}_std"]=float(np.std(x))
        row[f"pf_{key}_p90"]=float(np.percentile(x,90))
    rows.append(row)
PF = pd.DataFrame(rows)
F = F.merge(PF, on="w", how="left")

# (3) exp041 CONSIST columns (PREDICTION-consistency only, NO surface/geology leak)
t041 = pd.read_csv(os.path.join(ROOT, "EXP/exp041/exp041_train_table.csv"))
CONSIST041 = ["sel_mean","uk_mean","sel_absmean","uk_absmean","sel_std","uk_std",
              "seedstd_mean","seedstd_max","seedstd_p90","disagree_rms","sel_uk_corr",
              "sel_minus_uk_mean"]
t041s = t041[["wid"]+CONSIST041].rename(columns={"wid":"w"})
# avoid name collision with CONS_NEW's disagree_rms
t041s = t041s.rename(columns={c: c+"_041" for c in CONSIST041})
CONSIST041 = [c+"_041" for c in CONSIST041]
F = F.merge(t041s, on="w", how="left")

# benign leak-free geometry (proven safe in exp041 ablation; sensitivity set)
GEO041 = ["md_total","md_eval_span","frac_eval","tortuosity","zdip_eval","zdip_known",
          "zdip_change","z_range_eval","tw_len","tw_tvt_span","tw_gr_range",
          "gr_std_eval","gr_nan_frac","md_step_cv","last_tvt"]
F = F.merge(t041[["wid"]+GEO041].rename(columns={"wid":"w"}), on="w", how="left")

# align F to ST order
F = F.set_index("w").loc[wids].reset_index()
assert np.all(F["w"].values == wids)

CONS_NEW = ["s_mean","u_mean","s_std","u_std","s_absmean","u_absmean",
            "disagree_mean","disagree_rms","disagree_std","su_corr","n"]
PF_FEATS = [c for c in F.columns if c.startswith("pf_")]
FEAT_SETS = {
    "consist_new":        CONS_NEW,
    "consist_new+pf":     CONS_NEW + PF_FEATS,
    "consist_new+pf+041": CONS_NEW + PF_FEATS + CONSIST041,
    "all+geo":            CONS_NEW + PF_FEATS + CONSIST041 + GEO041,
}
for c in set(sum(FEAT_SETS.values(), [])):
    F[c] = pd.to_numeric(F[c], errors="coerce")
allf = list(set(sum(FEAT_SETS.values(), [])))
F[allf] = F[allf].fillna(F[allf].median())

# ---------------------------------------------------------------- folds (typewell-group, leak-free)
grp_of = dict(zip(well, group))
gvec = np.array([grp_of[w] for w in wids])
folds = H.well_folds(wids, gvec, K=5, seed=0)  # group-based, leak-free

# DIFFUSE GBDT (exp041 default) vs SHALLOW (exp124 trap) for contrast
GBDT_DIFFUSE = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=200,
                    l2_regularization=1.0, min_samples_leaf=25, random_state=0)
GBDT_SHALLOW = dict(max_depth=2, max_leaf_nodes=7, learning_rate=0.05, max_iter=200,
                    l2_regularization=1.0, min_samples_leaf=25, random_state=0)

def nested_gate(feats, lam, gbdt_kw, seed=0):
    """NESTED-CV: per fold fit GBDT(feat->w*) on train, predict+shrink test, pooled SSE.
       Returns pooled rmse and per-well predicted weight vector."""
    X = F[feats].values
    w_pred = np.zeros(len(ST))
    for k in range(5):
        tr = folds != k; te = folds == k
        # per-fold global weight (train only)
        wg = -np.sum(ST.Seg.values[tr]) / np.sum(ST.Sgg.values[tr])
        m = HistGradientBoostingRegressor(**gbdt_kw).fit(
            X[tr], w_orc_clip[tr], sample_weight=N[tr])
        w_pred[te] = wg + lam * (m.predict(X[te]) - wg)
    return pooled(sse_w(w_pred)), w_pred

# ---------------------------------------------------------------- run
print("\n" + "="*78)
print("NESTED-CV per-well gated blend (gate fit on TRAIN folds; leak-free group-folds)")
print("="*78)
LAMBDAS = [0.0, 0.2, 0.3, 0.5, 0.7, 1.0]
base_rmse = pooled(sse_w(np.full(len(ST), Wg)))  # global-w OOF-ish (full-data Wg; ~7.977)
# honest per-fold global baseline
def global_oof():
    w_pred = np.zeros(len(ST))
    for k in range(5):
        tr=folds!=k; te=folds==k
        wg = -np.sum(ST.Seg.values[tr]) / np.sum(ST.Sgg.values[tr])
        w_pred[te]=wg
    return pooled(sse_w(w_pred)), w_pred
g_oof, wg_vec = global_oof()
print(f"[baseline] global-w OOF (per-fold refit) = {g_oof:.4f}")
print(f"[baseline] fixed w=0.65                  = {pooled(sse_w(np.full(len(ST),0.65))):.4f}")
print(f"[baseline] stack proj_aug                = {H.rmse(s,target):.4f}")

results = {}
for fsname, feats in FEAT_SETS.items():
    print(f"\n--- feature set: {fsname} ({len(feats)} feats), DIFFUSE GBDT ---", flush=True)
    print(f"{'lam':>5} {'tw-OOF':>9} {'Δ vs global-w':>14}", flush=True)
    best=None
    for lam in LAMBDAS:
        r, wp = nested_gate(feats, lam, GBDT_DIFFUSE)
        d = r - g_oof
        flag = ""
        print(f"{lam:>5.1f} {r:>9.4f} {d:>+14.4f}{flag}", flush=True)
        if best is None or r<best[1]: best=(lam,r,wp)
    results[fsname]=best
    print(f"  best: lam={best[0]:.1f} tw-OOF={best[1]:.4f}", flush=True)

# best overall
bestfs = min(results, key=lambda k: results[k][1])
blam, brmse, bwp = results[bestfs]
print("\n" + "="*78)
print(f"BEST gated: feats={bestfs} lam={blam:.1f} -> nested tw-OOF = {brmse:.4f}")
print(f"   vs global-w OOF {g_oof:.4f}  (Δ={brmse-g_oof:+.4f})")
print(f"   vs headline 7.977, stack {H.rmse(s,target):.4f}")

# ---------------------------------------------------------------- diffuse_screen
# build full per-point pred for the best gate and for the global-w baseline
def points_pred(wvec):
    wmap = dict(zip(wids, wvec))
    Wp = np.array([wmap[w] for w in well])
    return s + Wp * (u - s)
pred_best = points_pred(bwp)
pred_glob = points_pred(wg_vec)
pred_fixed = s + 0.65*(u-s)

print(f"\n[verify] pred_best pooled = {H.rmse(pred_best, target):.4f}  (should match {brmse:.4f})")
print(f"[verify] pred_glob pooled = {H.rmse(pred_glob, target):.4f}")

print("\n[diffuse_screen] gated-blend vs global-w baseline:")
ds = H.diffuse_screen(pred_best, pred_glob, target, well)
for k,v in ds.items(): print(f"   {k:>22}: {v}")

print("\n[diffuse_screen] gated-blend vs fixed-w=0.65:")
ds2 = H.diffuse_screen(pred_best, pred_fixed, target, well)
for k,v in ds2.items(): print(f"   {k:>22}: {v}")

print("\n[diffuse_screen] global-w vs stack (sanity: the blend itself transfers?):")
ds3 = H.diffuse_screen(pred_glob, s, target, well)
for k,v in ds3.items(): print(f"   {k:>22}: {v}")

# also: shallow GBDT contrast (exp124 trap) on best feature set
print("\n--- SHALLOW GBDT (exp124-style) on best feat set (trap check) ---")
for lam in (0.3,0.5,0.7):
    r,wp = nested_gate(FEAT_SETS[bestfs], lam, GBDT_SHALLOW)
    print(f"  lam={lam:.1f} tw-OOF={r:.4f}")
