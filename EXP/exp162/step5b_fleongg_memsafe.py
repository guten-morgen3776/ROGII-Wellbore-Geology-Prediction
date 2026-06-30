"""exp162 step5b: fleongg honest OOF on 773-well train, MEMORY-SAFE for 16GB RAM.

Same design as step5 (train.csv 195 feats + likpf s5/s8/s12 -> 3 LGB ridge stack + fleongg PP)
but never holds the full dense matrix in RAM: it builds an augmented 198-col memmap on disk and
slices each fold's rows out of the memmap one at a time. CatBoost dropped (CPU+RAM cost); the
3-LGB ridge stack + likpf is faithful-class (exp143 measured the same HGB+likpf design at 9.54).

env: N_LGB (default 3)
"""
import os, json, time, numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error as rmse
from scipy.signal import savgol_filter
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

SCRATCH = "/private/tmp/claude-501/-Users-aokitenju-kaggle-ROGII-Wellbore-Geology-Prediction/3710912a-7b9f-4345-832e-581ea8968a9d/scratchpad"
FEATS195 = f"{SCRATCH}/fleongg_feats.npy"          # 195 cols (built by step5)
FEATNAMES = f"{SCRATCH}/fleongg_featnames.json"
AUG = f"{SCRATCH}/fleongg_feats_aug.npy"           # 198 cols memmap (feats + likpf)
N_LGB = int(os.environ.get("N_LGB", "3"))
t0 = time.time()

z = np.load(f"{SCRATCH}/train_keycols.npz", allow_pickle=True)
well = z["well"].astype(str); idc = z["id"].astype(str)
base = z["last_known_tvt"].astype(np.float64); md_since = z["md_since"].astype(np.float64)
y = z["target"].astype(np.float64); ytrue = y + base; N = len(y)
yf = y.astype(np.float32)

lp = np.load(f"{SCRATCH}/likpf_aligned.npz", allow_pickle=True)
assert np.array_equal(lp["id"].astype(str), idc)
likpf_s5d = lp["s5d"].astype(np.float64)
likpf_cols = np.column_stack([lp["s5d"], lp["s8d"], lp["s12d"]]).astype(np.float32)
feat_cols = json.load(open(FEATNAMES))
F0 = len(feat_cols); F = F0 + 3

# ---- build augmented 198-col memmap on disk (chunked, low RAM) ----
if not os.path.exists(AUG):
    print("building augmented 198-col memmap (chunked)...", flush=True)
    src = np.load(FEATS195, mmap_mode="r")
    dst = np.lib.format.open_memmap(AUG, mode="w+", dtype=np.float32, shape=(N, F))
    CH = 300_000
    for s in range(0, N, CH):
        e = min(s + CH, N)
        dst[s:e, :F0] = src[s:e]
        dst[s:e, F0:] = likpf_cols[s:e]
    dst.flush(); del dst, src
    print("aug memmap built %.0fs"%(time.time()-t0), flush=True)

X = np.load(AUG, mmap_mode="r")
print("aug memmap ready", X.shape, "%.0fs"%(time.time()-t0), flush=True)

folds = list(GroupKFold(n_splits=5).split(np.zeros(N), yf, groups=well))

def lgb_configs():
    bp = dict(boosting_type="gbdt", objective="regression", verbose=-1, n_jobs=-1, max_bin=255)
    return [
        dict(**bp, num_leaves=255, min_child_samples=15, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, reg_lambda=3.0, reg_alpha=0.05, learning_rate=0.03, n_estimators=5000, seed=123),
        dict(**bp, num_leaves=64, min_child_samples=40, subsample=0.474, subsample_freq=1,
             colsample_bytree=0.393, reg_lambda=95.75, reg_alpha=10.79, min_child_weight=0.24,
             learning_rate=0.0093, n_estimators=10000, random_state=0),
        dict(**bp, num_leaves=64, min_child_samples=40, subsample=0.474, subsample_freq=1,
             colsample_bytree=0.393, reg_lambda=95.75, reg_alpha=10.79, min_child_weight=0.24,
             learning_rate=0.0093, n_estimators=10000, random_state=29),
    ]

oof_cols = {}
def run_lgb(name, params):
    cf = f"{SCRATCH}/fleongg_oof_{name}.npy"
    if os.path.exists(cf):
        oof = np.load(cf); oof_cols[name] = oof
        print(f"  {name}: cached OOF RMSE={rmse(yf,oof):.4f}", flush=True); return
    oof = np.zeros(N)
    for k,(tr,va) in enumerate(folds):
        Xtr = np.asarray(X[tr]); ytr = yf[tr]      # one ~2.4GB copy at a time
        Xva = np.asarray(X[va]); yva = yf[va]
        m = LGBMRegressor(**params)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="rmse",
              callbacks=[early_stopping(250, verbose=False), log_evaluation(0)])
        oof[va] = m.predict(Xva, num_iteration=m.best_iteration_)
        del Xtr, Xva, m
        print(f"  {name} fold{k} best_iter done {time.time()-t0:.0f}s", flush=True)
    np.save(cf, oof); oof_cols[name] = oof
    print(f"  {name}: OOF RMSE={rmse(yf,oof):.4f}", flush=True)

for i,p in enumerate(lgb_configs()[:N_LGB]):
    run_lgb(f"lgb{i}", p)

OOF = np.column_stack([oof_cols[f"lgb{i}"] for i in range(N_LGB)])
meta = np.zeros(N)
for tr,va in folds:
    r = Ridge(alpha=1.66, positive=True, fit_intercept=True)
    r.fit(OOF[tr], yf[tr]); meta[va] = r.predict(OOF[va])
print("fleongg ridge-stack OOF RMSE (dTVT):", round(rmse(yf, meta), 4), flush=True)

# ---- fleongg PP (cell 32): w_sub1=0.6, alpha=1, tau=85, w_pf=0, sub2=likpf_scale5, sg 61/3 ----
def warmup(md, tau): return 1.-np.exp(-np.maximum(md,0.)/tau)
sub1 = warmup(md_since, 85.0) * meta.astype(np.float64)
delta = 0.6 * sub1 + 0.4 * likpf_s5d
pred = base + delta
out = pred.copy()
order = np.argsort(well, kind="stable"); ws = well[order]; i = 0
while i < N:
    j = i
    while j < N and ws[j] == ws[i]: j += 1
    idx = order[i:j]; v = pred[idx]; m = len(v); wl = min(61, m)
    if wl % 2 == 0: wl -= 1
    if wl >= 5: out[idx] = savgol_filter(v, wl, 3)
    i = j
print("*** fleongg honest 773-CV (PP, no smooth) =", round(rmse(ytrue, pred), 4), "***", flush=True)
print("*** fleongg honest 773-CV (PP + sg61)     =", round(rmse(ytrue, out), 4), "***", flush=True)
# single-LGB reference (lgb0 only) for triangulation
m0 = warmup(md_since, 85.0) * oof_cols["lgb0"].astype(np.float64)
p0 = base + (0.6*m0 + 0.4*likpf_s5d)
print("   [ref] fleongg w/ lgb0-only stack       =", round(rmse(ytrue, p0), 4), flush=True)
np.savez(f"{SCRATCH}/fleongg_oof.npz", id=idc, well=well, ytrue=ytrue, base=base,
         pred=out, pred_nosmooth=pred, meta=meta)
print("saved fleongg_oof.npz  %.0fs"%(time.time()-t0), flush=True)
