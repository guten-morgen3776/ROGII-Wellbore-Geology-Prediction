"""exp162 step5: fleongg branch honest OOF on 773-well train (leak-free).

fleongg = the public NB's self-contained pipeline (cells 23-33): the SAME sp45 feature set
PLUS the 128-seed lik-PF (likpf) features, a 5-booster (3 LGB + 2 CB) ridge stack with
GroupKFold(well) OOF, then PP that blends 0.6*model + 0.4*likpf_scale5 (cell 32).

Feature set = train.csv 195 feats + likpf_scale_{5,8,12}_d (from exp137 cache, the same lik-PF
exp143 used; s3/mean omitted -> faithful-class, not bit-exact). All training is leak-free
GroupKFold OOF. CatBoost can be dropped via MODELS=lgb for tractability on CPU.

env: MODELS=all|lgb (default all)   PROBE=1 (train one LGB fold, print time, exit)
"""
import os, time, json, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error as rmse
from scipy.signal import savgol_filter

SCRATCH = "/private/tmp/claude-501/-Users-aokitenju-kaggle-ROGII-Wellbore-Geology-Prediction/3710912a-7b9f-4345-832e-581ea8968a9d/scratchpad"
TRAIN_CSV = f"{SCRATCH}/data/train.csv"
FEATS_NPY = f"{SCRATCH}/fleongg_feats.npy"
FEATNAMES = f"{SCRATCH}/fleongg_featnames.json"
MODELS = os.environ.get("MODELS", "all")
PROBE = os.environ.get("PROBE", "0") == "1"
t0 = time.time()

# ---- key columns (well/id/base/md_since/target/pf_ancc) ----
z = np.load(f"{SCRATCH}/train_keycols.npz", allow_pickle=True)
well = z["well"].astype(str); idc = z["id"].astype(str)
base = z["last_known_tvt"].astype(np.float64); md_since = z["md_since"].astype(np.float64)
y = z["target"].astype(np.float64); pf_ancc = z["pf_ancc"].astype(np.float64)
ytrue = y + base
N = len(y)

# ---- full feature matrix (cache once, MEMORY-SAFE chunked read on 16GB RAM) ----
if not os.path.exists(FEATS_NPY):
    print("chunked-reading full train.csv feature matrix (one-time, 16GB-safe)...", flush=True)
    hdr = pd.read_csv(TRAIN_CSV, nrows=0)
    feat_cols = [c for c in hdr.columns if c not in {"well", "id", "target"}]
    Xmm = np.lib.format.open_memmap(FEATS_NPY, mode="w+", dtype=np.float32, shape=(N, len(feat_cols)))
    row = 0
    for ci, chunk in enumerate(pd.read_csv(TRAIN_CSV, usecols=feat_cols,
                                           dtype={c: np.float32 for c in feat_cols}, chunksize=250_000)):
        a = chunk[feat_cols].to_numpy(dtype=np.float32)
        Xmm[row:row+len(a)] = a
        row += len(a)
        if ci % 4 == 0:
            print(f"  chunk {ci} rows={row} {time.time()-t0:.0f}s", flush=True)
    assert row == N, (row, N)
    Xmm.flush(); del Xmm
    json.dump(feat_cols, open(FEATNAMES, "w"))
    print("cached feats (N=%d, F=%d) %.0fs"%(N, len(feat_cols), time.time()-t0), flush=True)
    feat_cols = json.load(open(FEATNAMES))
    X = np.load(FEATS_NPY, mmap_mode="r")
else:
    X = np.load(FEATS_NPY, mmap_mode="r")
    feat_cols = json.load(open(FEATNAMES))
    print("loaded feats", X.shape, "%.0fs"%(time.time()-t0), flush=True)

# ---- merge likpf (delta cols) ----
lp = np.load(f"{SCRATCH}/likpf_aligned.npz", allow_pickle=True)
assert np.array_equal(lp["id"].astype(str), idc), "likpf id order mismatch"
likpf_s5d = lp["s5d"].astype(np.float64)
likpf_cols = np.column_stack([lp["s5d"], lp["s8d"], lp["s12d"]]).astype(np.float32)
F0 = X.shape[1]
Xf = np.empty((N, F0 + 3), dtype=np.float32)  # single dense alloc (~3.0GB), 16GB-safe
Xf[:, :F0] = X            # streams memmap into RAM
Xf[:, F0:] = likpf_cols
del X; X = Xf
feat_cols = list(feat_cols) + ["likpf_scale_5_d", "likpf_scale_8_d", "likpf_scale_12_d"]
print("feature matrix with likpf:", X.shape, flush=True)

yf = y.astype(np.float32)
cv = GroupKFold(n_splits=5)
folds = list(cv.split(X, yf, groups=well))

# ---- booster configs (cell 31, CPU) ----
def lgb_configs():
    base_p = dict(boosting_type="gbdt", objective="regression", verbose=-1, n_jobs=-1, max_bin=255)
    return [
        dict(**base_p, num_leaves=255, min_child_samples=15, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, reg_lambda=3.0, reg_alpha=0.05, learning_rate=0.03, n_estimators=5000, seed=123),
        dict(**base_p, num_leaves=64, min_child_samples=40, subsample=0.474, subsample_freq=1,
             colsample_bytree=0.393, reg_lambda=95.75, reg_alpha=10.79, min_child_weight=0.24,
             learning_rate=0.0093, n_estimators=10000, random_state=0),
        dict(**base_p, num_leaves=64, min_child_samples=40, subsample=0.474, subsample_freq=1,
             colsample_bytree=0.393, reg_lambda=95.75, reg_alpha=10.79, min_child_weight=0.24,
             learning_rate=0.0093, n_estimators=10000, random_state=29),
    ]

def cb_configs():
    return [
        dict(iterations=8000, depth=7, l2_leaf_reg=2.0, min_data_in_leaf=15, border_count=254,
             loss_function="RMSE", task_type="CPU", od_type="Iter", od_wait=300, verbose=0,
             learning_rate=0.02, random_seed=7),
        dict(iterations=8000, depth=7, l2_leaf_reg=2.0, min_data_in_leaf=15, border_count=254,
             loss_function="RMSE", task_type="CPU", od_type="Iter", od_wait=300, verbose=0,
             learning_rate=0.03, random_seed=123),
    ]

from lightgbm import LGBMRegressor, early_stopping, log_evaluation

if PROBE:
    tr, va = folds[0]
    tp0 = time.time()
    m = LGBMRegressor(**lgb_configs()[0])
    m.fit(X[tr], yf[tr], eval_set=[(X[va], yf[va])],
          eval_metric="rmse", callbacks=[early_stopping(250, verbose=False), log_evaluation(0)])
    pv = m.predict(X[va], num_iteration=m.best_iteration_)
    print(f"PROBE lgb0 fold0: best_iter={m.best_iteration_} fold_rmse={rmse(yf[va],pv):.4f} time={time.time()-tp0:.0f}s", flush=True)
    raise SystemExit

oof_cols = {}
def _cache(name):
    return f"{SCRATCH}/fleongg_oof_{name}.npy"

def run_lgb(name, params):
    if os.path.exists(_cache(name)):
        oof = np.load(_cache(name)); oof_cols[name] = oof
        print(f"  {name}: cached OOF RMSE={rmse(yf,oof):.4f}", flush=True); return
    oof = np.zeros(N)
    for k,(tr,va) in enumerate(folds):
        m = LGBMRegressor(**params)
        m.fit(X[tr], yf[tr], eval_set=[(X[va], yf[va])],
              eval_metric="rmse", callbacks=[early_stopping(250, verbose=False), log_evaluation(0)])
        oof[va] = m.predict(X[va], num_iteration=m.best_iteration_)
        print(f"  {name} fold{k} best_iter={m.best_iteration_} {time.time()-t0:.0f}s", flush=True)
    np.save(_cache(name), oof); oof_cols[name] = oof
    print(f"  {name}: OOF RMSE={rmse(yf,oof):.4f}", flush=True)

def run_cb(name, params):
    if os.path.exists(_cache(name)):
        oof = np.load(_cache(name)); oof_cols[name] = oof
        print(f"  {name}: cached OOF RMSE={rmse(yf,oof):.4f}", flush=True); return
    from catboost import CatBoostRegressor
    oof = np.zeros(N)
    for k,(tr,va) in enumerate(folds):
        m = CatBoostRegressor(**params)
        m.fit(X[tr], yf[tr], eval_set=[(X[va], yf[va])], early_stopping_rounds=250, use_best_model=True)
        oof[va] = m.predict(X[va])
        print(f"  {name} fold{k} {time.time()-t0:.0f}s", flush=True)
    np.save(_cache(name), oof); oof_cols[name] = oof
    print(f"  {name}: OOF RMSE={rmse(yf,oof):.4f}", flush=True)

N_LGB = int(os.environ.get("N_LGB", "3"))
for i,p in enumerate(lgb_configs()[:N_LGB]):
    run_lgb(f"lgb{i}", p)
if MODELS == "all":
    for i,p in enumerate(cb_configs()):
        run_cb(f"cb{i}", p)

OOF = np.column_stack([oof_cols[k] for k in oof_cols])
rid = Ridge(alpha=1.66, positive=True, fit_intercept=True)
meta = np.zeros(N)
for tr,va in folds:
    rid.fit(OOF[tr], yf[tr]); meta[va] = rid.predict(OOF[va])
print("fleongg ridge-stack OOF RMSE (dTVT):", round(rmse(yf, meta), 4), flush=True)

# ---- fleongg PP (cell 32): w_sub1=0.6, alpha=1, tau=85, w_pf=0, sub2=likpf_scale5, sg 61/3 ----
def warmup(md, tau): return 1.-np.exp(-np.maximum(md,0.)/tau) if tau > 1e-6 else 1.0
model_delta = meta.astype(np.float64)
lp_delta = likpf_s5d  # likpf_scale_5 - last  (already delta)
sub1 = 1.0 * warmup(md_since, 85.0) * (model_delta * 1.0)  # w_pf=0
delta = 0.6 * sub1 + 0.4 * lp_delta
pred = base + delta
# per-well sg smooth (win 61, poly 3)
out = pred.copy()
order = np.argsort(well, kind="stable"); ws = well[order]
i = 0
while i < N:
    j = i
    while j < N and ws[j] == ws[i]:
        j += 1
    idx = order[i:j]; v = pred[idx]; m = len(v); wl = min(61, m)
    if wl % 2 == 0: wl -= 1
    if wl >= 5: out[idx] = savgol_filter(v, wl, 3)
    i = j
print("*** fleongg honest 773-CV (PP, no smooth) =", round(rmse(ytrue, pred), 4), "***", flush=True)
print("*** fleongg honest 773-CV (PP + sg61)     =", round(rmse(ytrue, out), 4), "***", flush=True)
np.savez(f"{SCRATCH}/fleongg_oof.npz", id=idc, well=well, ytrue=ytrue, base=base,
         pred=out, pred_nosmooth=pred, meta=meta)
print("saved fleongg_oof.npz  %.0fs"%(time.time()-t0), flush=True)
