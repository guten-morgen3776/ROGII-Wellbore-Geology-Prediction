"""exp162 step1: honest 773-CV of sp45 sub_1 (LGB/CB ridge-stack + PP) from artifacts OOF.

Reproduces pub_nb/rogii-lb7295-public-rebuild.ipynb cells 11-14 leak-free on the full 773-well
train set using booster OOF stored in the artifact trainer pkls. Validates harness against the
exp001 flat-persistence checksum (15.9099).
"""
import os, time, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error as rmse

SCRATCH = "/private/tmp/claude-501/-Users-aokitenju-kaggle-ROGII-Wellbore-Geology-Prediction/3710912a-7b9f-4345-832e-581ea8968a9d/scratchpad"
TRAIN_CSV = f"{SCRATCH}/data/train.csv"
COLS_NPZ = f"{SCRATCH}/train_keycols.npz"
BOOST_NPZ = f"{SCRATCH}/booster_oof.npz"
OUT_NPZ = f"{SCRATCH}/sp45_sub1_oof.npz"

t0 = time.time()
if not os.path.exists(COLS_NPZ):
    print("reading train.csv key columns (one-time cache)...", flush=True)
    df = pd.read_csv(TRAIN_CSV, usecols=["well","id","last_known_tvt","pf_ancc","target","md_since"],
                     dtype={"well":str,"id":str,"last_known_tvt":np.float64,"pf_ancc":np.float64,
                            "target":np.float64,"md_since":np.float64})  # default low_memory=True (chunked)
    np.savez(COLS_NPZ,
             well=df["well"].astype(str).values, id=df["id"].astype(str).values,
             last_known_tvt=df["last_known_tvt"].values.astype(np.float64),
             pf_ancc=df["pf_ancc"].values.astype(np.float64),
             target=df["target"].values.astype(np.float64),
             md_since=df["md_since"].values.astype(np.float64))
    print("cached key columns %.0fs"%(time.time()-t0), flush=True)

z = np.load(COLS_NPZ, allow_pickle=True)
well = z["well"].astype(str); idc = z["id"].astype(str)
base = z["last_known_tvt"]; pf_ancc = z["pf_ancc"]; y = z["target"]; md_since = z["md_since"]
ytrue = y + base
print("rows=%d  load %.0fs"%(len(y), time.time()-t0), flush=True)
print("PERSISTENCE checksum (vs exp001 15.9099):", round(rmse(ytrue, base), 4), flush=True)

oof = np.load(BOOST_NPZ)
names = ["lightgbm-1","lightgbm-2","lightgbm-3","catboost-1","catboost-2"]
OOF = np.column_stack([oof[n].astype(np.float64) for n in names])
assert len(OOF) == len(y)

ridge_params = dict(random_state=42, alpha=1.6602834637650032, tol=0.0005030247295617308,
                    positive=True, fit_intercept=True)
cv = GroupKFold(n_splits=5)
ridge_oof = np.zeros(len(y))
for k,(tr,va) in enumerate(cv.split(OOF, y, groups=well)):
    r = Ridge(**ridge_params); r.fit(OOF[tr], y[tr]); ridge_oof[va] = r.predict(OOF[va])
    print(f"  fold{k} ridge done {time.time()-t0:.0f}s", flush=True)
print("ridge-stack OOF RMSE (dTVT):", round(rmse(y, ridge_oof), 4), flush=True)

def apply_pp(md_since, md_pred, pf_pred, alpha, tau, w_pf):
    d = md_pred*(1-w_pf) + pf_pred*w_pf
    if tau: d *= (1.-np.exp(-np.maximum(md_since,0.)/tau))
    return d*alpha

pf_oof = pf_ancc - base
d = apply_pp(md_since, ridge_oof, pf_oof, alpha=1.0, tau=85, w_pf=0.09)
sub1_pred = base + d
print("*** sp45 sub_1 (ridge stack + PP) honest 773-CV =", round(rmse(ytrue, sub1_pred), 4), "***", flush=True)

np.savez(OUT_NPZ, id=idc, well=well, pred=sub1_pred, ytrue=ytrue, base=base, md_since=md_since,
         ridge_oof=ridge_oof, pf_ancc=pf_ancc)
print("saved", OUT_NPZ, "  total %.0fs"%(time.time()-t0), flush=True)
