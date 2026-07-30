#!/usr/bin/env python3
"""full249 を geo_kmeans_5fold で再学習し booster を保存(deploy 用)。exp270 と同一設定。resume 対応。"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0,'EXP/exp270'); sys.path.insert(0,'EXP/exp242')
from foldmap_geo import fold_of
from correlate import load_arms, rmse as crmse

REPO=Path('.')
XY=REPO/"EXP/exp242/artifacts/full/Xy.parquet"
FEATS=json.load(open(REPO/"EXP/exp242/artifacts/full/features.json"))
OUT=REPO/"EXP/exp279/deploy_geo/full249_geo/models"; OUT.mkdir(parents=True,exist_ok=True)
BASE=dict(objective="regression",metric="rmse",learning_rate=0.02,n_estimators=8000,
          num_leaves=127,min_child_samples=80,subsample=0.8,subsample_freq=1,
          colsample_bytree=0.6,reg_alpha=1.0,reg_lambda=10.0,max_bin=256,verbosity=-1)
SEED0,EARLY,NJOBS=42,200,8

t0=time.time()
df=pd.read_parquet(XY)
y=df["target"].to_numpy(np.float32); well=df["well"].astype(str).to_numpy()
xf=df[FEATS].replace([np.inf,-np.inf],np.nan).astype(np.float32); del df
fo=fold_of(); fold_row=np.array([fo[w] for w in well],np.int64)
print(f"[load] Xy={xf.shape} feats={len(FEATS)} ({time.time()-t0:.0f}s)",flush=True)

oof=np.full(len(y),np.nan,np.float32)
for f in range(5):
    va=np.flatnonzero(fold_row==f); tr=np.flatnonzero(fold_row!=f); t1=time.time()
    mp=OUT/f"fold{f+1}.txt"
    if mp.exists():
        bst=lgb.Booster(model_file=str(mp))
        oof[va]=bst.predict(xf.iloc[va]).astype(np.float32)
        print(f"  fold{f+1}: [resume] 既存 booster load rmse={crmse(y[va],oof[va]):.6f}",flush=True)
        continue
    m=lgb.LGBMRegressor(random_state=SEED0+f+1,n_jobs=NJOBS,**BASE)
    m.fit(xf.iloc[tr],y[tr],eval_set=[(xf.iloc[va],y[va])],eval_metric="rmse",
          callbacks=[lgb.early_stopping(EARLY,verbose=False)])
    oof[va]=m.predict(xf.iloc[va],num_iteration=m.best_iteration_).astype(np.float32)
    m.booster_.save_model(str(mp),num_iteration=m.best_iteration_)
    print(f"  fold{f+1}: rmse={crmse(y[va],oof[va]):.6f} iter={m.best_iteration_} "
          f"({time.time()-t1:.0f}s) → saved",flush=True)

std=crmse(y,oof)
np.save(REPO/"EXP/exp279/deploy_geo/full249_geo/oof_check.npy",oof)
cw,cy,_=load_arms(); anc=np.load('EXP/exp276/artifacts/anchors/full249_oof.npy').astype(np.float64)
print(f"\n[result] geo full249 OOF standalone = {std:.4f}  (anchor {crmse(anc,cy):.4f} = 7.9543)",flush=True)
print(f"  |std-anchor|={abs(std-crmse(anc,cy)):.4f}  total {time.time()-t0:.0f}s  DONE",flush=True)
