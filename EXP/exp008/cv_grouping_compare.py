"""Direct empirical leak test: GroupKFold by WELL vs by TYPEWELL-GROUP.
Same single LightGBM, same data; the DELTA in pooled OOF RMSE = effect of
letting same-typewell wells straddle train/val. Honest subset (peripheral) also reported."""
import time, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.metrics import root_mean_squared_error as RMSE
import lightgbm as lgb

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
t=time.time()
df=pd.read_pickle(HERE/"features.pkl")
print(f"loaded {df.shape} in {time.time()-t:.0f}s", flush=True)
feats=[c for c in df.columns if c not in {'well','id','target'}]
X=df[feats].to_numpy(np.float32); y=df['target'].to_numpy(np.float32)
well=df['well'].to_numpy()
nbr=df['cloud_knn_dist'].to_numpy() if 'cloud_knn_dist' in df.columns else None

g=pd.read_csv(ROOT/"EDA/typewell_groups.csv")
w2g=dict(zip(g.case,g.typewell_group))
tw=np.array([w2g[w] for w in well])
print("wells %d | typewell-groups %d"%(len(set(well)),len(set(tw))), flush=True)

PARAMS=dict(boosting_type="gbdt", num_leaves=255, min_child_samples=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=3.0, reg_alpha=0.05, objective="regression",
            verbose=-1, n_jobs=-1, device_type="cpu", max_bin=255,
            learning_rate=0.04, n_estimators=900, seed=42)

def run(groups, name):
    oof=np.zeros(len(X),np.float32)
    gkf=GroupKFold(n_splits=5)
    for k,(tr,va) in enumerate(gkf.split(X,y,groups=groups)):
        m=lgb.LGBMRegressor(**PARAMS)
        m.fit(X[tr],y[tr])
        oof[va]=m.predict(X[va]).astype(np.float32)
        print(f"  [{name}] fold{k} done RMSE={RMSE(y[va],oof[va]):.3f}  ({time.time()-t:.0f}s)", flush=True)
    pooled=RMSE(y,oof)
    line=f"{name}: pooled OOF RMSE = {pooled:.4f}"
    if nbr is not None:
        mask=nbr>=960
        line+=f"  | honest(nbr>=960, n={mask.sum()}) = {RMSE(y[mask],oof[mask]):.4f}"
    print(line, flush=True)
    return oof, pooled

print("\n=== Scheme A: GroupKFold by WELL (current NB) ===", flush=True)
_,pa=run(well,"WELL")
print("\n=== Scheme B: GroupKFold by TYPEWELL-GROUP (field-disjoint) ===", flush=True)
_,pb=run(tw,"TYPEWELL_GROUP")
print(f"\n>>> LEAK (B - A) = {pb-pa:+.4f} ft pooled  (positive = well-grouping was optimistic)", flush=True)
