"""Ablation: comp_stack の特徴サブセットで stack pooled を比較。
import で comp_stack の特徴構築を再利用し、特徴セットを差し替えて GroupKFold OOF を回す。"""
import sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"EXP"/"_nb_analysis"))
import comp_stack as cs

t0=time.time()
wells = cs.list_wells()
hw_cache = {w: cs.load_hw(w) for w in wells}
tree,P,F,W = cs.build_offset_surface(wells, hw_cache)
rows=[]
for k,w in enumerate(wells):
    r=cs.well_features(w, hw_cache[w], cs.load_tw(w), k, tree,P,F,W)
    if r is not None: rows.append(r)
print("feat done", time.time()-t0)

feat_names=list(rows[0]["feat"].keys())
X=np.concatenate([np.column_stack([r["feat"][f] for f in feat_names]) for r in rows])
y=np.concatenate([r["target"] for r in rows])
ytrue=np.concatenate([r["y_true"] for r in rows])
anchor=np.concatenate([r["anchor"] for r in rows])
valid=np.concatenate([r["valid"] for r in rows])
groups=np.concatenate([r["well_k"] for r in rows])
X=X[valid];y=y[valid];ytrue=ytrue[valid];anchor=anchor[valid];groups=groups[valid]
fi={f:i for i,f in enumerate(feat_names)}
def prmse(t,p): d=t-p; return float(np.sqrt(np.mean(d*d)))
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

def stack(cols):
    idx=[fi[c] for c in cols]
    Xs=X[:,idx]
    gkf=GroupKFold(5); oof=np.zeros(len(y))
    for tr,va in gkf.split(Xs,y,groups):
        dtr=lgb.Dataset(Xs[tr],y[tr])
        m=lgb.train(dict(objective="regression",metric="rmse",num_leaves=31,
            min_child_samples=200,learning_rate=0.03,feature_fraction=0.8,
            bagging_fraction=0.8,bagging_freq=1,lambda_l2=5.0,verbose=-1),dtr,500)
        oof[va]=m.predict(Xs[va])
    return prmse(ytrue, anchor+oof)

flatp=prmse(ytrue,anchor)
print(f"flat = {flatp:.4f}")
print(f"bases only (gr,spat,slope deltas)       = {stack(['gr_delta','spat_delta','slope_delta']):.4f}")
print(f"spat_delta only                          = {stack(['spat_delta']):.4f}")
print(f"bases + md_since/frac (local only)       = {stack(['gr_delta','spat_delta','slope_delta','md_since','frac']):.4f}")
print(f"bases + context(slope/known_len/eval_len)= {stack(['gr_delta','spat_delta','slope_delta','slope','known_len','eval_len']):.4f}")
print(f"NO per-well-const (drop known/eval_len,slope,dist) = {stack(['gr_delta','spat_delta','slope_delta','md_since','frac','gr_ma','gr_std','gr_vs_tw']):.4f}")
print("total", time.time()-t0)
