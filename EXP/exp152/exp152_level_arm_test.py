"""
exp152 — DIRECT TEST of the proposed highest-EV new arm: a GROUP-DATUM / LEVEL-OFFSET regressor.
The current blend residual is 60% per-well level offset (RMSE 6.19). A new arm that predicts that
level offset from LEAK-FREE per-well features would be maximally orthogonal (different component).

We predict the current blend's per-well between-residual (signed level error of the blend) from the
exp105 leak-free well features, using honest GROUP-KFold (no group leak). Then apply the correction
and measure pooled RMSE. This empirically bounds the realistic level-arm EV (exp105 said OOS R^2~0.16).

Honest: target = per-well mean of (blend - true). We learn this with HGB, group-CV, and we must NOT
use any feature derived from the target/blend (all exp105 feats are leak-free build-side).
"""
import numpy as np, pandas as pd, sys
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0,"/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
D=H.load(); t=D["target"]; well=D["well"]; group=D["group"]

def best_convex2(a,b,t):
    d=a-b;w=np.dot(t-b,d)/np.dot(d,d);w=min(max(w,0),1);return w*a+(1-w)*b,w
cur,_=best_convex2(D["proj_aug"],D["u2net_ks"],t)

# per-well between-residual of the blend = signed level error (what a level-arm tries to predict)
dfp=pd.DataFrame({"w":well,"g":group,"res":cur-t})
perw=dfp.groupby("w").agg(g=("g","first"),lvl=("res","mean"),n=("res","size")).reset_index()
print(f"per-well level error of blend: std={perw['lvl'].std():.3f} ft (this is the 6.19 between-RMSE source)")

feat=pd.read_csv(f"{ROOT}/EXP/exp105/exp105_well.csv")
# leak-free features only (exclude any rmse_/err_/level_/drift_/scatter_/frac that depend on truth)
LEAK=[c for c in feat.columns if c.startswith(("rmse_","err_","level_","drift_","scatter_")) or c in
      ("anchor_tvt",)]  # anchor_tvt is known(=last_known), keep it actually it's leak-free build-side -> keep
LEAK=[c for c in feat.columns if c.startswith(("rmse_","err_")) or c in ("level_frac","drift_frac","scatter_frac","err_lin_r2")]
feat_cols=[c for c in feat.columns if c not in (["wid","tw_group"]+LEAK)]
print(f"using {len(feat_cols)} leak-free features (dropped {len(LEAK)} truth-derived)")
m=perw.merge(feat[["wid"]+feat_cols],left_on="w",right_on="wid")
X=m[feat_cols].values.astype(float); y=m["lvl"].values; g=m["g"].values

# group-KFold honest OOF prediction of the level error
def well_folds(g,K=5,seed=0):
    uniq=pd.unique(g);rng=np.random.RandomState(seed);rng.shuffle(uniq)
    fo={v:(i%K) for i,v in enumerate(uniq)};return np.array([fo[v] for v in g])
folds=well_folds(g,5,0)
oof=np.zeros_like(y)
for k in range(5):
    tr=folds!=k;te=folds==k
    mdl=HistGradientBoostingRegressor(max_depth=3,learning_rate=0.05,max_iter=300,
                                      l2_regularization=1.0,min_samples_leaf=30,random_state=0)
    mdl.fit(X[tr],y[tr]);oof[te]=mdl.predict(X[te])
# OOS R^2 of level prediction
ss_res=np.sum((y-oof)**2);ss_tot=np.sum((y-y.mean())**2)
r2=1-ss_res/ss_tot
print(f"\nleak-free OOS level-prediction R^2 = {r2:.3f}  (exp105 reported ~0.16)")
print(f"  corr(pred,true level) = {np.corrcoef(oof,y)[0,1]:.3f}")

# apply correction: subtract predicted level (shrunk by R^2-optimal factor to avoid noise injection)
# optimal shrink for an unbiased noisy predictor ~ R^2... we test a small shrink sweep honestly.
lvl_map=dict(zip(m["w"].values,oof))
corr_arr=np.array([lvl_map[w] for w in well])
print("\napply level correction (blend - alpha*pred_level), pooled RMSE:")
base=H.rmse(cur,t)
print(f"  alpha=0.0 (base): {base:.4f}")
best=(0,base)
for a in [0.1,0.2,0.3,0.4,0.5,0.7,1.0]:
    rr=H.rmse(cur - a*corr_arr, t)
    if rr<best[1]: best=(a,rr)
    print(f"  alpha={a:.1f}: {rr:.4f} (Δ {rr-base:+.4f})")

# diffuse screen at best alpha
a,rr=best
corrected=cur - a*corr_arr
print(f"\nbest alpha={a}, RMSE={rr:.4f}")
sc=H.diffuse_screen(corrected, cur, t, well)
print("diffuse_screen:",{k:round(v,4) if isinstance(v,float) else v for k,v in sc.items()})
