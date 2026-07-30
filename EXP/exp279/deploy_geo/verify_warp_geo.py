#!/usr/bin/env python3
import sys, time
from pathlib import Path
import numpy as np, torch, joblib
sys.path.insert(0,'EXP/exp204'); sys.path.insert(0,'EXP/exp270'); sys.path.insert(0,'EXP/exp242')
from warp_model import WARP_U2Net
from train_warp import compute_norm, predict_well, DEVICE
from foldmap_geo import fold_of
from correlate import load_arms, rmse as crmse
HERE=Path('EXP/exp279/deploy_geo/warp_geo')
print(f"DEVICE={DEVICE} bundle load...",flush=True)
bundle=torch.load(HERE/"warp_raw_bundle.pt",map_location='cpu',weights_only=False)
wells=joblib.load('EXP/exp204/gr_features_cache.pkl'); fo=fold_of()
wid2well={w["wid"]:w for w in wells}
models={}
for f in range(5):
    m=WARP_U2Net(in_ch=15,use_typewell=True).to(DEVICE); m.load_state_dict(bundle[f]["state"]); m.eval()
    models[f]=(m,{k:bundle[f][k] for k in ("fmean","fstd","tmean","tstd")})
ck={}
for f in range(5):
    z=np.load(f'EXP/exp271/_ckpt_fold{f}_geo.npz',allow_pickle=True)
    for wid,pr in zip(z['wid'].astype(str),z['pred_raw']): ck[wid]=np.asarray(pr,np.float64)
cw,cy,_=load_arms()
u,idx,cnt=np.unique(cw,return_index=True,return_counts=True); o=np.argsort(idx); u=u[o]; cnt=cnt[o]
oof=np.empty(len(cy)); p=0; maxd=0.0; t0=time.time()
for i,(w,n) in enumerate(zip(u,cnt)):
    f=fo[w]; mdl,norm=models[f]
    pred=np.asarray(predict_well(mdl,wid2well[w],norm,DEVICE),np.float64)
    oof[p:p+n]=pred
    if w in ck: maxd=max(maxd,float(np.abs(pred-ck[w]).max()))
    p+=n
    if (i+1)%150==0: print(f"  {i+1}/773 ({time.time()-t0:.0f}s)",flush=True)
anc=np.load('EXP/exp276/artifacts/anchors/warp_oof.npy').astype(np.float64)
np.save(HERE/"oof_check.npy",oof)
print(f"[検証] held-out vs exp271 pred_raw 最大|Δ|={maxd:.3e}",flush=True)
print(f"[検証] geo WARP standalone={crmse(oof,cy):.4f} anchor={crmse(anc,cy):.4f} |Δ|={abs(crmse(oof,cy)-crmse(anc,cy)):.4f}",flush=True)
print(f"[検証] anchor 点ごと最大|Δ|={float(np.abs(oof-anc).max()):.3e}  DONE",flush=True)
