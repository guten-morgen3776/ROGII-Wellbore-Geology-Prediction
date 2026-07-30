#!/usr/bin/env python3
"""exp271 の geo raw 重み + 再計算 norm から deploy 形式の warp_raw_bundle(geo)を組む。
検証: 各 fold の held-out 予測が exp271 保存の pred_raw と一致するか / standalone が anchor 11.0542 か。"""
import sys, glob
from pathlib import Path
import numpy as np, torch, joblib
sys.path.insert(0,'EXP/exp204'); sys.path.insert(0,'EXP/exp270'); sys.path.insert(0,'EXP/exp242')
from warp_model import WARP_U2Net
from train_warp import compute_norm, predict_well, DEVICE
from foldmap_geo import fold_of
from correlate import load_arms, rmse as crmse

HERE=Path('EXP/exp279/deploy_geo/warp_geo'); HERE.mkdir(parents=True,exist_ok=True)
wells=joblib.load('EXP/exp204/gr_features_cache.pkl')
fo=fold_of()
print(f"wells={len(wells)} DEVICE={DEVICE}",flush=True)

# fold ごと norm 再計算 + geo raw 重みで bundle
bundle={}
norms={}
for f in range(5):
    tr=[w for w in wells if fo[w["wid"]]!=f]
    norm=compute_norm(tr); norms[f]=norm
    state=torch.load(f'EXP/exp271/warp_raw_fold{f}_geo.pt',map_location='cpu',weights_only=False)
    bundle[f]={"state":state,"fmean":norm["fmean"],"fstd":norm["fstd"],
               "tmean":norm["tmean"],"tstd":norm["tstd"]}
torch.save(bundle, HERE/"warp_raw_bundle.pt")
print(f"saved {HERE}/warp_raw_bundle.pt (5 fold)",flush=True)

# 検証1: held-out 予測が exp271 pred_raw と一致するか
maxd=0.0
models={f: WARP_U2Net(in_ch=15,use_typewell=True).to(DEVICE) for f in range(5)}
for f in range(5): models[f].load_state_dict(bundle[f]["state"]); models[f].eval()
ck={}
for f in range(5):
    z=np.load(f'EXP/exp271/_ckpt_fold{f}_geo.npz',allow_pickle=True)
    for wid,pr in zip(z['wid'].astype(str), z['pred_raw']): ck[wid]=np.asarray(pr,np.float64)
# canonical で OOF 構築
cw,cy,_=load_arms()
oof=np.empty(len(cy)); pos=0
wid2well={w["wid"]:w for w in wells}
# canonical well 順・行ブロック
import pandas as pd
uw=pd.Index(cw).unique() if False else None
# well ブロック境界
order=[]; seen=set()
for w in cw:
    if w not in seen: seen.add(w); order.append(w)
start=0; lens={}
import numpy as _np
# 各 well の行数
u,idx,cnt=_np.unique(cw,return_index=True,return_counts=True)
o=_np.argsort(idx); u=u[o]; cnt=cnt[o]
p=0
for w,n in zip(u,cnt):
    f=fo[w]; wobj=wid2well[w]
    pred=predict_well(models[f], wobj, norms[f], DEVICE)  # held-out fold model
    pred=_np.asarray(pred,_np.float64)
    assert len(pred)==n, f"{w}: {len(pred)} vs {n}"
    oof[p:p+n]=pred
    if w in ck: maxd=max(maxd, float(_np.abs(pred-ck[w]).max()))
    p+=n
std=crmse(oof,cy)
anc=_np.load('EXP/exp276/artifacts/anchors/warp_oof.npy').astype(_np.float64)
_np.save(HERE/"oof_check.npy",oof)
print(f"\n[検証] held-out 予測 vs exp271 pred_raw 最大|Δ|={maxd:.3e}",flush=True)
print(f"[検証] geo WARP standalone={std:.4f} (anchor {crmse(anc,cy):.4f} / 11.0542)  |Δ|={abs(std-crmse(anc,cy)):.4f}",flush=True)
print(f"[検証] anchor と点ごと 最大|Δ|={float(_np.abs(oof-anc).max()):.3e}",flush=True)
