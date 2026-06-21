import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata

W = pd.read_pickle("EXP/exp104/exp104_well.pkl")
print("n wells total:", len(W))

Wi = W[W.frac_extrap < 0.05].copy()
print("Interior wells (frac_extrap<0.05):", len(Wi))

# Analyst repro: per-well mean rmse_fin by knerr_min quartile
Wi["q"] = pd.qcut(Wi.knerr_min, 4, labels=False)
rep = Wi.groupby("q").rmse_fin.mean()
print("[repro] per-well mean rmse_fin by quartile:", rep.round(3).tolist())
sp_rep,_ = spearmanr(Wi.knerr_min, Wi.rmse_fin)
sp_nbR,_ = spearmanr(Wi.nbR, Wi.rmse_fin)
sp_nbd,_ = spearmanr(Wi.nbdist_mean, Wi.rmse_fin)
print("Spearman knerr=%.4f nbR=%.4f nbdist=%.4f"%(sp_rep,sp_nbR,sp_nbd))

# DIFFERENT METHOD: point-pooled RMSE by knerr quartile
P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
wid=P["wid"]; err_fin=P["err_fin"]
w_fe=W.frac_extrap.to_dict(); w_kn=W.knerr_min.to_dict()
fe_pt=np.array([w_fe[w] for w in wid]); kn_pt=np.array([w_kn[w] for w in wid])
m=fe_pt<0.05
ef=err_fin[m]; kn=kn_pt[m]
print("interior points:", m.sum())
edges=np.quantile(kn,[0,.25,.5,.75,1.])
qp=np.clip(np.digitize(kn,edges[1:-1]),0,3)
pooled=[float(np.sqrt(np.mean(ef[qp==i]**2))) for i in range(4)]
print("[point-pooled] RMSE_fin by quartile:", [round(x,3) for x in pooled])
sp_pt,_=spearmanr(kn,np.abs(ef))
print("Spearman(knerr,|err_fin|) point-level: %.4f"%sp_pt)

# per-well MEDIAN
print("[per-well median] by quartile:", Wi.groupby("q").rmse_fin.median().round(3).tolist())

# Confounds
print("--- confounds (interior) ---")
Wi["abs_dip_true"]=Wi.dip_true.abs()
for c in ["mean_h","max_h","p90_h","frac_extrap","md_len","n","nbdist_mean","nbR","abs_dip_true"]:
    s,_=spearmanr(Wi.knerr_min, Wi[c]); print("  knerr vs %-13s %.4f"%(c,s))

def pspear(x,y,z):
    rx,ry,rz=rankdata(x),rankdata(y),rankdata(z)
    bx=rx-np.polyval(np.polyfit(rz,rx,1),rz); by=ry-np.polyval(np.polyfit(rz,ry,1),rz)
    return np.corrcoef(bx,by)[0,1]
print("partial knerr~rmse|mean_h: %.4f"%pspear(Wi.knerr_min.values,Wi.rmse_fin.values,Wi.mean_h.values))
print("partial knerr~rmse|abs_dip:%.4f"%pspear(Wi.knerr_min.values,Wi.rmse_fin.values,Wi.abs_dip_true.values))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, japanize_matplotlib
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
ax[0].bar(np.arange(4)-.2,rep.values,.4,color="steelblue",label="per-well mean")
ax[0].bar(np.arange(4)+.2,pooled,.4,color="orange",label="point-pooled")
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["Q1","Q2","Q3","Q4"])
ax[0].set_title("rmse_fin by knerr_min quartile (内挿井)"); ax[0].legend(); ax[0].set_ylabel("RMSE_fin")
ax[1].scatter(Wi.knerr_min,Wi.rmse_fin,s=8,alpha=.4)
ax[1].set_xlabel("knerr_min"); ax[1].set_ylabel("rmse_fin"); ax[1].set_title("Spearman=%.3f"%sp_rep)
plt.tight_layout(); plt.savefig("EXP/exp104/chk_knerr.png",dpi=110); print("saved fig")
