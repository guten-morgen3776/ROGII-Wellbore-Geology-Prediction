"""exp048 最終機序図: exp029本体framework固定、cloud の ANCC(整列) vs ANCC+b_f(=v,非整列) のみ切替。
   純データム効果を近傍 typewell データム段差バケットで可視化。"""
import importlib.util, glob, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
s=importlib.util.spec_from_file_location("e29",f"{ROOT}/EXP/exp029/exp029_offset_uk_k4.py")
E=importlib.util.module_from_spec(s); s.loader.exec_module(E)
files=sorted(glob.glob(f"{ROOT}/input/train/*__horizontal_well.csv"))

E.FORMS=["ANCC"]
ref,cloud,clouds=E.build_reference(files)
vgm=E.fit_global_variograms(ref,clouds,verbose=False)
bf={}
for f in files:
    w=os.path.basename(f).split("__")[0]
    df=pd.read_csv(f,usecols=["Z","ANCC","TVT"]); bf[w]=np.nanmedian(df.TVT.values+df.Z.values-df.ANCC.values)
bf_pt=np.array([bf[w] for w in cloud["W"]],float)
cloud_v=dict(cloud); cloud_v["ANCC"]=cloud["ANCC"]+bf_pt
mx=ref.mx.values;my=ref.my.values;idx=ref.index.values

rows=[]
for f in files:
    w=os.path.basename(f).split("__")[0]
    df=pd.read_csv(f).dropna(subset=["TVT","Z","X","Y"])
    oa=E.predict_well(df,w,ref,cloud,vgm); ov=E.predict_well(df,w,ref,cloud_v,vgm)
    if oa is None or ov is None: continue
    pa,_,kn=oa; pv,_,_=ov; ev=~kn; tv=df.TVT.values
    tx,ty=df.X.median(),df.Y.median(); o=np.argsort(np.hypot(mx-tx,my-ty))
    nbw=[idx[j] for j in o if idx[j]!=w][:E.K]
    bv=np.array([bf[n] for n in nbw],float); bv=bv[np.isfinite(bv)]
    br=(bv.max()-bv.min()) if len(bv)>=2 else 0.0
    rows.append((w,E.rmse(pa[ev],tv[ev]),E.rmse(pv[ev],tv[ev]),br))
D=pd.DataFrame(rows,columns=["w","aligned","direct","brange"]); D["deg"]=D.direct-D.aligned
D.to_csv(f"{ROOT}/EXP/exp048/perwell_clean.csv",index=False)

pooled={"exp029\n6地層form_f\n(現状)":10.6414,"単一form_ANCC\n整列あり":10.9428,
        "直接 v=TVT+Z\n整列なし\n(同framework)":11.8209,
        "exp048\n直接v\n(提案・素朴実装)":14.0719,"flat":15.9099}
fig,ax=plt.subplots(1,2,figsize=(13.5,5.4))
names=list(pooled);vals=[pooled[k] for k in names]
cols=["#2a7","#6c8","#e87","#c33","#999"]
b=ax[0].bar(names,vals,color=cols); ax[0].set_ylim(9,16.6)
ax[0].set_ylabel("全773 honest CV pooled RMSE (ft)")
ax[0].axhline(10.6414,color="#2a7",ls="--",lw=1)
for r,v in zip(b,vals): ax[0].text(r.get_x()+r.get_width()/2,v+0.1,f"{v:.2f}",ha="center",fontsize=9.5)
ax[0].set_title("(A) 提案(直接v)=14.07 は現状10.64 から +3.43ft 悪化\n純データム効果だけでも +0.88ft",fontsize=11.5)
ax[0].tick_params(axis='x',labelsize=8.3)

buckets=[(-1,1),(1,50),(50,200),(200,1e9)]; labs=["<1ft\n(近傍同一\ntypewell)","1–50ft","50–200ft",">200ft"]
meds=[];ns=[]
for lo,hi in buckets:
    sub=D[(D.brange>lo)&(D.brange<=hi)]; meds.append(sub.deg.median()); ns.append(len(sub))
bb=ax[1].bar(labs,meds,color=["#2a7","#fb3","#e87","#c33"]); ax[1].axhline(0,color="k",lw=.8)
ax[1].set_ylabel("井別 RMSE 劣化 (直接v − 整列form) 中央値 (ft)")
ax[1].set_xlabel("対象井の K=4 近傍の b_f(typewell データム)範囲")
ax[1].set_title("(B) 純データム効果: 同一データムの69%井で≈0\n→ 段差>200ftの井で単調に害",fontsize=11.5)
for r,v,n in zip(bb,meds,ns): ax[1].text(r.get_x()+r.get_width()/2,v+(0.02 if v>=0 else -0.05),f"{v:+.3f}\n(n={n})",ha="center",fontsize=9)
plt.suptitle("exp048 検証結論: TVT+Z 直接補間は『b_f データム整列』を捨てる → NO-GO (feasibleだが効果は負)",fontsize=12.5)
plt.tight_layout(rect=[0,0,1,0.95]); plt.savefig(f"{ROOT}/EXP/exp048/exp048_mechanism.png",dpi=130)
print("saved. per-well deg by bucket:")
print(D.groupby(pd.cut(D.brange,[-1,1,50,200,1e9])).deg.agg(["median","mean","count"]))
print("share neighbor b_f range <1ft (direct==aligned): %.1f%%"%(100*np.mean(D.brange<1)))
