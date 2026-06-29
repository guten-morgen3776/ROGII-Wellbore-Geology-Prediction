"""exp154 — 第一原理: 問題=表面の経路積分外挿。ボトルネックの構造を特徴づけ図化。"""
import numpy as np, pandas as pd, sys, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
try: import japanize_matplotlib
except Exception: pass
sys.path.insert(0,"EXP/exp152"); import harness as H
D=H.load(); t=D["target"]; well=D["well"]; mds=D["md_since"]; stack=D["proj_aug"]
df=pd.DataFrame({"w":well,"t":t,"m":mds}); R=lambda p:float(np.sqrt(np.mean((p-t)**2)))

fig,ax=plt.subplots(1,3,figsize=(17,5))
# (1) irreducible accumulation vs PS distance
bins=[0,500,1000,2000,4000,8000]; cen=[]; rms=[]
res=t-stack
for lo,hi in zip(bins[:-1],bins[1:]):
    m=(mds>=lo)&(mds<hi); cen.append((lo+hi)/2); rms.append(np.sqrt(np.mean(res[m]**2)))
ax[0].plot(cen,rms,"o-",lw=2,color="#d62728")
ax[0].set_xlabel("PS点からの距離 (ft)"); ax[0].set_ylabel("既存最良法の残差RMS (ft)")
ax[0].set_title("① 誤差は経路積分=PS距離で累積\n(in-situ補正が無く減らせない)")
ax[0].grid(alpha=0.3)
for x,y in zip(cen,rms): ax[0].annotate(f"{y:.1f}",(x,y),textcoords="offset points",xytext=(0,8),fontsize=8)

# (2) oracle floor ladder
labels=["persist","exp116\nディップ式","deployed\nstack","oracle\nlevel+dip","perfect"]
vals=[15.91,12.15,R(stack),6.70,0]
col=["#999","#2ca02c","#1f77b4","#ff7f0e","#333"]
ax[1].bar(range(5),vals,color=col)
ax[1].set_xticks(range(5)); ax[1].set_xticklabels(labels,fontsize=9)
for i,v in enumerate(vals): ax[1].text(i,v+0.2,f"{v:.2f}",ha="center",fontsize=9)
ax[1].axhline(6.70,ls="--",color="#ff7f0e",alpha=0.6)
ax[1].axhspan(0,6.70,color="#ff7f0e",alpha=0.05)
ax[1].set_ylabel("honest CV (ft)")
ax[1].set_title("② 我々は oracle床(6.70)の上1.5ft\n上位5.6は床より下=要in-situ情報(無い)")

# (3) momentum decay
wins=["0-300","300-600","600-1.2k","1.2-2.4k"]; corrs=[0.411,0.007,-0.017,-0.024]
ax[2].bar(range(4),corrs,color="#9467bd")
ax[2].set_xticks(range(4)); ax[2].set_xticklabels(wins,fontsize=9)
ax[2].axhline(0,color="k",lw=0.8)
ax[2].set_xlabel("eval ゾーンの距離窓 (ft)"); ax[2].set_ylabel("corr(自坑井直近ディップ, eval実ディップ)")
ax[2].set_title("③ 表面の運動量(H=0.9)は300ftで消滅\n→ ディップ外挿は近傍のみ・遠方は無力")
ax[2].grid(alpha=0.3,axis="y")
plt.tight_layout(); plt.savefig("EXP/exp154/exp154_structure.png",dpi=120,bbox_inches="tight")
print("saved EXP/exp154/exp154_structure.png")
print(f"far-field(>2000ft) SSE share: {((mds>=2000)*(res**2)).sum()/(res**2).sum():.0%}")
