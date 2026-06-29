import numpy as np, pandas as pd, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
try: import japanize_matplotlib
except Exception: pass
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0,os.path.join(ROOT,"EXP/exp152")); import harness as H
z=np.load(os.path.join(ROOT,"EXP/exp153/terms.npz"),allow_pickle=True)
target=z["target"].astype(np.float64); well=z["well"]
dz=z["dz"]; md_since=z["md_since"]; bp=z["bp"]; bo=z["bo"]
hgb=z["hgb_top50"]; stack=z["proj_aug"]

fig,ax=plt.subplots(1,2,figsize=(13,5))
# panel 1: approximation ladder
names=["persistence","exp116\nc(b·dN−dz)","+likpf+idw\nlevel","HGB","stack\n(heavy)","ORACLE\nown-dip","ORACLE\n+true level"]
cvs=[15.91,12.17,11.94,10.41,8.15,7.36,8.34]
colors=["#888","#1f77b4","#2ca02c","#ff7f0e","#d62728","#9467bd","#9467bd"]
ax[0].bar(range(len(cvs)),cvs,color=colors)
for i,v in enumerate(cvs): ax[0].text(i,v+0.15,f"{v:.2f}",ha="center",fontsize=9)
ax[0].set_xticks(range(len(names))); ax[0].set_xticklabels(names,fontsize=8)
ax[0].set_ylabel("honest 773 pooled RMSE (ft)")
ax[0].set_title("Approximation ladder: clean formula vs heavy models")
ax[0].axhline(8.15,ls="--",c="#d62728",alpha=0.5)

# panel 2: level vs within decomposition
labels=["formula\n11.94","HGB\n10.41","stack\n8.15"]
def decomp(pred):
    r=pred-target; df=pd.DataFrame({"w":well,"r":r}); mu=df.groupby("w")["r"].transform("mean").values
    return np.sqrt(np.mean(mu**2)), np.sqrt(np.mean((r-mu)**2))
# formula best
folds=H.well_folds(well,z["group"],5,0)
import numpy.linalg as LA
# rebuild best formula pred quickly (reuse 11.94 components is overkill; use exp116+approx)
lev=np.array([decomp(p) for p in []])  # placeholder
preds={"formula":None}
# just use exp116 1-coef + computed in best script values
A=(bp*md_since-dz)[:,None]; pred=np.zeros_like(target)
for k in range(5):
    tr=folds!=k; te=folds==k; w,*_=LA.lstsq(A[tr],target[tr],rcond=None); pred[te]=A[te]@w
fl,fw=decomp(pred); hl,hw=decomp(hgb); sl,sw=decomp(stack)
x=np.arange(3)
ax[1].bar(x-0.2,[fl,hl,sl],0.4,label="level offset",color="#c44")
ax[1].bar(x+0.2,[fw,hw,sw],0.4,label="within (dip/scatter)",color="#48c")
ax[1].set_xticks(x); ax[1].set_xticklabels(["exp116","HGB","stack"])
ax[1].set_ylabel("RMSE component (ft)"); ax[1].legend()
ax[1].set_title("The formula gap is LEVEL OFFSET (irreducible, corr~0.16)")
for i,(l,w) in enumerate([(fl,fw),(hl,hw),(sl,sw)]):
    ax[1].text(i-0.2,l+0.1,f"{l:.1f}",ha="center",fontsize=8)
    ax[1].text(i+0.2,w+0.1,f"{w:.1f}",ha="center",fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(ROOT,"EXP/exp153/exp153_formula_gap.png"),dpi=120)
print("saved exp153_formula_gap.png")
