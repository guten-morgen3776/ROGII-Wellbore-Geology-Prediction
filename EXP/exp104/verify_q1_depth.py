import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
h = P["h"]; ef = P["err_fin"]; er = P["err_raw"]; wid = P["wid"]
intr = h < 0
hi = h[intr]; efi = ef[intr]; wi = wid[intr]
ae = np.abs(efi)
print(f"n_interior={intr.sum():,}  ({100*intr.mean():.1f}% of {len(h):,})")

# ============================================================
# METHOD A (reproduce analyst, point-pooled, exact bands) -- sanity baseline
print("\n=== A: point-pooled MAE (analyst's exact bands) ===")
bands = [(-100,0),(-200,-100),(-500,-200),(-1000,-500),(-1e18,-1000)]
labs  = ["(-100:0]","(-200:-100]","(-500:-200]","(-1000:-500]","<-1000"]
for (lo,hb),lab in zip(bands,labs):
    m=(hi>lo)&(hi<=hb)
    if m.sum()==0: continue
    print(f"{lab:>14} n={m.sum():>9,}  MAE={ae[m].mean():7.3f}  p99={np.percentile(ae[m],99):6.2f}  median={np.median(ae[m]):.3f}")

# ============================================================
# METHOD B: PER-WELL-WEIGHTED MAE within each band (different aggregation).
# For each well compute its band MAE, then average across wells equally.
print("\n=== B: PER-WELL-WEIGHTED MAE within bands (equal weight per well, min 10 pts/well/band) ===")
dfB = pd.DataFrame({"wid":wi,"h":hi,"ae":ae})
band_idx = np.full(len(hi), -1)
for i,(lo,hb) in enumerate(bands):
    band_idx[(hi>lo)&(hi<=hb)] = i
dfB["band"]=band_idx
for i,lab in enumerate(labs):
    sub=dfB[dfB.band==i]
    pw=sub.groupby("wid")["ae"].agg(["mean","size"])
    pw=pw[pw["size"]>=10]
    print(f"{lab:>14} n_wells={len(pw):>4}  well-avg MAE={pw['mean'].mean():7.3f}  median-of-well-MAE={pw['mean'].median():7.3f}  p90={pw['mean'].quantile(.9):.2f}")

# ============================================================
# METHOD C: DIFFERENT BINNING -- 6 equal-count quantile bins of depth |h|.
# This removes the analyst's arbitrary fixed cutpoints. If accuracy is flat
# vs depth, MAE across equal-count depth-quantiles should be ~constant
# EXCEPT possibly the shallowest (boundary) bin.
print("\n=== C: equal-count depth quantile bins (point-pooled) ===")
depth = -hi  # positive depth into interior
qs = np.quantile(depth, np.linspace(0,1,7))
binc = np.digitize(depth, qs[1:-1])
for b in range(6):
    m = binc==b
    lo,hh = depth[m].min(), depth[m].max()
    print(f"depth[{lo:7.1f},{hh:7.1f}] n={m.sum():>9,}  MAE={ae[m].mean():7.3f}  p99={np.percentile(ae[m],99):6.2f}")

# ============================================================
# METHOD D: monotonicity / trend test. Spearman corr of |err| vs depth,
# and regression slope of band-MAE vs band-center-depth.
print("\n=== D: trend tests ===")
# subsample for spearman (point-pooled, full is huge but fine)
from scipy.stats import spearmanr
rho,_ = spearmanr(depth, ae)
print(f"Spearman rho(|err_fin|, depth) over ALL interior pts = {rho:+.4f}")
# boundary vs deep direct test
shallow = ae[depth<=100]
deep    = ae[depth>1000]
print(f"boundary(depth<=100ft) MAE={shallow.mean():.3f} n={len(shallow):,}")
print(f"deep    (depth>1000ft) MAE={deep.mean():.3f} n={len(deep):,}")
print(f"=> deep MAE / boundary MAE = {deep.mean()/shallow.mean():.3f}  (>1 means deep WORSE; ~<1 means deep not worse)")
# best band
best = min(range(len(labs)), key=lambda i:ae[band_idx==i].mean() if (band_idx==i).any() else 9e9)
print(f"best band (lowest pooled MAE) = {labs[best]}  MAE={ae[band_idx==best].mean():.3f}")

# p99 spread across analyst bands
p99s=[np.percentile(ae[band_idx==i],99) for i in range(len(labs)) if (band_idx==i).any()]
print(f"p99 across bands: min={min(p99s):.2f} max={max(p99s):.2f} range={max(p99s)-min(p99s):.2f}")

# ============================================================
# FIGURE
fig,ax=plt.subplots(1,2,figsize=(13,5))
# A bands pooled vs per-well
xs=np.arange(len(labs))
pooled=[ae[band_idx==i].mean() for i in range(len(labs))]
perwell=[]
for i in range(len(labs)):
    sub=dfB[dfB.band==i]; pw=sub.groupby("wid")["ae"].agg(["mean","size"]); pw=pw[pw["size"]>=10]
    perwell.append(pw["mean"].mean())
ax[0].plot(xs,pooled,"o-",label="点プール MAE (analyst)")
ax[0].plot(xs,perwell,"s--",label="井別平均 MAE (検証)")
ax[0].set_xticks(xs); ax[0].set_xticklabels(labs,rotation=25,fontsize=8)
ax[0].set_title("内挿: 深さ帯別 MAE (集計法2種)"); ax[0].set_ylabel("MAE ft"); ax[0].legend(); ax[0].set_ylim(0,None)
# C quantile bins
cx=[(qs[b]+qs[b+1])/2 for b in range(6)]
cy=[ae[binc==b].mean() for b in range(6)]
ax[1].plot(cx,cy,"o-",color="C2")
ax[1].set_title("内挿: 等数深さ分位ビンの MAE"); ax[1].set_xlabel("内挿深さ |h| ft"); ax[1].set_ylabel("MAE ft"); ax[1].set_ylim(0,None)
plt.tight_layout(); plt.savefig("EXP/exp104/verify_q1_depth.png",dpi=110)
print("\nsaved figure -> EXP/exp104/verify_q1_depth.png")
