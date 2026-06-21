import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy import stats

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
W = pd.read_pickle("EXP/exp104/exp104_well.pkl")

wid = P["wid"]
md = P["md_from_ps"].astype(float)
h = P["h"].astype(float)
err_fin = P["err_fin"].astype(float)

# group point indices per well
order = np.argsort(wid, kind="stable")
wid_s = wid[order]
md_s = md[order]; h_s = h[order]; ef_s = err_fin[order]
# boundaries
uniq, start = np.unique(wid_s, return_index=True)
end = np.append(start[1:], len(wid_s))

def breakaway(mdw, efw):
    # sort by md
    o = np.argsort(mdw)
    m = mdw[o]; e = np.abs(efw[o])
    first100 = e[m < (m.min()+100)]
    base = first100.mean() if len(first100) else e[:min(100,len(e))].mean()
    thr = max(5.0, 1.5*base)
    # rolling 75ft window mean of |err|, centered on each point's [md, md+75]
    # use forward window of 75ft as "rolling-75ft mean" anchored at point
    bk = -1.0
    for i in range(len(m)):
        lo = m[i]; hi = lo+75.0
        win = e[(m>=lo)&(m<hi)]
        if len(win) and win.mean() > thr:
            bk = m[i]; break
    return bk

bk_list = []; cross_list = []; wids = []
for u, s, en in zip(uniq, start, end):
    mdw = md_s[s:en]; efw = ef_s[s:en]; hw = h_s[s:en]
    bk = breakaway(mdw, efw)
    # md_cross0 from point data: first md where h>0
    o = np.argsort(mdw)
    mm = mdw[o]; hh = hw[o]
    pos = np.where(hh>0)[0]
    cross = mm[pos[0]] if len(pos) else -1.0
    bk_list.append(bk); cross_list.append(cross); wids.append(u)

D = pd.DataFrame({"wid":wids, "breakaway_md":bk_list, "md_cross0_pt":cross_list}).set_index("wid")
D = D.join(W[["md_cross0","frac_extrap","knerr_min","max_h","mean_h","rmse_fin","rmse_flat"]])

# compare my md_cross0 to well file's
both_cross = D[(D.md_cross0_pt>0)&(D.md_cross0>0)]
print("md_cross0 pt vs well file: max abs diff =",
      (both_cross.md_cross0_pt-both_cross.md_cross0).abs().max(),
      " n=",len(both_cross))

# restrict: both >0
sub = D[(D.breakaway_md>0)&(D.md_cross0>0)].copy()
sub["diff"] = sub["breakaway_md"] - sub["md_cross0"]
print("\n=== CLAIM CHECK (both breakaway>0 and md_cross0>0), n =", len(sub),"===")
r,p = stats.pearsonr(sub.md_cross0, sub.breakaway_md)
print(f"corr(md_cross0, breakaway_md) = {r:.4f}  (p={p:.2e})")
print(f"median(breakaway - hullexit)   = {sub['diff'].median():.1f} ft")
print(f"mean   (breakaway - hullexit)   = {sub['diff'].mean():.1f} ft")
print(f"%% break BEFORE exiting hull (diff<0) = {100*(sub['diff']<0).mean():.1f}%")
print(f"%% coincident within 200ft (|diff|<=200) = {100*(sub['diff'].abs()<=200).mean():.1f}%")

# frac_extrap flat across breakaway bands?
print("\nfrac_extrap across breakaway_md bands (all wells with breakaway>0):")
allbk = D[D.breakaway_md>0].copy()
allbk["band"] = pd.cut(allbk.breakaway_md, [0,500,1000,2000,4000,1e6])
print(allbk.groupby("band", observed=True)["frac_extrap"].agg(["mean","median","count"]))

# CONFOUND: is breakaway just tracking interior-error magnitude / knerr, not hull?
# Partial corr of (md_cross0, breakaway) controlling for knerr_min and rmse_flat (difficulty)
def pcorr(a,b,c):
    a=np.asarray(a);b=np.asarray(b);c=np.asarray(c)
    ra=a-np.polyval(np.polyfit(c,a,1),c)
    rb=b-np.polyval(np.polyfit(c,b,1),c)
    return stats.pearsonr(ra,rb)[0]
s2 = sub.dropna(subset=["knerr_min","rmse_flat"])
print("\n=== CONFOUND control ===")
print(f"raw corr (n={len(s2)})                 = {stats.pearsonr(s2.md_cross0,s2.breakaway_md)[0]:.4f}")
print(f"partial corr | knerr_min             = {pcorr(s2.md_cross0,s2.breakaway_md,s2.knerr_min):.4f}")
print(f"partial corr | rmse_flat (difficulty)= {pcorr(s2.md_cross0,s2.breakaway_md,s2.rmse_flat):.4f}")

# Key confound: breakaway depends on threshold = 1.5*first100. Low-knerr wells have tiny first100 -> low thr -> early breakaway regardless of hull.
print("\nthreshold base (first100 |err|) corr with breakaway_md:")
allbk2 = D[D.breakaway_md>0].dropna()
print(f"  corr(knerr_min, breakaway_md) = {stats.pearsonr(allbk2.knerr_min,allbk2.breakaway_md)[0]:.4f}")

# Is the "-2760 median" robust? Note many wells never exit hull (md_cross0=-1) and are EXCLUDED.
print("\n# wells: breakaway>0 =",(D.breakaway_md>0).sum(),
      " md_cross0>0 =",(D.md_cross0>0).sum(),
      " both>0 =",len(sub),
      " breakaway>0 but never exits hull (cross=-1) =",((D.breakaway_md>0)&(D.md_cross0<=0)).sum())

# figure
fig,ax=plt.subplots(1,2,figsize=(11,4.5))
ax[0].scatter(sub.md_cross0, sub.breakaway_md, s=6, alpha=.3)
lim=[0,sub[["md_cross0","breakaway_md"]].max().max()]
ax[0].plot(lim,lim,"r--",lw=1,label="y=x (coincident)")
ax[0].set_xlabel("md_cross0 (hull exit, ft)"); ax[0].set_ylabel("breakaway_md (ft)")
ax[0].set_title(f"corr={r:.3f}  median diff={sub['diff'].median():.0f}ft"); ax[0].legend()
ax[1].hist(sub["diff"], bins=60, color="steelblue")
ax[1].axvline(0,color="k"); ax[1].axvline(sub["diff"].median(),color="r",ls="--",label="median")
ax[1].set_xlabel("breakaway - hullexit (ft)"); ax[1].set_title(f"{100*(sub['diff']<0).mean():.0f}% break before hull exit"); ax[1].legend()
plt.tight_layout(); plt.savefig("EXP/exp104/verify_breakaway.png", dpi=110)
print("\nsaved fig")
