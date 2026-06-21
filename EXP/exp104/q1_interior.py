import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
h = P["h"]; ef = P["err_fin"]; er = P["err_raw"]; eflat = P["err_flat"]
dr_true = P["drift_true"]; dr_fin = P["drift_fin"]; md = P["md_from_ps"]
W = pd.read_pickle("EXP/exp104/exp104_well.pkl")

def rmse(x): return float(np.sqrt(np.mean(x**2)))
def pct(x, q): return float(np.percentile(np.abs(x), q))

# ---- restrict to INTERIOR points ----
intr = h < 0
print(f"=== INTERIOR (h<0) points ===")
print(f"n_interior={intr.sum():,} of {len(h):,} ({100*intr.mean():.1f}%)")
afi = np.abs(ef[intr]); ari = np.abs(er[intr]); afl = np.abs(eflat[intr])

# ===== Q1: distribution =====
print("\n--- Q1: |err| distribution over interior points ---")
for name, a in [("err_fin", afi), ("err_raw", ari), ("err_flat", afl)]:
    print(f"{name}: mean={a.mean():.3f} median={np.median(a):.3f} "
          f"p90={np.percentile(a,90):.3f} p95={np.percentile(a,95):.3f} p99={np.percentile(a,99):.3f} "
          f"max={a.max():.2f}")
print(f"RMSE_fin(interior)={rmse(ef[intr]):.3f}  RMSE_raw={rmse(er[intr]):.3f}  RMSE_flat={rmse(eflat[intr]):.3f}")
for thr in (5,10,15):
    print(f"frac |err_fin|>{thr}ft = {(afi>thr).mean()*100:.2f}%   |err_raw|>{thr} = {(ari>thr).mean()*100:.2f}%   |err_flat|>{thr} = {(afl>thr).mean()*100:.2f}%")

# ===== Q2: depth stratification =====
print("\n--- Q2: interior accuracy vs DEPTH (h) ---")
bands = [(-100,0),(-200,-100),(-500,-200),(-1000,-500),(-1e9,-1000)]
blabels = ["-100:0","-200:-100","-500:-200","-1000:-500","<-1000"]
band_stats=[]
hi = h[intr]; efi = ef[intr]; eri = er[intr]; sef=np.abs(efi); ser=np.abs(eri)
for (lo,hbnd),lab in zip(bands,blabels):
    m = (hi>lo)&(hi<=hbnd)
    if m.sum()==0:
        continue
    mae_f = sef[m].mean(); mae_r = ser[m].mean()
    p99f = np.percentile(sef[m],99); p99r=np.percentile(ser[m],99)
    print(f"h in ({lab:>10}] n={m.sum():>9,} ({100*m.mean():5.1f}%)  MAE_fin={mae_f:6.3f} MAE_raw={mae_r:6.3f}  p99_fin={p99f:6.2f} p99_raw={p99r:6.2f}  RMSE_fin={rmse(efi[m]):.3f}")
    band_stats.append((lab,mae_f,mae_r,p99f))

# ===== Q3: bad interior wells =====
print("\n--- Q3: BAD interior wells (frac_extrap<0.05) ---")
fi = W[W["frac_extrap"]<0.05].copy()
print(f"n near-fully-interior wells = {len(fi)} (frac_extrap<0.05)")
print(f"their rmse_fin: mean={fi.rmse_fin.mean():.3f} median={fi.rmse_fin.median():.3f} p90={fi.rmse_fin.quantile(.9):.3f} p99={fi.rmse_fin.quantile(.99):.3f} max={fi.rmse_fin.max():.3f}")
print(f"of these, frac with rmse_fin>10 = {(fi.rmse_fin>10).mean()*100:.1f}%  >15 = {(fi.rmse_fin>15).mean()*100:.1f}%")
# knerr_min quartiles
fi["kq"] = pd.qcut(fi["knerr_min"], 4, labels=["Q1(best fit)","Q2","Q3","Q4(worst fit)"])
print("\nrmse_fin by knerr_min quartile (UK trust proxy):")
g = fi.groupby("kq", observed=True).agg(n=("rmse_fin","size"), rmse_fin_mean=("rmse_fin","mean"),
        rmse_fin_med=("rmse_fin","median"), rmse_flat_mean=("rmse_flat","mean"),
        knerr_mean=("knerr_min","mean"), dipabs=("dip_pred", lambda s: s.abs().mean()),
        nbR=("nbR","mean"), nbdist=("nbdist_mean","mean"), md_len=("md_len","mean"))
print(g.to_string())
# correlations of well features with rmse_fin among interior wells
feats=["knerr_min","dip_pred","nbR","nbdist_mean","md_len"]
print("\nSpearman corr(feature, rmse_fin) among interior wells (n=%d):"%len(fi))
for f in feats:
    v = fi[f].copy()
    if f=="dip_pred": v=v.abs()
    c = pd.Series(v).corr(fi["rmse_fin"], method="spearman")
    print(f"  {f:14s}{'(abs)' if f=='dip_pred' else '     '}: rho={c:+.3f}")
# worst interior wells
print("\ntop 8 worst interior wells:")
print(fi.sort_values("rmse_fin",ascending=False)[["rmse_fin","rmse_flat","knerr_min","dip_pred","dip_true","nbR","nbdist_mean","md_len","mean_h"]].head(8).to_string())

# ===== Q4: interior UK vs flat =====
print("\n--- Q4: interior final vs flat (pooled) ---")
print(f"pooled interior RMSE: final={rmse(ef[intr]):.3f}  flat={rmse(eflat[intr]):.3f}  gain={rmse(eflat[intr])-rmse(ef[intr]):.3f}")
# is gain uniform? per-well interior rmse final vs flat
wid = P["wid"]
df = pd.DataFrame({"wid":wid[intr],"ef":ef[intr],"efl":eflat[intr]})
pw = df.groupby("wid").apply(lambda d: pd.Series({"rf":rmse(d.ef.values),"rfl":rmse(d.efl.values),"n":len(d)}), include_groups=False)
pw=pw[pw.n>=20]
pw["gain"]=pw.rfl-pw.rf
print(f"per-interior-well gain (flat-final): mean={pw.gain.mean():.3f} median={pw.gain.median():.3f} p10={pw.gain.quantile(.1):.3f} p25={pw.gain.quantile(.25):.3f}")
print(f"frac of interior wells where final BEATS flat = {(pw.gain>0).mean()*100:.1f}%  (final WORSE = {(pw.gain<0).mean()*100:.1f}%)")
# concentration: gain by flat-difficulty
pw["flq"]=pd.qcut(pw.rfl,4,labels=["easy(low flat err)","Q2","Q3","hard(high flat err)"])
print("\ninterior gain by flat-difficulty quartile:")
print(pw.groupby("flq",observed=True).agg(n=("gain","size"),flat=("rfl","mean"),final=("rf","mean"),gain=("gain","mean")).to_string())

# ===== FIGURE =====
fig,ax=plt.subplots(2,2,figsize=(13,9))
# (a) interior error distribution
ax[0,0].hist(np.clip(afi,0,30),bins=60,alpha=.6,label="final",color="C0")
ax[0,0].hist(np.clip(ari,0,30),bins=60,alpha=.4,label="raw",color="C1")
ax[0,0].axvline(np.median(afi),color="C0",ls="--",lw=1)
ax[0,0].set_title("(a) 内挿点の|誤差|分布 (clip30ft)"); ax[0,0].set_xlabel("|err| ft"); ax[0,0].legend()
ax[0,0].set_yscale("log")
# (b) MAE vs depth band
labs=[b[0] for b in band_stats]; maf=[b[1] for b in band_stats]; mar=[b[2] for b in band_stats]; p99=[b[3] for b in band_stats]
x=np.arange(len(labs))
ax[0,1].plot(x,maf,"o-",label="MAE_fin"); ax[0,1].plot(x,mar,"s-",label="MAE_raw")
ax2=ax[0,1].twinx(); ax2.plot(x,p99,"^--",color="C3",label="p99_fin"); ax2.set_ylabel("p99 ft",color="C3")
ax[0,1].set_xticks(x); ax[0,1].set_xticklabels(labs,rotation=30,fontsize=8)
ax[0,1].set_title("(b) 内挿深さ(h)別の誤差"); ax[0,1].set_ylabel("MAE ft"); ax[0,1].legend(loc="upper left")
# (c) bad interior driver: rmse_fin vs knerr_min
ax[1,0].scatter(fi.knerr_min, fi.rmse_fin, s=10, alpha=.4)
ax[1,0].set_xscale("log"); ax[1,0].set_xlabel("knerr_min (UK信頼度=型井fit RMSE)"); ax[1,0].set_ylabel("rmse_fin")
ax[1,0].set_title("(c) 内挿井: UK信頼度 vs 誤差")
ax[1,0].axhline(10,color="r",ls=":",lw=1)
# (d) per-interior-well gain hist
ax[1,1].hist(np.clip(pw.gain,-10,20),bins=50,color="C2",alpha=.7)
ax[1,1].axvline(0,color="k",lw=1); ax[1,1].axvline(pw.gain.median(),color="r",ls="--",lw=1,label=f"median={pw.gain.median():.2f}")
ax[1,1].set_title("(d) 内挿井 final vs flat の改善量"); ax[1,1].set_xlabel("flat_rmse - final_rmse (ft)"); ax[1,1].legend()
plt.tight_layout()
plt.savefig("EXP/exp104/q1_interior.png",dpi=110)
print("\nsaved figure")
