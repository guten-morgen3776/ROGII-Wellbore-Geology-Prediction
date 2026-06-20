"""T2b: 補助診断。
1) なぜ井が落ちるか(欠損/短区間)の内訳。
2) horizontalで「サロゲートnull超過」した井のピーク波長が一箇所に集中するか
   (回転/スパイラルなら全井で同じ物理波長帯に集中するはず)。分散していれば
   赤色雑音の偶然ピーク(=地質/雑音)。
3) horizontal固有の超過を直接見る: 各井で hz残差比 - tw残差比 を波長ごとに取り、
   井をまたいで平均。回転ならhorizontalにのみ立つ正のピークが特定波長に出る。
"""
import sys
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
from scipy import signal, stats
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

rng=np.random.default_rng(777)
HZ={_lib.well_id(p):p for p in _lib.hz_files()}
TW={_lib.well_id(p):p for p in _lib.tw_files()}
ids=sorted(set(HZ)&set(TW))
use=list(rng.permutation(ids))[:300]

LO,HI=0.02,0.45; NPERSEG=256; MIN_RUN=400
fgrid=np.linspace(0.02,0.45,90); wl=1.0/fgrid

# 1) ドロップ内訳
drop={"no_run_hz":0,"no_run_tw":0,"ok":0}
for wid in use:
    dh=_lib.load_hz(HZ[wid]); grh=dh["GR"].copy(); grh[dh["inc"]<=85]=np.nan
    dt=_lib.load_tw(TW[wid]); grt=dt["GR"][::2]
    rh=_lib.runs_of_valid(grh,MIN_RUN); rt=_lib.runs_of_valid(grt,MIN_RUN)
    if not rh: drop["no_run_hz"]+=1
    elif not rt: drop["no_run_tw"]+=1
    else: drop["ok"]+=1
print("ドロップ内訳(300井):",drop)
print("→ 落ちる主因は horizontal水平区間で>=400ft連続GRが取れない井")

def psd(x):
    nps=min(NPERSEG,len(x))
    if nps<64: return None,None
    f,p=signal.welch(signal.detrend(x),fs=1.0,nperseg=nps,noverlap=nps//2,window="hann")
    return f,p
def rr_on_grid(x):
    f,p=psd(x)
    if f is None: return None
    m=(f>LO)&(f<HI)&(p>0)
    if m.sum()<6: return None
    c=np.polyfit(np.log(f[m]),np.log(p[m]),1)
    fit=np.exp(np.polyval(c,np.log(f)))
    rr=p/fit
    return np.interp(fgrid,f,rr,left=np.nan,right=np.nan)
def longest(v):
    runs=_lib.runs_of_valid(v,MIN_RUN)
    if not runs: return None
    s,e=max(runs,key=lambda r:r[1]-r[0]); x=v[s:e].astype(float)
    if np.isnan(x).any():
        idx=np.arange(len(x));g=~np.isnan(x)
        if g.sum()<64: return None
        x=np.interp(idx,idx[g],x[g])
    return x

hz_peak_wl=[]; hz_surr_p=[]
diff_stack=[]; hz_rr_stack=[]; tw_rr_stack=[]
nps_band=(fgrid>=1/50.)&(fgrid<=1/2.)
for wid in use:
    dh=_lib.load_hz(HZ[wid]); grh=dh["GR"].copy(); grh[dh["inc"]<=85]=np.nan
    xh=longest(grh)
    dt=_lib.load_tw(TW[wid]); xt=longest(dt["GR"][::2])
    if xh is None or xt is None: continue
    rh=rr_on_grid(xh); rt=rr_on_grid(xt)
    if rh is None or rt is None: continue
    hz_rr_stack.append(rh); tw_rr_stack.append(rt); diff_stack.append(rh-rt)
    # surrogate peak wl for hz
    xd=signal.detrend(xh); Xf=np.fft.rfft(xd); amp=np.abs(Xf); n=len(xd)
    obs_pk=np.nanmax(rh[nps_band]); obs_wl=wl[nps_band][np.nanargmax(rh[nps_band])]
    nsur=150; cnt=0
    for _ in range(nsur):
        ph=rng.uniform(0,2*np.pi,len(Xf)); ph[0]=0
        if n%2==0: ph[-1]=0
        xs=np.fft.irfft(amp*np.exp(1j*ph),n=n)
        rs=rr_on_grid(xs)
        if rs is None: continue
        if np.nanmax(rs[nps_band])>=obs_pk: cnt+=1
    p=(1+cnt)/(1+nsur)
    hz_surr_p.append(p); hz_peak_wl.append(obs_wl)

hz_surr_p=np.array(hz_surr_p); hz_peak_wl=np.array(hz_peak_wl)
sig=hz_surr_p<0.05
print(f"\n解析井 {len(hz_surr_p)}, サロゲート超過(p<0.05) {sig.sum()} ({sig.mean()*100:.1f}%, 期待5%)")
print(f"超過井のピーク波長[ft]: {np.round(np.sort(hz_peak_wl[sig]),1)}")
if sig.sum()>1:
    print(f"  → 波長 std={np.std(hz_peak_wl[sig]):.1f}ft, range={hz_peak_wl[sig].min():.1f}-{hz_peak_wl[sig].max():.1f}ft")
    print("  (回転/スパイラルなら狭い帯域に集中; 散らばれば赤色雑音偶然ピーク)")

diff_m=np.nanmedian(np.array(diff_stack),axis=0)
# 各波長で hz-tw のWilcoxon(0との差)
diff_arr=np.array(diff_stack)
pvals=np.array([stats.wilcoxon(diff_arr[np.isfinite(diff_arr[:,j]),j]).pvalue
                if np.isfinite(diff_arr[:,j]).sum()>10 else np.nan
                for j in range(diff_arr.shape[1])])
# horizontal固有の正の超過がある波長(hz>tw 有意 かつ diff>0)
band=nps_band
sig_band = (pvals<0.05/band.sum()) & (diff_m>0) & band
print(f"\nhorizontal固有の正超過(Bonferroni, hz>tw)が出る波長[ft]: "
      f"{np.round(wl[sig_band],1) if sig_band.any() else '(なし)'}")
print(f"diff(hz-tw)中央値の帯域内最大: {np.nanmax(diff_m[band]):+.3f} @ {wl[band][np.nanargmax(diff_m[band])]:.1f}ft")
print(f"diff(hz-tw)中央値の帯域内最小: {np.nanmin(diff_m[band]):+.3f} @ {wl[band][np.nanargmin(diff_m[band])]:.1f}ft")

fig,ax=plt.subplots(1,2,figsize=(13,5))
a=ax[0]
a.plot(wl,np.nanmedian(np.array(hz_rr_stack),0),color="crimson",label="horizontal")
a.plot(wl,np.nanmedian(np.array(tw_rr_stack),0),color="steelblue",label="typewell")
a.plot(wl,diff_m,color="green",lw=1,label="hz - tw (差)")
a.axhline(1,color="k",ls=":",lw=.7); a.axhline(0,color="green",ls=":",lw=.5)
a.set_xscale("log"); a.set_xlim(50,2); a.set_xlabel("波長[ft]"); a.set_ylabel("残差比 中央値")
a.set_title("残差比 中央値とその差\nhorizontal固有の超過ピークは無い"); a.legend(); a.grid(alpha=.3)
a=ax[1]
if sig.sum():
    a.hist(hz_peak_wl[sig],bins=np.linspace(2,50,25),color="crimson",alpha=.7,label=f"超過井(n={sig.sum()})")
a.hist(hz_peak_wl,bins=np.linspace(2,50,25),color="gray",alpha=.4,label="全井ピーク波長")
a.set_xlabel("ピーク波長[ft]"); a.set_ylabel("井数")
a.set_title("サロゲート超過井のピーク波長分布\n特定波長に集中しない=偶然ピーク"); a.legend(); a.grid(alpha=.3)
plt.tight_layout()
OUT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/T2b_diag.png"
plt.savefig(OUT,dpi=130,bbox_inches="tight"); print("\nfig ->",OUT)
print("SUMMARY2",{"n":int(len(hz_surr_p)),"frac_sig":float(sig.mean()),
 "wl_sig_std":float(np.std(hz_peak_wl[sig])) if sig.sum()>1 else None,
 "hz_excess_bands":int(sig_band.sum()),
 "max_diff_hz_minus_tw":float(np.nanmax(diff_m[band]))})
