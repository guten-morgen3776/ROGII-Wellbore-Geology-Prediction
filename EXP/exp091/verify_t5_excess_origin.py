"""21-23%の棄却(excess)の正体を診断: 回転(狭帯域コヒーレント)か, 量子化/補間/べきフィット端点か。
(1) GR_raw(補間なし) vs GR(短ギャップ補間) で棄却率が変わるか -> 補間アーチファクト診断
(2) excess を生むピーク波長の分布 -> 共通波長があるか(回転なら集中)
(3) AR(1)+gaussian な「単純赤色」サロゲートでなく, position-shuffle ではなく
    GR を整数1ft格子で 量子化(0.01 API丸め等)した影響テスト
(4) typewell GR (回転と無関係な垂直参照井) に同じ検定 -> 同等の棄却率なら地質由来
"""
import sys, os, json
sys.path.insert(0,"/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
from scipy import signal
rng=np.random.default_rng(99)
HERE="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091"
LO_LAM,HI_LAM=2.0,50.0
flo,fhi=1.0/HI_LAM,1.0/LO_LAM

def test_one(x,NS=200,return_peak=False):
    x=signal.detrend(np.asarray(x,float)[~np.isnan(x)])
    n=len(x)
    if n<128: return None
    nseg=min(256,n)
    f,p=signal.welch(x,fs=1.0,nperseg=nseg)
    fr,ratio=_lib.powerlaw_residual(f,p,lo=0.02,hi=0.45)
    m=(fr>=flo)&(fr<=fhi)&(p>0)
    if m.sum()<5: return None
    obs=float(np.mean(np.maximum(ratio[m]-1,0)))
    peak_lam = 1.0/fr[m][np.argmax(ratio[m])] if m.sum() else np.nan
    Xf=np.fft.rfft(x);mag=np.abs(Xf);surr=[]
    for _ in range(NS):
        ph=rng.uniform(0,2*np.pi,len(Xf));ph[0]=0
        if n%2==0: ph[-1]=0
        xs=np.fft.irfft(mag*np.exp(1j*ph),n=n)
        fs_,ps_=signal.welch(xs,fs=1.0,nperseg=nseg)
        frs,rs=_lib.powerlaw_residual(fs_,ps_,lo=0.02,hi=0.45)
        ms=(frs>=flo)&(frs<=fhi)
        if ms.sum()>=5: surr.append(np.mean(np.maximum(rs[ms]-1,0)))
    surr=np.array(surr)
    pval=float((1+(surr>=obs).sum())/(1+len(surr)))
    if return_peak: return pval,peak_lam
    return pval

files=_lib.hz_files()
rng2=np.random.default_rng(7)
idx=rng2.choice(len(files),size=220,replace=False)
sub=[files[i] for i in sorted(idx)]

# --- horizontal GR: interp vs raw ---
pj_interp=[];pj_raw=[];peaks=[]
for path in sub:
    w=_lib.load_hz(path)
    horiz=w["inc"]>85
    runs=_lib.runs_of_valid(np.where(horiz,1.0,np.nan),minlen=128)
    if not runs: continue
    s,e=max(runs,key=lambda ab:ab[1]-ab[0])
    g=w["GR"][s:e]; graw=w["GR_raw"][s:e]
    if np.isnan(g).mean()>0.5: continue
    r=test_one(g,return_peak=True)
    if r is not None:
        pj_interp.append(r[0]); peaks.append(r[1])
    # raw: only if enough non-nan after dropping (no interp)
    rr=test_one(graw)
    if rr is not None: pj_raw.append(rr)
pj_interp=np.array(pj_interp);pj_raw=np.array(pj_raw);peaks=np.array(peaks)
print(f"水平GR(補間) n={len(pj_interp)} 棄却率={ (pj_interp<0.05).mean()*100:.1f}%  p_median={np.median(pj_interp):.3f}")
print(f"水平GR(raw,補間なし) n={len(pj_raw)} 棄却率={ (pj_raw<0.05).mean()*100:.1f}%  p_median={np.median(pj_raw):.3f}")
# 棄却された井のピーク波長分布
rejpk=peaks[pj_interp<0.05]
if len(rejpk):
    print(f"棄却井のピーク波長: median={np.median(rejpk):.1f}ft IQR=[{np.percentile(rejpk,25):.1f},{np.percentile(rejpk,75):.1f}] "
          f"std={np.std(rejpk):.1f}ft  (回転なら集中, 地質/べき端なら散在)")
    # 帯端(2ft or 50ft近傍)集中か
    near_lo=(rejpk<3).mean(); near_hi=(rejpk>40).mean()
    print(f"  ピークが帯端<3ft: {near_lo*100:.0f}%  >40ft: {near_hi*100:.0f}% (端点アーチファクト指標)")

# --- typewell (垂直参照井, 回転スパイラルと無関係) に同じ検定 ---
print("\ntypewell GR (回転スパイラル仮説と無関係) に同検定:")
twf=_lib.tw_files()
idx3=rng2.choice(len(twf),size=min(220,len(twf)),replace=False)
ptw=[]
for i in sorted(idx3):
    tw=_lib.load_tw(twf[i])
    g=tw["GR"]
    r=test_one(g)
    if r is not None: ptw.append(r)
ptw=np.array(ptw)
print(f"typewell GR n={len(ptw)} 棄却率={ (ptw<0.05).mean()*100:.1f}%  p_median={np.median(ptw):.3f}")
print("  -> typewellでも同程度に棄却されるなら, 21%は地質スペクトル(べき乗則からの逸脱)由来で回転ではない")

out=dict(
  hz_interp_reject=float((pj_interp<0.05).mean()), hz_interp_pmed=float(np.median(pj_interp)),
  hz_raw_reject=float((pj_raw<0.05).mean()),
  tw_reject=float((ptw<0.05).mean()), tw_pmed=float(np.median(ptw)),
  rej_peak_median=float(np.median(rejpk)) if len(rejpk) else None,
  rej_peak_std=float(np.std(rejpk)) if len(rejpk) else None,
)
print("\n=== ORIGIN SUMMARY ===")
print(json.dumps(out,indent=2))
with open(os.path.join(HERE,"verify_t5_origin.json"),"w") as f: json.dump(out,f,indent=2)
