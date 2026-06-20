"""独立再確認: T5 の (A)エイリアス物理 と (B)方向性検定 の落とし穴を精査。
特に: (1) surrogate test の null較正(false-positive率), (2) dogleg metric が量子化支配か,
(3) 21.5% rejection (JSON) vs headline 9.5% の食い違い, (4) excess の符号と分布。
"""
import sys, os, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
import pandas as pd
from scipy import signal, stats

rng = np.random.default_rng(12345)
HERE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091"

# ---------- (A) エイリアス物理を独立再計算 ----------
print("="*60)
print("(A) エイリアス物理 (決定的算術)")
ROP = np.linspace(20, 300, 281)
RPM = np.linspace(40, 200, 161)
RG, PG = np.meshgrid(ROP, RPM)
dpr = RG/(PG*60.0)                 # ft/rev
f_rot = 1.0/dpr
print(f"  depth/rev range: {dpr.min()*12:.3f} - {dpr.max()*12:.3f} in/rev")
print(f"  f_rot range: {f_rot.min():.2f} - {f_rot.max():.2f} cyc/ft (Nyq=0.5)")
print(f"  frac f_rot<Nyquist: {(f_rot<0.5).mean()*100:.2f}%  (need ROP>4800ft/hr for RPM=40)")
# sinc at f_rot
sinc = np.abs(np.sinc(f_rot))
print(f"  sinc atten median={np.median(sinc):.4g} max={sinc.max():.4g}")
print("  => (A) は単純算術で再現。直接RPM回転は1ft格子に物理的に出ない。確定。")

# ---------- dogleg metric の dynamic range ----------
print("\n"+"="*60)
print("(B-pre) dogleg metric が量子化支配か検証")
dfm = pd.read_csv(os.path.join(HERE,"t5_well_metrics.csv"))
print(f"  dogleg_med: min={dfm.dogleg_med.min():.5f} max={dfm.dogleg_med.max():.5f} "
      f"std={dfm.dogleg_med.std():.5f} (CV={dfm.dogleg_med.std()/dfm.dogleg_med.mean()*100:.1f}%)")
# 0.01ft量子化が κ=norm(d²X)/ds² にどれだけ寄与するか: 一定傾斜の井で擬似dogleg推定
# 実井で X,Y,Z を 0.01ft 丸めると dogleg がどう変わるか直接見る
files = _lib.hz_files()
def dogleg_series(X,Y,Z):
    d = np.vstack([np.gradient(X),np.gradient(Y),np.gradient(Z)]).T
    ds = np.linalg.norm(d,axis=1)
    T = d/np.maximum(ds[:,None],1e-9)
    dT = np.vstack([np.gradient(T[:,k]) for k in range(3)]).T
    return np.degrees(np.linalg.norm(dT,axis=1)/np.maximum(ds,1e-9))
# 取り出した区間で「真の幾何 dogleg」(強平滑) vs raw dogleg を比較
w = _lib.load_hz(files[0])
horiz = w["inc"]>85
runs = _lib.runs_of_valid(np.where(horiz,1.0,np.nan),minlen=512)
s,e = max(runs,key=lambda ab:ab[1]-ab[0])
X,Y,Z = w["X"][s:e],w["Y"][s:e],w["Z"][s:e]
dl_raw = dogleg_series(X,Y,Z)
# 強平滑したセンターラインから geometric dogleg
Xs=signal.savgol_filter(X,51,2);Ys=signal.savgol_filter(Y,51,2);Zs=signal.savgol_filter(Z,51,2)
dl_smooth = dogleg_series(Xs,Ys,Zs)
print(f"  例井: raw dogleg median={np.nanmedian(dl_raw):.4f}, "
      f"平滑後 geometric dogleg median={np.nanmedian(dl_smooth):.5f} deg/ft")
print(f"  raw/smooth median比={np.nanmedian(dl_raw)/max(np.nanmedian(dl_smooth),1e-9):.1f}x "
      f"-> rawのdoglegは量子化階段ノイズに支配されている可能性")

# ---------- surrogate test の null較正 ----------
print("\n"+"="*60)
print("(B-core) surrogate null の false-positive率を独立較正")
# 純べき色ノイズ(回転なし)を生成し、同じ検定で p<0.05 になる率を測る。
# べき乗則色ノイズ: PSD ~ f^-1.5
LO_LAM,HI_LAM=2.0,50.0
flo,fhi=1.0/HI_LAM,1.0/LO_LAM
def excess_obs_and_p(x, NS=200):
    x = signal.detrend(np.asarray(x,float)[~np.isnan(x)])
    n=len(x); nseg=min(256,n)
    f,p=signal.welch(x,fs=1.0,nperseg=nseg)
    fr,ratio=_lib.powerlaw_residual(f,p,lo=0.02,hi=0.45)
    m=(fr>=flo)&(fr<=fhi)&(p>0)
    if m.sum()<5: return None
    obs=float(np.mean(np.maximum(ratio[m]-1,0)))
    Xf=np.fft.rfft(x); mag=np.abs(Xf); surr=[]
    for _ in range(NS):
        ph=rng.uniform(0,2*np.pi,len(Xf)); ph[0]=0
        if n%2==0: ph[-1]=0
        xs=np.fft.irfft(mag*np.exp(1j*ph),n=n)
        fs_,ps_=signal.welch(xs,fs=1.0,nperseg=nseg)
        frs,rs=_lib.powerlaw_residual(fs_,ps_,lo=0.02,hi=0.45)
        ms=(frs>=flo)&(frs<=fhi)
        if ms.sum()>=5: surr.append(np.mean(np.maximum(rs[ms]-1,0)))
    surr=np.array(surr)
    pval=float((1+(surr>=obs).sum())/(1+len(surr)))
    return obs,pval,float(np.median(surr))

def powerlaw_noise(n, beta=1.5):
    f=np.fft.rfftfreq(n); f[0]=f[1]
    amp=f**(-beta/2.0)
    ph=rng.uniform(0,2*np.pi,len(f))
    x=np.fft.irfft(amp*np.exp(1j*ph),n=n)
    return x

NCAL=200
rej=0; ps=[]
for _ in range(NCAL):
    x=powerlaw_noise(4000,beta=1.5)
    r=excess_obs_and_p(x,NS=200)
    if r is None: continue
    ps.append(r[1])
    if r[1]<0.05: rej+=1
ps=np.array(ps)
print(f"  純べき色ノイズ(回転なし)での p<0.05 棄却率 = {rej/len(ps)*100:.1f}% (nominal 5%)")
print(f"  p値分布: median={np.median(ps):.3f} 5pct={np.percentile(ps,5):.3f} "
      f"min={ps.min():.3f} (一様ならmedian~0.5)")

# ---------- 実井での棄却率 (JSON 21.5% を再確認, 多井) ----------
print("\n"+"="*60)
print("(B) 実井 GR での棄却率を多井で再確認 (headline 9.5% vs JSON 21.5%)")
rng2=np.random.default_rng(7)
idx=rng2.choice(len(files),size=min(220,len(files)),replace=False)
sub=[files[i] for i in sorted(idx)]
realp=[]; realobs=[]; surrmed=[]
for path in sub:
    w=_lib.load_hz(path)
    horiz=w["inc"]>85
    runs=_lib.runs_of_valid(np.where(horiz,1.0,np.nan),minlen=128)
    if not runs: continue
    s,e=max(runs,key=lambda ab:ab[1]-ab[0])
    g=w["GR"][s:e]
    if np.isnan(g).mean()>0.5: continue
    r=excess_obs_and_p(g,NS=200)
    if r is None: continue
    realobs.append(r[0]); realp.append(r[1]); surrmed.append(r[2])
realp=np.array(realp)
print(f"  実井 n={len(realp)}, p<0.05棄却率={ (realp<0.05).mean()*100:.1f}%")
print(f"  実井 p値: median={np.median(realp):.3f} (一様null なら 0.5)")
print(f"  obs mean={np.mean(realobs):.4f} surr_med mean={np.mean(surrmed):.4f} "
      f"excess mean={np.mean(np.array(realobs)-np.array(surrmed)):.4f}")

out=dict(
  A_frac_below_nyq=float((f_rot<0.5).mean()),
  A_sinc_med=float(np.median(sinc)),
  cal_reject_rate=float(rej/len(ps)),
  cal_p_median=float(np.median(ps)),
  real_reject_rate=float((realp<0.05).mean()),
  real_p_median=float(np.median(realp)),
  dogleg_med_cv=float(dfm.dogleg_med.std()/dfm.dogleg_med.mean()),
  raw_vs_smooth_dogleg=[float(np.nanmedian(dl_raw)),float(np.nanmedian(dl_smooth))],
)
print("\n=== VERIFY SUMMARY ===")
print(json.dumps(out,indent=2))
with open(os.path.join(HERE,"verify_t5_summary.json"),"w") as f:
    json.dump(out,f,indent=2)
