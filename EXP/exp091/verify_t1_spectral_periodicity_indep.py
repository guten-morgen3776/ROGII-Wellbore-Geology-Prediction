"""独立再確認: T1/T1bの核心。
1) GR 2-50ft帯に有意な狭帯域線があるか(局所突出度+位相サロゲートFWE)を独立実装で再現。
2) 感度床を 0.5/0.6/0.7/0.8 API で直接測り、headlineの"0.6 API 100%検出"が正しいか検証。
3) 落とし穴チェック: medfilt背景でなく "ローカル中央値=robust" + Nyquist端bin除外で再評価。
4) サロゲートが線を保存してしまう懸念→注入が検出されるかで実証。
"""
import sys, json, numpy as np
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
from scipy import signal
from scipy.signal.windows import dpss

rng = np.random.default_rng(7)
NSEG=512; NW,KTAP=3.0,5
BAND_LO,BAND_HI=0.02,0.48   # Nyquist端(0.5)を僅かに除外
MAX_WELLS=200; MAX_SEG=3; NSURR=200
TAP=dpss(NSEG,NW,KTAP)
f=np.fft.rfftfreq(NSEG,1.0)
band=(f>=BAND_LO)&(f<=BAND_HI)
SMOOTH=21

def mtm(x):
    return np.mean([np.abs(np.fft.rfft(x*TAP[k]))**2 for k in range(KTAP)],axis=0)
def Lof(p):
    lp=np.log(np.where(p>0,p,np.nan))
    bg=signal.medfilt(np.nan_to_num(lp,nan=np.nanmin(lp)),SMOOTH)
    L=np.exp(lp-bg); o=np.full_like(p,np.nan); o[band]=L[band]; return o
def surr(x):
    X=np.fft.rfft(x); a=np.abs(X); ph=rng.uniform(0,2*np.pi,a.shape); ph[0]=0
    if len(x)%2==0: ph[-1]=0
    return np.fft.irfft(a*np.exp(1j*ph),n=len(x))

segs,sw=[],[]
fa=_lib.hz_files(); rng.shuffle(fa)
for p in fa:
    if len(set(sw))>=MAX_WELLS and len(segs)>=300: break
    w=_lib.load_hz(p); gr=w["GR"].copy(); gr[w["inc"]<=85]=np.nan; c=0
    for s,e in _lib.runs_of_valid(gr,NSEG):
        if c>=MAX_SEG: break
        x=gr[s:s+NSEG]
        if np.isnan(x).any(): continue
        segs.append(signal.detrend(x)); sw.append(w["wid"]); c+=1
segs=np.array(segs); nw=len(set(sw))
print(f"segs={len(segs)} wells={nw}")

obs=np.nanmean([Lof(mtm(x)) for x in segs],axis=0)
fb=f[band]; ob=obs[band]
obm=np.nanmax(ob); obm_wl=1/fb[np.nanargmax(ob)]

bm=[]
for _ in range(NSURR):
    acc=np.zeros(len(f)); cnt=np.zeros(len(f))
    for x in segs:
        L=Lof(mtm(surr(x))); g=~np.isnan(L); acc[g]+=L[g]; cnt[g]+=1
    st=acc/np.maximum(cnt,1); bm.append(np.nanmax(st[band]))
bm=np.array(bm)
fwe=(bm>=obm).mean()
print(f"観測band-max L={obm:.3f}@{obm_wl:.2f}ft  surr null mean={bm.mean():.3f} 95%={np.percentile(bm,95):.3f}  FWE p={fwe:.3f}")

# 6.9ft 局所
ti=np.argmin(np.abs(fb-1/6.9))
print(f"6.9ft 観測L={ob[ti]:.3f}")

# ---- 感度床: 0.5/0.6/0.7/0.8/1.0 API を直接 ----
f0=1/5.6
inj=segs[:120]
grstd=np.mean([np.std(x) for x in inj])
def Lstack(arr):
    acc=np.zeros(len(f)); cnt=np.zeros(len(f))
    for x in arr:
        L=Lof(mtm(x)); g=~np.isnan(L); acc[g]+=L[g]; cnt[g]+=1
    return acc/np.maximum(cnt,1)
nb=[np.nanmax(Lstack([surr(x) for x in inj])[band]) for _ in range(120)]
thr=np.percentile(nb,95)
print(f"\n[inj] grstd={grstd:.2f}API thr(null95)={thr:.3f}")
def rate(a,nt=30):
    h=0
    for _ in range(nt):
        phi=rng.uniform(0,2*np.pi,len(inj))
        arr=[inj[i]+a*np.sin(2*np.pi*f0*np.arange(NSEG)+phi[i]) for i in range(len(inj))]
        if np.nanmax(Lstack(arr)[band])>thr: h+=1
    return h/nt
for a in [0.4,0.5,0.6,0.7,0.8,1.0]:
    print(f"  a={a:.2f}API ({a/grstd*100:.1f}%std) -> 検出率 {rate(a):.2f}")
