"""(D深掘り) 現実のらせんはピッチが変動する→全長DFTの感度は劣化する。
ピッチ変動量(0,5,10,20,30%)別に、全長DFT感度床がどれだけ悪化するかを定量。
constant-pitch注入で報告された0.8-2APIが、現実のドリフトでどこまで甘くなるかを評価。
これが「感度十分」主張の頑健性を決める。
"""
import sys, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np

rng = np.random.default_rng(99)
MIN_RUN=256; INC_MIN=85.0

def phase_randomize(x,n,rng):
    N=len(x);Xf=np.fft.rfft(x);amp=np.abs(Xf);nf=len(Xf);out=np.empty((n,N))
    for i in range(n):
        ph=rng.uniform(0,2*np.pi,nf);ph[0]=0.0
        if N%2==0:ph[-1]=0.0
        out[i]=np.fft.irfft(amp*np.exp(1j*ph),n=N)
    return out

def me_global(x,lam):
    N=len(x);z=np.arange(N);xd=x-x.mean();return 2.0/N*np.abs(np.sum(xd*np.exp(-2j*np.pi*z/lam)))

def collect(paths):
    segs=[]
    for p in paths:
        w=_lib.load_hz(p);gr=w["GR"];valid=(w["inc"]>=INC_MIN)&~np.isnan(gr)
        for s,e in _lib.runs_of_valid(np.where(valid,0.0,np.nan),MIN_RUN):
            seg=gr[s:e].astype(float)
            if not np.isnan(seg).any(): segs.append(seg)
    return segs

def inject_drift(seg, lam0, A, drift_frac, rng):
    """ピッチが±drift_frac 変動するコヒーレント正弦を注入。瞬時波長が緩く揺れる。"""
    N=len(seg); z=np.arange(N); phi=rng.uniform(0,2*np.pi)
    # 瞬時周波数 = (1/lam0)*(1 + drift_frac*sin(緩い変調)) を積分して位相に
    f0=1.0/lam0
    mod = drift_frac*np.sin(2*np.pi*z/max(N,1)*1.5 + rng.uniform(0,2*np.pi))
    inst_f = f0*(1+mod)
    phase = 2*np.pi*np.cumsum(inst_f) + phi
    return seg + A*np.cos(phase)

def main():
    paths=_lib.hz_files()
    sel=sorted(rng.choice(len(paths),180,replace=False))
    segs=collect([paths[i] for i in sel])
    print(f"井={len(sel)} セグ={len(segs)}")
    sub=[segs[i] for i in rng.choice(len(segs),40,replace=False)]
    grstd=np.median([np.std(s) for s in segs])

    lam0=10.0  # 物理的に最も起こりやすいBHA whirl帯の代表
    amps=np.array([0.3,0.5,0.75,1.0,1.5,2.0,3.0,5.0,8.0])
    drifts=[0.0,0.05,0.10,0.20,0.30]
    print(f"\nλ0={lam0}ft 全長DFT感度床 vs ピッチ変動率 (GR-std={grstd:.1f}API):")
    floors={}
    for df in drifts:
        floor=np.nan
        for A in amps:
            det=0
            for seg in sub:
                inj=inject_drift(seg,lam0,A,df,rng)
                surr=phase_randomize(seg-seg.mean(),120,rng)
                se=np.array([me_global(surr[i],lam0) for i in range(120)])
                zz=(me_global(inj,lam0)-se.mean())/(se.std()+1e-12)
                if zz>=3.0: det+=1
            if det/len(sub)>=0.8: floor=A; break
        floors[df]=floor
        print(f"  ピッチ変動±{df*100:3.0f}% → 感度床={floor:.2f}API ({floor/grstd*100:.0f}% GR-std)" if not np.isnan(floor) else f"  ピッチ変動±{df*100:3.0f}% → 5-8API超でも非検出")
    json.dump({f"drift_{int(k*100)}pct":(float(v) if not np.isnan(v) else None) for k,v in floors.items()}|{"grstd":float(grstd)},
        open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/verify_t6_drift_result.json","w"),indent=2,ensure_ascii=False)
    print("saved")

if __name__=="__main__":
    main()
