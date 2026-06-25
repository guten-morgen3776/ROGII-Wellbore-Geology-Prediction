"""exp132: simple PF with COMBINED (own-build x typewell) reference vs typewell.
Honest 773-well pooled RMSE. Only the likelihood reference `eg` changes across strategies;
motion model / gs / ensemble held fixed (canonical exp011 predict_min).

ROBUST runner: each invocation processes a chunk wells[CHUNK::NCHUNK] single-threaded and
appends per-well results to pf132_pw_part{CHUNK}.csv incrementally (resumable). Driver
launches NCHUNK independent processes (no Pool pipe fragility). Combine with --combine.
"""
import os
# pin BLAS threads BEFORE numpy import (prevents oversubscription crash under multiprocessing)
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v,'1')
import glob, sys, time
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..', 'input', 'train'))
WSTAR = None; EDGES = None
try:
    z = np.load(os.path.join(HERE, '..', 'exp131', 'dual_ref.npz'))
    WSTAR, EDGES = z['wstar'], z['edges']
except Exception:
    pass
N_SEEDS=int(os.environ.get('NSEEDS','12'))

def incl_deg(df):
    dZ=df.Z.diff(); dXY=np.hypot(df.X.diff(),df.Y.diff())
    return np.degrees(np.arctan2(dXY,-dZ))

def make_ref(tvt,gr):
    m=np.isfinite(tvt)&np.isfinite(gr); tvt,gr=tvt[m],gr[m]
    if len(tvt)<2: return None,None
    o=np.argsort(tvt);tvt,gr=tvt[o],gr[o]
    u,idx=np.unique(tvt,return_inverse=True)
    g=np.zeros_like(u);c=np.zeros_like(u);np.add.at(g,idx,gr);np.add.at(c,idx,1.0)
    return u,g/c

def w_policy(name, d):
    if name=='tw':        return np.zeros_like(d)
    if name=='build':     return np.ones_like(d)
    if name=='w025':      return np.full_like(d,0.25)
    if name=='w050':      return np.full_like(d,0.5)
    if name=='w075':      return np.full_like(d,0.75)
    if name=='ramp':      return np.clip(1-d/2400.0,0,1)
    if name=='switch1500':return (d<1500).astype(float)
    if name=='switch1000':return (d<1000).astype(float)
    if name=='optbin':
        if WSTAR is None: return np.full_like(d,0.5)
        bi=np.clip(np.digitize(d,EDGES)-1,0,len(WSTAR)-1); return WSTAR[bi]
    raise ValueError(name)

STRATS=['tw','build','w025','w050','w075','ramp','switch1500','switch1000','optbin']

def run_pf_once(md_v,z_v,gr_v,Tb,Gb,Ta,Ga,last_tvt,last_Z,last_MD,ir,
                w_steps,gs,n_particles=500,seed=42):
    N=n_particles; rng=np.random.default_rng(seed)
    ls=last_tvt+last_Z
    pos=ls+2.0*rng.standard_normal(N); rate=ir+0.01*rng.standard_normal(N); w=np.ones(N)/N
    MOM=0.998;VN=0.002;PN=0.005;RP=0.1;RR=0.001;RESAMP=0.5
    lo_c,hi_c=Tb[0]-100,Tb[-1]+100
    has_build = Ta is not None
    if has_build: a0,a1=Ta[0],Ta[-1]
    res=np.empty(len(md_v)); prev=last_MD; log_lik=0.0
    for i in range(len(md_v)):
        dm=max(md_v[i]-prev,1.0)
        rate=MOM*rate+VN*rng.standard_normal(N)
        pos=pos+rate*dm+PN*rng.standard_normal(N)
        tvt_p=np.clip(pos-z_v[i],lo_c,hi_c); pos=tvt_p+z_v[i]
        eg=np.interp(tvt_p,Tb,Gb)
        wi=w_steps[i]
        if wi>0 and has_build:
            eg_b=np.interp(tvt_p,Ta,Ga)
            cov=(tvt_p>=a0)&(tvt_p<=a1)
            eg=np.where(cov, wi*eg_b+(1-wi)*eg, eg)
        d=(gr_v[i]-eg)/gs
        lk=np.maximum(np.exp(-0.5*np.minimum(d**2,600.)),1e-300)
        avg=float((w*lk).sum()); log_lik+=np.log(max(avg,1e-300))
        w=w*lk; ws=w.sum(); w=w/ws if ws>0 else np.ones(N)/N
        if 1.0/(w**2).sum()<RESAMP*N:
            cum=np.cumsum(w); u0=rng.uniform(0,1.0/N)
            idx=np.clip(np.searchsorted(cum,u0+np.arange(N)/N),0,N-1)
            pos=pos[idx]+RP*rng.standard_normal(N); rate=rate[idx]+RR*rng.standard_normal(N); w=np.ones(N)/N
        res[i]=float(np.dot(w,pos-z_v[i])); prev=md_v[i]
    return res, log_lik

def run_ens(pf_args, w_steps, gs, n_seeds, scale=5.0, n_particles=500):
    preds=[];liks=[]
    for s in range(n_seeds):
        p,ll=run_pf_once(*pf_args, w_steps=w_steps, gs=gs, n_particles=n_particles, seed=s)
        preds.append(p);liks.append(ll)
    liks=np.array(liks); wts=np.exp((liks-liks.max())/scale); wts/=wts.sum()
    return (wts[:,None]*np.stack(preds,0)).sum(0)

def process_well(wid):
    try:
        hw=pd.read_csv(os.path.join(BASE,f'{wid}__horizontal_well.csv'))
        tw=pd.read_csv(os.path.join(BASE,f'{wid}__typewell.csv'))
        hw['incl']=incl_deg(hw)
        Tb,Gb=make_ref(tw.TVT.values, tw.GR.fillna(tw.GR.mean()).values)
        if Tb is None: return None
        hor=hw.incl.values>=85; il=np.argmax(hor) if hor.any() else len(hw)
        build=hw.iloc[:il]
        Ta,Ga=make_ref(build.TVT_input.values, build.GR.values)  # known-only -> leak-free
        kn=hw[hw.TVT_input.notna()]; ev=hw[hw.TVT_input.isna()]
        if len(ev)==0 or len(kn)<5: return None
        last=kn.iloc[-1]; last_tvt=float(last.TVT_input); last_Z=float(last.Z); last_MD=float(last.MD)
        tw_at_k=np.interp(kn.TVT_input.values,Tb,Gb)
        gs=float(np.clip(np.nanstd(kn.GR.fillna(0).values-tw_at_k),10.,60.))
        tail=kn.tail(30); dt=np.diff(tail.TVT_input.values); dz=np.diff(tail.Z.values); dm=np.diff(tail.MD.values)
        m=dm>0; ir=float(np.median((dt+dz)[m]/dm[m])) if m.sum()>=3 else 0.0
        md_v=ev.MD.values.astype(float); z_v=ev.Z.values.astype(float)
        gr_v=hw.GR.interpolate(limit_direction='both').fillna(np.nanmean(Gb)).values.astype(float)[ev.index]
        true=ev.TVT.values.astype(float)
        bx,by=build.X.values,build.Y.values
        if len(bx)>0:
            d_ev=np.sqrt((ev.X.values[:,None]-bx[None,:])**2+(ev.Y.values[:,None]-by[None,:])**2).min(axis=1)
        else:
            d_ev=np.full(len(ev),1e9)
        pf_args=(md_v,z_v,gr_v,Tb,Gb,Ta,Ga,last_tvt,last_Z,last_MD,ir)
        out={}
        rp=true-last_tvt; out['persist']=(float(np.sum(rp**2)),len(true))
        for st in STRATS:
            if st!='tw' and Ta is None:
                continue
            w_steps=w_policy(st,d_ev)
            pred=run_ens(pf_args, w_steps, gs, n_seeds=N_SEEDS)
            r=true-pred; out[st]=(float(np.sum(r**2)),len(true))
        return (wid,out)
    except Exception as e:
        return (wid,{'_error':(repr(e),0)})

def main_chunk():
    chunk=int(os.environ.get('CHUNK','0')); nch=int(os.environ.get('NCHUNK','1'))
    wells=sorted(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(BASE,'*__horizontal_well.csv')))
    if len(sys.argv)>1 and sys.argv[1].isdigit(): wells=wells[:int(sys.argv[1])]
    mine=wells[chunk::nch]
    part=os.path.join(HERE,f'pf132_pw_part{chunk}.csv')
    done=set()
    if os.path.exists(part):
        try: done=set(pd.read_csv(part).wid.unique())
        except Exception: pass
    new=not os.path.exists(part) or os.path.getsize(part)==0
    f=open(part,'a')
    if new: f.write('wid,strategy,sse,n\n')
    t0=time.time(); cnt=0
    for wid in mine:
        if wid in done: continue
        r=process_well(wid)
        if r:
            wid2,out=r
            for k,v in out.items():
                if v is None: continue
                f.write(f'{wid2},{k},{v[0]},{v[1]}\n')
            f.flush(); os.fsync(f.fileno())
        cnt+=1
        if cnt%10==0:
            sys.stderr.write(f'[chunk{chunk}] {cnt}/{len(mine)-len(done)} {time.time()-t0:.0f}s\n'); sys.stderr.flush()
    f.close()
    sys.stderr.write(f'[chunk{chunk}] DONE {cnt} wells {time.time()-t0:.0f}s\n')

def combine():
    parts=sorted(glob.glob(os.path.join(HERE,'pf132_pw_part*.csv')))
    df=pd.concat([pd.read_csv(p) for p in parts],ignore_index=True)
    err=df[df.strategy=='_error']
    if len(err): sys.stderr.write(f'errors in {err.wid.nunique()} wells\n')
    df=df[df.strategy!='_error'].copy()
    df['sse']=df.sse.astype(float); df['n']=df.n.astype(int)
    df.to_csv(os.path.join(HERE,'pf132_per_well.csv'),index=False)
    agg=df.groupby('strategy').agg(sse=('sse','sum'),n=('n','sum'))
    agg['rmse']=np.sqrt(agg.sse/agg.n)
    agg.to_csv(os.path.join(HERE,'pf132_results.csv'))
    tw=agg.loc['tw','rmse']
    order=['persist','tw','build','w025','w050','w075','ramp','switch1000','switch1500','optbin']
    print(f'=== exp132 pooled RMSE | {df.wid.nunique()} wells | {N_SEEDS} seeds ===')
    for k in order:
        if k not in agg.index: continue
        rm=agg.loc[k,'rmse']; dl='' if k in('persist','tw') else f'{rm-tw:+.4f}'
        flag=' [CONTAMINATED]' if k=='optbin' else ''
        print(f'  {k:11s} {rm:8.4f}   {dl}{flag}')

if __name__=='__main__':
    if '--combine' in sys.argv: combine()
    else: main_chunk()
