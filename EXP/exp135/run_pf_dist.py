"""exp135: per-well RMSE distribution of the SIMPLE PF (typewell, 128-seed lik-ensemble scale=5
= deployed exp011/exp132 config). honest 773. Records per-well PF & persistence SSE + leak-free
difficulty proxies, to see WHERE the diffuse (whole-distribution) accuracy headroom is
(not just the catastrophic tail, which doesn't transfer to LB).
Robust chunked runner (BLAS-pinned / independent procs / incremental fsync)."""
import os
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v,'1')
import glob, sys, time
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings('ignore')

HERE=os.path.dirname(os.path.abspath(__file__))
BASE=os.path.abspath(os.path.join(HERE,'..','..','input','train'))
N_SEEDS=int(os.environ.get('NSEEDS','128'))
SCALE=5.0

def run_pf_once(md_v,z_v,gr_v,tw_tvt,tw_gr,gs,last_tvt,last_Z,last_MD,ir,n_particles=500,seed=42):
    N=n_particles; rng=np.random.default_rng(seed)
    pos=last_tvt+last_Z+2.0*rng.standard_normal(N); rate=ir+0.01*rng.standard_normal(N); w=np.ones(N)/N
    MOM=0.998;VN=0.002;PN=0.005;RP=0.1;RR=0.001;RESAMP=0.5
    lo_c,hi_c=tw_tvt[0]-100,tw_tvt[-1]+100
    res=np.empty(len(md_v)); prev=last_MD; ll=0.0
    for i in range(len(md_v)):
        dm=max(md_v[i]-prev,1.0)
        rate=MOM*rate+VN*rng.standard_normal(N); pos=pos+rate*dm+PN*rng.standard_normal(N)
        tvt_p=np.clip(pos-z_v[i],lo_c,hi_c); pos=tvt_p+z_v[i]
        eg=np.interp(tvt_p,tw_tvt,tw_gr)
        d=(gr_v[i]-eg)/gs; lk=np.maximum(np.exp(-0.5*np.minimum(d**2,600.)),1e-300)
        ll+=np.log(max(float((w*lk).sum()),1e-300)); w=w*lk; ws=w.sum(); w=w/ws if ws>0 else np.ones(N)/N
        if 1.0/(w**2).sum()<RESAMP*N:
            cum=np.cumsum(w); u0=rng.uniform(0,1.0/N)
            idx=np.clip(np.searchsorted(cum,u0+np.arange(N)/N),0,N-1)
            pos=pos[idx]+RP*rng.standard_normal(N); rate=rate[idx]+RR*rng.standard_normal(N); w=np.ones(N)/N
        res[i]=float(np.dot(w,pos-z_v[i])); prev=md_v[i]
    return res,ll

def run_ens(args,n_seeds=N_SEEDS,scale=SCALE):
    preds=[];liks=[]
    for s in range(n_seeds):
        p,ll=run_pf_once(*args,seed=s); preds.append(p);liks.append(ll)
    liks=np.array(liks); wts=np.exp((liks-liks.max())/scale); wts/=wts.sum()
    return (wts[:,None]*np.stack(preds,0)).sum(0)

def process_well(wid):
    try:
        hw=pd.read_csv(os.path.join(BASE,f'{wid}__horizontal_well.csv'))
        tw=pd.read_csv(os.path.join(BASE,f'{wid}__typewell.csv'))
        tw_s=tw.sort_values('TVT'); tw_tvt=tw_s.TVT.values.astype(float)
        tw_gr=tw_s.GR.fillna(tw_s.GR.mean()).values.astype(float)
        kn=hw[hw.TVT_input.notna()]; ev=hw[hw.TVT_input.isna()]
        if len(ev)==0 or len(kn)<5: return None
        last=kn.iloc[-1]; last_tvt=float(last.TVT_input); last_Z=float(last.Z); last_MD=float(last.MD)
        tw_at_k=np.interp(kn.TVT_input.values,tw_tvt,tw_gr)
        gs=float(np.clip(np.nanstd(kn.GR.fillna(0).values-tw_at_k),10.,60.))
        tail=kn.tail(30); dt=np.diff(tail.TVT_input.values); dz=np.diff(tail.Z.values); dm=np.diff(tail.MD.values)
        m=dm>0; ir=float(np.median((dt+dz)[m]/dm[m])) if m.sum()>=3 else 0.0
        md_v=ev.MD.values.astype(float); z_v=ev.Z.values.astype(float)
        gr_raw=hw.GR.values[ev.index]
        gr_v=hw.GR.interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float)[ev.index]
        true=ev.TVT.values.astype(float)
        pred=run_ens((md_v,z_v,gr_v,tw_tvt,tw_gr,gs,last_tvt,last_Z,last_MD,ir))
        pf_sse=float(np.sum((true-pred)**2)); per_sse=float(np.sum((true-last_tvt)**2)); n=len(true)
        # leak-free difficulty proxies
        zspan=float(np.nanmax(z_v)-np.nanmin(z_v))
        md_span=float(md_v.max()-md_v.min())
        gr_nan=float(np.mean(~np.isfinite(gr_raw)))
        return dict(wid=wid, n=n, n_known=len(kn), pf_sse=pf_sse, persist_sse=per_sse,
                    z_span=zspan, md_span=md_span, gr_nan_frac=gr_nan, gs=gs)
    except Exception as e:
        return dict(wid=wid, n=0, error=repr(e))

def main_chunk():
    chunk=int(os.environ.get('CHUNK','0')); nch=int(os.environ.get('NCHUNK','1'))
    wells=sorted(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(BASE,'*__horizontal_well.csv')))
    if len(sys.argv)>1 and sys.argv[1].isdigit(): wells=wells[:int(sys.argv[1])]
    mine=wells[chunk::nch]
    part=os.path.join(HERE,f'pw_part{chunk}.csv'); done=set()
    if os.path.exists(part):
        try: done=set(pd.read_csv(part).wid.unique())
        except Exception: pass
    cols=['wid','n','n_known','pf_sse','persist_sse','z_span','md_span','gr_nan_frac','gs']
    new=not os.path.exists(part) or os.path.getsize(part)==0
    f=open(part,'a')
    if new: f.write(','.join(cols)+'\n')
    t0=time.time(); cnt=0
    for wid in mine:
        if wid in done: continue
        r=process_well(wid)
        if r and r.get('n',0)>0:
            f.write(','.join(str(r.get(c,'')) for c in cols)+'\n'); f.flush(); os.fsync(f.fileno())
        cnt+=1
        if cnt%10==0: sys.stderr.write(f'[c{chunk}] {cnt}/{len(mine)-len(done)} {time.time()-t0:.0f}s\n'); sys.stderr.flush()
    f.close(); sys.stderr.write(f'[c{chunk}] DONE {cnt} {time.time()-t0:.0f}s\n')

def combine():
    parts=sorted(glob.glob(os.path.join(HERE,'pw_part*.csv')))
    df=pd.concat([pd.read_csv(p) for p in parts],ignore_index=True).drop_duplicates('wid')
    df['pf_rmse']=np.sqrt(df.pf_sse/df.n); df['persist_rmse']=np.sqrt(df.persist_sse/df.n)
    df.to_csv(os.path.join(HERE,'pf_dist_per_well.csv'),index=False)
    pooled_pf=np.sqrt(df.pf_sse.sum()/df.n.sum()); pooled_per=np.sqrt(df.persist_sse.sum()/df.n.sum())
    print(f'=== exp135 simple-PF per-well distribution | {len(df)} wells | {N_SEEDS} seeds ===')
    print(f'pooled: persist {pooled_per:.4f} | simple-PF {pooled_pf:.4f}')
    print(f'per-well PF RMSE: mean {df.pf_rmse.mean():.3f} median {df.pf_rmse.median():.3f}')

if __name__=='__main__':
    combine() if '--combine' in sys.argv else main_chunk()
