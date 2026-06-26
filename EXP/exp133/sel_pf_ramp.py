"""exp133: integrate exp132 `ramp` combined reference into the BEST PF (selector-PF,
faithful to pub_nb/lb8-781-rogii-sel15-spread3).  honest 773 pooled RMSE, two arms:
  - 'tw'   : selector-PF with typewell reference (faithful baseline)
  - 'ramp' : same selector-PF but PF likelihood reference = ramp(own-build x typewell)
Selector (n_eval/z_span variant), beam, hold(persistence) are IDENTICAL across arms;
only the PF likelihood reference changes -> isolates ramp's effect on the deployed best PF.

Question: does ramp's gain survive on top of 128-seed lik-ensemble + persistence-hold
(the strongest divergence handling)? exp132 found ramp's gain was ~83% divergent-rescue.
"""
import os
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v,'1')
import glob, sys, time
import numpy as np, pandas as pd
from scipy.signal import savgol_filter
import warnings; warnings.filterwarnings('ignore')

HERE=os.path.dirname(os.path.abspath(__file__))
BASE=os.path.abspath(os.path.join(HERE,'..','..','input','train'))
N_SEEDS=int(os.environ.get('NSEEDS','128'))
RAMP_D=2400.0   # ramp scale (exp132 best)

# ---- selector config (faithful to sel15-spread3) ----
SEL_N_EVAL_THR=4840.0
SEL_Z_SPAN_THR=(136.73000000000016,185.5133333333342)
SEL_BIN_VARIANTS={0:"pf_scale_5_hold_0.2",1:"pf_scale_3_hold_0.15",
    2:"pf_scale_12_beam_0.2_hold_0.15",3:"pf_scale_5_hold_0.15",
    4:"pf_scale_5_beam_0.05_hold_0.05",5:"pf_scale_12_beam_0.2_hold_0.05"}
SEL_GLOBAL="pf_scale_8_hold_0.2"
SEL_SCALES=(3.0,5.0,8.0,12.0)
BEAM_CONFIGS=[(10,20.,144.,2),(10,8.,64.,2),(8,35.,220.,1),(10,14.,90.,5),(20,4.,36.,3),
    (12,12.,100.,3),(15,25.,180.,2),(20,30.,200.,2),(15,10.,80.,4),(25,6.,50.,3),
    (10,40.,300.,1),(12,18.,120.,5),(30,8.,70.,2),(10,50.,400.,0)]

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

def pf_single(md_v,z_v,gr_v,tw_tvt,tw_gr,Ta,Ga,w_steps,gs,last_tvt,last_Z,last_MD,ir,
              n_particles=500,seed=42):
    N=n_particles; rng=np.random.default_rng(seed)
    pos=last_tvt+last_Z+2.0*rng.standard_normal(N); rate=ir+0.01*rng.standard_normal(N); w=np.ones(N)/N
    MOM=0.998;VN=0.002;PN=0.005;RP=0.1;RR=0.001;RESAMP=0.5
    lo_c,hi_c=tw_tvt[0]-100,tw_tvt[-1]+100
    has_b=Ta is not None and w_steps is not None
    if has_b: a0,a1=Ta[0],Ta[-1]
    res=np.empty(len(md_v)); prev=last_MD; ll=0.0
    for i in range(len(md_v)):
        dm=max(md_v[i]-prev,1.0)
        rate=MOM*rate+VN*rng.standard_normal(N); pos=pos+rate*dm+PN*rng.standard_normal(N)
        tvt_p=np.clip(pos-z_v[i],lo_c,hi_c); pos=tvt_p+z_v[i]
        eg=np.interp(tvt_p,tw_tvt,tw_gr)
        if has_b:
            wi=w_steps[i]
            if wi>0:
                eg_b=np.interp(tvt_p,Ta,Ga); cov=(tvt_p>=a0)&(tvt_p<=a1)
                eg=np.where(cov, wi*eg_b+(1-wi)*eg, eg)
        d=(gr_v[i]-eg)/gs; lk=np.maximum(np.exp(-0.5*np.minimum(d**2,600.)),1e-300)
        ll+=np.log(max(float((w*lk).sum()),1e-300)); w=w*lk; ws=w.sum(); w=w/ws if ws>0 else np.ones(N)/N
        if 1.0/(w**2).sum()<RESAMP*N:
            cum=np.cumsum(w); u0=rng.uniform(0,1.0/N)
            idx=np.clip(np.searchsorted(cum,u0+np.arange(N)/N),0,N-1)
            pos=pos[idx]+RP*rng.standard_normal(N); rate=rate[idx]+RR*rng.standard_normal(N); w=np.ones(N)/N
        res[i]=float(np.dot(w,pos-z_v[i])); prev=md_v[i]
    return res,ll

def pf_scales(md_v,z_v,gr_v,tw_tvt,tw_gr,Ta,Ga,w_steps,gs,last_tvt,last_Z,last_MD,ir,
              scales=SEL_SCALES,n_seeds=N_SEEDS):
    preds=[];liks=[]
    for s in range(n_seeds):
        p,ll=pf_single(md_v,z_v,gr_v,tw_tvt,tw_gr,Ta,Ga,w_steps,gs,last_tvt,last_Z,last_MD,ir,seed=s)
        preds.append(p);liks.append(ll)
    arr=np.stack(preds,0); liks=np.array(liks); ln=liks-liks.max()
    out={}
    for sc in scales:
        wts=np.exp(ln/float(sc)); wts/=wts.sum(); out[f"pf_scale_{sc:g}"]=(wts[:,None]*arr).sum(0)
    out["pf_mean"]=arr.mean(0)
    return out

def beam_search(hgr,tw_tvt,tw_gr,last_tvt,bs,mc,es,r):
    n=len(hgr); nt=len(tw_tvt)
    if n==0: return np.array([last_tvt])
    if r>0 and n>max(3,2*r+1):
        win=min(2*r+1, n if n%2==1 else n-1); sgr=savgol_filter(hgr,win,min(2,win-1))
    else: sgr=hgr.copy()
    si=int(np.argmin(np.abs(tw_tvt-last_tvt)))
    MOVES=np.array([-2,-1,0,1,2]); MC=mc*np.array([2.,1.,0.,1.,2.])
    bidx=np.full(bs,si); bcost=np.full(bs,np.inf); bcost[0]=0.; bn=1; result=np.zeros(n)
    for step in range(n):
        gv=sgr[step]; ni=bidx[:bn,None]+MOVES[None,:]; ci=np.clip(ni,0,nt-1)
        valid=(ni>=0)&(ni<nt); gr_e=(gv-tw_gr[ci])**2/es; tot=bcost[:bn,None]+gr_e+MC[None,:]
        tot=np.where(valid,tot,np.inf); ni_f=ni.flatten(); tot_f=tot.flatten(); vf=valid.flatten()
        ni_f=ni_f[vf]; tot_f=tot_f[vf]; order=np.argsort(tot_f); ni_s=ni_f[order]; tot_s=tot_f[order]
        _,first=np.unique(ni_s,return_index=True); ni_u=ni_s[first]; tot_u=tot_s[first]
        kept=min(bs,len(ni_u)); top=np.argpartition(tot_u,min(kept-1,len(tot_u)-1))[:kept]
        top=top[np.argsort(tot_u[top])]; bidx[:kept]=ni_u[top]; bcost[:kept]=tot_u[top]
        if kept<bs: bidx[kept:]=bidx[kept-1]; bcost[kept:]=np.inf
        bn=kept; result[step]=tw_tvt[bidx[0]]
    return result

def parse_variant(name):
    p=name.split('_'); scale=float(p[2]); bw=0.;hw_=0.
    if 'beam' in p: bw=float(p[p.index('beam')+1])
    if 'hold' in p: hw_=float(p[p.index('hold')+1])
    return scale,bw,hw_
def apply_variant(name,pf_by_scale,tvt_beam,last_tvt):
    sc,bw,hw_=parse_variant(name)
    base=pf_by_scale.get(f"pf_scale_{sc:g}", pf_by_scale["pf_scale_8"])
    pred=(1-bw)*base+bw*tvt_beam
    pred=(1-hw_)*pred+hw_*last_tvt
    return pred

def selector_code(hw):
    ev=hw.TVT_input.isna().to_numpy(); n_eval=float(ev.sum())
    ze=hw.loc[ev,'Z'].values.astype(float); zspan=float(np.nanmax(ze)-np.nanmin(ze)) if len(ze) else 0.0
    nb=int(n_eval>SEL_N_EVAL_THR); zb=int(np.searchsorted(SEL_Z_SPAN_THR,zspan,side='right'))
    code=nb+2*zb; return SEL_BIN_VARIANTS.get(code,SEL_GLOBAL)

def process_well(wid):
    try:
        hw=pd.read_csv(os.path.join(BASE,f'{wid}__horizontal_well.csv'))
        tw=pd.read_csv(os.path.join(BASE,f'{wid}__typewell.csv'))
        hw['incl']=incl_deg(hw)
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
        gr_v=hw.GR.interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float)[ev.index]
        true=ev.TVT.values.astype(float)
        # build ref + ramp weights
        hor=hw.incl.values>=85; il=np.argmax(hor) if hor.any() else len(hw)
        build=hw.iloc[:il]; Ta,Ga=make_ref(build.TVT_input.values,build.GR.values)
        if Ta is not None and len(build)>0:
            bx,by=build.X.values,build.Y.values
            d_ev=np.sqrt((ev.X.values[:,None]-bx[None,:])**2+(ev.Y.values[:,None]-by[None,:])**2).min(axis=1)
            w_steps=np.clip(1-d_ev/RAMP_D,0,1)
        else:
            w_steps=None
        # beam (typewell, shared)
        beam_res=[beam_search(gr_v,tw_tvt,tw_gr,last_tvt,bs,mc,es,r) for (bs,mc,es,r) in BEAM_CONFIGS]
        tvt_beam=np.stack(beam_res,0).mean(0)
        variant=selector_code(hw)
        out={}
        rp=true-last_tvt; out['persist']=(float(np.sum(rp**2)),len(true))
        for arm,ws in (('tw',None),('ramp',w_steps)):
            if arm=='ramp' and ws is None:
                out['ramp']=out['tw']; continue
            pf_by_scale=pf_scales(md_v,z_v,gr_v,tw_tvt,tw_gr,Ta,Ga,ws,gs,last_tvt,last_Z,last_MD,ir)
            pred=apply_variant(variant,pf_by_scale,tvt_beam,last_tvt)
            r=true-pred; out[arm]=(float(np.sum(r**2)),len(true))
        return (wid,out)
    except Exception as e:
        return (wid,{'_error':(repr(e),0)})

def main_chunk():
    chunk=int(os.environ.get('CHUNK','0')); nch=int(os.environ.get('NCHUNK','1'))
    wells=sorted(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(BASE,'*__horizontal_well.csv')))
    if len(sys.argv)>1 and sys.argv[1].isdigit(): wells=wells[:int(sys.argv[1])]
    mine=wells[chunk::nch]
    part=os.path.join(HERE,f'sel_pw_part{chunk}.csv'); done=set()
    if os.path.exists(part):
        try: done=set(pd.read_csv(part).wid.unique())
        except Exception: pass
    new=not os.path.exists(part) or os.path.getsize(part)==0
    f=open(part,'a')
    if new: f.write('wid,arm,sse,n\n')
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
        if cnt%5==0: sys.stderr.write(f'[c{chunk}] {cnt}/{len(mine)-len(done)} {time.time()-t0:.0f}s\n'); sys.stderr.flush()
    f.close(); sys.stderr.write(f'[c{chunk}] DONE {cnt} {time.time()-t0:.0f}s\n')

def combine():
    parts=sorted(glob.glob(os.path.join(HERE,'sel_pw_part*.csv')))
    df=pd.concat([pd.read_csv(p) for p in parts],ignore_index=True)
    err=df[df.arm=='_error']
    if len(err): sys.stderr.write(f'errors: {err.wid.nunique()} wells: {list(err.wid)[:5]}\n')
    df=df[df.arm!='_error'].copy(); df['sse']=df.sse.astype(float); df['n']=df.n.astype(int)
    df.to_csv(os.path.join(HERE,'sel_per_well.csv'),index=False)
    agg=df.groupby('arm').agg(sse=('sse','sum'),n=('n','sum')); agg['rmse']=np.sqrt(agg.sse/agg.n)
    agg.to_csv(os.path.join(HERE,'sel_results.csv'))
    print(f'=== exp133 selector-PF + ramp | {df.wid.nunique()} wells | {N_SEEDS} seeds ===')
    tw=agg.loc['tw','rmse'] if 'tw' in agg.index else np.nan
    for k in ['persist','tw','ramp']:
        if k not in agg.index: continue
        rm=agg.loc[k,'rmse']; dl='' if k in('persist','tw') else f'{rm-tw:+.4f}'
        print(f'  {k:8s} {rm:8.4f}   {dl}')

if __name__=='__main__':
    if '--combine' in sys.argv: combine()
    else: main_chunk()
