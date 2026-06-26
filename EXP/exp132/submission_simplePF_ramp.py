"""
exp132 SUBMISSION — simple PF with `ramp` combined reference (own-build x typewell).

A/B toggle:
  USE_RAMP = True  -> PF likelihood reference = ramp(own-build x typewell)  [exp132 honest CV -0.49 vs tw]
  USE_RAMP = False -> typewell reference = faithful canonical simple PF (exp011 predict_min)
Everything else (128-seed lik-ensemble scale=5 / physical model for visible wells) is IDENTICAL
to the canonical simple PF => the LB delta isolates ramp's effect.

The ramp reference is built ENTIRELY from each well's OWN files (its build section + its
typewell) -> NO external dataset needed beyond the competition data.
"""
import os, glob, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')

# ===================== CONFIG =====================
USE_RAMP     = True     # True = ramp (own-build x typewell) ; False = typewell baseline (canonical exp011)
N_SEEDS      = 128      # deployed standard
PF_SCALE     = 5.0      # lik-ensemble scale (canonical)
RAMP_D       = 2400.0   # w(d)=clip(1-d/RAMP_D,0,1), d=lateral dist from heel  (exp132 best)
FORCE_HIDDEN = False    # debug: treat visible wells as hidden too (exercises PF path locally)

def find_input_dir():
    cands=['/kaggle/input/rogii-wellbore-geology-prediction',
           '/kaggle/input/competitions/rogii-wellbore-geology-prediction']
    try:
        here=os.path.dirname(os.path.abspath(__file__))
        cands.append(os.path.abspath(os.path.join(here,'..','..','input')))
    except NameError: pass
    cands.append(os.path.join(os.getcwd(),'input'))
    for c in cands:
        if os.path.isfile(os.path.join(c,'sample_submission.csv')):
            print(f'INPUT_DIR={c}'); return c
    hits=glob.glob('/kaggle/input/**/sample_submission.csv',recursive=True)
    if hits:
        d=os.path.dirname(hits[0]); print(f'Discovered INPUT_DIR={d}'); return d
    raise FileNotFoundError('Cannot locate competition data')

def load_well(wid, base):
    hw=pd.read_csv(os.path.join(base,f'{wid}__horizontal_well.csv'))
    tw=pd.read_csv(os.path.join(base,f'{wid}__typewell.csv'))
    return hw,tw

def tvt_from_contacts(hw_tr, tw_tr, ref_col='EGFDU'):
    tw_g=tw_tr.dropna(subset=['Geology'])
    ref_tvt=tw_g[tw_g['Geology']==ref_col]['TVT'].min()
    if np.isnan(ref_tvt):
        ref_col=tw_g['Geology'].iloc[0]; ref_tvt=tw_g[tw_g['Geology']==ref_col]['TVT'].min()
    offset=(hw_tr['TVT']-(ref_tvt-(hw_tr['Z']-hw_tr[ref_col]))).mean()
    return ref_tvt-(hw_tr['Z']-hw_tr[ref_col])+offset

def incl_deg(df):
    dZ=df['Z'].diff(); dXY=np.hypot(df['X'].diff(),df['Y'].diff())
    return np.degrees(np.arctan2(dXY,-dZ))
def make_ref(tvt,gr):
    m=np.isfinite(tvt)&np.isfinite(gr); tvt,gr=tvt[m],gr[m]
    if len(tvt)<2: return None,None
    o=np.argsort(tvt);tvt,gr=tvt[o],gr[o]
    u,idx=np.unique(tvt,return_inverse=True)
    g=np.zeros_like(u);c=np.zeros_like(u);np.add.at(g,idx,gr);np.add.at(c,idx,1.0)
    return u,g/c

def ramp_weights(hw):
    """own-build ref (Ta,Ga) + per-eval ramp weights w(d). Returns (None,None,None) if no build section."""
    incl=incl_deg(hw).values
    hor=incl>=85; il=int(np.argmax(hor)) if hor.any() else len(hw)
    build=hw.iloc[:il]
    Ta,Ga=make_ref(build['TVT_input'].values, build['GR'].values)  # build is pre-PS -> TVT_input known (leak-free)
    if Ta is None or len(build)==0: return None,None,None
    ev=hw[hw['TVT_input'].isna()]
    bx,by=build['X'].values,build['Y'].values
    d=np.sqrt((ev['X'].values[:,None]-bx[None,:])**2+(ev['Y'].values[:,None]-by[None,:])**2).min(axis=1)
    return Ta,Ga,np.clip(1-d/RAMP_D,0,1)

def run_particle_filter(hw, tw, Ta, Ga, w_steps, n_particles=500, seed=42):
    tw_s=tw.sort_values('TVT'); tw_tvt=tw_s['TVT'].values.astype(float)
    tw_gr=tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)
    kn=hw[hw['TVT_input'].notna()]; ev=hw[hw['TVT_input'].isna()]
    if len(ev)==0: return hw['TVT_input'].values.astype(float).copy(),0.0
    last=kn.iloc[-1]; last_tvt=float(last['TVT_input']); last_Z=float(last['Z']); last_MD=float(last['MD'])
    tw_at_k=np.interp(kn['TVT_input'].values,tw_tvt,tw_gr)
    gs=float(np.clip(np.nanstd(kn['GR'].fillna(0).values-tw_at_k),10.,60.))
    tail=kn.tail(30); dt=np.diff(tail['TVT_input'].values); dz=np.diff(tail['Z'].values); dm=np.diff(tail['MD'].values)
    m=dm>0; ir=float(np.median((dt+dz)[m]/dm[m])) if m.sum()>=3 else 0.0
    N=n_particles; rng=np.random.default_rng(seed)
    pos=last_tvt+last_Z+2.0*rng.standard_normal(N); rate=ir+0.01*rng.standard_normal(N); w=np.ones(N)/N
    MOM=0.998;VN=0.002;PN=0.005;RP=0.1;RR=0.001;RESAMP=0.5
    md_v=ev['MD'].values.astype(float); z_v=ev['Z'].values.astype(float)
    gr_v=hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float)[ev.index]
    has_b = Ta is not None and w_steps is not None
    if has_b: a0,a1=Ta[0],Ta[-1]
    out=hw['TVT_input'].values.astype(float).copy(); res=np.empty(len(ev)); prev=last_MD; ll=0.0
    for i in range(len(ev)):
        dm_step=max(md_v[i]-prev,1.0)
        rate=MOM*rate+VN*rng.standard_normal(N); pos=pos+rate*dm_step+PN*rng.standard_normal(N)
        tvt_p=np.clip(pos-z_v[i],tw_tvt[0]-100,tw_tvt[-1]+100); pos=tvt_p+z_v[i]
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
    out[list(ev.index)]=res; return out, ll

def run_pf_lik_ensemble(hw, tw, Ta, Ga, w_steps, n_particles=500, n_seeds=N_SEEDS, scale=PF_SCALE):
    preds=[];liks=[]
    for s in range(n_seeds):
        p,ll=run_particle_filter(hw,tw,Ta,Ga,w_steps,n_particles=n_particles,seed=s)
        preds.append(p);liks.append(ll)
    liks=np.array(liks); wts=np.exp((liks-liks.max())/scale); wts/=wts.sum()
    return (wts[:,None]*np.stack(preds,0)).sum(0)

def main():
    INPUT_DIR=find_input_dir(); TRAIN=os.path.join(INPUT_DIR,'train'); TEST=os.path.join(INPUT_DIR,'test')
    test_wells=sorted(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(TEST,'*__horizontal_well.csv')))
    sample=pd.read_csv(os.path.join(INPUT_DIR,'sample_submission.csv'))
    sample['well']=sample['id'].str[:8]; sample['row_idx']=sample['id'].str[9:].astype(int)
    train_wids=set(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(TRAIN,'*__horizontal_well.csv')))
    print(f'mode: {"RAMP" if USE_RAMP else "TYPEWELL baseline"} | seeds={N_SEEDS} scale={PF_SCALE} | test wells={len(test_wells)}')
    rows=[]
    for wid in test_wells:
        hw_te,tw_te=load_well(wid,TEST); tvt_phys=None; hw_tr=None; tw_tr=None
        if (not FORCE_HIDDEN) and wid in train_wids:
            try:
                hw_tr,tw_tr=load_well(wid,TRAIN); hw_te['TVT_input']=hw_tr['TVT_input'].values
                tvt_phys=tvt_from_contacts(hw_tr,tw_tr)
            except Exception as e: print(f'  {wid} phys failed: {e}'); tvt_phys=None
        if tvt_phys is None:  # hidden well -> simple PF (with ramp if USE_RAMP)
            tw_ref=tw_tr if tw_tr is not None else tw_te
            if USE_RAMP: Ta,Ga,w_steps=ramp_weights(hw_te)
            else: Ta,Ga,w_steps=None,None,None
            try:
                tvt_pred=run_pf_lik_ensemble(hw_te,tw_ref,Ta,Ga,w_steps,n_particles=500,n_seeds=N_SEEDS,scale=PF_SCALE)
            except Exception as e:
                print(f'  {wid} PF failed: {e}')
                lk=hw_te['TVT_input'].dropna(); lv=float(lk.iloc[-1]) if len(lk)>0 else 0.0
                tvt_pred=hw_te['TVT_input'].fillna(lv).values.astype(float)
        ws=sample[sample['well']==wid]
        for _,row in ws.iterrows():
            ridx=int(row['row_idx'])
            tvt_val=float(tvt_phys.iloc[ridx]) if tvt_phys is not None else float(tvt_pred[ridx])
            rows.append({'id':row['id'],'tvt':tvt_val})
        print(f'  {wid}: {"phys" if tvt_phys is not None else "PF-"+("ramp" if USE_RAMP else "tw")} ({len(ws)} rows)')
    sub=pd.DataFrame(rows); sub.to_csv('submission.csv',index=False)
    print(f'\nDone: {len(sub)} rows -> submission.csv'); print(sub.head())

if __name__=='__main__':
    main()
