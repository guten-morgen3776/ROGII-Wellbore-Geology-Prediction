"""exp134 level-registration predictor (honest 773-well pooled RMSE).

Faithful to the user's design: use the pre-PS LATERAL GR(TVT) window as the most-local, same-tool
reference to register the eval-zone level against a persistence prior. MAP estimate per eval point:
    t_hat = argmin_t [ ((GR_lat(t) - GR_obs)/sigma_gr)^2 + ((t - TVT_PS)/sigma_prior(d))^2 ]
sigma_prior(d) optionally decays with MD-distance-from-PS (reference de-correlates far from PS).

To ISOLATE the reference's contribution, the identical registration is run with the typewell
reference (reg_tw_*). Window-size variants of the lateral reference are also compared.

Predicts ALL eval points (TVT_input.isna); persistence default where not lateral / GR missing, so
pooled persistence == official 15.9099 (sanity). Registration is a delta on top.

Usage: python EXP/exp134/predict134.py [N]
"""
import os, glob, sys, time
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..', 'input', 'train'))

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

def register(Tr,Gr, gr_obs, tvt_ps, dPS, sigma_gr, sigma_prior, decay=None):
    """MAP registration. Returns predicted TVT array (len of gr_obs).
    decay: None -> constant sigma_prior. else 'ramp' -> sigma_prior * max(0.1, 1-dPS/2000)."""
    if Tr is None: return np.full(len(gr_obs), tvt_ps)
    grid=np.arange(tvt_ps-30, tvt_ps+30+1e-9, 0.5)
    eg=np.interp(grid, Tr, Gr)                       # clamped outside band -> flat
    gr_term=((eg[None,:]-gr_obs[:,None])/sigma_gr)**2   # (n, G)
    if decay=='ramp':
        sp=sigma_prior*np.maximum(0.1, 1-dPS/2000.0)    # (n,)
        prior=((grid[None,:]-tvt_ps)/sp[:,None])**2
    else:
        prior=((grid[None,:]-tvt_ps)/sigma_prior)**2    # (G,) broadcast
    score=gr_term+prior
    return grid[np.argmin(score,axis=1)]

def smooth_register(Tr,Gr, gr_obs, tvt_ps, dPS, md, sigma_gr, sp, win_ft, alpha=1.0, ramp=True):
    """Windowed level registration: per-point MAP correction, running-median smoothed over win_ft
    (averages the ~9.5-API nugget down by sqrt(N) -> a LEVEL estimate, not point positioning),
    anchored to 0 at PS, optionally ramped down with PS distance, blended by alpha."""
    if Tr is None: return np.full(len(gr_obs), tvt_ps)
    t_hat=register(Tr,Gr, gr_obs, tvt_ps, dPS, sigma_gr, sp, None)
    corr=t_hat-tvt_ps
    o=np.argsort(md); inv=np.argsort(o)
    cs=pd.Series(corr[o]).rolling(window=max(3,int(win_ft)), center=True, min_periods=3).median().values[inv]
    cs=np.where(np.isfinite(cs), cs, 0.0)
    if ramp: cs=cs*np.maximum(0.1, 1-dPS/3000.0)
    return tvt_ps + alpha*cs

# strategies: (name, ref_key, sigma_prior, decay)
SIGMAS=[1.0,2.0,4.0,8.0,16.0]
def build_strats():
    s=[]
    for sp in SIGMAS:
        s.append((f'lat_sp{sp:g}','lat_full',sp,None))
        s.append((f'tw_sp{sp:g}', 'tw',      sp,None))
    s.append(('lat_ramp_sp8','lat_full',8.0,'ramp'))
    s.append(('lat_ramp_sp16','lat_full',16.0,'ramp'))
    s.append(('lat_w300_sp4','lat_w300',4.0,None))
    s.append(('lat_w1000_sp4','lat_w1000',4.0,None))
    s.append(('lat_w300_sp8','lat_w300',8.0,None))
    return s
STRATS=build_strats()

def process_well(wid):
    hw=pd.read_csv(os.path.join(BASE,f'{wid}__horizontal_well.csv'))
    tw=pd.read_csv(os.path.join(BASE,f'{wid}__typewell.csv'))
    hw['incl']=incl_deg(hw)
    Ttw,Gtw=make_ref(tw.TVT.values, tw.GR.values)
    kn=hw[hw.TVT_input.notna()]
    if len(kn)<5 or Ttw is None: return None
    last=kn.iloc[-1]; tvt_ps=float(last.TVT_input); md_ps=float(last.MD)
    # pre-PS lateral reference (full + windowed)
    latm=(hw.incl.values>=85)&hw.TVT_input.notna().values&hw.GR.notna().values
    lat=hw[latm]
    refs={'tw':(Ttw,Gtw)}
    if len(lat)>=5:
        Tl,Gl=make_ref(lat.TVT_input.values, lat.GR.values); refs['lat_full']=(Tl,Gl)
        for w,key in [(300,'lat_w300'),(1000,'lat_w1000')]:
            sub=lat[lat.MD.values>=md_ps-w]
            T,G=make_ref(sub.TVT_input.values, sub.GR.values) if len(sub)>=3 else (Tl,Gl)
            refs[key]=(T if T is not None else Tl, G if G is not None else Gl)
        # per-well sigma_gr = scatter of lateral GR around its TVT-binned mean (the nugget)
        gl_at=np.interp(lat.TVT_input.values, Tl, Gl)
        sigma_gr=float(np.clip(np.std(lat.GR.values-gl_at),5.0,30.0))
    else:
        refs['lat_full']=refs['lat_w300']=refs['lat_w1000']=(None,None); sigma_gr=12.0
    # eval = ALL post-PS points
    ev=hw[hw.TVT_input.isna()]
    if len(ev)==0: return None
    true=ev.TVT.values.astype(float)
    pred_base=np.full(len(ev), tvt_ps)             # persistence default
    out={}
    out['persist']=(float(np.sum((true-pred_base)**2)), len(true))
    # registerable subset: lateral + GR observed
    reg_mask=(ev.incl.values>=85)&ev.GR.notna().values
    dPS=ev.MD.values.astype(float)-md_ps
    gr_obs=ev.GR.values.astype(float)
    md_ev=ev.MD.values.astype(float)
    for name,refkey,sp,decay in STRATS:
        Tr,Gr=refs.get(refkey,(None,None))
        pred=pred_base.copy()
        if Tr is not None and reg_mask.any():
            pred[reg_mask]=register(Tr,Gr, gr_obs[reg_mask], tvt_ps, dPS[reg_mask], sigma_gr, sp, decay)
        out[name]=(float(np.sum((true-pred)**2)), len(true))
    # smoothed/windowed level-registration (fairest test of "level registration")
    for name,refkey,sp,win in [('lat_sm150','lat_full',8.0,150),('lat_sm400','lat_full',8.0,400),
                                ('lat_sm150_sp16','lat_full',16.0,150),('tw_sm150','tw',8.0,150)]:
        Tr,Gr=refs.get(refkey,(None,None))
        pred=pred_base.copy()
        if Tr is not None and reg_mask.any():
            pred[reg_mask]=smooth_register(Tr,Gr, gr_obs[reg_mask], tvt_ps, dPS[reg_mask], md_ev[reg_mask],
                                           sigma_gr, sp, win, alpha=1.0, ramp=True)
        out[name]=(float(np.sum((true-pred)**2)), len(true))
    # also: early-zone-only effect (PS dist<500) for the best lateral strat sweep -> store separately
    early=reg_mask&(dPS<500)
    if early.any():
        for tag,refkey in [('persist_early','tw'),('lat_sp8_early','lat_full'),('tw_sp8_early','tw')]:
            if tag=='persist_early':
                pe=pred_base[early]
            else:
                Tr,Gr=refs.get(refkey,(None,None))
                pe=register(Tr,Gr, gr_obs[early], tvt_ps, dPS[early], sigma_gr, 8.0, None) if Tr is not None else pred_base[early]
            out[tag]=(float(np.sum((true[early]-pe)**2)), int(early.sum()))
    return (wid,out)

def main():
    wells=sorted(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(BASE,'*__horizontal_well.csv')))
    if len(sys.argv)>1 and sys.argv[1].isdigit(): wells=wells[:int(sys.argv[1])]
    rows=[]; t0=time.time()
    for i,wid in enumerate(wells):
        try:
            r=process_well(wid)
        except Exception as e:
            sys.stderr.write(f'{wid} ERR {e!r}\n'); continue
        if r:
            for k,(sse,n) in r[1].items(): rows.append((r[0],k,sse,n))
        if (i+1)%100==0: sys.stderr.write(f'{i+1}/{len(wells)} {time.time()-t0:.0f}s\n')
    df=pd.DataFrame(rows,columns=['wid','strategy','sse','n'])
    df.to_csv(os.path.join(HERE,'predict_per_well.csv'),index=False)
    agg=df.groupby('strategy').agg(sse=('sse','sum'),n=('n','sum'))
    agg['rmse']=np.sqrt(agg.sse/agg.n)
    pe=agg.loc['persist','rmse']
    print(f'\n=== exp134 level-registration | {df.wid.nunique()} wells ===')
    print(f'(sanity) persistence pooled = {pe:.4f}   [official flat = 15.9099]')
    print('\n--- POOLED RMSE over ALL eval points (delta vs persistence) ---')
    main_order=['persist']+[s[0] for s in STRATS]+['lat_sm150','lat_sm400','lat_sm150_sp16','tw_sm150']
    for k in main_order:
        if k not in agg.index: continue
        rm=agg.loc[k,'rmse']
        print(f'  {k:16s} {rm:8.4f}   {"" if k=="persist" else f"{rm-pe:+.4f}"}')
    print('\n--- EARLY ZONE only (PS dist<500ft, lateral+GR) pooled RMSE ---')
    if 'persist_early' in agg.index:
        pee=agg.loc['persist_early','rmse']
        for k in ['persist_early','tw_sp8_early','lat_sp8_early']:
            if k in agg.index:
                rm=agg.loc[k,'rmse']
                print(f'  {k:16s} {rm:8.4f}   {"" if k=="persist_early" else f"{rm-pee:+.4f}"}  (n={int(agg.loc[k,"n"])})')
    agg.to_csv(os.path.join(HERE,'predict_results.csv'))
    print('\nsaved predict_per_well.csv, predict_results.csv')

if __name__=='__main__':
    main()
