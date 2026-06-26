"""exp134 analysis: pre-PS LATERAL GR window as the most-local level-registration reference.

Distinct from exp130/131 which used the BUILD section (at the heel, ~3km laterally from eval
points). Here the reference is the pre-PS LATERAL (incl>=85 & TVT_input known) = the GR window
*immediately adjacent* to the early eval zone, same tool, same TVT level.

Outputs (single pass over 773 wells):
  A. Premise: TVT overlap of pre-PS lateral vs eval zone; coverage; drift of eval TVT from PS.
  B. Distance decay: GR residual (obs - ref(true TVT)) vs MD-distance-from-PS, for 3 references
     (pre-PS lateral / build / typewell). Uses TRUE eval TVT (train ground truth) -> oracle ref quality.
  C. Along-lateral GR variogram at fixed TVT: semivariance vs MD-lag (correlation length).

Usage: python EXP/exp134/analyze134.py [N]   (N = limit #wells for a quick check)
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

def lk(t,g,x):
    if t is None: return np.full_like(x,np.nan)
    out=np.interp(x,t,g); out[(x<t.min())|(x>t.max())]=np.nan; return out

def main():
    paths=sorted(glob.glob(os.path.join(BASE,'*__horizontal_well.csv')))
    if len(sys.argv)>1 and sys.argv[1].isdigit(): paths=paths[:int(sys.argv[1])]
    # accumulators
    prem=[]   # per-well premise rows
    # distance-decay residual arrays (pooled points)
    D=[]; R_lat=[]; R_build=[]; R_tw=[]; COV_lat=[]; COV_build=[]
    # along-lateral variogram at fixed TVT: (lag, semivar) accumulators per lag bin
    vg_edges=np.array([0,50,100,200,400,800,1600,3200,6400,1e9])
    vg_sum=np.zeros(len(vg_edges)-1); vg_cnt=np.zeros(len(vg_edges)-1)
    t0=time.time()
    for k,hp in enumerate(paths):
        wid=os.path.basename(hp).split('__')[0]
        df=pd.read_csv(hp); df['incl']=incl_deg(df)
        tw=pd.read_csv(hp.replace('__horizontal_well','__typewell'))
        Ttw,Gtw=make_ref(tw.TVT.values, tw.GR.values)
        hor=df.incl.values>=85; il=np.argmax(hor) if hor.any() else len(df)
        build=df.iloc[:il]
        Tb,Gb=make_ref(build.TVT_input.values, build.GR.values)  # build, known-only (leak-free)
        # pre-PS lateral = horizontal AND known
        latm=(df.incl.values>=85)&df.TVT_input.notna().values&df.GR.notna().values
        lat=df[latm]
        Tl,Gl=make_ref(lat.TVT_input.values, lat.GR.values)      # pre-PS lateral ref (leak-free)
        kn=df[df.TVT_input.notna()]
        if len(kn)<5 or Tl is None or Ttw is None: continue
        last=kn.iloc[-1]; last_tvt=float(last.TVT_input); last_MD=float(last.MD)
        # eval zone lateral points with GR + true TVT
        evm=df.TVT_input.isna().values&(df.incl.values>=85)&df.GR.notna().values&np.isfinite(df.TVT.values)
        ev=df[evm]
        if len(ev)<10: continue
        te=ev.TVT.values.astype(float); ge=ev.GR.values.astype(float)
        dPS=ev.MD.values.astype(float)-last_MD
        # references at TRUE eval TVT
        gl=lk(Tl,Gl,te); gb=lk(Tb,Gb,te); gt=lk(Ttw,Gtw,te)
        cov_lat=np.isfinite(gl); cov_build=np.isfinite(gb)
        # premise stats
        lat_lo,lat_hi=Tl.min(),Tl.max()
        in_band=((te>=lat_lo)&(te<=lat_hi)).mean()
        prem.append(dict(wid=wid, n_lat=len(lat), n_ev=len(ev),
            lat_span=lat_hi-lat_lo, ev_span=te.max()-te.min(),
            lat_lo=lat_lo, lat_hi=lat_hi, tvt_ps=last_tvt,
            ev_tvt_lo=te.min(), ev_tvt_hi=te.max(),
            drift_med=np.median(np.abs(te-last_tvt)), drift_max=np.max(np.abs(te-last_tvt)),
            cov_lat=in_band, cov_build=np.isfinite(gb).mean(),
            build_span=(Tb.max()-Tb.min()) if Tb is not None else np.nan))
        # accumulate distance-decay residuals (typewell ~always covers; keep all, NaN where uncovered)
        D.append(dPS); R_lat.append(ge-gl); R_build.append(ge-gb); R_tw.append(ge-gt)
        COV_lat.append(cov_lat); COV_build.append(cov_build)
        # along-lateral variogram at fixed TVT: use full lateral (pre-PS lateral + eval), true TVT + GR
        allm=(df.incl.values>=85)&df.GR.notna().values&np.isfinite(df.TVT.values)
        al=df[allm]
        if len(al)>30:
            mdv=al.MD.values.astype(float); tvtv=al.TVT.values.astype(float); grv=al.GR.values.astype(float)
            # subsample pairs for speed: random-ish via strided index pairs
            n=len(al); step=max(1,n//400)
            idx=np.arange(0,n,step)
            for a in idx:
                lagv=np.abs(mdv[a]-mdv); dtv=np.abs(tvtv[a]-tvtv)
                sel=(dtv<0.5)&(lagv>0)
                if not sel.any(): continue
                gd2=0.5*(grv[a]-grv[sel])**2
                lags=lagv[sel]
                bi=np.clip(np.digitize(lags,vg_edges)-1,0,len(vg_sum)-1)
                np.add.at(vg_sum,bi,gd2); np.add.at(vg_cnt,bi,1.0)
        if (k+1)%100==0: sys.stderr.write(f'{k+1}/{len(paths)} {time.time()-t0:.0f}s\n')
    P=pd.DataFrame(prem)
    D=np.concatenate(D); R_lat=np.concatenate(R_lat); R_build=np.concatenate(R_build); R_tw=np.concatenate(R_tw)
    COV_lat=np.concatenate(COV_lat); COV_build=np.concatenate(COV_build)
    np.savez(os.path.join(HERE,'decay.npz'), D=D, R_lat=R_lat, R_build=R_build, R_tw=R_tw,
             COV_lat=COV_lat, COV_build=COV_build, vg_edges=vg_edges, vg_sum=vg_sum, vg_cnt=vg_cnt)
    P.to_csv(os.path.join(HERE,'premise.csv'),index=False)

    def stat(x):
        x=x[np.isfinite(x)]; return np.sqrt(np.mean(x**2)), np.mean(np.abs(x))
    print(f'\n=== exp134 | {len(P)} wells | {len(D)} eval points ===')
    print('\n--- A. PREMISE: pre-PS lateral TVT band vs eval zone ---')
    print(f'pre-PS lateral TVT span (ft): median {P.lat_span.median():.1f}  (IQR {P.lat_span.quantile(.25):.1f}-{P.lat_span.quantile(.75):.1f})')
    print(f'build TVT span (ft):          median {P.build_span.median():.1f}')
    print(f'eval zone TVT span (ft):      median {P.ev_span.median():.1f}')
    print(f'eval drift |TVT-TVT_PS| median (ft): median-of-wells {P.drift_med.median():.2f} ; max-per-well median {P.drift_max.median():.1f}')
    print(f'frac eval points within pre-PS lateral TVT band: mean {P.cov_lat.mean()*100:.1f}%  median {P.cov_lat.median()*100:.1f}%')
    print(f'frac eval points within build       TVT band: mean {P.cov_build.mean()*100:.1f}%  median {P.cov_build.median()*100:.1f}%')
    print(f'wells with >50% lateral coverage: {(P.cov_lat>0.5).mean()*100:.1f}%   >80%: {(P.cov_lat>0.8).mean()*100:.1f}%')

    print('\n--- B. DISTANCE DECAY: GR residual @ TRUE eval TVT, by MD-distance-from-PS ---')
    print('   (residual = GR_obs - GR_ref(true TVT); lower=better; lateral only where it covers)')
    edges=np.array([0,100,250,500,1000,2000,3000,5000,1e9])
    print(f'{"PSdist[ft]":>12} | {"n":>8} | {"cov_lat%":>8} | {"lat RMSE":>9} | {"build RMSE":>10} | {"tw RMSE":>8} | {"lat-tw":>7}')
    for b in range(len(edges)-1):
        m=(D>=edges[b])&(D<edges[b+1])
        if m.sum()<50: continue
        clat=COV_lat[m].astype(bool)
        # compare lateral vs typewell on the SAME covered subset (fair), and report tw on all
        rl,_=stat(R_lat[m][clat]); rb,_=stat(R_build[m][COV_build[m].astype(bool)]); rt,_=stat(R_tw[m])
        rt_cov,_=stat(R_tw[m][clat])  # tw on lateral-covered subset for fair lat-tw delta
        lab=f'{edges[b]:.0f}-{edges[b+1]:.0f}' if edges[b+1]<1e9 else f'{edges[b]:.0f}+'
        print(f'{lab:>12} | {m.sum():8d} | {clat.mean()*100:7.1f} | {rl:9.2f} | {rb:10.2f} | {rt:8.2f} | {rl-rt_cov:+7.2f}')

    print('\n--- C. ALONG-LATERAL GR variogram at fixed TVT (|dTVT|<0.5) ---')
    print('   (semivariance vs MD lag; sqrt(2*semivar)=expected |GR diff| of a ref at that lag)')
    cent=[25,75,150,300,600,1200,2400,4800,9600]
    print(f'{"MDlag[ft]":>12} | {"n_pairs":>9} | {"sqrt(2*semivar) API":>18}')
    for b in range(len(vg_edges)-1):
        if vg_cnt[b]<100: continue
        sv=vg_sum[b]/vg_cnt[b]
        lab=f'{vg_edges[b]:.0f}-{vg_edges[b+1]:.0f}' if vg_edges[b+1]<1e9 else f'{vg_edges[b]:.0f}+'
        print(f'{lab:>12} | {vg_cnt[b]:9.0f} | {np.sqrt(2*sv):18.2f}')
    print('\nsaved decay.npz, premise.csv')

if __name__=='__main__':
    main()
