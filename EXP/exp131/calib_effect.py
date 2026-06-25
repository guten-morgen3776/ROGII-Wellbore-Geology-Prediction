import pandas as pd, numpy as np, glob, os
PATHS=sorted(glob.glob('input/train/*__horizontal_well.csv'))
def incl_deg(df):
    dZ=df.Z.diff(); dXY=np.hypot(df.X.diff(),df.Y.diff())
    return np.degrees(np.arctan2(dXY,-dZ))
def make_ref(tvt,gr):
    m=np.isfinite(tvt)&np.isfinite(gr); tvt,gr=tvt[m],gr[m]
    o=np.argsort(tvt);tvt,gr=tvt[o],gr[o]
    u,idx=np.unique(tvt,return_inverse=True)
    g=np.zeros_like(u);c=np.zeros_like(u);np.add.at(g,idx,gr);np.add.at(c,idx,1.0)
    return u,g/c
def lk(t,g,x):
    out=np.interp(x,t,g);out[(x<t.min())|(x>t.max())]=np.nan;return out

per=[]; P_r0=[]; P_r1=[]; P_dk=[]; P_mdps=[]
for hp in PATHS:
    wid=os.path.basename(hp).split('__')[0]
    df=pd.read_csv(hp); df['incl']=incl_deg(df)
    tw=pd.read_csv(hp.replace('__horizontal_well','__typewell'))
    Tb,Gb=make_ref(tw.TVT.values,tw.GR.values)
    if len(Tb)<5: continue
    hor=df.incl.values>=85
    # ① calibration data = own KNOWN LATERAL (same tool, same environment as eval), pre-PS
    kn=df[(df.incl.values>=85)&df.TVT_input.notna()&df.GR.notna()]
    if len(kn)<20: continue
    rk = kn.GR.values - lk(Tb,Gb,kn.TVT.values)
    rk = rk[np.isfinite(rk)]
    if len(rk)<20: continue
    dk = np.median(rk)                       # Δ_known  (leak-free, from pre-PS)
    # eval zone, true TVT (train ground truth, for measuring effect)
    ev=df[(df.incl.values>=85)&df.TVT_input.isna()&df.GR.notna()]
    if len(ev)<10: continue
    r0 = ev.GR.values - lk(Tb,Gb,ev.TVT.values)   # raw typewell residual
    m=np.isfinite(r0); r0=r0[m]
    if len(r0)<10: continue
    r1 = r0 - dk                                   # ①-corrected residual
    de = np.median(r0)                             # Δ_eval (oracle, for stability diagnostic)
    mdps = (ev.MD.values[m] - kn.MD.max())         # along-hole distance into eval zone
    per.append(dict(wid=wid, dk=dk, de=de, n_kn=len(rk), n_ev=len(r0),
        bias_raw=np.mean(r0), bias_corr=np.mean(r1),
        rmse_raw=np.sqrt(np.mean(r0**2)), rmse_corr=np.sqrt(np.mean(r1**2)),
        std=np.std(r0)))
    P_r0.append(r0); P_r1.append(r1); P_dk.append(np.full(len(r0),dk)); P_mdps.append(mdps)
Pw=pd.DataFrame(per); Pw.to_csv('EXP/exp131/calib_per_well.csv',index=False)
r0=np.concatenate(P_r0); r1=np.concatenate(P_r1); dk=np.concatenate(P_dk); mdps=np.concatenate(P_mdps)

print('=== n wells', len(Pw), ' n eval points', len(r0))
print()
print('--- STABILITY: does pre-PS offset Δ_known predict eval offset Δ_eval? ---')
c=np.corrcoef(Pw.dk,Pw.de)[0,1]
sl=np.polyfit(Pw.dk,Pw.de,1)
print('  corr(Δ_known, Δ_eval) = %.3f   (slope %.2f, intercept %.2f)'%(c,sl[0],sl[1]))
print('  |Δ_known| mean %.2f  |Δ_eval| mean %.2f  |Δ_eval-Δ_known| mean %.2f'%(Pw.dk.abs().mean(),Pw.de.abs().mean(),(Pw.de-Pw.dk).abs().mean()))
print()
print('--- POOLED eval GR-match RMSE (the metric ① can move via per-well bias) ---')
print('  raw typewell      : %.3f API'%np.sqrt(np.mean(r0**2)))
print('  ① full correction : %.3f API'%np.sqrt(np.mean(r1**2)))
# optimal shrink alpha
a=np.sum(r0*dk)/np.sum(dk**2)
print('  optimal shrink α* = %.2f  -> RMSE %.3f API'%(a, np.sqrt(np.mean((r0-a*dk)**2))))
print()
print('--- per-well (does ① help each well?) ---')
imp=(Pw.rmse_corr<Pw.rmse_raw)
print('  wells improved: %d/%d (%.0f%%)   mean ΔRMSE(corr-raw) %+.3f'%(imp.sum(),len(Pw),100*imp.mean(),(Pw.rmse_corr-Pw.rmse_raw).mean()))
print('  mean |bias| raw %.2f -> corr %.2f'%(Pw.bias_raw.abs().mean(),Pw.bias_corr.abs().mean()))
print()
print('--- effect vs distance into eval zone (along-hole ft from PS) ---')
for lo,hi in [(0,500),(500,1500),(1500,3000),(3000,1e9)]:
    m=(mdps>=lo)&(mdps<hi)
    if m.sum()<100: continue
    print('  %5d-%-5.0f ft | n=%7d | raw %.2f  ①%.2f  α*%.2f'%(lo,hi,m.sum(),
        np.sqrt(np.mean(r0[m]**2)),np.sqrt(np.mean(r1[m]**2)),np.sqrt(np.mean((r0[m]-a*dk[m])**2))))
