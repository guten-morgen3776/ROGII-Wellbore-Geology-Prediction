import pandas as pd, numpy as np, glob, os
PY_TRAIN = sorted(glob.glob('input/train/*__horizontal_well.csv'))

def incl_deg(df):
    dZ = df.Z.diff(); dXY = np.hypot(df.X.diff(), df.Y.diff())
    return np.degrees(np.arctan2(dXY, -dZ))

rows=[]
for hp in PY_TRAIN:
    wid = os.path.basename(hp).split('__')[0]
    df = pd.read_csv(hp)
    df['incl']=incl_deg(df)
    # landing index: first time inclination reaches sustained horizontal (>=85)
    hor = df.incl.values>=85
    if hor.any():
        idx_land = np.argmax(hor)
    else:
        idx_land = len(df)
    build = df.iloc[:idx_land]
    lat   = df.iloc[idx_land:]
    known = df.TVT_input.notna()
    evalz = df.TVT_input.isna()
    # build GR available?
    b_gr = build.GR.notna().sum()
    # build TVT span
    if len(build):
        b_lo, b_hi = build.TVT.min(), build.TVT.max()
    else:
        b_lo=b_hi=np.nan
    # lateral / eval TVT spans
    lat_tvt = lat.TVT
    ev_tvt  = df.loc[evalz,'TVT']
    # overlap: fraction of EVAL-zone points whose TVT in build range
    if len(build) and len(ev_tvt):
        ov = ((ev_tvt>=b_lo)&(ev_tvt<=b_hi)).mean()
    else:
        ov = np.nan
    # overlap for all lateral known too
    tw = pd.read_csv(hp.replace('__horizontal_well','__typewell'))
    rows.append(dict(wid=wid, n=len(df), idx_land=idx_land, n_build=len(build), b_gr=b_gr,
        build_tvt_lo=b_lo, build_tvt_hi=b_hi, build_tvt_span=(b_hi-b_lo) if len(build) else np.nan,
        n_eval=int(evalz.sum()), eval_tvt_lo=ev_tvt.min() if len(ev_tvt) else np.nan,
        eval_tvt_hi=ev_tvt.max() if len(ev_tvt) else np.nan,
        eval_in_build_frac=ov,
        lat_tvt_lo=lat_tvt.min() if len(lat) else np.nan, lat_tvt_hi=lat_tvt.max() if len(lat) else np.nan,
        tw_tvt_lo=tw.TVT.min(), tw_tvt_hi=tw.TVT.max(), tw_n=len(tw)))
R = pd.DataFrame(rows)
R.to_csv('EXP/exp130/characterize.csv', index=False)
print('=== n wells', len(R))
print('build section present (n_build>20 & b_gr>20):', ((R.n_build>20)&(R.b_gr>20)).sum())
print('build GR points: pctl', np.nanpercentile(R.b_gr,[10,25,50,75,90]).round(0))
print('build TVT span ft: pctl', np.nanpercentile(R.build_tvt_span,[10,25,50,75,90]).round(0))
print()
print('=== KEY: eval-zone TVT inside build-section TVT range (overlap) ===')
print('eval_in_build_frac pctl[10,25,50,75,90]:', np.nanpercentile(R.eval_in_build_frac,[10,25,50,75,90]).round(2))
print('mean eval_in_build_frac:', round(R.eval_in_build_frac.mean(),3))
print('wells with >50% eval covered by build:', (R.eval_in_build_frac>0.5).sum(), '/', len(R))
print('wells with >90% eval covered by build:', (R.eval_in_build_frac>0.9).sum())
print('wells with  <5% eval covered by build:', (R.eval_in_build_frac<0.05).sum())
