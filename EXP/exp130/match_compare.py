import pandas as pd, numpy as np, glob, os
PATHS = sorted(glob.glob('input/train/*__horizontal_well.csv'))

def incl_deg(df):
    dZ = df.Z.diff(); dXY = np.hypot(df.X.diff(), df.Y.diff())
    return np.degrees(np.arctan2(dXY, -dZ))

def make_ref(tvt, gr):
    m = np.isfinite(tvt)&np.isfinite(gr)
    tvt, gr = tvt[m], gr[m]
    o = np.argsort(tvt)
    tvt, gr = tvt[o], gr[o]
    # collapse duplicate TVT by mean
    u, idx = np.unique(tvt, return_inverse=True)
    g = np.zeros_like(u); cnt=np.zeros_like(u)
    np.add.at(g, idx, gr); np.add.at(cnt, idx, 1.0)
    g = g/cnt
    return u, g

def lookup(ref_t, ref_g, t):
    lo, hi = ref_t.min(), ref_t.max()
    out = np.interp(t, ref_t, ref_g)
    out[(t<lo)|(t>hi)] = np.nan  # only within support
    return out

per=[]
pool_h=[]; pool_A=[]; pool_B=[]; pool_wid=[]
for hp in PATHS:
    wid = os.path.basename(hp).split('__')[0]
    df = pd.read_csv(hp)
    df['incl']=incl_deg(df)
    hor = df.incl.values>=85
    idx_land = np.argmax(hor) if hor.any() else len(df)
    build = df.iloc[:idx_land]
    # references
    Ta,Ga = make_ref(build.TVT.values, build.GR.values)            # own build section
    tw = pd.read_csv(hp.replace('__horizontal_well','__typewell'))
    Tb,Gb = make_ref(tw.TVT.values, tw.GR.values)                  # typewell
    if len(Ta)<5 or len(Tb)<5: continue
    # test set = EVAL zone (post-PS), lateral, true TVT (train ground truth), GR present
    ev = df[df.TVT_input.isna() & (df.incl.values>=85) & df.GR.notna()]
    if len(ev)<10: continue
    t = ev.TVT.values; grh = ev.GR.values
    GA = lookup(Ta,Ga,t); GB = lookup(Tb,Gb,t)
    both = np.isfinite(GA)&np.isfinite(GB)
    n_both = int(both.sum())
    cov_A = np.isfinite(GA).mean(); cov_B = np.isfinite(GB).mean()
    if n_both>=20:
        h=grh[both]; a=GA[both]; b=GB[both]
        rA=h-a; rB=h-b
        # shape-only: remove per-well median offset of each ref vs h
        rAs = rA - np.median(rA); rBs = rB - np.median(rB)
        per.append(dict(wid=wid, n_both=n_both, cov_A=cov_A, cov_B=cov_B,
            std_A=np.std(rA), std_B=np.std(rB), mae_A=np.mean(np.abs(rA)), mae_B=np.mean(np.abs(rB)),
            std_As=np.std(rAs), std_Bs=np.std(rBs),
            offset_A=np.median(rA), offset_B=np.median(rB),
            corr_A=np.corrcoef(h,a)[0,1] if np.std(a)>1e-6 else np.nan,
            corr_B=np.corrcoef(h,b)[0,1] if np.std(b)>1e-6 else np.nan))
        pool_h.append(h); pool_A.append(a); pool_B.append(b); pool_wid+= [wid]*n_both
P = pd.DataFrame(per)
P.to_csv('EXP/exp130/match_compare.csv', index=False)
h=np.concatenate(pool_h); a=np.concatenate(pool_A); b=np.concatenate(pool_B)

print('=== wells with >=20 overlapping eval points (own-build & typewell both cover):', len(P), '/ 773')
print('   (the rest lack TVT overlap -> own-build cannot serve as reference there)')
print()
print('--- POOLED over all overlapping eval points (n=%d) ---'%len(h))
print('coverage of eval by own-build (mean per-well):  %.1f%%'%(100*P.cov_A.mean()))
print('coverage of eval by typewell (mean per-well):   %.1f%%'%(100*P.cov_B.mean()))
print()
print('RAW residual (level+shape):')
print('   pooled RMSE  own-build = %.2f API   typewell = %.2f API'%(np.sqrt(np.mean((h-a)**2)), np.sqrt(np.mean((h-b)**2))))
print('   pooled MAE   own-build = %.2f API   typewell = %.2f API'%(np.mean(np.abs(h-a)), np.mean(np.abs(h-b))))
print()
print('--- PER-WELL means ---')
print('std  RAW : own-build %.2f  vs typewell %.2f'%(P.std_A.mean(), P.std_B.mean()))
print('MAE  RAW : own-build %.2f  vs typewell %.2f'%(P.mae_A.mean(), P.mae_B.mean()))
print('std SHAPE(offset removed): own-build %.2f vs typewell %.2f'%(P.std_As.mean(), P.std_Bs.mean()))
print('corr GR_h vs ref: own-build %.3f vs typewell %.3f'%(P.corr_A.mean(), P.corr_B.mean()))
print('abs level offset |median|: own-build %.2f vs typewell %.2f'%(P.offset_A.abs().mean(), P.offset_B.abs().mean()))
print()
print('--- HEAD-TO-HEAD (per well, lower std wins) ---')
print('own-build better (RAW std):   %d / %d  (%.0f%%)'%((P.std_A<P.std_B).sum(), len(P), 100*(P.std_A<P.std_B).mean()))
print('own-build better (SHAPE std): %d / %d  (%.0f%%)'%((P.std_As<P.std_Bs).sum(), len(P), 100*(P.std_As<P.std_Bs).mean()))
print('own-build better (corr):      %d / %d  (%.0f%%)'%((P.corr_A>P.corr_B).sum(), len(P), 100*(P.corr_A>P.corr_B).mean()))
