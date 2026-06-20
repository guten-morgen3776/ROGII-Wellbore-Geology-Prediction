import sys
sys.path.insert(0,"/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib, numpy as np
from scipy import signal
rng=np.random.default_rng(7)
HZ={_lib.well_id(p):p for p in _lib.hz_files()}
ids=list(rng.permutation(sorted(HZ)))[:200]
gstd=[]
for wid in ids:
    dh=_lib.load_hz(HZ[wid]); g=dh["GR"].copy(); g[dh["inc"]<=85]=np.nan
    runs=_lib.runs_of_valid(g,400)
    if not runs: continue
    s,e=max(runs,key=lambda r:r[1]-r[0]); x=g[s:e]
    x=x[~np.isnan(x)]
    if len(x)<64: continue
    gstd.append(np.std(signal.detrend(x)))
gstd=np.array(gstd)
print(f"horizontal GR_std (detrended, water平区間): med={np.median(gstd):.1f} API  p25={np.percentile(gstd,25):.1f} p75={np.percentile(gstd,75):.1f} API  n={len(gstd)}")
print(f"検出床 12% of GR_std = {0.12*np.median(gstd):.1f} API 相当のコヒーレント正弦")
print(f"  (eval帯GRの代表振幅~{np.median(gstd):.0f}API中央のレッドノイズに対し)")
