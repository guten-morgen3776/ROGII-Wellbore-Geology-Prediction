"""
Deeper check of diagnostic (3): is eval TVT a linear drift or a random walk?

Subtlety: lag-1 autocorr of RAW increments (diff TVT) being ~0.91 does NOT mean linear.
A pure linear trend has constant increments -> autocorr of (inc-mean) is undefined/dominated by tiny noise.
A random walk has iid increments -> autocorr ~ 0.
High positive autocorr of increments (0.91) = increments themselves are smooth/correlated = INTEGRATED process
(smoother than random walk; "wander" with persistence in the slope). To distinguish trend vs wander we should:
 - detrend each eval series (remove best linear fit) and ask how big the residual wander is vs the trend
 - variance-ratio test: var(TVT(t+k)-TVT(t)) / (k*var step). Linear: grows ~k^2. RW: ~k. Mean-revert: saturates.
"""
import os, glob
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
OUT = os.path.dirname(os.path.abspath(__file__))
ref = pd.read_csv(os.path.join(OUT, "well_features.csv")).set_index("case")
keep = set(ref.index)

vr_list = []          # variance ratio exponent
trend_share = []      # fraction of variance explained by linear trend (=r2_lin)
resid_wander = []     # std of detrended residual (ft)
trend_amp = []        # amplitude of linear trend across eval (ft)
files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
for f in files:
    case = os.path.basename(f).split("__")[0]
    if case not in keep:
        continue
    df = pd.read_csv(f, usecols=["MD", "TVT", "TVT_input"])
    md = df["MD"].values.astype(float); TVT = df["TVT"].values.astype(float)
    ev = ~df["TVT_input"].notna().values
    if ev.sum() < 50:
        continue
    t = TVT[ev]; x = md[ev] - md[ev][0]
    # linear fit
    A = np.c_[np.ones_like(x), x]
    coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    fit = A @ coef
    resid = t - fit
    ss_tot = np.sum((t - t.mean()) ** 2)
    r2 = 1 - np.sum(resid ** 2) / ss_tot if ss_tot > 0 else np.nan
    trend_share.append(r2)
    resid_wander.append(resid.std())
    trend_amp.append(abs(coef[1] * (x.max() - x.min())))
    # variance ratio: D(k)=mean (t[i+k]-t[i])^2. Fit log D ~ alpha*log k. alpha=2 linear,1 RW,0 saturate
    ks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    ks = [k for k in ks if k < len(t) - 5]
    Dk = []
    for k in ks:
        diff = t[k:] - t[:-k]
        Dk.append(np.mean(diff ** 2))
    Dk = np.array(Dk); ks = np.array(ks, float)
    good = Dk > 0
    if good.sum() >= 3:
        a_exp = np.polyfit(np.log(ks[good]), np.log(Dk[good]), 1)[0]
        vr_list.append(a_exp)

vr = np.array(vr_list)
ts = np.array(trend_share)
rw = np.array(resid_wander)
ta = np.array(trend_amp)
print(f"n wells = {len(vr)}")
print(f"\nVariance-ratio exponent alpha (D(k)~k^alpha): median={np.median(vr):.3f}")
print(f"  (alpha=2 pure linear trend; alpha=1 random walk; alpha=0 mean-reverting/bounded)")
print(f"  frac alpha<1.3 (RW-like or less) = {(vr<1.3).mean():.3f}")
print(f"  frac alpha>1.7 (trend-like)      = {(vr>1.7).mean():.3f}")
print(f"  IQR alpha = [{np.percentile(vr,25):.2f}, {np.percentile(vr,75):.2f}]")
print(f"\nLinear-trend share of eval-TVT variance (R^2): median={np.median(ts):.3f}, mean={np.mean(ts):.3f}")
print(f"\nDetrended residual wander std: median={np.median(rw):.2f} ft")
print(f"Linear trend amplitude across eval: median={np.median(ta):.2f} ft")
print(f"ratio residual_wander_std / persistence-rmse(15.9): the wander floor that linear can't remove")
print(f"  median detrended-resid std = {np.median(rw):.2f} ft  (vs persistence 10.67 per-well median)")
