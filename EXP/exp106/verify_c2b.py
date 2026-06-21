"""
Skeptic follow-up on C2:
The mean gamma at near-lag is far above medAbs -> heavy tail / few well-pairs.
Examine the <75ft different-well pairs:
 - how many DISTINCT well-pairs contribute, distribution of their disagreement
 - robust estimators (median, Cressie-Hawkins) of gamma at <75ft
 - is the "~15ft RMS disagreement" a real per-well offset, or a tail artifact?
 - per-well-pair MEAN form difference (constant offset between two wells passing close)
   -> this is the cross-well "level" inconsistency the claim invokes.
"""
import glob, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
DOM = "EGFDL"
sys.path.insert(0, str(ROOT / "EXP" / "exp021"))
import exp021_offset_uk as E
STEP = E.STEP

files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
Xs, Ys, Vform, Vform_dt, Wid = [], [], [], [], []
for wi, f in enumerate(files):
    df = pd.read_csv(f, usecols=["X", "Y", "Z", DOM]).dropna()
    ds = df.iloc[::STEP]
    x = ds.X.values.astype(float); y = ds.Y.values.astype(float)
    form = ds[DOM].values.astype(float)
    n = len(x)
    if n < 5: continue
    A = np.c_[np.ones(n), x - x.mean(), y - y.mean()]
    coef, *_ = np.linalg.lstsq(A, form, rcond=None)
    Xs.append(x); Ys.append(y); Vform.append(form); Vform_dt.append(form - A@coef); Wid.append(np.full(n, wi))
Xs=np.concatenate(Xs); Ys=np.concatenate(Ys); Vform=np.concatenate(Vform)
Vform_dt=np.concatenate(Vform_dt); Wid=np.concatenate(Wid)
tree = cKDTree(np.c_[Xs, Ys])

for vals, lab in [(Vform,"RAW form"), (Vform_dt,"DETREND form")]:
    pairs = tree.query_pairs(r=75, output_type="ndarray")
    diffw = Wid[pairs[:,0]] != Wid[pairs[:,1]]
    pairs = pairs[diffw]
    d = vals[pairs[:,0]] - vals[pairs[:,1]]
    gg = 0.5*d*d
    # robust gamma estimators
    mean_g = gg.mean()
    med_g = 0.5*np.median(d*d)
    # Cressie-Hawkins
    ch = (np.mean(np.abs(d)**0.5))**4 / (0.457 + 0.494/len(d)) / 2.0
    print(f"\n[{lab}] <75ft diff-well pairs={len(d)}")
    print(f"   mean gamma={mean_g:.1f} (RMSdiff={np.sqrt(2*mean_g):.2f}ft)")
    print(f"   median gamma={med_g:.1f} (RMSdiff={np.sqrt(2*med_g):.2f}ft)")
    print(f"   Cressie-Hawkins gamma={ch:.1f} (RMSdiff={np.sqrt(2*ch):.2f}ft)")
    print(f"   |diff| pct: 50%={np.percentile(np.abs(d),50):.2f} 75%={np.percentile(np.abs(d),75):.2f} "
          f"90%={np.percentile(np.abs(d),90):.2f} 95%={np.percentile(np.abs(d),95):.2f} 99%={np.percentile(np.abs(d),99):.2f} max={np.abs(d).max():.1f}")
    # per well-pair: number of pairs, mean offset
    wp = np.minimum(Wid[pairs[:,0]],Wid[pairs[:,1]])*100000 + np.maximum(Wid[pairs[:,0]],Wid[pairs[:,1]])
    uniq, inv = np.unique(wp, return_inverse=True)
    # mean signed diff per well-pair (sign normalized by lower well id first)
    lo = np.minimum(Wid[pairs[:,0]],Wid[pairs[:,1]])
    sgn = np.where(Wid[pairs[:,0]]==lo, 1.0, -1.0)
    dsg = d*sgn
    offs = np.array([dsg[inv==k].mean() for k in range(len(uniq))])
    cnts = np.array([(inv==k).sum() for k in range(len(uniq))])
    print(f"   distinct well-pairs={len(uniq)}; RMS of per-wellpair MEAN offset={np.sqrt(np.mean(offs**2)):.2f}ft "
          f"(this = constant cross-well level disagreement)")
    print(f"   per-wellpair |mean offset|: 50%={np.percentile(np.abs(offs),50):.2f} 90%={np.percentile(np.abs(offs),90):.2f} max={np.abs(offs).max():.2f}ft")
    # how much of total gamma sum from top well-pair?
    persum = np.array([gg[inv==k].sum() for k in range(len(uniq))])
    order = np.argsort(persum)[::-1]
    top = persum[order[:3]].sum()/persum.sum()
    print(f"   top-3 well-pairs account for {top*100:.1f}% of total semivariance")
