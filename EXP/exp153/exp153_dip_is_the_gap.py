"""
exp153 — THE FORMULA GAP IS DIP ESTIMATION.

Established: clean 1-coef formula  dTVT = c*(b*dN - dz)
  b = b_pred80 (neighbor) -> CV 12.17
  b = b_am1   (own/oracle) -> CV 7.36   <-- beats heavy stack 8.15!

So the whole gap 12.17 -> ~7 is dip-estimation error, NOT GR level.
Question: is there a SIMPLE leak-free dip estimate better than b_pred80?
Candidates (all leak-free, no eval-zone target):
  - b_pre  : own pre-PS build/lateral dip from KNOWN TVT_input (exp116 computed)
  - b_pred80 : neighbor planar-dip projection
  - blends of the two
We also map CV as a function of dip-error to show the sensitivity (transfer).
"""
import numpy as np, pandas as pd, os, sys, glob
from scipy.spatial import cKDTree
ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp152")); import harness as H

z = np.load(os.path.join(ROOT, "EXP/exp153/terms.npz"), allow_pickle=True)
target = z["target"].astype(np.float64); well = z["well"]; group = z["group"]
dz = z["dz"]; md_since = z["md_since"]
folds = H.well_folds(well, group, K=5, seed=0)

# rebuild per-well b candidates exactly like exp116 neighbor_ab_final
ea = pd.read_csv(os.path.join(ROOT, "EXP/exp116/estimation_accuracy.csv"))
ea["case"] = ea["case"].astype(str)
# we have b_am1 (own oracle) and b_pred80 (neighbor). Need b_pre (own pre-PS leak-free).
# Recompute b_pre from raw TVT_input known zone.
b_pre = {}
for f in sorted(glob.glob(os.path.join(ROOT, "input/train/*__horizontal_well.csv"))):
    case = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f, usecols=["MD","Z","TVT_input"])
    md=df["MD"].values; Z=df["Z"].values; TI=df["TVT_input"].values
    kk = np.where(~np.isnan(TI))[0]
    if len(kk) < 25: b_pre[case]=0.0; continue
    dti=np.diff(TI[kk]); dzk=np.diff(Z[kk]); dmk=np.diff(md[kk])
    lat=(dmk>0)&(np.abs(dzk/np.where(dmk==0,1,dmk))<0.10)
    b_pre[case]= float(np.sum(dti[lat]+dzk[lat])/np.sum(dmk[lat])) if lat.sum()>20 else 0.0

wmap = {str(c):i for i,c in enumerate(ea["case"])}
cases = ea["case"].values
b_am1 = ea["b_am1"].values
b_pred80 = ea["b_pred80"].values
b_pre_arr = np.array([b_pre.get(c,0.0) for c in cases])

# per-point lookup
wells_arr = np.array([str(w) for w in well])
def perpoint(bdict):
    m = dict(zip(cases, bdict))
    return np.array([m[w] for w in wells_arr])

def cv_for_b(b_perwell, c_fit=True):
    bp = perpoint(b_perwell)
    term = bp*md_since - dz
    A = term[:,None]
    pred=np.zeros_like(target)
    for k in range(5):
        tr=folds!=k; te=folds==k
        w,*_=np.linalg.lstsq(A[tr],target[tr],rcond=None)
        pred[te]=A[te]@w
    return H.rmse(pred,target)

print("=== dip source -> formula CV  (formula: c*(b*dN - dz)) ===")
print("  b=0 (persistence-ish)  :", round(cv_for_b(np.zeros_like(b_am1)),4))
print("  b=b_pre (own pre-PS)   :", round(cv_for_b(b_pre_arr),4))
print("  b=b_pred80 (neighbor)  :", round(cv_for_b(b_pred80),4))
print("  b=b_am1  (own ORACLE)  :", round(cv_for_b(b_am1),4))

print("\n=== blends of leak-free dip sources ===")
for a in [0.0,0.2,0.3,0.4,0.5,0.6,0.7,0.8,1.0]:
    bb = a*b_pre_arr + (1-a)*b_pred80
    print(f"  {a:.1f}*b_pre + {1-a:.1f}*b_pred80 :", round(cv_for_b(bb),4))

# dip error analysis: how accurate is each leak-free estimate vs oracle b_am1?
print("\n=== dip estimation error vs oracle b_am1 ===")
for nm,bb in [("b_pre",b_pre_arr),("b_pred80",b_pred80),
              ("0.4pre+0.6pred",0.4*b_pre_arr+0.6*b_pred80)]:
    err = bb - b_am1
    print(f"  {nm:16s} rmse(b)={np.sqrt(np.mean(err**2)):.4f}  corr={np.corrcoef(bb,b_am1)[0,1]:.3f}")

# sensitivity: CV as we interpolate estimate toward oracle (how much dip accuracy buys)
print("\n=== CV vs fraction-toward-oracle (sensitivity / headroom) ===")
for frac in [0,0.25,0.5,0.75,1.0]:
    bb = (1-frac)*b_pred80 + frac*b_am1
    print(f"  frac={frac:.2f} :", round(cv_for_b(bb),4))
