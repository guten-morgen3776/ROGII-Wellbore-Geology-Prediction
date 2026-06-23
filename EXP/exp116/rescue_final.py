"""
exp116 rescue final: R2 の本質 = -c*(dZ - blocal*dN) を確定し honest OOF で堅牢性を測る。
  pred = tps - c*(dZ - blocal*dN)
  (dZ - blocal*dN) = 「実際の垂直降下 - 構造ディップが説明する降下」= ジオステア起因の局所偏差
理屈: eval で TVT≈一定(dTVT≈0)。恒等式 dTVT = -(dZ) + b_true*dN。
  もし真b≈構造dip blocal なら dZ ≈ blocal*dN で残差0。
  だが実際は steer により dZ は blocal*dN から系統的にずれ、その偏差の一部が dTVT に漏れる。
  → -c*偏差 で部分補正できる(c~0.1)。これがリーク無で効く理由。
検証:
 F1 c をスイープ(full)+ blocal の代わりに global dip / 0 と比較(blocal が効くか)
 F2 honest GroupKFold OOF で c と (使う dip ソース)を選び持続を確認
 F3 per-well tail(fat tail 改悪井)監査
 F4 KNN 感度 / detrend の堅牢性
"""
import os, glob
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
OUT = os.path.dirname(os.path.abspath(__file__))

ref = pd.read_csv(os.path.join(OUT, "well_features.csv")).set_index("case")
az_rad = np.radians(ref["azimuth"].values)
U_all = np.c_[np.sin(az_rad), np.cos(az_rad)]
B_struct = ref["b_full"].values
PSxy = ref[["ps_x", "ps_y"]].values
grp_all = ref["grp"].values
cases_ref = ref.index.to_numpy()
cidx = {c: i for i, c in enumerate(cases_ref)}
D_global = np.linalg.lstsq(U_all, B_struct, rcond=None)[0]

wells = {}
for f in sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))):
    case = os.path.basename(f).split("__")[0]
    if case not in cidx: continue
    df = pd.read_csv(f)
    md, Z, TVT = df["MD"].values, df["Z"].values, df["TVT"].values
    known = df["TVT_input"].notna().values; ev = ~known
    if ev.sum() == 0 or known.sum() < 20: continue
    ps = np.where(known)[0][-1]
    wells[case] = dict(dZ=Z[ev]-Z[ps], dN=md[ev]-md[ps], true=TVT[ev], tps=TVT[ps])
cases = list(wells.keys())

def build_blocal(K):
    tree = cKDTree(PSxy); bl = {}
    for case in cases:
        i = cidx[case]
        d, nb = tree.query(PSxy[i], k=K + 1)
        nb = np.array([jj for jj in nb if jj != i][:K])
        D, *_ = np.linalg.lstsq(U_all[nb], B_struct[nb], rcond=None)
        bl[case] = float(D @ U_all[i])
    return bl

blocal = build_blocal(12)
bglobal = {c: float(D_global @ U_all[cidx[c]]) for c in cases}
bself = {c: float(B_struct[cidx[c]]) for c in cases}   # well's own structural b (leak-free, azimuth*dip)

SS = {c: dict(base=wells[c]["tps"]-wells[c]["true"], dZ=wells[c]["dZ"], dN=wells[c]["dN"],
              n=len(wells[c]["true"])) for c in cases}

def rmse_dev(subset, c, bsrc):
    """pred=tps - c*(dZ - bsrc*dN). err = base - c*(dZ - bsrc*dN)"""
    tot=0.0;n=0
    for k in subset:
        s=SS[k]; dev=s["dZ"]-bsrc[k]*s["dN"]; err=s["base"]-c*dev
        tot+=float(np.sum(err*err)); n+=s["n"]
    return np.sqrt(tot/n)

PERS=rmse_dev(cases,0.0,blocal)
print(f"persistence={PERS:.4f}")

print("\n== F1: pred = tps - c*(dZ - bsrc*dN), full 773 ==")
for name,bsrc in [("blocal",blocal),("bglobal",bglobal),("bself",bself),
                  ("b=0(pure dZ)", {c:0.0 for c in cases})]:
    row=[]
    for c in [0.02,0.05,0.08,0.1,0.12,0.15,0.2]:
        row.append((c,rmse_dev(cases,c,bsrc)))
    bc=min(row,key=lambda x:x[1])
    print(f"  {name:14s} best c={bc[0]:.2f} rmse={bc[1]:.4f} gain={PERS-bc[1]:+.4f}  | "
          + " ".join(f"{c:.2f}:{r:.3f}" for c,r in row))

# F2 honest OOF: choose (c, bsrc) on other folds
uniq=np.unique([grp_all[cidx[c]] for c in cases]); rng=np.random.RandomState(0)
folds=np.array_split(rng.permutation(uniq),5); g2f={}
for fi,gs in enumerate(folds):
    for g in gs:g2f[g]=fi
cf={c:g2f[grp_all[cidx[c]]] for c in cases}
SRCS={"blocal":blocal,"bglobal":bglobal,"bself":bself,"b0":{c:0.0 for c in cases}}
cgrid=[0.02,0.04,0.06,0.08,0.1,0.12,0.15]
def oof():
    tot=0;n=0;chosen=[]
    for fi in range(5):
        tr=[c for c in cases if cf[c]!=fi]; te=[c for c in cases if cf[c]==fi]
        best=(None,None,1e9)
        for sname,bsrc in SRCS.items():
            for cc in cgrid:
                r=rmse_dev(tr,cc,bsrc)
                if r<best[2]: best=(sname,cc,r)
        chosen.append((best[0],best[1]))
        bsrc=SRCS[best[0]]
        for k in te:
            s=SS[k];dev=s["dZ"]-bsrc[k]*s["dN"];err=s["base"]-best[1]*dev
            tot+=float(np.sum(err*err));n+=s["n"]
    return np.sqrt(tot/n),chosen
oof_r,chosen=oof()
print(f"\n== F2 HONEST OOF (select c,bsrc per fold): {oof_r:.4f} gain={PERS-oof_r:+.4f} ==")
print(f"   chosen per fold: {chosen}")

# F3 per-well tail audit at full-optimum (blocal, best c)
bc=min([(c,rmse_dev(cases,c,blocal)) for c in cgrid],key=lambda x:x[1])
copt=bc[0]
gains=[]
for k in cases:
    s=SS[k];dev=s["dZ"]-blocal[k]*s["dN"]
    e0=s["base"];e1=s["base"]-copt*dev
    gains.append(np.sqrt(np.mean(e0*e0))-np.sqrt(np.mean(e1*e1)))
gains=np.array(gains)
print(f"\n== F3 per-well audit (blocal,c={copt}) ==")
print(f"  median gain={np.median(gains):+.3f} improved={np.mean(gains>0):.1%} worsened={np.mean(gains<0):.1%}")
print(f"  p10={np.percentile(gains,10):+.2f} p90={np.percentile(gains,90):+.2f} worst={gains.min():.2f} best={gains.max():.2f}")

# F4 KNN sensitivity
print("\n== F4 KNN sensitivity (best c each) ==")
for K in [6,8,12,20,30]:
    bl=build_blocal(K)
    bc=min([(c,rmse_dev(cases,c,bl)) for c in cgrid],key=lambda x:x[1])
    print(f"  K={K:2d}: best c={bc[0]:.2f} rmse={bc[1]:.4f} gain={PERS-bc[1]:+.4f}")

print("\nFINAL: best operational rmse =", round(min(rmse_dev(cases,c,blocal) for c in cgrid),4))
print("DONE")
