"""
exp116 rescue mechanism: なぜ R2(a=-0.1 + 0.1*blocal*dN)が効くのか分解し、
本物の operational 改善か(リーク無・OOFで持続)を確定する。
仮説:
 H1 partial-a と dip 項の interaction が本質 (単独では弱い/有害)
 H2 実は「eval ドリフトの微小だが系統的な負成分」を partial-a が拾い、dip がそれを方位補正
 H3 これは per-well の自由度なし(全井共通スカラ)なので robust だが、gain は小さく天井 UK(10.64)に遠い
追加検証:
 V1 a を pre-PS slope(自分の既知区間の dTVT/dZ)から、収縮して使う(operational, leak-free)
 V2 a を近傍井の pre-PS slope 平均から
 V3 best R2 を well 別 gain で見て、改悪井の割合(fat tail)を確認
 V4 a と b を 2D grid full search で大域最適スカラ(a,b定数)を出し、honest OOFで持続するか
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

wells = {}
files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
for f in files:
    case = os.path.basename(f).split("__")[0]
    if case not in cidx:
        continue
    df = pd.read_csv(f)
    md, Z, TVT = df["MD"].values, df["Z"].values, df["TVT"].values
    known = df["TVT_input"].notna().values
    ev = ~known
    if ev.sum() == 0 or known.sum() < 20:
        continue
    ps = np.where(known)[0][-1]
    dZ = Z[ev] - Z[ps]; dN = md[ev] - md[ps]; true = TVT[ev]; tps = TVT[ps]
    # pre-PS slope a (dTVT/dZ) on known lateral tail
    kk = np.where(known)[0]; zk, tk, mk = Z[kk], TVT[kk], md[kk]
    n_k = len(kk); tail = slice(int(n_k*0.6), n_k)
    zt, tt = zk[tail], tk[tail]
    if len(zt) > 5 and zt.std() > 1:
        a_pre = float(np.polyfit(zt - zt[0], tt - tt[0], 1)[0])
    else:
        a_pre = -1.0
    wells[case] = dict(dZ=dZ, dN=dN, true=true, tps=tps, a_pre=a_pre,
                       dZ_mean=float(dZ.mean()), dN_mean=float(dN.mean()))
cases = list(wells.keys())

tree = cKDTree(PSxy)
KNN = 12
blocal = {}; NB = {}
for case in cases:
    i = cidx[case]
    d, nb = tree.query(PSxy[i], k=KNN + 1)
    nb = np.array([jj for jj in nb if jj != i][:KNN]); NB[case] = nb
    D, *_ = np.linalg.lstsq(U_all[nb], B_struct[nb], rcond=None)
    blocal[case] = float(D @ U_all[i])
# neighbor pre-PS a average (leak-free)
a_nb = {}
for case in cases:
    vals = [wells[cases_ref[j]]["a_pre"] for j in NB[case] if cases_ref[j] in wells]
    a_nb[case] = float(np.median(vals)) if vals else -1.0

SS = {}
for case in cases:
    w = wells[case]
    SS[case] = dict(base=w["tps"]-w["true"], dZ=w["dZ"], dN=w["dN"], n=len(w["true"]))

def rmse_pred(subset, a_of, b_of):
    tot=0.0;n=0
    for c in subset:
        s=SS[c]; err=s["base"]+a_of(c)*s["dZ"]+b_of(c)*s["dN"]
        tot+=float(np.sum(err*err)); n+=s["n"]
    return np.sqrt(tot/n)

PERS = rmse_pred(cases, lambda c:0, lambda c:0)
print(f"persistence={PERS:.4f}")

# V4: global 2D grid of CONSTANT a,b scalars (no per-well), full 773
print("\n== V4: best CONSTANT (a,b) scalar, full 773 ==")
best=(0,0,PERS)
for a in np.arange(-0.30,0.05,0.01):
    for b in np.arange(-0.002,0.0021,0.0002):
        r=rmse_pred(cases, (lambda A:lambda c:A)(a), (lambda B:lambda c:B)(b))
        if r<best[2]: best=(a,b,r)
print(f"  best const a={best[0]:.3f} b={best[1]:.5f} rmse={best[2]:.4f} gain={PERS-best[2]:+.4f}")
const_a, const_b = best[0], best[1]

# Decompose: a only vs b only at the joint optimum
print(f"  a-only({const_a:.3f},b=0): {rmse_pred(cases,(lambda A:lambda c:A)(const_a),lambda c:0):.4f}")
print(f"  b-only(a=0,{const_b:.5f}): {rmse_pred(cases,lambda c:0,(lambda B:lambda c:B)(const_b)):.4f}")

# R2 form best
print("\n== R2 form a=-0.1, b=0.1*blocal ==")
print(f"  {rmse_pred(cases, lambda c:-0.1, lambda c:0.1*blocal[c]):.4f}")

# V1: a = shrink * a_pre (operational, own pre-PS), b=0
print("\n== V1: a = s*a_pre (own pre-PS tail slope), b=0 ==")
for s in [0,0.02,0.05,0.08,0.1,0.15]:
    print(f"  s={s}: {rmse_pred(cases,(lambda S:lambda c:S*wells[c]['a_pre'])(s),lambda c:0):.4f}")

# V2: a = s*a_nb (neighbor pre-PS slope median), b=0
print("\n== V2: a = s*a_nb (neighbor pre-PS), b=0 ==")
for s in [0,0.05,0.08,0.1,0.15]:
    print(f"  s={s}: {rmse_pred(cases,(lambda S:lambda c:S*a_nb[c])(s),lambda c:0):.4f}")

# V3 per-well gain distribution for best const (a,b)
print("\n== V3: per-well gain for best const (a,b) ==")
gains=[]
for c in cases:
    s=SS[c]
    e0=s["base"]; e1=s["base"]+const_a*s["dZ"]+const_b*s["dN"]
    r0=np.sqrt(np.mean(e0*e0)); r1=np.sqrt(np.mean(e1*e1))
    gains.append(r0-r1)
gains=np.array(gains)
print(f"  median per-well gain={np.median(gains):+.3f}  frac improved={np.mean(gains>0):.2%}  worsened={np.mean(gains<0):.2%}")
print(f"  worst 5 (most worsened): {np.sort(gains)[:5].round(2)}")
print(f"  best 5: {np.sort(gains)[-5:].round(2)}")

# HONEST OOF for const (a,b): choose on other folds
uniq=np.unique([grp_all[cidx[c]] for c in cases]); rng=np.random.RandomState(0)
folds=np.array_split(rng.permutation(uniq),5)
g2f={};
for fi,gs in enumerate(folds):
    for g in gs: g2f[g]=fi
cf={c:g2f[grp_all[cidx[c]]] for c in cases}
grid=[(a,b) for a in np.arange(-0.30,0.05,0.01) for b in np.arange(-0.002,0.0021,0.0002)]
def oof_const():
    tot=0;n=0
    for fi in range(5):
        tr=[c for c in cases if cf[c]!=fi]; te=[c for c in cases if cf[c]==fi]
        th=min(grid,key=lambda t:rmse_pred(tr,(lambda A:lambda c:A)(t[0]),(lambda B:lambda c:B)(t[1])))
        for c in te:
            s=SS[c];err=s["base"]+th[0]*s["dZ"]+th[1]*s["dN"]
            tot+=float(np.sum(err*err));n+=s["n"]
    return np.sqrt(tot/n)
print(f"\n== HONEST OOF const(a,b): {oof_const():.4f} (gain {PERS-oof_const():+.4f}) ==")
print("DONE")
