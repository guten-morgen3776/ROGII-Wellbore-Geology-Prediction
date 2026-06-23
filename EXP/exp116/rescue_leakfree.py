"""
exp116 rescue LEAK-FREE: well_features.csv の b_full / dip_deg は full-well の diff(TVT) や EGFDL を
使っており eval-zone 真値を含む = LEAK。これを除去して再評価する。

leak-free な構造ディップの作り方:
  EGFDL = TVT + Z (pos恒等式). pre-PS では TVT(=TVT_input)も Z も既知 → EGFDL 既知 → 構造面が観測可。
  構造ディップ b_self_lf = slope(EGFDL vs 水平累積距離) を pre-PS のみで fit。
  (EGFDLは地質構造面なので eval でもほぼ線形に続く前提。これが「ディップは既知」の正しい意味)
  さらに b を ft/MD に直す: pred 式は dN=ΔMD ベースなので EGFDL slope を per-MD に。

予測式(検証で勝った形): pred = tps - c*(dZ_eval - b*dN_eval)
   dZ_eval = Z(MD)-Z(PS) は eval で既知(リーク無)
   b = per-MD 構造ドリフト(pre-PS EGFDLから, リーク無) または 近傍井 pre-PS から
比較:
  bself_lf : 自分 pre-PS EGFDL slope (per MD)
  bnb_lf   : 近傍井の pre-PS EGFDL slope の方位整合(D推定) → 自分方位へ投影
  bself_leak: 旧 b_full (LEAK, 参考)
honest GroupKFold OOF で c と src を選び持続を確認。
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
B_leak = ref["b_full"].values          # LEAK reference
PSxy = ref[["ps_x", "ps_y"]].values
grp_all = ref["grp"].values
cases_ref = ref.index.to_numpy()
cidx = {c: i for i, c in enumerate(cases_ref)}

wells = {}
for f in sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))):
    case = os.path.basename(f).split("__")[0]
    if case not in cidx: continue
    df = pd.read_csv(f)
    md, Z, TVT = df["MD"].values, df["Z"].values, df["TVT"].values
    X, Y = df["X"].values, df["Y"].values
    EG = df["EGFDL"].values
    known = df["TVT_input"].notna().values; ev = ~known
    if ev.sum() == 0 or known.sum() < 20: continue
    ps = np.where(known)[0][-1]
    dZ = Z[ev]-Z[ps]; dN = md[ev]-md[ps]; true = TVT[ev]; tps = TVT[ps]

    # ----- leak-free self structural b from pre-PS -----
    kk = np.where(known)[0]
    # EGFDL pre-PS known? EGFDL=TVT+Z; pre-PS TVT known so EGFDL known. Use EGFDL column directly if finite.
    eg_k = EG[kk]; md_k = md[kk]
    # horizontal cumulative distance pre-PS
    dxk = np.diff(X[kk]); dyk = np.diff(Y[kk])
    hd_k = np.concatenate([[0], np.cumsum(np.sqrt(dxk**2 + dyk**2))])
    okeg = np.isfinite(eg_k)
    # b per-MD: slope EGFDL vs MD over pre-PS (use lateral tail where horizontal moving)
    n_k = len(kk); tail = slice(int(n_k*0.5), n_k)
    mt = md_k[tail]; et = eg_k[tail]; mok = np.isfinite(et)
    if mok.sum() > 5 and (mt[mok].max()-mt[mok].min()) > 50:
        b_self_lf = float(np.polyfit(mt[mok]-mt[mok][0], et[mok]-np.nanmean(et[mok]), 1)[0])
    else:
        b_self_lf = 0.0
    # also EGFDL-vs-horizontal-dist slope (dip) pre-PS for D-method
    if okeg.sum() > 5 and np.nanstd(hd_k[okeg]) > 1:
        dip_slope_lf = float(np.polyfit(hd_k[okeg], eg_k[okeg], 1)[0])  # ft per ft horizontal
    else:
        dip_slope_lf = np.nan

    wells[case] = dict(dZ=dZ, dN=dN, true=true, tps=tps,
                       b_self_lf=b_self_lf, dip_slope_lf=dip_slope_lf,
                       u=U_all[cidx[case]])
cases = list(wells.keys())
print(f"n wells={len(cases)}")

# neighbor leak-free b via D fit on neighbors' OWN pre-PS b_self_lf (their b is leak-free; using for target is fine)
tree = cKDTree(PSxy)
def build_nb_b(K):
    bl={}
    for case in cases:
        i=cidx[case]; d,nb=tree.query(PSxy[i],k=K+1)
        nb=[jj for jj in nb if jj!=i][:K]
        u_nb=np.array([wells[cases_ref[j]]["u"] for j in nb if cases_ref[j] in wells])
        b_nb=np.array([wells[cases_ref[j]]["b_self_lf"] for j in nb if cases_ref[j] in wells])
        if len(b_nb)>=2:
            D,*_=np.linalg.lstsq(u_nb,b_nb,rcond=None)
            bl[case]=float(D@wells[case]["u"])
        else:
            bl[case]=0.0
    return bl
bnb_lf=build_nb_b(12)
bself_lf={c:wells[c]["b_self_lf"] for c in cases}
bself_leak={c:float(B_leak[cidx[c]]) for c in cases}
b0={c:0.0 for c in cases}

SS={c:dict(base=wells[c]["tps"]-wells[c]["true"],dZ=wells[c]["dZ"],dN=wells[c]["dN"],
           n=len(wells[c]["true"])) for c in cases}

def rmse_dev(subset,c,bsrc):
    tot=0.0;n=0
    for k in subset:
        s=SS[k];dev=s["dZ"]-bsrc[k]*s["dN"];err=s["base"]-c*dev
        tot+=float(np.sum(err*err));n+=s["n"]
    return np.sqrt(tot/n)

PERS=rmse_dev(cases,0.0,b0)
print(f"persistence={PERS:.4f}")

print("\n== F1: pred=tps - c*(dZ - b*dN), full 773 ==")
SRCS=[("bself_lf(NO LEAK)",bself_lf),("bnb_lf(NO LEAK)",bnb_lf),
      ("b0(pure dZ,NO LEAK)",b0),("bself_LEAK(ref)",bself_leak)]
cgrid=[0.02,0.05,0.08,0.1,0.12,0.15,0.2,0.25,0.3]
for name,bsrc in SRCS:
    row=[(c,rmse_dev(cases,c,bsrc)) for c in cgrid]
    bc=min(row,key=lambda x:x[1])
    print(f"  {name:22s} best c={bc[0]:.2f} rmse={bc[1]:.4f} gain={PERS-bc[1]:+.4f}")

# honest OOF over leak-free sources only
uniq=np.unique([grp_all[cidx[c]] for c in cases]);rng=np.random.RandomState(0)
folds=np.array_split(rng.permutation(uniq),5);g2f={}
for fi,gs in enumerate(folds):
    for g in gs:g2f[g]=fi
cf={c:g2f[grp_all[cidx[c]]] for c in cases}
LF_SRCS={"bself_lf":bself_lf,"bnb_lf":bnb_lf,"b0":b0}
def oof(srcdict):
    tot=0;n=0;ch=[]
    for fi in range(5):
        tr=[c for c in cases if cf[c]!=fi];te=[c for c in cases if cf[c]==fi]
        best=(None,None,1e9)
        for sn,bs in srcdict.items():
            for cc in cgrid:
                r=rmse_dev(tr,cc,bs)
                if r<best[2]:best=(sn,cc,r)
        ch.append((best[0],best[1]));bs=srcdict[best[0]]
        for k in te:
            s=SS[k];dev=s["dZ"]-bs[k]*s["dN"];err=s["base"]-best[1]*dev
            tot+=float(np.sum(err*err));n+=s["n"]
    return np.sqrt(tot/n),ch
o,ch=oof(LF_SRCS)
print(f"\n== HONEST OOF (LEAK-FREE sources only): {o:.4f} gain={PERS-o:+.4f} chosen={ch} ==")

# also: is bself_lf actually leak-free-correlated to leak version?
import numpy as np
v1=np.array([bself_lf[c] for c in cases]);v2=np.array([bself_leak[c] for c in cases])
print(f"\ncorr(bself_lf pre-PS, bself_LEAK full)={np.corrcoef(v1,v2)[0,1]:.3f}")
print(f"bself_lf: mean={v1.mean():.4f} std={v1.std():.4f} | bself_LEAK mean={v2.mean():.4f} std={v2.std():.4f}")

# per-well audit for best leak-free
bc=min([(c,rmse_dev(cases,c,bself_lf)) for c in cgrid],key=lambda x:x[1])
copt=bc[0];gains=[]
for k in cases:
    s=SS[k];dev=s["dZ"]-bself_lf[k]*s["dN"]
    e0=s["base"];e1=s["base"]-copt*dev
    gains.append(np.sqrt(np.mean(e0*e0))-np.sqrt(np.mean(e1*e1)))
gains=np.array(gains)
print(f"\nper-well (bself_lf,c={copt}): median gain={np.median(gains):+.3f} improved={np.mean(gains>0):.1%} worst={gains.min():.1f} p10={np.percentile(gains,10):.2f}")
print("DONE")
