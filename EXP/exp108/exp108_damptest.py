"""isolate: agent's rawuk -0.09 = ENSEMBLING or DAMP-knerr method change?
single near4 & ens(near45+dir4) under damp(a)=min-over-formations(prod) vs damp(b)=rmse(blended rawuk[kn])."""
import sys, glob, os
sys.path.insert(0, "EXP/exp021"); sys.path.insert(0, "EXP/exp108")
import numpy as np, pandas as pd
import exp021_offset_uk as E
from exp108_compute import directional_select
FORMS, MIN, CAP, L = E.FORMS, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L
def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))
_G = {}
def _init(ref, cloud, vgm): _G.update(ref=ref, cloud=cloud, vgm=vgm)
def member(nm, cloud, vgm, anchor, aidx, Xe, Ye, Ze, kn, TVTin):
    mask = np.fromiter((w in set(nm) for w in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0]); nX, nY = cloud["X"][sel], cloud["Y"][sel]
    if len(nX) < MIN: return None
    preds, kn_ = [], []
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < MIN: continue
        fa = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c]); base = -Ze + fa
        p = anchor + base - base[aidx]; preds.append(p); kn_.append(rmse(p[kn], TVTin[kn]))
    if not preds: return None
    preds = np.array(preds); kn_ = np.array(kn_); wts = 1 / (kn_ + 1); wts /= wts.sum()
    return (preds * wts[:, None]).sum(0), float(kn_.min())
def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0: return None
    ref, cloud, vgm = _G["ref"], _G["cloud"], _G["vgm"]
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values; TVTin, TVT = df.TVT_input.values, df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
    cx, cy = df.X.median(), df.Y.median(); oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - cx, oth.my.values - cy); order = np.argsort(dd); names = oth.index.values[order]
    pool = list(names[:12])
    if len(pool) < 6: return None
    ms = {"near_4": list(names[:4]), "near_5": list(names[:5]), "dir_4": directional_select(pool, cx, cy, ref, 4)}
    M = {}
    for k, nm in ms.items():
        r = member(nm, cloud, vgm, anchor, aidx, Xe, Ye, Ze, kn, TVTin)
        if r: M[k] = r
    if "near_4" not in M: return None
    def pipe(ru, kmin):
        drift = np.clip(ru - anchor, -CAP, CAP); pcap = anchor + drift
        damp = float(np.clip(1 - (kmin - 3) / 20, 0.2, 1.0)); wgt = damp * np.exp(-np.hypot(Xe - ax, Ye - ay) / L)
        return wgt * pcap + (1 - wgt) * anchor
    out = {"n": int(ev.sum())}
    ru, kmin_a = M["near_4"]; kmin_b = rmse(ru[kn], TVTin[kn])
    out["near4_a"] = rmse(pipe(ru, kmin_a)[ev], TVT[ev]); out["near4_b"] = rmse(pipe(ru, kmin_b)[ev], TVT[ev])
    av = [k for k in ["near_4", "near_5", "dir_4"] if k in M]
    ru2 = np.mean([M[k][0] for k in av], 0); kmin2_a = np.mean([M[k][1] for k in av]); kmin2_b = rmse(ru2[kn], TVTin[kn])
    out["ens_a"] = rmse(pipe(ru2, kmin2_a)[ev], TVT[ev]); out["ens_b"] = rmse(pipe(ru2, kmin2_b)[ev], TVT[ev])
    # ---- decompose agent's gain: min-kmin (less damping) vs averaging ----
    kmin_min = min(M[k][1] for k in av)                       # agent: min over members
    out["ens_minkmin"] = rmse(pipe(ru2, kmin_min)[ev], TVT[ev])   # ensemble + min-kmin (agent's method)
    out["near4_minkmin"] = rmse(pipe(ru, kmin_min)[ev], TVT[ev])  # near4 ALONE + reduced damp (no averaging)
    return out
def main():
    from multiprocessing import Pool
    files = sorted(glob.glob("input/train/*__horizontal_well.csv"))
    ref, cloud, clouds = E.build_reference(files); vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    with Pool(8, initializer=_init, initargs=(ref, cloud, vgm)) as p:
        res = [r for r in p.imap(_work, files, chunksize=4) if r]
    d = pd.DataFrame(res); n = d["n"].values
    def pl(c): return float(np.sqrt(np.sum(d[c].values ** 2 * n) / n.sum()))
    a4, b4, ea, eb = pl("near4_a"), pl("near4_b"), pl("ens_a"), pl("ens_b")
    em, n4m = pl("ens_minkmin"), pl("near4_minkmin")
    print(f"single near4  damp=min-formation(prod): {a4:.4f}  (exp029=10.6414 健全性)")
    print(f"single near4  damp=blended-knerr      : {b4:.4f}  Δ={b4-a4:+.4f}")
    print(f"ens near45dir4 mean-kmin(公平)        : {ea:.4f}  Δvs near4={ea-a4:+.4f}  <- 純ensembling(damp同等)")
    print(f"ens near45dir4 blended-kmin           : {eb:.4f}  Δvs near4={eb-a4:+.4f}")
    print(f"--- agent法の正体: min-kmin(=減衰を弱める) の分解 ---")
    print(f"ens near45dir4 MIN-kmin(agent法)      : {em:.4f}  Δvs near4={em-a4:+.4f}  <- agentの-0.09を再現?")
    print(f"near4単独 + MIN-kmin(平均なし減衰のみ) : {n4m:.4f}  Δvs near4={n4m-a4:+.4f}  <- 平均しなくても同じ利得なら正体は減衰")
    print(f"\n★分解: agent gain({em-a4:+.4f}) のうち, 減衰のみ(平均なし)={n4m-a4:+.4f}, 平均の純寄与={em-n4m:+.4f}")
    print(f"  → 減衰を弱める = exp024/exp027 の damp緩和(CV利得→LB非転移の罠)と同一レバー")
if __name__ == "__main__":
    main()
