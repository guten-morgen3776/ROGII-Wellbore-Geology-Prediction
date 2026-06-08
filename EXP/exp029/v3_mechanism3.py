"""
V3 深掘り3: なぜ被覆≠精度なのか。final blend の実効重み w_eff を far点で測る。
final = w_eff*pcap + (1-w_eff)*anchor,  w_eff = damp*exp(-dist/L).
far点は anchor から遠い(exp小) → w_eff≈0 で面情報が消える。これが K に依らず効くなら
「被覆できても面の寄与がゼロなので救えない」が真の機序。
さらに rawUK が真値に近いか(被覆点で面は正しいのに捨てられているのか)を確認。
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp029_compute as C
E = C.E
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
KS = [3, 5, 8, 12, 20]
HFAR = 1000.0
L = E.BLEND_L


def predict_k_weff(df, ref, cloud, vgm, w, k):
    """predict_k と同じだが w_eff(= damp*exp(-dist/L)) も返す。"""
    kn = df.TVT_input.notna().values; ev = ~kn
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    TVTin, TVT = df.TVT_input.values, df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
    nX, nY, sel = C.neighbors(df, w, ref, cloud, k)
    if len(nX) < E.MIN_NB_PTS:
        return None
    preds, knerr = [], []
    for cc in E.FORMS:
        fv = cloud[cc][sel]; m = np.isfinite(fv)
        if m.sum() < E.MIN_NB_PTS:
            continue
        fa = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[cc]); base = -Ze + fa
        p = anchor + base - base[aidx]; preds.append(p); knerr.append(C.rmse(p[kn], TVTin[kn]))
    if not preds:
        return None
    preds = np.array(preds); knerr = np.array(knerr); wts = 1/(knerr+1); wts /= wts.sum()
    rawuk = (preds*wts[:, None]).sum(0)
    drift = np.clip(rawuk-anchor, -E.DRIFT_CAP, E.DRIFT_CAP); pcap = anchor+drift
    damp = float(np.clip(1-(knerr.min()-3)/20, 0.2, 1.0))
    dist = np.hypot(Xe-ax, Ye-ay)
    weff = damp*np.exp(-dist/L)
    final = weff*pcap + (1-weff)*anchor
    return {"ev": ev, "rawuk": rawuk, "pcap": pcap, "final": final, "true": TVT,
            "anchor": anchor, "weff": weff, "nX": nX, "nY": nY, "Xe": Xe, "Ye": Ye, "dist": dist}


def main():
    files = sorted((INPUT / "train").glob("*__horizontal_well.csv"))
    fmap = {f.name.split("__")[0]: f for f in files}
    ref, cloud, clouds = E.build_reference([str(f) for f in files])
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    well = pd.read_pickle(HERE / "exp029_well.pkl")
    cand = well[(well.max_h3 > HFAR) & (well.n > 1500)].sort_values("max_h3", ascending=False)
    wids = list(cand.index[:28])

    WE = {k: [] for k in KS}; DIST = []; AR = {k: [] for k in KS}
    APCAP = {k: []for k in KS}  # |pcap-true| 面(cap後)が真値に近いか
    for w in wids:
        df = pd.read_csv(fmap[w]).dropna(subset=["TVT", "Z", "X", "Y"])
        kn = df.TVT_input.notna().values
        if (~kn).sum() == 0 or kn.sum() == 0:
            continue
        r3 = predict_k_weff(df, ref, cloud, vgm, w, 3)
        if r3 is None:
            continue
        ev = r3["ev"]; Xe = r3["Xe"][ev]; Ye = r3["Ye"][ev]
        h3 = C.signed_hull_dist(r3["nX"], r3["nY"], Xe, Ye)
        far_m = h3 > HFAR
        if far_m.sum() < 30:
            continue
        DIST.append(r3["dist"][ev][far_m])
        for k in KS:
            rk = predict_k_weff(df, ref, cloud, vgm, w, k)
            if rk is None:
                continue
            WE[k].append(rk["weff"][ev][far_m])
            AR[k].append(np.abs(rk["rawuk"][ev][far_m]-rk["true"][ev][far_m]))
            APCAP[k].append(np.abs(rk["pcap"][ev][far_m]-rk["true"][ev][far_m]))
    DIST = np.concatenate(DIST)
    for k in KS:
        WE[k] = np.concatenate(WE[k]); AR[k] = np.concatenate(AR[k]); APCAP[k] = np.concatenate(APCAP[k])
    N = len(DIST)
    print(f"[V3.3] far eval points = {N}")
    print(f"  far点の anchor距離 dist: median={np.median(DIST):.0f}ft mean={DIST.mean():.0f}ft "
          f"(BLEND_L={L})")
    print(f"\n=== far点での final 実効重み w_eff (= damp*exp(-dist/L)); 1=面そのまま 0=anchor ===")
    print(f"  {'K':>3} {'med_weff':>9} {'mean_weff':>10} {'%weff<0.05':>11} {'MAE_pcap(面cap)':>15} {'MAE_raw':>9}")
    for k in KS:
        print(f"  {k:>3} {np.median(WE[k]):>9.3f} {WE[k].mean():>10.3f} "
              f"{(WE[k]<0.05).mean()*100:>10.1f}% {APCAP[k].mean():>15.2f} {AR[k].mean():>9.2f}")
    print(f"\n  → w_eff が K に依らず ~0 なら、far点では面(pcap)が被覆されても final に反映されない=救えない。")
    print(f"  → MAE_pcap(cap後の面)が小さくても final に効かないことを示す。")


if __name__ == "__main__":
    main()
