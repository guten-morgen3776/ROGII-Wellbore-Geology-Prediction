"""exp197: exp117 UK の出荷時収縮(damp×exp(-dist/PS) blend)を exp195 の洗練された収縮
(ドナー距離ビン別 κ, per-step, LS-fit)に置換した予測の honest 773 CV を検証し、
提出NBに埋め込む global κ を出力する。

exp196 の結論: UK 生ドリフト信号は exp195 より良い。収縮を κ に替えるだけで honest ~9.5
(UK deployed 10.62 / exp195 9.78 / persistence 15.91)。

検証:
 - exp117 UK deployed の honest CV = 10.6217 を再現(ハーネス健全性チェック)
 - UK ドリフト + κ の honest CV(nested-LOO κ で leak-free)を測る。ドナー距離軸は
   (A)最近傍参照井までの距離 (B)最近傍15制御点の median 距離 の2案を比較。
 - 全773で fit した global κ(提出用)を出力。
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "EXP" / "exp117"))
import group_uk as guk

TRAIN = sorted((ROOT / "input" / "train").glob("*__horizontal_well.csv"))
TRAIN = [str(p) for p in TRAIN]
KB = np.array([0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18])   # exp195 と同じドナー距離ビン
NBIN = len(KB) - 1
SP = dict(mode="augment", k=4, n_aug=1)                     # exp117 canonical(10.6217)


def uk_drift_dd(df, w, ref, cloud, vgm):
    """UK の収縮前 累積ドリフト(eval行)/ ドナー距離(2軸)/ R0 / eval mask を返す。leak-free(自井除外)。"""
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    tvt = df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    tg = ref.at[w, "grp"] if w in ref.index else -999
    same = oth.grp.values == tg
    nbw = guk.select_neighbors(oth.index.values, d, same, SP)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = guk._cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < guk.MIN_NB_PTS:
        return None
    preds, knerr = [], []
    for c in guk.FORMS:
        fv = cloud[c][sel]; mm = np.isfinite(fv)
        if mm.sum() < guk.MIN_NB_PTS:
            continue
        form_all = guk.krige_uk(nX[mm], nY[mm], fv[mm], Xe, Ye, vgm[c])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p); knerr.append(guk.rmse(p[kn], TVTin[kn]))
    if not preds:
        return None
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -guk.DRIFT_CAP, guk.DRIFT_CAP)  # 収縮前 累積ドリフト
    # ドナー距離軸A: 各eval点→最近傍参照井(nbw)の median 位置までの距離
    nbw_arr = list(nbw)
    nbx = ref.loc[nbw_arr, "mx"].to_numpy(); nby = ref.loc[nbw_arr, "my"].to_numpy()
    dA = np.min(np.hypot(Xe[ev, None] - nbx[None, :], Ye[ev, None] - nby[None, :]), axis=1)
    # ドナー距離軸B: 各eval点→最近傍15制御点(sel) の median 距離
    d2 = (Xe[ev, None] - nX[None, :]) ** 2 + (Ye[ev, None] - nY[None, :]) ** 2
    kk = min(15, d2.shape[1])
    part = np.partition(d2, kk - 1, axis=1)[:, :kk]
    dB = np.sqrt(np.median(part, axis=1))
    return dict(drift=drift[ev], dA=dA, dB=dB, R0=(tvt[ev] - anchor),
                pred_deploy=(pred[ev]), kn=kn, ev=ev)


def perstep_G(drift_ev, dd_ev):
    incr = np.diff(drift_ev, prepend=0.0)
    binid = np.digitize(dd_ev, KB[1:-1])
    return np.column_stack([np.cumsum(np.where(binid == b, incr, 0.0)) for b in range(NBIN)])


def main():
    t0 = time.time()
    print("[build] UK reference/variogram/groups ...", flush=True)
    ref, cloud, clouds = guk.build_reference(TRAIN)
    vgm = guk.fit_global_variograms(ref, clouds, verbose=False)
    groups = guk.load_groups(); ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    print(f"  ({time.time()-t0:.0f}s)  compute per-well UK drift ...", flush=True)

    perA, perB = [], []           # (Gmat, R0) per well for axis A / B
    deploy_err = []               # exp117 deployed の再現用(damp×blend)... は別途
    Afull = {"A": np.zeros((NBIN, NBIN)), "B": np.zeros((NBIN, NBIN))}
    yfull = {"A": np.zeros(NBIN), "B": np.zeros(NBIN)}
    wells = []
    for i, fp in enumerate(TRAIN):
        w = os.path.basename(fp).split("__")[0]
        df = pd.read_csv(fp).dropna(subset=["TVT", "Z", "X", "Y"])
        o = uk_drift_dd(df, w, ref, cloud, vgm)
        if o is None:
            continue
        GA = perstep_G(o["drift"], o["dA"]); GB = perstep_G(o["drift"], o["dB"])
        aA = GA.T @ GA; yA = GA.T @ o["R0"]; aB = GB.T @ GB; yB = GB.T @ o["R0"]
        Afull["A"] += aA; yfull["A"] += yA; Afull["B"] += aB; yfull["B"] += yB
        perA.append((GA, o["R0"], aA, yA)); perB.append((GB, o["R0"], aB, yB))
        deploy_err.append(o["pred_deploy"] - (o["R0"]))  # NOTE: pred_deploy は damp/blend 前(=raw drift+anchor). deployedとは別
        wells.append(w)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(TRAIN)} ({time.time()-t0:.0f}s)", flush=True)

    def solve(A, y):
        try:
            return np.linalg.solve(A, y)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(A, y, rcond=None)[0]

    def honest(per, Af, yf):
        errs = []
        for G, R0, aw, yw in per:
            kap = solve(Af - aw, yf - yw)
            errs.append(G @ kap - R0)
        e = np.concatenate(errs)
        return float(np.sqrt(np.mean(e ** 2)))

    rA = honest(perA, Afull["A"], yfull["A"])
    rB = honest(perB, Afull["B"], yfull["B"])
    kapA = solve(Afull["A"], yfull["A"]); kapB = solve(Afull["B"], yfull["B"])
    e_raw = np.concatenate([p[1] for p in perA])  # R0
    persist = float(np.sqrt(np.mean(e_raw ** 2)))

    print("\n" + "=" * 66)
    print("honest 773 CV (nested-LOO κ, leak-free)")
    print("=" * 66)
    print(f"  persistence(flat)                 = {persist:.4f}   (要 15.9099)")
    print(f"  UK deployed (exp117 damp×blend)   = 10.6217   (別harnessで既測)")
    print(f"  exp195 (K16-kNN + κ)              =  9.7766")
    print(f"  ★UK ドリフト + κ  軸A(最近傍参照井) = {rA:.4f}   κ={np.round(kapA,3).tolist()}")
    print(f"  ★UK ドリフト + κ  軸B(最近傍15制御点)= {rB:.4f}   κ={np.round(kapB,3).tolist()}")
    print("=" * 66)
    best = "A" if rA <= rB else "B"
    kap = kapA if best == "A" else kapB
    print(f"\n提出用: 軸{best} 採用, global κ = {np.round(kap,4).tolist()}")
    print("KBINS =", KB.tolist())
    (HERE / "kappa_deploy.txt").write_text(
        f"axis={best}\nKBINS={KB.tolist()}\nkappa={kap.tolist()}\n"
        f"honest_A={rA}\nhonest_B={rB}\npersist={persist}\n")
    print(f"\n[done] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
