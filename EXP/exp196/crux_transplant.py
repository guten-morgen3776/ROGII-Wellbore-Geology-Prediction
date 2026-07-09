"""exp196 crux: 「exp195 が UK を上回るのは (A)ドリフト推定が優れているから か
(B)距離適応の収縮較正が優れているから か」を厳密に切り分ける。

方法: 両手法の *収縮前* の生ドリフト信号 D(PSからの累積ドリフト)を評価点ごとに取り出し、
   全く同じ「ドナー距離ビン別ゲイン k_b」較正を両方に施して pooled RMSE を比べる。
   - もし UK_D + 同一較正 ≈ exp195_D + 同一較正 なら → 生ドリフト推定は同等、
     差の正体は収縮較正(B)。
   - もし exp195_D + 較正 が UK_D + 較正 を明確に上回るなら → 生ドリフト推定(A)が優れる。

k_b は各ビンで pred=k_b·D を R0 に最小二乗回帰した最適ゲイン(in-sample, 5パラメータ=無視可)。
両手法に同一手続きなので比較は公平。global(単一ビン)版も併記。
"""
from __future__ import annotations
import glob, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT = ROOT / "input"
sys.path.insert(0, str(ROOT / "EXP" / "exp117"))
sys.path.insert(0, str(HERE))
import group_uk as guk
import attribution as at

TRAIN = at.TRAIN
KB = [0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18]   # exp195 と同じドナー距離ビン


def uk_raw_drift(df, w, ref, cloud, vgm, sp):
    """predict_well_grp の *収縮(damp/blend)前* 生ドリフト(anchor基準の累積)を返す。"""
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    tg = ref.at[w, "grp"] if w in ref.index else -999
    same = oth.grp.values == tg
    nbw = guk.select_neighbors(oth.index.values, d, same, sp)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = guk._cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < guk.MIN_NB_PTS:
        return np.zeros(ev.sum()), kn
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
        return np.zeros(ev.sum()), kn
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -guk.DRIFT_CAP, guk.DRIFT_CAP)  # ★収縮前の生ドリフト
    return drift[ev], kn


def per_bin_gain_rmse(D, R0, dd, edges, label):
    """各ドナー距離ビンで pred=k_b·D を R0 に最小二乗 → 適用 → pooled RMSE。"""
    binid = np.digitize(dd, edges[1:-1])
    pred = np.empty_like(D)
    gains = []
    for b in range(len(edges) - 1):
        m = binid == b
        if m.sum() == 0:
            gains.append(np.nan); continue
        num = np.sum(D[m] * R0[m]); den = np.sum(D[m] ** 2) + 1e-9
        k = num / den
        gains.append(k); pred[m] = k * D[m]
    rm = float(np.sqrt(np.mean((pred - R0) ** 2)))
    # global(単一ゲイン)版
    kg = np.sum(D * R0) / (np.sum(D ** 2) + 1e-9)
    rg = float(np.sqrt(np.mean((kg * D - R0) ** 2)))
    print(f"  {label:28s} per-bin gain RMSE={rm:.4f}   single-gain RMSE={rg:.4f}   "
          f"gains={[round(g,2) for g in gains]}")
    return rm, rg


def main():
    t0 = time.time()
    print("exp195 生ドリフト信号(κ=1)を取得 ...", flush=True)
    o = at.run195(force_kappa=1.0, want_oof=True)
    D195 = o["err"] + o["R0"]          # κ=1 の err = cumsum(g)-R0 = D_raw - R0 → D_raw
    df195 = pd.DataFrame(dict(
        key=np.char.add(np.char.add(o["well"].astype(str), "_"), o["row"].astype(str)),
        D195=D195, R0=o["R0"], dd=o["donor"]))
    print(f"  exp195 pts={len(df195)}  ({time.time()-t0:.0f}s)", flush=True)

    print("UK 生ドリフト信号(収縮前)を取得 ...", flush=True)
    ref, cloud, clouds = guk.build_reference(TRAIN)
    vgm = guk.fit_global_variograms(ref, clouds, verbose=False)
    groups = guk.load_groups(); ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    sp = dict(mode="augment", k=4, n_aug=1)
    keys, Duk = [], []
    for i, fp in enumerate(TRAIN):
        w = os.path.basename(fp).split("__")[0]
        df = pd.read_csv(fp).dropna(subset=["TVT", "Z", "X", "Y"])
        out = uk_raw_drift(df, w, ref, cloud, vgm, sp)
        if out is None:
            continue
        dr, kn = out; nev = (~kn).sum()
        keys.append(np.char.add(np.char.add(np.full(nev, w), "_"),
                                np.arange(1, nev + 1).astype(str)))
        Duk.append(dr)
        if (i + 1) % 200 == 0:
            print(f"  UK {i+1}/{len(TRAIN)} ({time.time()-t0:.0f}s)", flush=True)
    dfuk = pd.DataFrame(dict(key=np.concatenate(keys), Duk=np.concatenate(Duk)))

    m = df195.merge(dfuk, on="key", how="inner")
    print(f"\n整列点 {len(m)}  ({time.time()-t0:.0f}s)")
    D195 = m.D195.to_numpy(); Duk = m.Duk.to_numpy(); R0 = m.R0.to_numpy(); dd = m.dd.to_numpy()

    print("\n" + "=" * 70)
    print("同一の距離適応ゲイン較正を両ドリフト信号に施した pooled RMSE")
    print("=" * 70)
    r195b, r195g = per_bin_gain_rmse(D195, R0, dd, KB, "exp195 ドリフト信号")
    rukb, rukg = per_bin_gain_rmse(Duk, R0, dd, KB, "UK ドリフト信号")
    print("-" * 70)
    print(f"per-bin較正下の差 (UK - exp195) = {rukb - r195b:+.4f}   "
          f"single-gain下の差 = {rukg - r195g:+.4f}")
    print(f"参考: 実測 exp195=9.7766 / UK=10.6217 (差+0.845)")
    # 生ドリフトの真ドリフトとの相関(較正非依存の推定品質)
    print(f"\n生ドリフト vs 真R0 の相関: exp195 r={np.corrcoef(D195,R0)[0,1]:.4f}  "
          f"UK r={np.corrcoef(Duk,R0)[0,1]:.4f}")
    # ドナー距離ビン別の較正非依存相関
    print("ドナー距離ビン別 corr(D,R0)  exp195 / UK:")
    binid = np.digitize(dd, np.array(KB)[1:-1])
    for b in range(len(KB) - 1):
        mb = binid == b
        if mb.sum() < 500:
            continue
        c195 = np.corrcoef(D195[mb], R0[mb])[0, 1]; cuk = np.corrcoef(Duk[mb], R0[mb])[0, 1]
        lo, hi = KB[b], KB[b + 1]
        print(f"   {lo:>5.0f}..{hi:<7.0f} n={mb.sum():>8d}   {c195:.4f} / {cuk:.4f}")
    print(f"\n[done] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
