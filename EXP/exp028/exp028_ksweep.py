"""
exp028 — 仮説検証「外挿になりうる井は近傍K本を増やして内挿に近づければよいのでは?」

検証点(全773 honest CV, leak-free):
  (A) K を増やすと外挿が内挿化するか = 被覆(bbox_out_frac / onesided_R)が K で下がるか。
      ★帯状分布の縁の井は、反対側に井が無いので K を増やしても片側のまま、という限界を定量化。
  (B) rawUK / final の pooled が K でどう動くか。**全体**と**外挿strata**(K=3幾何で onesided/bbox_out 高)で別々に。
      内挿の井(K=3で十分)を larger K が薄めて悪化させないかも見る。
  (C) 適応K: 外挿井のみ K を増やす(内挿井は K=3 維持)。

K と damp/blend は eval 真値を使わない=leak-free。
実行: EXP/exp008/.venv/bin/python EXP/exp028/exp028_ksweep.py --procs 9
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E  # noqa: E402
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, MIN, CAP, L = E.FORMS, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L
KS = [3, 5, 8, 12, 20]


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def angular_R(ang):
    if len(ang) == 0:
        return np.nan
    return float(np.hypot(np.cos(ang).mean(), np.sin(ang).mean()))


def predict_k(df, w, ref, cloud, vgm, k):
    """指定 k で rawUK と final の eval 予測 + 被覆指標を返す。exp021 機構準拠。"""
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    TVTin, TVT = df.TVT_input.values, df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(dd)[:k]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    nX, nY = cloud["X"][sel], cloud["Y"][sel]
    if len(nX) < MIN:
        return None
    # 被覆指標(この k での)
    bbox_out = float(np.mean((Xe[ev] < nX.min()) | (Xe[ev] > nX.max()) |
                             (Ye[ev] < nY.min()) | (Ye[ev] > nY.max())))
    onesided = angular_R(np.arctan2(nY - ty, nX - tx))
    cmind = float(np.hypot(nX - tx, nY - ty).min())

    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < MIN:
            continue
        fa = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c]); base = -Ze + fa
        p = anchor + base - base[aidx]; preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    if not preds:
        return None
    preds = np.array(preds); knerr = np.array(knerr); wts = 1 / (knerr + 1); wts /= wts.sum()
    rawuk = (preds * wts[:, None]).sum(0)
    drift = np.clip(rawuk - anchor, -CAP, CAP); pcap = anchor + drift
    damp = float(np.clip(1 - (knerr.min() - 3) / 20, 0.2, 1.0))
    wgt = damp * np.exp(-np.hypot(Xe - ax, Ye - ay) / L)
    final = wgt * pcap + (1 - wgt) * anchor
    return {"wid": w, "n": int(ev.sum()),
            "rawuk": rawuk[ev], "final": final[ev], "true": TVT[ev], "anchor": anchor,
            "bbox_out": bbox_out, "onesided": onesided, "cmind": cmind}


_G = {}
def _init(ref, cloud, vgm): _G.update(ref=ref, cloud=cloud, vgm=vgm)

def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    out = {}
    for k in KS:
        r = predict_k(df, w, _G["ref"], _G["cloud"], _G["vgm"], k)
        if r is None:
            return None
        out[k] = r
    return w, out


def pooled_over(items, key):
    p = np.concatenate([it[key] for it in items]); t = np.concatenate([it["true"] for it in items])
    return rmse(p, t)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=9); a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    from multiprocessing import Pool
    with Pool(a.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
        res = [r for r in pool.imap(_work, files, chunksize=4) if r]
    # 各 well の K=3 幾何で strata 固定
    by_k = {k: [res_i[1][k] for res_i in res] for k in KS}
    base3 = {r[0]: r[1][3] for r in res}
    onesided3 = np.array([base3[w]["onesided"] for w, _ in res])
    bbox3 = np.array([base3[w]["bbox_out"] for w, _ in res])
    interior = bbox3 <= 0.01
    extrap = bbox3 > 0.25
    onesided_hi = onesided3 > np.quantile(onesided3, 0.75)

    print("=" * 78)
    print("(A) K を増やすと外挿は内挿化するか — 被覆指標の K 依存")
    print("=" * 78)
    print(f"{'K':>4} {'bbox_out平均':>12} {'onesided平均':>12} {'cmind中央(ft)':>14} "
          f"{'外挿井(bbox>.25)':>16}")
    for k in KS:
        items = by_k[k]
        bo = np.mean([it["bbox_out"] for it in items])
        os_ = np.mean([it["onesided"] for it in items])
        cm = np.median([it["cmind"] for it in items])
        nex = int(np.sum([it["bbox_out"] > 0.25 for it in items]))
        print(f"{k:>4} {bo:>12.3f} {os_:>12.3f} {cm:>14.0f} {nex:>16d}")
    # K=3 で外挿だった井が larger K で内挿化したか
    print("\n  K=3で外挿(bbox_out>0.25)だった井が larger K で bbox_out が下がるか(同一井追跡):")
    ex_ids = [w for (w, _), e in zip(res, extrap) if e]
    print(f"  対象 {len(ex_ids)} 井の bbox_out 平均:")
    for k in KS:
        m = {r[0]: r[1][k] for r in res}
        print(f"    K={k:>2}: {np.mean([m[w]['bbox_out'] for w in ex_ids]):.3f}  "
              f"onesided {np.mean([m[w]['onesided'] for w in ex_ids]):.3f}")

    print("\n" + "=" * 78)
    print("(B) pooled RMSE の K 依存(全体 / strata)")
    print("=" * 78)
    print(f"{'K':>4} {'rawuk全体':>10} {'final全体':>10} {'rawuk内挿':>10} {'rawuk外挿':>10} "
          f"{'final外挿':>10} {'rawuk片側':>10}")
    for k in KS:
        items = by_k[k]
        it_int = [it for it, m in zip(items, interior) if m]
        it_ext = [it for it, m in zip(items, extrap) if m]
        it_os = [it for it, m in zip(items, onesided_hi) if m]
        print(f"{k:>4} {pooled_over(items,'rawuk'):>10.3f} {pooled_over(items,'final'):>10.3f} "
              f"{pooled_over(it_int,'rawuk'):>10.3f} {pooled_over(it_ext,'rawuk'):>10.3f} "
              f"{pooled_over(it_ext,'final'):>10.3f} {pooled_over(it_os,'rawuk'):>10.3f}")
    print(f"  (内挿={interior.sum()}井 / 外挿={extrap.sum()}井 / 片側hi={onesided_hi.sum()}井; flat全体=15.9099)")

    print("\n" + "=" * 78)
    print("(C) 適応K: 外挿井(K=3でbbox_out>0.25)のみ larger K, 内挿井は K=3 維持")
    print("=" * 78)
    m_by = {r[0]: r[1] for r in res}
    wids = [w for w, _ in res]
    for kbig in [5, 8, 12, 20]:
        rr, tt = [], []
        for w in wids:
            use = kbig if m_by[w][3]["bbox_out"] > 0.25 else 3
            rr.append(m_by[w][use]["rawuk"]); tt.append(m_by[w][use]["true"])
        pr = rmse(np.concatenate(rr), np.concatenate(tt))
        # final 版も
        rrf = [m_by[w][(kbig if m_by[w][3]["bbox_out"] > 0.25 else 3)]["final"] for w in wids]
        prf = rmse(np.concatenate(rrf), np.concatenate(tt))
        print(f"  外挿井→K={kbig:>2}: rawuk全体={pr:.3f}  final全体={prf:.3f}  "
              f"(K=3一律 rawuk={pooled_over(by_k[3],'rawuk'):.3f}/final={pooled_over(by_k[3],'final'):.3f})")

    # ---- per-well per-K 保存(holdout / workflow 用) ----
    tg = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    tg = tg[tg.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"]
    rows = []
    for w in wids:
        d = {"wid": w, "n": m_by[w][3]["n"], "tw_group": tg.get(w, -1),
             "bbox3": m_by[w][3]["bbox_out"], "onesided3": m_by[w][3]["onesided"]}
        for k in KS:
            d[f"rawuk_{k}"] = rmse(m_by[w][k]["rawuk"], m_by[w][k]["true"])
            d[f"final_{k}"] = rmse(m_by[w][k]["final"], m_by[w][k]["true"])
        rows.append(d)
    pw = pd.DataFrame(rows).set_index("wid")
    pw.to_pickle(HERE / "exp028_ksweep_perwell.pkl")
    pw.to_csv(HERE / "exp028_ksweep_perwell.csv")
    # 点も保存(正確な pooled holdout 用)
    import pickle
    pts = {w: {k: {"final": m_by[w][k]["final"].astype(np.float32),
                   "true": m_by[w][k]["true"].astype(np.float32)} for k in KS} for w in wids}
    with open(HERE / "exp028_ksweep_points.pkl", "wb") as fh:
        pickle.dump(pts, fh)

    print("\n" + "=" * 78)
    print("(D) typewell-group honest holdout: K を片foldで選び他foldで評価(過適合チェック)")
    print("=" * 78)
    grp = pw["tw_group"].values
    gids = sorted(set(grp.tolist()) - {-1})
    A = set(gids[::2]); B = set(gids[1::2])
    mA = np.isin(grp, list(A)); mB = np.isin(grp, list(B))
    def pool_final(maskwells, k):
        ww = [w for w, mm in zip(wids, maskwells) if mm]
        p = np.concatenate([m_by[w][k]["final"] for w in ww])
        t = np.concatenate([m_by[w][k]["true"] for w in ww])
        return rmse(p, t)
    for name, mtune, mtest in [("tuneA->testB", mA, mB), ("tuneB->testA", mB, mA)]:
        bestk = min(KS, key=lambda k: pool_final(mtune, k))
        oos = pool_final(mtest, bestk); oos3 = pool_final(mtest, 3)
        print(f"  {name}: best K={bestk}  OOS final={oos:.3f}  K=3 final={oos3:.3f}  Δ={oos-oos3:+.3f}")
    print("\n[done] wrote exp028_ksweep_perwell.{pkl,csv}, exp028_ksweep_points.pkl")


if __name__ == "__main__":
    main()
