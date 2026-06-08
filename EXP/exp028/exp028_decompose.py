"""
exp028 — 著しく悪い井の根本原因「細分化」: **UK面自体(rawUK)が外す理由**を分解

前提の転換(exp024 LB=12.329 で確定):
  exp021(damp強)LB12.197 > exp024(damp弱/shrink置換)LB12.329。**LBでは damping が正しく機能**
  (外挿の多いtestでUKは不信頼→anchor寄せが安全)。CVで効いた「damp緩和」はtrain分布への過適合で
  LB非転移=dead end([[rogii-exp027-error-trend]])。よって本質の敵は**後処理でなくUK面そのものが外すこと**、
  特に**外挿で**(LBはそこに住む)。

理論(exp027, −Z厳密相殺): rawUK eval誤差 err(s)=[TVT(s)-anchor]-[rawUK(s)-anchor]
  = true_change - pred_change。s=MD-MD_anchor。誤差は「真のdip×距離 − 予測dip×距離」が主成分。

本スクリプト: 全773井で rawUK 誤差を分解し、worst-rawUK 井の原因を細分類。
  (A) level / dip / curvature 分解(eval): 誤差のどの成分が支配的か
  (B) ★leak-free 検出可能性: 既知ゾーンで UK の dip 誤差が出ているか(=近傍が構造的に不整合で
      予測前から面が傾き違い)→ 出ていれば検出可能、eval でのみ出るなら外挿発散
  (C) 近傍 dip 不一致: K近傍が各々違う dip を示すか(krigingが矛盾構造を平均)
  (D) 外挿幾何: onesided / bbox_out / cloud_min_dist (exp027_well から join)
  (E) 方向: overshoot(予測dipが急すぎ) / undershoot(緩すぎ)
出力: exp028_decompose.{pkl,csv} + worst井の dump(forensics2/<wid>.npz)
実行: EXP/exp008/.venv/bin/python EXP/exp028/exp028_decompose.py --topn 30 --procs 9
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
FORMS, K, MIN, CAP, L = E.FORMS, E.K, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def lin_decomp(s, y):
    """y を s で 1次回帰し (intercept, slope, 残差RMS, 線形R2)。"""
    s = np.asarray(s, float); y = np.asarray(y, float)
    if len(s) < 3 or np.ptp(s) == 0:
        return float(np.mean(y)) if len(y) else 0.0, 0.0, float(np.std(y)) if len(y) else 0.0, 0.0
    b, a = np.polyfit(s, y, 1)
    resid = y - (a + b * s)
    ss = np.sum((y - y.mean()) ** 2) + 1e-9
    return float(a), float(b), float(np.sqrt(np.mean(resid ** 2))), float(1 - np.sum(resid ** 2) / ss)


_G = {}
def _init(ref, cloud, vgm, dumpset, well_geo):
    _G.update(ref=ref, cloud=cloud, vgm=vgm, dumpset=dumpset, well_geo=well_geo)


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    MDe, GRe = df.MD.values, df.GR.values
    TVTin, TVT = df.TVT_input.values, df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx])
    ax, ay, aMD = Xe[aidx], Ye[aidx], MDe[aidx]
    s = MDe - aMD

    ref, cloud, vgm = _G["ref"], _G["cloud"], _G["vgm"]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(dd); nb_ids = list(oth.index.values[order[:K]])
    nbw = set(nb_ids)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    nX, nY = cloud["X"][sel], cloud["Y"][sel]
    nW = cloud["W"][sel]
    if len(nX) < MIN:
        return None

    preds, knerr, surf = [], [], {}
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < MIN:
            continue
        fa = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c]); surf[c] = fa
        base = -Ze + fa; p = anchor + base - base[aidx]
        preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    if not preds:
        return None
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1 / (knerr + 1); wts /= wts.sum()
    rawuk = (preds * wts[:, None]).sum(0)
    bestc = FORMS[int(np.argmin(knerr))]

    rec = {"wid": w, "n_eval": int(ev.sum()), "anchor": anchor}
    rec["rawuk_rmse"] = rmse(rawuk[ev], TVT[ev])
    rec["flat_rmse"] = rmse(anchor, TVT[ev])
    rec["true_drift"] = float(np.mean(TVT[ev]) - anchor)

    # (A) eval 分解: 誤差 = true_change - pred_change
    err_ev = (TVT[ev] - anchor) - (rawuk[ev] - anchor)
    a_e, b_e, curv_e, r2_e = lin_decomp(s[ev], err_ev)
    rec["err_level"] = a_e            # s=0 切片(本来0近傍; 大なら known/eval 段差)
    rec["err_dip"] = b_e              # 誤差の沿坑勾配 = dip誤差
    rec["err_dip_span"] = float(b_e * (s[ev].max() - s[ev].min()))
    rec["err_curv_rms"] = curv_e      # 線形除去後(wander/段差)
    rec["err_lin_r2"] = r2_e
    # SSE 寄与の分解(level^2 ・ dip成分 ・ curv)
    sse = np.sum(err_ev ** 2) + 1e-9
    lin = a_e + b_e * s[ev]
    rec["frac_curv"] = float(np.sum((err_ev - lin) ** 2) / sse)        # 非線形(wander)比
    rec["frac_level"] = float(np.sum((a_e + 0 * s[ev]) ** 2) / sse)    # 定数オフセット比(粗)

    # 真/予測の dip(沿坑)
    _, td_e, _, _ = lin_decomp(s[ev], TVT[ev] - anchor)
    _, pd_e, _, _ = lin_decomp(s[ev], rawuk[ev] - anchor)
    rec["true_dip_eval"] = td_e; rec["pred_dip_eval"] = pd_e
    rec["dir"] = "overshoot" if abs(pd_e) > abs(td_e) else "undershoot"

    # (B) ★leak-free: 既知ゾーンの dip 誤差
    err_kn = (TVTin[kn] - anchor) - (rawuk[kn] - anchor)
    _, b_k, _, _ = lin_decomp(s[kn], err_kn)
    rec["err_dip_known"] = b_k
    rec["knerr_best"] = float(knerr.min())
    # 検出可能性: 既知 dip 誤差が eval dip 誤差を符号一致で説明するか
    rec["dip_sign_match"] = int(np.sign(b_k) == np.sign(b_e) and abs(b_k) > 1e-4)
    rec["dip_known_over_eval"] = float(b_k / b_e) if abs(b_e) > 1e-4 else np.nan

    # (C) 近傍 dip 不一致: best formation で各近傍の平面 dip を比較
    dirv = np.array([np.mean(Xe[ev]) - ax, np.mean(Ye[ev]) - ay])
    nrm = np.hypot(*dirv) + 1e-9; dirv = dirv / nrm
    nb_dips = []
    for nb in nb_ids:
        mnb = (nW == nb) & np.isfinite(cloud[bestc][sel])
        if mnb.sum() < MIN:
            continue
        A = np.c_[nX[mnb], nY[mnb], np.ones(mnb.sum())]
        coef, *_ = np.linalg.lstsq(A, cloud[bestc][sel][mnb], rcond=None)
        nb_dips.append(coef[0] * dirv[0] + coef[1] * dirv[1])   # 勾配·軌跡方向
    rec["nb_dip_std"] = float(np.std(nb_dips)) if len(nb_dips) >= 2 else np.nan
    rec["nb_dip_mean"] = float(np.mean(nb_dips)) if nb_dips else np.nan

    # (D) 幾何は exp027_well から join(main で)
    # dump(worst rawUK 井)
    if w in _G["dumpset"]:
        (HERE / "forensics2").mkdir(exist_ok=True)
        np.savez_compressed(HERE / "forensics2" / f"{w}.npz",
            MD=MDe, X=Xe, Y=Ye, Z=Ze, TVT=TVT, TVT_input=TVTin, GR=GRe,
            kn=kn, ev=ev, aidx=aidx, anchor=anchor, s=s,
            rawuk=rawuk, pred_per_form=preds, forms=np.array(list(surf.keys())),
            knerr=knerr, nb_ids=np.array(nb_ids), nb_dips=np.array(nb_dips))
    return rec


def classify(r):
    """rawUK 失敗の細分類(rawuk_rmse 大の井向け)。
    ⚠ 訂正(7エージェント検証, README §2): DIP_DETECTABLE と DIP_EXTRAP の区別は **統計的に無効**。
    判定に使う dip_sign_match(既知/eval の dip 誤差の符号一致)は無条件では 52.8%≒偶然で、
    この条件を要件にするため DIP_DETECTABLE は循環ラベリング(定義上100%一致)になる。
    両群の |err_dip_known| は同等・corr(known,eval dip)=−0.065 で、実体は単一の
    『DIP_OVERSHOOT_EXTRAP(外挿でトレンド面が dip を過外挿)』。leak-free 補正は不可(README §3)。
    本関数は一次分解の記録として残すが、解釈は README の検証済 taxonomy を参照。"""
    if r["rawuk_rmse"] < 12:
        return "OK_RAWUK"
    if r["err_lin_r2"] < 0.35 or r["frac_curv"] > 0.6:
        return "WANDER/STEP(非線形)"
    # dip 支配
    if r["dip_sign_match"] and abs(r.get("err_dip_known", 0)) > 0.003:
        base = "DIP_DETECTABLE(既知でも傾き違い=近傍構造不整合)"
    elif r.get("nb_dip_std", 0) is not None and (r.get("nb_dip_std") or 0) > 0.01:
        base = "DIP_NEIGHBOR_DISAGREE(近傍が別dip)"
    else:
        base = "DIP_EXTRAP(既知OK・外挿で発散)"
    return base + ("/overshoot" if r["dir"] == "overshoot" else "/undershoot")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topn", type=int, default=30); ap.add_argument("--procs", type=int, default=9)
    a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    geo = pd.read_pickle(HERE.parents[0] / "exp027" / "exp027_well.pkl")
    # worst rawUK は exp027_postproc(rmse_rawuk)で先に決める
    pp = pd.read_csv(HERE.parents[0] / "exp027" / "exp027_postproc.csv").set_index("wid")
    dumpset = set(pp.sort_values("rmse_rawuk", ascending=False).head(a.topn).index)

    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    from multiprocessing import Pool
    with Pool(a.procs, initializer=_init, initargs=(ref, cloud, vgm, dumpset, geo)) as pool:
        recs = [r for r in pool.imap(_work, files, chunksize=4) if r]
    R = pd.DataFrame(recs).set_index("wid")
    # join 幾何
    for c in ["cloud_onesided_R", "bbox_out_frac", "cloud_min_dist", "nb_d1", "gr_eval_std", "n_cloud"]:
        R[c] = geo[c]
    R["primary"] = R.apply(classify, axis=1)
    R.to_pickle(HERE / "exp028_decompose.pkl"); R.to_csv(HERE / "exp028_decompose.csv")

    print(f"全{len(R)}井。rawUK が悪い(rmse>12)井 = {(R.rawuk_rmse>12).sum()}")
    bad = R[R.rawuk_rmse > 12]
    sse = R.rawuk_rmse ** 2 * R.n_eval
    print(f"\n[rawUK失敗の細分類] (rmse>12 の {len(bad)}井; () 内 = 全pooled二乗誤差シェア)")
    for m, sub in bad.groupby("primary"):
        share = 100 * sse[R.primary == m].sum() / sse.sum()
        print(f"  {m:46s} {len(sub):3d}井  median rawuk={sub.rawuk_rmse.median():5.1f}  share={share:4.1f}%")
    print(f"\n  全体 pooled: rawuk={np.sqrt((R.rawuk_rmse**2*R.n_eval).sum()/R.n_eval.sum()):.3f}")

    # eval SSE の成分分解(全 bad)
    print(f"\n[誤差成分(bad井)] frac_curv(非線形) median={bad.frac_curv.median():.2f}  "
          f"dip支配(lin_r2>0.6)={int((bad.err_lin_r2>0.6).sum())}井 / wander={int((bad.err_lin_r2<0.35).sum())}井")
    print(f"  dip検出可能(既知でも符号一致) = {int(bad.dip_sign_match.sum())}/{len(bad)}井  "
          f"(=近傍構造不整合で予測前から傾き違い)")
    print(f"  overshoot={int((bad.dir=='overshoot').sum())} / undershoot={int((bad.dir=='undershoot').sum())}")

    cols = ["rawuk_rmse", "flat_rmse", "true_drift", "err_dip", "err_dip_known", "dip_sign_match",
            "err_lin_r2", "frac_curv", "nb_dip_std", "cloud_onesided_R", "bbox_out_frac", "primary"]
    print(f"\n[worst rawUK 18井]")
    print(R.sort_values("rawuk_rmse", ascending=False).head(18)[cols].round(2).to_string())
    print("\n[done] exp028_decompose.{pkl,csv} + forensics2/<wid>.npz")


if __name__ == "__main__":
    main()
