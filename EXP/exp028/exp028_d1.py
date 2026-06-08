"""
D1: DIP_DETECTABLE は本当に leak-free で救えるか(可約性の核心)

仮説: 既知ゾーンで UK の dip 誤差 b_k が出ている井は、b_k を eval に外挿して
  pred_corr(s) = rawUK(s) + b_k*(s - s_anchor)  で救えるのでは(真値不使用=leak-free)。

補正の作り方(anchor で連続):
  既知ゾーン誤差 err_kn(s) = TVTin(s) - rawUK(s)  (真値=既知のTVTin のみ使用; eval真値不使用)
  これを s で1次回帰: err_kn ≈ a_k + b_k*s。
  anchor では rawUK は厳密に TVTin に一致(p=anchor+base-base[aidx], s_a=0)なので、誤差は
  s=0 で 0 が理想。連続補正 = b_k*(s - s_anchor)。s_anchor は anchor の s(=0)。
  → pred_corr(s) = rawUK(s) + b_k*s   (s は MD-MD_anchor; anchor で +0 → 連続)
  ※ a_k(切片)は anchor 相殺で既に rawUK が吸収済なので加えない(加えると anchor で不連続)。

leak-free 担保: b_k は err_kn = TVTin - rawUK の既知ゾーン回帰のみ。eval の TVT は一切不使用。

測定:
  1) 全773 honest pooled が rawUK(11.031) / final(10.864) からどう動くか。
     (補正は rawUK に適用。final(=damp後)にも適用した版も測る)
  2) corr(err_dip_known, err_dip_eval) と回帰係数、per-well 改善/悪化数。
  3) 転移性: typewell-group holdout / 外挿strata(cloud_onesided_R高 / bbox_out>0.5)で利得が残るか。
  4) exp022(残差トレンド無効・persistence最適)と整合するか。

実行: EXP/exp008/.venv/bin/python EXP/exp028/exp028_d1.py --procs 9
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


def lin_fit(s, y):
    s = np.asarray(s, float); y = np.asarray(y, float)
    if len(s) < 3 or np.ptp(s) == 0:
        return (float(np.mean(y)) if len(y) else 0.0), 0.0
    b, a = np.polyfit(s, y, 1)
    return float(a), float(b)


_G = {}
def _init(ref, cloud, vgm):
    _G.update(ref=ref, cloud=cloud, vgm=vgm)


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    MDe = df.MD.values
    TVTin, TVT = df.TVT_input.values, df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx])
    ax, ay, aMD = Xe[aidx], Ye[aidx], MDe[aidx]
    s = MDe - aMD

    ref, cloud, vgm = _G["ref"], _G["cloud"], _G["vgm"]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(dd)[:K]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    nX, nY = cloud["X"][sel], cloud["Y"][sel]
    if len(nX) < MIN:
        return None

    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < MIN:
            continue
        fa = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])
        base = -Ze + fa; p = anchor + base - base[aidx]
        preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    if not preds:
        return None
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1 / (knerr + 1); wts /= wts.sum()
    rawuk = (preds * wts[:, None]).sum(0)

    # ---- final (exp021 damp/blend/cap) を再構成 ----
    drift = np.clip(rawuk - anchor, -CAP, CAP)
    final0 = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / L)
    final = wgt * final0 + (1.0 - wgt) * anchor

    # ---- D1 補正: 既知ゾーン err_kn = TVTin - rawUK の slope b_k ----
    err_kn = TVTin[kn] - rawuk[kn]
    a_k, b_k = lin_fit(s[kn], err_kn)   # leak-free
    corr = b_k * s
    rawuk_corr = rawuk + corr
    # final にも適用(corr を damp 後の rawuk 部分にだけ足す版: pred = wgt*(final0+corr)+(1-wgt)*anchor)
    final_corr = wgt * (final0 + corr) + (1.0 - wgt) * anchor

    # ---- 診断量(eval) ----
    err_ev = (TVT[ev] - anchor) - (rawuk[ev] - anchor)
    _, b_e = lin_fit(s[ev], err_ev)
    # eval真値dip / known真値dip(真のdip)
    _, true_dip_ev = lin_fit(s[ev], TVT[ev] - anchor)
    _, true_dip_kn = lin_fit(s[kn], TVTin[kn] - anchor)

    # α-family の SSE 係数(rawuk + α*b_k*s; resid = (TVT-rawuk) - α*(b_k*s))
    res0 = TVT[ev] - rawuk[ev]            # α=0 残差
    inc = (b_k * s)[ev]                   # 補正増分
    sse0 = float(np.sum(res0 ** 2))
    cross = float(np.sum(res0 * inc))     # Σ res0*inc
    incsq = float(np.sum(inc ** 2))       # Σ inc^2

    rec = {
        "wid": w, "n_eval": int(ev.sum()),
        "rawuk_rmse": rmse(rawuk[ev], TVT[ev]),
        "rawuk_corr_rmse": rmse(rawuk_corr[ev], TVT[ev]),
        "final_rmse": rmse(final[ev], TVT[ev]),
        "final_corr_rmse": rmse(final_corr[ev], TVT[ev]),
        "flat_rmse": rmse(anchor, TVT[ev]),
        "err_dip_known": b_k, "err_dip_eval": b_e,
        "true_dip_eval": true_dip_ev, "true_dip_known": true_dip_kn,
        "s_ev_max": float(s[ev].max()), "s_ev_min": float(s[ev].min()),
        "wgt_mean": float(wgt[ev].mean()),
        "sse0": sse0, "cross": cross, "incsq": incsq,
    }
    return rec


def pooled(R, col):
    return float(np.sqrt((R[col] ** 2 * R.n_eval).sum() / R.n_eval.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=9)
    a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    from multiprocessing import Pool
    with Pool(a.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
        recs = [r for r in pool.imap(_work, files, chunksize=4) if r]
    R = pd.DataFrame(recs).set_index("wid")
    R.to_csv(HERE / "exp028_d1.csv")

    print("=" * 70)
    print(f"全{len(R)}井  eval点={int(R.n_eval.sum())}")
    print("[全773 honest pooled]")
    print(f"  flat        = {pooled(R,'flat_rmse'):.4f}  (checksum 15.9099)")
    print(f"  rawUK       = {pooled(R,'rawuk_rmse'):.4f}")
    print(f"  rawUK+b_k*s = {pooled(R,'rawuk_corr_rmse'):.4f}  "
          f"(Δ={pooled(R,'rawuk_corr_rmse')-pooled(R,'rawuk_rmse'):+.4f})")
    print(f"  final(exp021)        = {pooled(R,'final_rmse'):.4f}  (target 10.864)")
    print(f"  final+b_k*s          = {pooled(R,'final_corr_rmse'):.4f}  "
          f"(Δ={pooled(R,'final_corr_rmse')-pooled(R,'final_rmse'):+.4f})")

    # corr / regression
    sub = R.dropna(subset=["err_dip_known", "err_dip_eval"])
    print("\n[corr / regression]")
    print(f"  corr(err_dip_known, err_dip_eval) ALL = "
          f"{np.corrcoef(sub.err_dip_known, sub.err_dip_eval)[0,1]:+.3f}  n={len(sub)}")
    b, a_ = np.polyfit(sub.err_dip_known, sub.err_dip_eval, 1)
    print(f"    regress err_dip_eval ~ err_dip_known: slope={b:+.3f} (1.0=完全外挿可)")
    # true dip known vs eval (核心の機序: build急/lateral緩)
    print(f"  corr(true_dip_known, true_dip_eval)   = "
          f"{np.corrcoef(R.true_dip_known, R.true_dip_eval)[0,1]:+.3f}")
    print(f"    |true_dip_known| median={R.true_dip_known.abs().median():.4f}  "
          f"|true_dip_eval| median={R.true_dip_eval.abs().median():.4f}")

    # per-well 改善/悪化
    d = R.rawuk_corr_rmse - R.rawuk_rmse
    print("\n[per-well rawUK+b_k*s vs rawUK]")
    print(f"  改善={int((d<-0.01).sum())}井  悪化={int((d>0.01).sum())}井  "
          f"不変={int((d.abs()<=0.01).sum())}井")
    dbad = (R[R.rawuk_rmse>12].rawuk_corr_rmse - R[R.rawuk_rmse>12].rawuk_rmse)
    print(f"  bad井(rmse>12, n={len(dbad)}): 改善={int((dbad<-0.01).sum())}  悪化={int((dbad>0.01).sum())}")

    # dip_sign_match 井に限定した利得(=DIP_DETECTABLE仮説の主対象)
    R["dip_sign_match"] = ((np.sign(R.err_dip_known)==np.sign(R.err_dip_eval)) &
                           (R.err_dip_known.abs()>1e-4)).astype(int)
    sm = R[R.dip_sign_match==1]
    print(f"\n[dip_sign_match=1 井 n={len(sm)}] (DIP_DETECTABLE主対象)")
    print(f"  pooled rawUK={pooled(sm,'rawuk_rmse'):.4f}  rawUK+corr={pooled(sm,'rawuk_corr_rmse'):.4f}  "
          f"Δ={pooled(sm,'rawuk_corr_rmse')-pooled(sm,'rawuk_rmse'):+.4f}")

    # ---- 転移strata: 外挿 ----
    geo = pd.read_pickle(HERE.parents[0] / "exp027" / "exp027_well.pkl")
    for c in ["cloud_onesided_R", "bbox_out_frac"]:
        R[c] = geo[c]
    print("\n[転移strata: 外挿の多い井で利得が残るか]")
    for name, mask in [
        ("onesided_R>0.5", R.cloud_onesided_R > 0.5),
        ("bbox_out>0.5", R.bbox_out_frac > 0.5),
        ("interior(onesided<0.3 & bbox<0.2)", (R.cloud_onesided_R<0.3)&(R.bbox_out_frac<0.2)),
    ]:
        ss = R[mask.fillna(False)]
        if len(ss) < 5:
            continue
        print(f"  {name:36s} n={len(ss):3d}  rawUK={pooled(ss,'rawuk_rmse'):.3f}  "
              f"+corr={pooled(ss,'rawuk_corr_rmse'):.3f}  Δ={pooled(ss,'rawuk_corr_rmse')-pooled(ss,'rawuk_rmse'):+.3f}")

    # ---- typewell-group holdout: b_k の effective scale を group内で決めて他groupに適用 ----
    grp = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    grp = grp[grp.split == "train"].set_index("case")["typewell_group"]
    R["grp"] = grp
    print("\n[typewell-group holdout: 補正スケール α を group外で学習]")
    # corr モデル = rawuk + α*b_k*s。pooled SSE(α) = Σ_well [sse0 - 2α*cross + α²*incsq]
    # (resid = res0 - α*inc; res0=TVT-rawuk, inc=b_k*s)。α* を解析最小化できる。
    Rg = R.dropna(subset=["grp"]).copy()

    def sse_alpha(df, alpha):
        return float((df.sse0 - 2 * alpha * df.cross + alpha ** 2 * df.incsq).sum())

    def best_alpha(df):
        # d/dα [ -2α*Σcross + α²*Σincsq ] = 0 → α* = Σcross / Σincsq
        sc, si = df.cross.sum(), df.incsq.sum()
        return float(sc / si) if si > 1e-9 else 0.0

    # 全データでの最適α(参考; in-sample 上限)
    a_full = best_alpha(Rg)
    p_full = float(np.sqrt(sse_alpha(Rg, a_full) / Rg.n_eval.sum()))
    print(f"  in-sample 最適 α*={a_full:.3f} → pooled {p_full:.4f} "
          f"(α=0:{np.sqrt(sse_alpha(Rg,0)/Rg.n_eval.sum()):.4f}, α=1:{np.sqrt(sse_alpha(Rg,1)/Rg.n_eval.sum()):.4f})")

    res_held = 0.0
    alpha_log = []
    for g in sorted(Rg.grp.unique()):
        tr = Rg[Rg.grp != g]; te = Rg[Rg.grp == g]
        if len(te) == 0:
            continue
        a_star = best_alpha(tr)              # leak-free(held-out group 不使用)
        a_star = float(np.clip(a_star, 0.0, 2.0))
        res_held += sse_alpha(te, a_star)
        alpha_log.append(a_star)
    held_pooled = float(np.sqrt(res_held / Rg.n_eval.sum()))
    print(f"  group-holdout α*(連続, group外学習) median={np.median(alpha_log):.3f} "
          f"[{np.min(alpha_log):.2f},{np.max(alpha_log):.2f}]")
    print(f"  → held-out pooled = {held_pooled:.4f}  "
          f"(Δ vs rawUK α=0 = {held_pooled - np.sqrt(sse_alpha(Rg,0)/Rg.n_eval.sum()):+.4f})")

    print("\n[done] exp028_d1.csv")


if __name__ == "__main__":
    main()
