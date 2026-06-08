"""
exp027 — テール(著しく悪い)坑井の誤差**機序解剖**

理論(exp021 の式 TVT=-Z+form_f+b_f, p=anchor+base-base[aidx] から):
  pred(s) = anchor + (Z_a - Z(s)) + (form_f(s) - form_f(a))
  true(s) = anchor + (TVT(s) - anchor)
  err(s)  = true - pred = [g_true(s) - g_true(a)] - [form_f(s) - form_f(a)]      (g := TVT + Z)
  ⇒ -Z は厳密相殺。誤差は「オフセット面の空間勾配 vs 真の地層面勾配のズレ」のみ。
    アンカー(s=0)で err=0、離れるほど発散する**勾配誤差の積分**。

本スクリプト:
  (1) 全773井で eval-zone 誤差を分解 → 失敗モード自動分類(下記)。prevalence を集計。
  (2) worst N 井は per-formation UK面・g_true・近傍診断・GR を含む npz dump + 図を出力
      (後段のエージェント法医学解剖の素材)。

失敗モード(eval-zone, s=MD-MD_anchor で診断):
  WANDER     : flat も壊滅 かつ uk/flat>0.85 → 坑井固有 random-walk(既約、手法非依存)
  OVERSHOOT  : uk_rmse > flat_rmse → UK が能動的に悪化(片側外挿で偽トレンドを引く)
  DIP_PARTIAL: uk<flat だが両方大 & 強い真の線形傾斜 → 真の dip を UK が部分的にしか当てられず
  STEP/FAULT : g_true(真の地層位置)に段差 → 断層/層境界。滑らかな面では表現不可
  KNOWN_MISFIT: knerr 大 → 面が既知ゾーンでも合わない(別構造ブロック)
実行:
  PY=EXP/exp008/.venv/bin/python
  $PY EXP/exp027/exp027_forensics.py --topn 24
"""
from __future__ import annotations
import argparse, glob, os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP021 = HERE.parents[0] / "exp021"
sys.path.insert(0, str(EXP021))
import exp021_offset_uk as E  # noqa: E402

ROOT = HERE.parents[1]
INPUT = ROOT / "input"
FORMS = E.FORMS
K, BLEND_L, DRIFT_CAP, MIN_NB_PTS = E.K, E.BLEND_L, E.DRIFT_CAP, E.MIN_NB_PTS


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def decompose(s, err, flat_err, gtrue, gr):
    """eval-zone の誤差を分解して失敗モードの数量を返す。s=MD-MD_anchor。"""
    o = np.argsort(s); s = s[o]; err = err[o]; flat_err = flat_err[o]
    gtrue = gtrue[o]; gr = gr[o]
    n = len(s)
    out = {}
    # 線形成分(勾配誤差): err ~ a + b*s
    if n >= 3 and np.ptp(s) > 0:
        b, a = np.polyfit(s, err, 1)
        lin = a + b * s
        ss_tot = np.sum((err - err.mean()) ** 2) + 1e-9
        out["err_lin_R2"] = float(1 - np.sum((err - lin) ** 2) / ss_tot)
        out["err_slope"] = float(b)              # ft誤差 / ft沿坑
        out["err_lin_endspan"] = float(b * (s.max() - s.min()))
    else:
        out["err_lin_R2"] = np.nan; out["err_slope"] = np.nan; out["err_lin_endspan"] = np.nan
    out["err_bias"] = float(err.mean())
    out["err_std"] = float(err.std())
    # 真の地層位置 g_true の段差(断層) : 最大の局所ジャンプ / 典型ジャンプ
    dg = np.diff(gtrue)
    if len(dg) > 5:
        typ = np.median(np.abs(dg)) + 1e-6
        out["gtrue_maxjump"] = float(np.max(np.abs(dg)))
        out["gtrue_jump_ratio"] = float(np.max(np.abs(dg)) / typ)
        # 累積で見た最大の段差(窓平均差)
        k = max(3, n // 50)
        csum = np.cumsum(gtrue)
        out["gtrue_step"] = float(_max_step(gtrue, k))
    else:
        out["gtrue_maxjump"] = np.nan; out["gtrue_jump_ratio"] = np.nan; out["gtrue_step"] = np.nan
    # GR の段差(断層/層境界の傍証)
    dgr = np.diff(gr)
    out["gr_maxjump"] = float(np.nanmax(np.abs(dgr))) if len(dgr) else np.nan
    return out


def _max_step(x, k):
    """長さkの前後窓平均の差の最大絶対値(滑らかな段差検出)。"""
    n = len(x)
    if n < 2 * k + 1:
        return 0.0
    c = np.cumsum(np.insert(x, 0, 0.0))
    left = (c[k:n - k] - c[0:n - 2 * k]) / k
    right = (c[2 * k:n] - c[k:n - k]) / k
    return float(np.max(np.abs(right - left)))


def classify(d):
    uk, fl = d["uk_rmse"], d["flat_rmse"]
    ratio = uk / max(fl, 1e-6)
    modes = []
    if d.get("knerr_best", 0) > 12:
        modes.append("KNOWN_MISFIT")
    if d.get("gtrue_step", 0) > 15 and d.get("gtrue_jump_ratio", 0) > 8:
        modes.append("STEP/FAULT")
    if ratio > 1.0:
        modes.append("OVERSHOOT")
    if fl > 15 and ratio > 0.85 and (np.isnan(d["err_lin_R2"]) or d["err_lin_R2"] < 0.3):
        modes.append("WANDER")
    if uk < fl and fl > 15 and d.get("err_lin_R2", 0) is not None and (d.get("err_lin_R2") or 0) >= 0.3:
        modes.append("DIP_PARTIAL")
    if not modes:
        modes.append("MIXED")
    # primary = 最初(優先度順)
    return modes[0], "|".join(modes)


# ---------------------------------------------------------------- per-well 詳細
def analyze_well(df, w, ref, cloud, vgm, dump=False):
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    MDe, GRe = df.MD.values, df.GR.values
    TVTin, TVT = df.TVT_input.values, df.TVT.values
    gtrue = TVT + Ze                                  # 真の地層マーカー位置
    aidx = np.where(kn)[0][-1]
    anchor = TVTin[aidx]; ax, ay, az, aMD = Xe[aidx], Ye[aidx], Ze[aidx], MDe[aidx]

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(dd); nb_ids = list(oth.index.values[order[:K]])
    nbw = set(nb_ids)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    nX, nY = cloud["X"][sel], cloud["Y"][sel]
    rec = {"wid": w, "n_eval": int(ev.sum()), "n_known": int(kn.sum()),
           "nb_ids": ",".join(nb_ids), "nb_d1": float(dd[order[0]])}
    if len(nX) < MIN_NB_PTS:
        return None

    preds, knerr, surfaces = [], [], {}
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        form_all = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])
        surfaces[c] = form_all
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred_w = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred_w - anchor, -DRIFT_CAP, DRIFT_CAP)
    pred_cap = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / BLEND_L)
    pred = wgt * pred_cap + (1.0 - wgt) * anchor

    rec["uk_rmse"] = rmse(pred[ev], TVT[ev])
    rec["flat_rmse"] = rmse(np.full(ev.sum(), anchor), TVT[ev])
    rec["rawuk_rmse"] = rmse(pred_w[ev], TVT[ev])
    rec["knerr_best"] = float(best_kn); rec["damp"] = damp
    rec["best_form"] = FORMS[int(np.argmin(knerr))] if len(knerr) else ""
    # oracle: 6 form のうち eval で最良だったもの(誤差が"重み付け"のせいか"全form外れ"か)
    if len(preds):
        ev_rmse_per_form = np.array([rmse(preds[i][ev], TVT[ev]) for i in range(len(preds))])
        rec["oracle_form_rmse"] = float(ev_rmse_per_form.min())
    # 既知ゾーンの面バイアス(面が既知でどれだけ系統ズレか) ※ pred は aidx で true に固定される
    rec["known_surf_bias"] = float(np.mean((pred_w - TVTin)[kn]))

    s = MDe[ev] - aMD
    err = TVT[ev] - pred[ev]
    flat_err = TVT[ev] - anchor
    d = decompose(s, err, flat_err, gtrue[ev], GRe[ev])
    rec.update(d)
    primary, profile = classify(rec)
    rec["primary_mode"] = primary; rec["mode_profile"] = profile

    if dump:
        np.savez_compressed(
            HERE / "forensics" / f"{w}.npz",
            MD=MDe, X=Xe, Y=Ye, Z=Ze, TVT=TVT, TVT_input=TVTin, GR=GRe,
            gtrue=gtrue, kn=kn, ev=ev, aidx=aidx, anchor=anchor,
            pred=pred, pred_rawuk=pred_w, pred_per_form=preds,
            forms=np.array([c for c in FORMS if c in surfaces]),
            surfaces=np.array([surfaces[c] for c in FORMS if c in surfaces]),
            knerr=knerr, wts=wts, nb_ids=np.array(nb_ids),
        )
    return rec


_G = {}
def _init(ref, cloud, vgm, dumpset):
    _G.update(ref=ref, cloud=cloud, vgm=vgm, dumpset=dumpset)

def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    return analyze_well(df, w, _G["ref"], _G["cloud"], _G["vgm"], dump=(w in _G["dumpset"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topn", type=int, default=24)
    ap.add_argument("--procs", type=int, default=9)
    args = ap.parse_args()
    (HERE / "forensics").mkdir(exist_ok=True)

    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    well = pd.read_pickle(HERE / "exp027_well.pkl")
    worst = list(well.sort_values("rmse", ascending=False).head(args.topn).index)
    print(f"[forensics] dump worst {args.topn}: {worst[:8]} ...")

    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    dumpset = set(worst)
    from multiprocessing import Pool
    with Pool(args.procs, initializer=_init, initargs=(ref, cloud, vgm, dumpset)) as pool:
        recs = [r for r in pool.imap(_work, files, chunksize=4) if r]
    R = pd.DataFrame(recs).set_index("wid")
    R.to_pickle(HERE / "exp027_forensics.pkl")
    R.to_csv(HERE / "exp027_forensics.csv")

    # prevalence(全773)
    print(f"\n[forensics] 全{len(R)}井の primary 失敗モード分布:")
    vc = R["primary_mode"].value_counts()
    sse = (R["uk_rmse"] ** 2 * R["n_eval"])
    for m in vc.index:
        sub = R[R.primary_mode == m]
        print(f"  {m:13s}: {vc[m]:3d}井  pooled二乗誤差占有={100*sse[R.primary_mode==m].sum()/sse.sum():5.1f}%"
              f"  median uk_rmse={sub.uk_rmse.median():.1f}")
    # worst テールだけ
    tail = R.sort_values("uk_rmse", ascending=False).head(args.topn)
    print(f"\n[forensics] worst {args.topn} 井の機序:")
    cols = ["uk_rmse", "flat_rmse", "knerr_best", "err_bias", "err_slope", "err_lin_R2",
            "gtrue_step", "gtrue_jump_ratio", "oracle_form_rmse", "primary_mode"]
    print(tail[cols].round(2).to_string())
    print(f"\n[forensics] wrote exp027_forensics.{{pkl,csv}} + forensics/<wid>.npz ({len(dumpset)})")


if __name__ == "__main__":
    main()
