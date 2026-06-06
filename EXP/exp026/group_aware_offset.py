"""
exp026 step6: 唯一の前向き利用法の決定的テスト —
  「typewell_group(=空間テッセレーション)を使ってオフセット井選択を地質一貫に制限すると
   空間ベースラインは良くなるか?」

背景: exp004 の空間ベースライン(TVT = -Z + 平面(X,Y) + b)は、対象井の K=3 最近傍オフセット井の
地層トップ点群に平面を当てる。本実験(step2/3)で typewell_group は空間テッセレーションと判明し、
群境界では層厚が ~30ft 段差(=地層面が不連続)。距離KNN は群境界をまたいで井を拾い得る
→ 群をまたぐ点を平面フィットに入れると面が歪む可能性。

3モードを全773 honest CV で比較(集計は exp004 と同一 pooled RMSE):
  base : 距離のみ K 最近傍 (= exp004 再現, 12.29 になるはず=検算)
  hard : 同 typewell_group の中から K 最近傍 (不足時のみ他群で補充)
  soft : 全井から K 近傍だが、群が違うオフセット点の重みを penalty 倍に下げる

群境界井(group_outlier)での層別も出す。
"""
from __future__ import annotations
import sys, glob, os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "EXP" / "exp004"))
from exp004_offset_spatial import build_reference, rmse, FORMS, DRIFT_CAP, MIN_NB_PTS  # noqa

INPUT = ROOT / "input"
OUT = Path(__file__).resolve().parent
K = 3
BLEND_L = 40000.0


def load_groups():
    g = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    g = g[g.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"]
    return g.to_dict()


def predict_well_grp(df, w, ref, cloud, grpmap, mode, k=K, blend_l=BLEND_L, penalty=0.1):
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe, Ye, Ze, TVTin = df.X.values, df.Y.values, df.Z.values, df.TVT_input.values
    aidx = np.where(kn)[0][-1]
    anchor = TVTin[aidx]
    ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    my_grp = grpmap.get(w, -1)
    oth_grp = np.array([grpmap.get(ww, -1) for ww in oth.index.values])
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)

    if mode == "hard":
        same = oth_grp == my_grp
        order = np.argsort(d)
        same_order = order[same[order]]
        if same_order.size >= k:
            sel = same_order[:k]
        else:  # 同群が不足 → 残りを距離順の他群で補充(平面退化を防ぐ)
            rest = order[~np.isin(order, same_order)]
            sel = np.concatenate([same_order, rest])[:k]
        nbw = set(oth.index.values[sel])
    else:  # base / soft は距離 K 近傍
        nbw = set(oth.index.values[np.argsort(d)[:k]])

    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    nX, nY = cloud["X"][mask], cloud["Y"][mask]
    nW = cloud["W"][mask]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn

    dd = np.hypot(nX - tx, nY - ty)
    pw = np.exp(-dd / (dd.std() + 1e-9))
    if mode == "soft":  # 群が違うオフセット点の重みを下げる
        pen = np.array([1.0 if grpmap.get(ww, -1) == my_grp else penalty for ww in nW])
        pw = pw * pen

    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][mask]
        m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        A = np.c_[nX[m], nY[m], np.ones(m.sum())]
        sw = np.sqrt(pw[m])
        try:
            coef, *_ = np.linalg.lstsq(A * sw[:, None], fv[m] * sw, rcond=None)
        except np.linalg.LinAlgError:
            continue
        form_all = coef[0] * Xe + coef[1] * Ye + coef[2]
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p)
        knerr.append(rmse(p[kn], TVTin[kn]))
    if not preds:
        return np.full(len(df), anchor), anchor, kn
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP)
    pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn


def run(mode, grpmap, files, ref, cloud, outliers):
    pp, pt, fp = [], [], []
    pw_all, fl_all, wid_all = [], [], []
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
        out = predict_well_grp(df, w, ref, cloud, grpmap, mode)
        if out is None:
            continue
        pred, anchor, kn = out
        ev = ~kn
        true = df.TVT.values[ev]; sp = pred[ev]; fl = np.full(ev.sum(), anchor)
        pp.append(sp); pt.append(true); fp.append(fl)
        pw_all.append(rmse(sp, true)); fl_all.append(rmse(fl, true)); wid_all.append(w)
    pp = np.concatenate(pp); pt = np.concatenate(pt); fp = np.concatenate(fp)
    pw_all = np.array(pw_all); fl_all = np.array(fl_all); wid_all = np.array(wid_all)
    pooled = rmse(pp, pt)
    is_out = np.array([w in outliers for w in wid_all])
    return dict(mode=mode, pooled=pooled, pooled_flat=rmse(fp, pt),
                wins=int((pw_all < fl_all).sum()), nwells=len(wid_all),
                pwmed=float(np.median(pw_all)),
                pwmed_out=float(np.median(pw_all[is_out])),
                pwmed_in=float(np.median(pw_all[~is_out])))


def main():
    grpmap = load_groups()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    print(f"reference を {len(files)} 坑井から構築中 ...")
    ref, cloud = build_reference(files)
    ut = pd.read_csv(OUT / "utility_table.csv")
    outliers = set(ut[ut.group_outlier == 1].case)
    print(f"group_outlier 井数 = {len(outliers)}\n")
    print(f"{'mode':6s} {'pooled':>8s} {'flat':>8s} {'wins':>6s} {'pwmed':>7s} "
          f"{'pwmed(整合)':>11s} {'pwmed(縁)':>10s}")
    for mode in ["base", "hard", "soft"]:
        r = run(mode, grpmap, files, ref, cloud, outliers)
        print(f"{r['mode']:6s} {r['pooled']:8.4f} {r['pooled_flat']:8.4f} "
              f"{r['wins']:6d} {r['pwmed']:7.3f} {r['pwmed_in']:11.3f} {r['pwmed_out']:10.3f}")
    print("\nbase が exp004 の 12.29 に一致すれば検算OK。hard/soft が base を下回れば群aware有効。")


if __name__ == "__main__":
    main()
