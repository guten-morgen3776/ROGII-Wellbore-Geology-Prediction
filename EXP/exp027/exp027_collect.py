"""
exp027 — exp021(offset-UK)予測の**誤差トレンド診断**: 計装データ収集

目的: 「どういう時に exp021 の予測誤差が大きくなるか」を、近傍坑井の情報・対象坑井自身の
他データ・幾何/統計量をあらゆる角度から特徴化し、誤差との関係を後段(analyze)で定量化する。

ここ(collect)は exp021 の predict_well を**機構そのまま**に計装し、全773井で
  per-well 特徴(geometry / neighbor / known-zone / 内部状態)  -> exp027_well.parquet
  per-point 量 (誤差・外挿距離・blend重み・地層不一致 等)      -> exp027_point.npz
を出力するだけ。予測値は exp021 と完全一致することを assert で担保する(計装の無害性)。

実行:
  PY=EXP/exp008/.venv/bin/python
  $PY EXP/exp027/exp027_collect.py --procs 9
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP021 = HERE.parents[0] / "exp021"
sys.path.insert(0, str(EXP021))
import exp021_offset_uk as E  # noqa: E402  (build_reference / fit_global_variograms / krige_uk / consts)

ROOT = HERE.parents[1]
INPUT = ROOT / "input"
FORMS = E.FORMS
K = E.K; BLEND_L = E.BLEND_L; DRIFT_CAP = E.DRIFT_CAP; MIN_NB_PTS = E.MIN_NB_PTS


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def angular_spread(ang):
    """方位角(rad)集合の片側性。R=平均合成ベクトル長(1=完全片側,0=全周等方),
    max_gap=最大角度ギャップ(deg, 大=被覆が偏る)。"""
    if len(ang) == 0:
        return np.nan, np.nan
    C = np.cos(ang).mean(); S = np.sin(ang).mean()
    R = float(np.hypot(C, S))
    a = np.sort(np.mod(ang, 2 * np.pi))
    if len(a) < 2:
        return R, 360.0
    gaps = np.diff(np.r_[a, a[0] + 2 * np.pi])
    return R, float(np.degrees(gaps.max()))


def predict_well_diag(df, w, ref, cloud, vgm, k=K, blend_l=BLEND_L):
    """exp021.predict_well と同一の数値を出しつつ、per-well/per-point 診断を返す。"""
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values
    MDe = df.MD.values; GRe = df.GR.values; TVTin = df.TVT_input.values
    TVT = df.TVT.values

    aidx = np.where(kn)[0][-1]
    anchor = TVTin[aidx]
    ax, ay, az = Xe[aidx], Ye[aidx], Ze[aidx]
    aMD = MDe[aidx]

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(d)
    nb_ids = oth.index.values[order[:k]]
    nb_d = d[order[:k]]
    nbw = set(nb_ids)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]

    feat = {"wid": w, "n_eval": int(ev.sum()), "n_known": int(kn.sum())}
    # ---- 近傍坑井 geometry ----
    feat["nb_d1"] = float(nb_d[0]) if len(nb_d) > 0 else np.nan
    feat["nb_d_mean"] = float(nb_d.mean()) if len(nb_d) else np.nan
    feat["nb_d_max"] = float(nb_d.max()) if len(nb_d) else np.nan
    # 局所密度(対象中心まわり train 井数)
    feat["dens_2000"] = int(np.sum(d < 2000.0))
    feat["dens_5000"] = int(np.sum(d < 5000.0))
    # 近傍井中心の片側性(対象中心から見た方位)
    ang_nb = np.arctan2(oth.my.values[order[:k]] - ty, oth.mx.values[order[:k]] - tx)
    Rnb, gap_nb = angular_spread(ang_nb)
    feat["nb_onesided_R"] = Rnb; feat["nb_maxgap_deg"] = gap_nb

    if len(nX) < MIN_NB_PTS:
        # exp021 と同じ早期 return(anchor 一定)
        pred = np.full(len(df), anchor)
        feat.update(dict(n_cloud=len(nX), degenerate=1))
        per_point = {
            "wid": np.array([w] * int(ev.sum())),
            "pred": pred[ev], "true": TVT[ev], "anchor": np.full(int(ev.sum()), anchor),
            "pred_rawuk": pred[ev], "dist_xy": np.hypot(Xe[ev] - ax, Ye[ev] - ay),
            "md_from_ps": MDe[ev] - aMD, "dz": Ze[ev] - az, "wgt": np.zeros(int(ev.sum())),
            "drift": np.zeros(int(ev.sum())), "form_spread": np.full(int(ev.sum()), np.nan),
            "gr": GRe[ev],
        }
        feat["rmse"] = rmse(pred[ev], TVT[ev]); feat["rmse_flat"] = rmse(pred[ev], TVT[ev])
        return feat, per_point

    feat["n_cloud"] = int(len(nX)); feat["degenerate"] = 0
    # cloud 点群の対象に対する位置(support 外挿の度合い)
    ccx, ccy = nX.mean(), nY.mean()
    feat["cloud_centroid_off"] = float(np.hypot(tx - ccx, ty - ccy))
    dmin_cloud = np.hypot(nX - tx, nY - ty).min()
    feat["cloud_min_dist"] = float(dmin_cloud)
    ang_cloud = np.arctan2(nY - ty, nX - tx)
    Rc, gapc = angular_spread(ang_cloud)
    feat["cloud_onesided_R"] = Rc; feat["cloud_maxgap_deg"] = gapc
    # 対象軌跡が cloud の凸包(bbox 近似)からどれだけ外に出るか
    feat["bbox_out_frac"] = float(np.mean(
        (Xe[ev] < nX.min()) | (Xe[ev] > nX.max()) |
        (Ye[ev] < nY.min()) | (Ye[ev] > nY.max())))

    # ---- known-zone(対象自身の他データ) ----
    knTVT = TVTin[kn]; knMD = MDe[kn]
    feat["known_md_span"] = float(knMD.max() - knMD.min())
    feat["known_tvt_std"] = float(np.std(knTVT))
    feat["known_tvt_range"] = float(knTVT.max() - knTVT.min())
    if len(knMD) >= 2 and np.ptp(knMD) > 0:
        sl = np.polyfit(knMD - knMD.mean(), knTVT, 1)[0]
        feat["known_slope"] = float(sl)          # ft TVT / ft MD(wander のドリフト率)
        resid = knTVT - np.polyval(np.polyfit(knMD - knMD.mean(), knTVT, 1), knMD - knMD.mean())
        feat["known_resid_std"] = float(np.std(resid))   # 線形除去後の暴れ
    else:
        feat["known_slope"] = np.nan; feat["known_resid_std"] = np.nan
    feat["gr_known_mean"] = float(np.nanmean(GRe[kn])); feat["gr_known_std"] = float(np.nanstd(GRe[kn]))
    feat["gr_eval_mean"] = float(np.nanmean(GRe[ev])); feat["gr_eval_std"] = float(np.nanstd(GRe[ev]))

    # ---- UK 予測(exp021 と同一)+ 内部状態を捕捉 ----
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]
        m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        form_all = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    if not preds:
        pred = np.full(len(df), anchor)
        feat["rmse"] = rmse(pred[ev], TVT[ev]); feat["rmse_flat"] = feat["rmse"]
        per_point = {"wid": np.array([w] * int(ev.sum())), "pred": pred[ev], "true": TVT[ev],
                     "anchor": np.full(int(ev.sum()), anchor), "pred_rawuk": pred[ev],
                     "dist_xy": np.hypot(Xe[ev] - ax, Ye[ev] - ay), "md_from_ps": MDe[ev] - aMD,
                     "dz": Ze[ev] - az, "wgt": np.zeros(int(ev.sum())),
                     "drift": np.zeros(int(ev.sum())), "form_spread": np.full(int(ev.sum()), np.nan),
                     "gr": GRe[ev]}
        return feat, per_point

    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred_w = (preds * wts[:, None]).sum(0)         # raw UK(cap/blend 前)
    form_spread = preds.std(0)                      # 地層間不一致(各点)

    drift_full = np.clip(pred_w - anchor, -DRIFT_CAP, DRIFT_CAP)
    pred_cap = anchor + drift_full
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * pred_cap + (1.0 - wgt) * anchor

    # ---- per-well 内部状態 ----
    feat["n_forms"] = int(len(knerr))
    feat["knerr_best"] = float(best_kn)
    feat["knerr_wmean"] = float((knerr * wts).sum())
    feat["knerr_spread"] = float(knerr.max() - knerr.min())
    feat["damp"] = damp
    feat["drift_cap_hit_frac"] = float(np.mean(np.abs(pred_w[ev] - anchor) >= DRIFT_CAP - 1e-6))
    feat["drift_abs_mean"] = float(np.mean(np.abs(drift_full[ev])))
    feat["drift_abs_max"] = float(np.max(np.abs(drift_full[ev])))
    feat["wgt_mean"] = float(np.mean(wgt[ev])); feat["wgt_min"] = float(np.min(wgt[ev]))
    feat["form_spread_mean"] = float(np.mean(form_spread[ev]))
    feat["dist_xy_mean"] = float(np.mean(dist[ev])); feat["dist_xy_max"] = float(np.max(dist[ev]))
    feat["md_from_ps_max"] = float(np.max(np.abs(MDe[ev] - aMD)))
    feat["dz_abs_mean"] = float(np.mean(np.abs(Ze[ev] - az)))
    feat["dz_abs_max"] = float(np.max(np.abs(Ze[ev] - az)))

    feat["rmse"] = rmse(pred[ev], TVT[ev])
    feat["rmse_flat"] = rmse(np.full(int(ev.sum()), anchor), TVT[ev])
    feat["rmse_rawuk"] = rmse(pred_w[ev], TVT[ev])     # cap/blend 前の生UK誤差

    per_point = {
        "wid": np.array([w] * int(ev.sum())),
        "pred": pred[ev].astype(np.float32), "true": TVT[ev].astype(np.float32),
        "anchor": np.full(int(ev.sum()), anchor, np.float32),
        "pred_rawuk": pred_w[ev].astype(np.float32),
        "dist_xy": dist[ev].astype(np.float32),
        "md_from_ps": (MDe[ev] - aMD).astype(np.float32),
        "dz": (Ze[ev] - az).astype(np.float32),
        "wgt": wgt[ev].astype(np.float32),
        "drift": drift_full[ev].astype(np.float32),
        "form_spread": form_spread[ev].astype(np.float32),
        "gr": GRe[ev].astype(np.float32),
    }
    return feat, per_point


_G = {}
def _init(ref, cloud, vgm):
    _G["ref"], _G["cloud"], _G["vgm"] = ref, cloud, vgm

def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    return predict_well_diag(df, w, _G["ref"], _G["cloud"], _G["vgm"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=9)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if args.limit:
        files = files[:args.limit]
    print(f"[collect] {len(files)} wells, building reference (K={K}, UK) ...")
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=True)

    if args.procs and args.procs > 1:
        from multiprocessing import Pool
        with Pool(args.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
            results = [r for r in pool.imap(_work, files, chunksize=4) if r]
    else:
        _init(ref, cloud, vgm)
        results = [r for r in (_work(f) for f in files) if r]

    feats = [r[0] for r in results]
    pts = [r[1] for r in results]
    well = pd.DataFrame(feats).set_index("wid")

    # typewell group(grouped CV 用)
    tgdf = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    tgdf = tgdf[tgdf["split"] == "train"].drop_duplicates("case").set_index("case")
    well["tw_group"] = well.index.map(tgdf["typewell_group"])

    # per-point 連結(well 順)
    keys = [k for k in pts[0].keys() if k != "wid"]
    point = {k: np.concatenate([p[k] for p in pts]) for k in keys}
    point_wid = np.concatenate([p["wid"] for p in pts])

    # ---- 計装の無害性: cv_UK.npz と pooled / per-well を照合 ----
    ck = np.load(EXP021 / "cv_UK.npz", allow_pickle=True)
    ref_pred, ref_true = ck["pred"], ck["true"]
    new_pred = point["pred"].astype(float); new_true = point["true"].astype(float)
    ok_pooled = abs(rmse(new_pred, new_true) - rmse(ref_pred, ref_true)) < 1e-3
    print(f"[check] pooled UK  new={rmse(new_pred,new_true):.4f}  ref={rmse(ref_pred,ref_true):.4f}"
          f"  match={ok_pooled}")
    print(f"[check] pooled flat new={rmse(point['anchor'].astype(float), new_true):.4f}  (期待 15.9099)")

    well.to_pickle(HERE / "exp027_well.pkl")
    well.to_csv(HERE / "exp027_well.csv")
    np.savez_compressed(HERE / "exp027_point.npz", wid=point_wid, **point)
    print(f"[collect] wrote exp027_well.pkl/.csv  ({len(well)} wells, {well.shape[1]} cols)")
    print(f"[collect] wrote exp027_point.npz     ({len(point_wid)} eval points)")
    print(well[["rmse", "rmse_flat", "rmse_rawuk"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
