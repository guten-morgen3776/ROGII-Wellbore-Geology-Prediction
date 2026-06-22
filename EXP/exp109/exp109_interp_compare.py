"""
exp109 — 面推定法をクリギング以外(スプライン法 / 最小曲率法 等)に置換した時の精度比較

依頼: exp029(offset Universal Kriging, K=4)で **地層面 form_f(X,Y) の推定に使っている
クリギング** を、別手法(スプライン法・面補間の最小曲率法 等)に置き換えたときに
honest CV(全773井 pooled RMSE)がどう変わるかを知りたい。

設計(★公平比較):
  exp021/exp029 のオフセット予測ハーネス
      TVT = -Z + form_f(X,Y) + anchor補正
  を **完全に据え置き**、唯一 `form_f(X,Y)` を散布点群から張る面の **補間器だけ** を差し替える。
  近傍井 K=4 の選択 / 点群ダウンサンプル / 6地層の knerr 加重 / drift cap ±100 /
  外挿 damp ブレンド(L=40000)/ PS アンカー はすべて UK 版と同一。
  → method 間の差は「面の張り方」だけに由来する apples-to-apples。

比較する面推定法(散布点 (Xs,Ys,vs) → query (Xt,Yt) の値):
  uk           : Universal Kriging(1次トレンド+残差バリオグラム) … exp021/029 のベースライン
  tps          : Thin-Plate Spline(RBF r^2 ln r + 1次多項式) = スプライン法/曲げエネルギ最小
  tps_nug      : TPS をクリギングのナゲット c0 で平滑化(過剰振動の抑制版)
  biharmonic   : 最小曲率法(Sandwell 1987 の biharmonic Green関数 r^2(ln r-1), 厳密内挿)
  bih_nug      : 最小曲率法を ridge で平滑化(過剰外挿の抑制版)
  multiquadric : Multiquadric RBF(sqrt(r^2+e^2)) … 古典 RBF 補間
  cubic        : Cubic RBF(r^3 + 1次多項式)

注意: 近傍点群は「水平坑井 K=4 本の軌跡(各々ほぼ1次元の線)」の和集合で **準共線**。
  exp021 で UK が「実座標(~3e6)だと特異化 → 中心化必須」と確認済なので、UK 以外も
  必ず中心化+スケーリングしてから補間する。準共線で系が特異化したら GLS 1次平面へ
  フォールバック(回数を計測して報告)。

実行:
  PY=EXP/exp008/.venv/bin/python
  $PY EXP/exp109/exp109_interp_compare.py --procs 8                 # 全773 honest CV
  $PY EXP/exp109/exp109_interp_compare.py --procs 8 --limit 40      # 動作確認(数値は悪化)
"""
from __future__ import annotations
import argparse, glob, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E  # noqa: E402

from scipy.interpolate import RBFInterpolator  # noqa: E402

ROOT = HERE.parents[1]
INPUT = ROOT / "input"
FORMS = E.FORMS
MIN = E.MIN_NB_PTS          # 1地層の推定に必要な最小点数 (=10)
CAP = E.DRIFT_CAP           # アンカーからの |ドリフト| 上限 (=100ft)
L = E.BLEND_L               # 外挿 damp ブレンド長 (=40000ft)
K = 4                       # 近傍井数(exp029 推奨の頑健値)

METHODS = ["uk", "tps", "tps_nug", "biharmonic", "bih_nug", "multiquadric", "cubic"]


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# =============================================================================
# 面補間器: 散布点 (Xs,Ys,vs) から面を張り (Xt,Yt) で評価。
#   返り値 (values, fell_back)。 fell_back=True は準共線で平面フォールバックした印。
# =============================================================================
def _green(r):
    """biharmonic Green 関数 g(r)=r^2 (ln r - 1), g(0)=0(最小曲率)。"""
    r = np.asarray(r, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = r * r * (np.log(r) - 1.0)
    return np.where(r > 0, g, 0.0)


def _biharmonic(xs, ys, vs, xt, yt, ridge=1e-3):
    n = len(xs)
    Hdd = np.hypot(xs[:, None] - xs[None, :], ys[:, None] - ys[None, :])
    G = _green(Hdd)
    np.fill_diagonal(G, 0.0)
    G += ridge * np.eye(n)
    try:
        w = np.linalg.solve(G, vs)
    except Exception:
        w, *_ = np.linalg.lstsq(G, vs, rcond=None)
    Hdt = np.hypot(xs[:, None] - xt[None, :], ys[:, None] - yt[None, :])
    return (w[:, None] * _green(Hdt)).sum(0)


def _plane(xs, ys, vs, xt, yt):
    """GLS 1次平面(フォールバック)。"""
    A = np.c_[np.ones(len(xs)), xs, ys]
    coef, *_ = np.linalg.lstsq(A, vs, rcond=None)
    return np.c_[np.ones(len(xt)), xt, yt] @ coef


def interp_surface(name, Xs, Ys, vs, Xt, Yt, vgm_form):
    if name == "uk":
        # UK は実座標を内部で中心化する自前実装(exp021)。フォールバック無し。
        return E.krige_uk(Xs, Ys, vs, Xt, Yt, vgm_form), False
    # --- 中心化 + スケーリング(準共線・大座標対策) ---
    cx, cy = Xs.mean(), Ys.mean()
    s = max(Xs.std(), Ys.std(), 1.0)
    xs = (Xs - cx) / s; ys = (Ys - cy) / s
    xt = (Xt - cx) / s; yt = (Yt - cy) / s
    P = np.c_[xs, ys]; Q = np.c_[xt, yt]
    try:
        if name == "tps":
            r = RBFInterpolator(P, vs, kernel="thin_plate_spline", smoothing=0.0)
            return r(Q), False
        if name == "tps_nug":
            sm = max(float(vgm_form.get("c0", 0.0)), 1e-6)
            r = RBFInterpolator(P, vs, kernel="thin_plate_spline", smoothing=sm)
            return r(Q), False
        if name == "biharmonic":
            return _biharmonic(xs, ys, vs, xt, yt, ridge=1e-3), False
        if name == "bih_nug":
            # スケール後座標(単位std)で ridge を強め、過剰外挿を抑制した最小曲率
            return _biharmonic(xs, ys, vs, xt, yt, ridge=1.0), False
        if name == "multiquadric":
            r = RBFInterpolator(P, vs, kernel="multiquadric", epsilon=1.0, smoothing=1e-6)
            return r(Q), False
        if name == "cubic":
            r = RBFInterpolator(P, vs, kernel="cubic", smoothing=0.0)
            return r(Q), False
        raise ValueError(name)
    except Exception:
        return _plane(xs, ys, vs, xt, yt), True


# =============================================================================
# 近傍選択 + final 合成(exp021/029 と完全同一)
# =============================================================================
def neighbors(df, w, ref, cloud, k=K):
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(dd)[:k]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    return E._cap_idx(np.where(mask)[0])


def finalize(rawuk, anchor, knerr, Xe, Ye, ax, ay):
    drift = np.clip(rawuk - anchor, -CAP, CAP)
    pcap = anchor + drift
    damp = float(np.clip(1.0 - (knerr.min() - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / L)
    return wgt * pcap + (1.0 - wgt) * anchor


def predict_all(df, w, ref, cloud, vgm, methods=METHODS, k=K):
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    TVTin, TVT = df.TVT_input.values, df.TVT.values
    aidx = np.where(kn)[0][-1]
    anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
    sel = neighbors(df, w, ref, cloud, k)
    nX, nY = cloud["X"][sel], cloud["Y"][sel]
    n_ev = int(ev.sum())
    flat = rmse(np.full(n_ev, anchor), TVT[ev])
    if len(nX) < MIN:
        return {m: {"rawuk": flat, "final": flat, "fb": 0} for m in methods}, n_ev, flat

    fvs = {c: cloud[c][sel] for c in FORMS}
    out = {}
    for mname in methods:
        preds, knerr, fb = [], [], 0
        for c in FORMS:
            fv = fvs[c]; mf = np.isfinite(fv)
            if mf.sum() < MIN:
                continue
            form_all, fell = interp_surface(mname, nX[mf], nY[mf], fv[mf], Xe, Ye, vgm[c])
            fb += int(fell)
            base = -Ze + form_all
            p = anchor + base - base[aidx]
            preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
        if not preds:
            out[mname] = {"rawuk": flat, "final": flat, "fb": fb}
            continue
        preds = np.array(preds); knerr = np.array(knerr)
        wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
        rawuk = (preds * wts[:, None]).sum(0)
        final = finalize(rawuk, anchor, knerr, Xe, Ye, ax, ay)
        out[mname] = {"rawuk": rmse(rawuk[ev], TVT[ev]),
                      "final": rmse(final[ev], TVT[ev]), "fb": fb}
    return out, n_ev, flat


# =============================================================================
# CV(全773 並列)
# =============================================================================
_G = {}
def _init(ref, cloud, vgm):
    _G.update(ref=ref, cloud=cloud, vgm=vgm)


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values
    if (~kn).sum() == 0 or kn.sum() == 0:
        return None
    r = predict_all(df, w, _G["ref"], _G["cloud"], _G["vgm"])
    if r is None:
        return None
    out, n_ev, flat = r
    rec = {"wid": w, "n": n_ev, "flat": flat}
    for m in METHODS:
        rec[f"rawuk_{m}"] = out[m]["rawuk"]
        rec[f"final_{m}"] = out[m]["final"]
        rec[f"fb_{m}"] = out[m]["fb"]
    return rec


def pooled(well, col):
    n = well["n"].values
    return float(np.sqrt(np.sum(well[col].values ** 2 * n) / n.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if args.limit:
        files = files[:args.limit]
    print(f"[exp109] wells={len(files)}  K={K}  methods={METHODS}")
    t0 = time.time()
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=True)

    if args.procs and args.procs > 1:
        from multiprocessing import Pool
        with Pool(args.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
            recs = [r for r in pool.imap_unordered(_work, files, chunksize=4) if r]
    else:
        _init(ref, cloud, vgm)
        recs = [r for r in (_work(f) for f in files) if r]

    well = pd.DataFrame(recs).set_index("wid")
    well.to_pickle(HERE / "exp109_well.pkl")
    well.to_csv(HERE / "exp109_well.csv")

    # === checksum: flat pooled は公式773 CV の 15.9099 と一致すべし ===
    flat_pool = pooled(well, "flat")
    print(f"\n[exp109] wells_used={len(well)}  flat pooled={flat_pool:.4f} (期待 15.9099)")
    ok = abs(flat_pool - 15.9099) < 0.02 if len(well) >= 770 else None

    rows = []
    for m in METHODS:
        pr = pooled(well, f"rawuk_{m}")
        pf = pooled(well, f"final_{m}")
        fb = int(well[f"fb_{m}"].sum())
        rows.append({"method": m, "pooled_rawuk": pr, "pooled_final": pf,
                     "fallbacks": fb, "wins_vs_flat": int((well[f"final_{m}"] < well["flat"]).sum())})
    summary = pd.DataFrame(rows)
    uk_final = float(summary.loc[summary.method == "uk", "pooled_final"].iloc[0])
    summary["delta_vs_uk"] = summary["pooled_final"] - uk_final
    summary.to_csv(HERE / "exp109_summary.csv", index=False)

    print("\n[exp109] === pooled RMSE (全eval点プール) ===")
    print(f"{'method':<13}{'rawuk(純面)':>13}{'final':>10}{'Δ vs UK':>10}{'fallbk':>8}{'wins/flat':>11}")
    for _, r in summary.sort_values("pooled_final").iterrows():
        print(f"{r.method:<13}{r.pooled_rawuk:>13.4f}{r.pooled_final:>10.4f}"
              f"{r.delta_vs_uk:>+10.4f}{int(r.fallbacks):>8}{int(r.wins_vs_flat):>11}")
    print(f"\nflat baseline pooled = {flat_pool:.4f}"
          + ("  [checksum OK]" if ok else ("  [checksum NG!]" if ok is False else "  (部分集合)")))
    print(f"[exp109] elapsed {time.time()-t0:.1f}s -> exp109_well.{{pkl,csv}}, exp109_summary.csv")


if __name__ == "__main__":
    main()
