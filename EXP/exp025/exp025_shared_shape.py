"""
exp025 追加検証: **shared-shape + isochore** 予測器(ユーザ提案)の honest 773 CV A/B。

提案(ユーザ):6面を独立にクリギングするより、
  「共通残差場 S(X,Y) を1本だけクリギング」+「層ごとの薄い補正=層厚 isochore t_f を積み上げ」
の形で form_f = S + Σ isochore に分解する方が整合的では?

exp025 の構造知見と整合:坑井内で6面は S(X,Y)+b_f(剛体1枚=自由度1)。S は構造形状(高リリーフ・
共有98.6%)、b_f=isochore は坑井間で滑らかに変化(8–42ft, Moran 0.8–1.0)。

検証する3変種(exp021 の機構=PSアンカー/drift cap/damp/flat blend は完全据え置き。違いは surface 推定のみ):
  A exp021 UK : 6面を各々 UK → 6候補を knerr 加重(本家。10.86 を再現して harness を検証)
  B shared    : 中央パッケージ面 S=mean_f(form_f) を1本だけ UK → アンカー(提案の純粋形・候補1本)
  C shared_iso: S を構造 vgm で UK + 層ごと isochore t_f=form_f−S を **滑らかな vgm** で UK → 6候補 knerr 加重
                (= S+isochore 積み上げ。isochore を平滑化して候補選択の過学習を抑える狙い)
  [sanity] iso_exact: S と iso を **同一の per-form vgm** でクリギング → 線形性で A に一致(実装検証)

なぜ効き得るか:アンカーで絶対オフセットは消えるので、6候補が実際に違うのは「eval ゾーンを横切る
**kriged isochore 差分の形**」だけ(=form固有1.4%)。A はこの微小差分を knerr で過学習し 262/773 井で
オーバーシュート。B は差分を捨てて共有形状にコミット(正則化)、C は差分を平滑化して残す。

使い方:
  PY=EXP/exp008/.venv/bin/python
  $PY EXP/exp025/exp025_shared_shape.py --mode A --procs 9   # exp021 再現(harness 検証)
  $PY EXP/exp025/exp025_shared_shape.py --mode B --procs 9   # shared
  $PY EXP/exp025/exp025_shared_shape.py --mode C --procs 9   # shared+isochore
  $PY EXP/exp025/exp025_shared_shape.py --mode all --procs 9 # 一括比較
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as e  # 検証済の build_reference / fit_global_variograms / krige_uk / rmse を再利用

FORMS = e.FORMS
K = e.K; BLEND_L = e.BLEND_L; DRIFT_CAP = e.DRIFT_CAP; MIN_NB_PTS = e.MIN_NB_PTS
INPUT = e.INPUT
krige_uk = e.krige_uk; rmse = e.rmse

# isochore 用の滑らかな variogram(ナゲット0・長レンジ=平滑内挿。isochore は Moran~0.9 の滑らか場)
VGM_ISO_SMOOTH = {"model": "exp", "c0": 0.0, "c": 1.0, "a": 20000.0}


def make_vgm_shared(vgm):
    """6面の variogram を平均して共有形状用の1本にする(6面はほぼ同形状なので近い)。"""
    c0 = float(np.mean([vgm[c]["c0"] for c in FORMS]))
    c = float(np.mean([vgm[c]["c"] for c in FORMS]))
    a = float(np.mean([vgm[c]["a"] for c in FORMS]))
    return {"model": "exp", "c0": c0, "c": c, "a": a}


def predict_well_shared(df, w, ref, cloud, vgm, vgm_shared, mode, vgm_iso=VGM_ISO_SMOOTH):
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(d)[:K]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = e._cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn

    Fmat = np.column_stack([cloud[c][sel] for c in FORMS])      # (n,6) 近傍点の6面
    Smean = np.nanmean(Fmat, axis=1)                            # 中央パッケージ面(=形状 S + mean b)
    mS = np.isfinite(Smean)
    if mS.sum() < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn

    preds, knerr = [], []
    if mode == "B":
        # 共有形状を1本だけクリギング
        S_all = krige_uk(nX[mS], nY[mS], Smean[mS], Xe, Ye, vgm_shared)
        p = anchor + (-Ze + S_all) - (-Ze[aidx] + S_all[aidx])
        preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    else:
        # C: shared(構造vgm) + isochore(滑らかvgm)。iso_exact: 両方 per-form vgm で A に一致(sanity)
        S_all = krige_uk(nX[mS], nY[mS], Smean[mS], Xe, Ye, vgm_shared)
        for c in FORMS:
            fv = cloud[c][sel]
            iso = fv - Smean
            m = np.isfinite(iso) & mS
            if m.sum() < MIN_NB_PTS:
                continue
            if mode == "iso_exact":
                # S と iso を同一 per-form vgm で → krige(S)+krige(iso)=krige(form_f)（線形性で A 一致）
                S_c = krige_uk(nX[mS], nY[mS], Smean[mS], Xe, Ye, vgm[c])
                iso_all = krige_uk(nX[m], nY[m], iso[m], Xe, Ye, vgm[c])
                form_all = S_c + iso_all
            else:  # C
                iso_all = krige_uk(nX[m], nY[m], iso[m], Xe, Ye, vgm_iso)
                form_all = S_all + iso_all
            p = anchor + (-Ze + form_all) - (-Ze[aidx] + form_all[aidx])
            preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
        if not preds:
            return np.full(len(df), anchor), anchor, kn

    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP); pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / BLEND_L)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn


_G = {}


def _init(ref, cloud, vgm, vgm_shared, mode, vgm_iso=VGM_ISO_SMOOTH):
    _G.update(ref=ref, cloud=cloud, vgm=vgm, vgm_shared=vgm_shared, mode=mode, vgm_iso=vgm_iso)


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    if _G["mode"] == "A":
        out = e.predict_well(df, w, _G["ref"], _G["cloud"], _G["vgm"])
    else:
        out = predict_well_shared(df, w, _G["ref"], _G["cloud"], _G["vgm"], _G["vgm_shared"],
                                  _G["mode"], _G["vgm_iso"])
    if out is None:
        return None
    pred, anchor, kn = out
    ev = ~kn
    # 外挿距離: アンカー(最後の既知点)から eval 点までの最大距離(整合性が効くべき所の指標)
    aidx = np.where(kn)[0][-1]
    ax, ay = df.X.values[aidx], df.Y.values[aidx]
    extrap = float(np.hypot(df.X.values[ev] - ax, df.Y.values[ev] - ay).max())
    return rmse(pred[ev], df.TVT.values[ev]), pred[ev], df.TVT.values[ev], int(ev.sum()), w, extrap


def run_cv(mode, limit=None, procs=0, ref=None, cloud=None, vgm=None, vgm_shared=None,
           vgm_iso=VGM_ISO_SMOOTH):
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if limit:
        files = files[:limit]
    if ref is None:
        ref, cloud, clouds = e.build_reference(files)
        vgm = e.fit_global_variograms(ref, clouds, verbose=False)
        vgm_shared = make_vgm_shared(vgm)
    pp, pt = [], []
    perwell = {}                       # well -> (rmse, n_eval, extrap_dist)
    if procs and procs > 1:
        from multiprocessing import Pool
        with Pool(procs, initializer=_init, initargs=(ref, cloud, vgm, vgm_shared, mode, vgm_iso)) as pool:
            results = [r for r in pool.imap_unordered(_work, files, chunksize=4) if r]
    else:
        _init(ref, cloud, vgm, vgm_shared, mode, vgm_iso)
        results = [r for r in (_work(f) for f in files) if r]
    for pwe, sp, true, nev, w, extrap in results:
        pp.append(sp); pt.append(true)
        perwell[w] = (pwe, nev, extrap)
    pp = np.concatenate(pp); pt = np.concatenate(pt)
    pooled = rmse(pp, pt)
    return {"mode": mode, "n_wells": len(results), "eval_points": int(pt.size),
            "pooled_rmse": pooled,
            "per_well_median": float(np.median([v[0] for v in perwell.values()])),
            "perwell": perwell,
            "_ref": ref, "_cloud": cloud, "_vgm": vgm, "_vgm_shared": vgm_shared}


def flat_checksum(limit=None, procs=0, ref=None, cloud=None):
    """flat persistence pooled = 15.9099 を再現して集計の正しさを確認(exp021/exp001 と同一)。"""
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if limit:
        files = files[:limit]
    fp, pt = [], []
    for f in files:
        df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
        kn = df.TVT_input.notna().values; ev = ~kn
        if ev.sum() == 0 or kn.sum() == 0:
            continue
        anchor = df.TVT_input.values[np.where(kn)[0][-1]]
        fp.append(np.full(int(ev.sum()), anchor)); pt.append(df.TVT.values[ev])
    return rmse(np.concatenate(fp), np.concatenate(pt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["A", "B", "C", "iso_exact", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--procs", type=int, default=9)
    args = ap.parse_args()

    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if args.limit:
        files = files[:args.limit]
    print(f"[setup] reference を {len(files)} 坑井から構築・variogram fit 中 ...")
    ref, cloud, clouds = e.build_reference(files)
    vgm = e.fit_global_variograms(ref, clouds, verbose=False)
    vgm_shared = make_vgm_shared(vgm)
    print(f"[vgm_shared] {vgm_shared}")
    flat = flat_checksum(limit=args.limit)
    print(f"[checksum] flat persistence pooled = {flat:.4f}  "
          f"({'OK 15.9099 一致' if abs(flat-15.9099)<0.02 or args.limit else '※limit時は非一致でOK'})")

    modes = ["A", "B", "C"] if args.mode == "all" else [args.mode]
    rows = []
    for m in modes:
        r = run_cv(m, limit=args.limit, procs=args.procs, ref=ref, cloud=cloud, vgm=vgm, vgm_shared=vgm_shared)
        rows.append(r)
        print(f"[CV] mode={m:9s} pooled RMSE = {r['pooled_rmse']:.4f}  "
              f"per-well median = {r['per_well_median']:.4f}  (wells={r['n_wells']}, pts={r['eval_points']})")
    if len(rows) > 1:
        base = rows[0]["pooled_rmse"]
        print("\n[compare] vs mode A (exp021 UK):")
        for r in rows:
            print(f"   {r['mode']:9s} {r['pooled_rmse']:.4f}  Δ={r['pooled_rmse']-base:+.4f}")


if __name__ == "__main__":
    main()
