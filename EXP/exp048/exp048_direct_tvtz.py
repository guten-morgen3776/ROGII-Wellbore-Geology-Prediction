"""
ROGII - Wellbore Geology Prediction
exp048: **TVT+Z を直接 UK 補間**(6地層 form_f を経由しない) — exp029(offset-UK K=4)の直接版

アイデア(EXP/exp048/idea.md):
  現状 exp029 は 6地層 form_f(=TVT+Z-b_f)を各々 UK 補間し、anchor 補正後に knerr 加重平均する。
  恒等式 form_f = TVT + Z - b_f(全773井 std<=0.009ft, [[rogii-formation-cols-provenance]])より、
  b_f は「井ごとの定数」。提案は **v := TVT + Z を直接 1 回だけ補間**し TVT = krige(v) - Z とする。
    → b_f 不要・6地層の冗長処理不要・点群は NaN 除外が減る。

★検証上の注意(このスクリプトで明示的に潰す点):
  「b_f は補間の前後の定数シフトなので相殺する」は **近傍井の b_f が井ごとに異なる場合は成立しない**。
  クリギングは複数近傍井の点群をプールするため、井ごとに b_f^j を引く=「データム整列」であって大域定数ではない。
  導出: form_f を補間した予測 p_f(i) と、本スクリプトの直接版 pred(i) の差は
    p_f(i) - pred(i) = -(β_f(i) - β_f(a)),  β_f(i)=Σ_j b_f^j w_{i,j}(w=井jへのクリギング総重み, Σ_j w=1)
  つまり「井別 b_f をクリギング重みで重み付けした値の、評価点 i と anchor 点 a の差」。
  近傍が同一 typewell を共有(b_f^j 一定)なら差=0 で両者厳密一致、
  近傍 typewell が不揃いなら直接版は **データム段差を跨いで補間**することになり、外挿尾で悪化しうる。
  → 本スクリプトで v 場のバリオグラム nugget が form_f より膨らむか・773CV が 10.641 から動くかを実測する。

リーク制御は exp029 と同一: reference(近傍点群 v=TVT+Z)・バリオグラムは train 坑井のみ、対象井は近傍から除外。
対象井からは X,Y,Z と anchor(TVT_input@PS)のみ使用(TVT 全体は使わない)→ test でも同手順で動く。

使い方:
  python EXP/exp048/exp048_direct_tvtz.py --mode cv --procs 9     # 全773 pooled RMSE
  python EXP/exp048/exp048_direct_tvtz.py --mode cv --procs 9 --vgm-source ancc  # 比較: ANCC変動図を流用
  python EXP/exp048/exp048_direct_tvtz.py --mode submit --out submission.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import lu_factor, lu_solve

warnings.filterwarnings("ignore")

IS_KAGGLE = Path("/kaggle").exists()
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if IS_KAGGLE:
    INPUT = Path("/kaggle/input/rogii-wellbore-geology-prediction")
    OUTPUT_DIR = Path("/kaggle/working")
else:
    ROOT = HERE.parents[1]
    INPUT = ROOT / "input"
    OUTPUT_DIR = ROOT

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

# ---- exp004/exp029 ハイパーパラメータ(据え置き) ----
K = 4
BLEND_L = 40000.0
STEP = 25
DRIFT_CAP = 100.0
MIN_NB_PTS = 10
N_CAP = 200
RIDGE = 1e-6
VGM_N_SAMPLE = 250
VGM_CLOUD_CAP = 250
VGM_BINS = np.array([0, 50, 100, 150, 200, 300, 400, 500, 600, 800,
                     1000, 1250, 1500, 2000, 2500, 3000, 4000], float)


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ===== クリギング核(exp029 と同一) =====
def vgm_exp(h, c0, c, a):
    h = np.asarray(h, float)
    g = c0 + c * (1.0 - np.exp(-h / max(a, 1e-9)))
    return np.where(h <= 0, 0.0, g)


def vgm_sph(h, c0, c, a):
    h = np.asarray(h, float); a = max(a, 1e-9)
    hr = np.clip(h / a, 0.0, 1.0)
    g = c0 + c * (1.5 * hr - 0.5 * hr ** 3)
    g = np.where(h >= a, c0 + c, g)
    return np.where(h <= 0, 0.0, g)


MODELS = {"exp": vgm_exp, "sph": vgm_sph}


def krige_uk(Xs, Ys, vs, Xt, Yt, vgm, ridge=RIDGE):
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    n = len(Xs); M = len(Xt)
    f = MODELS[vgm["model"]]
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    G = f(Hdd, vgm["c0"], vgm["c"], vgm["a"]); np.fill_diagonal(G, 0.0)
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :])
    g0 = f(Hdt, vgm["c0"], vgm["c"], vgm["a"])
    cx, cy = Xs.mean(), Ys.mean()
    F = np.c_[np.ones(n), Xs - cx, Ys - cy]; p = F.shape[1]
    A = np.zeros((n + p, n + p))
    A[:n, :n] = G + ridge * np.eye(n); A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T
    rhs = np.zeros((n + p, M)); rhs[:n, :] = g0; rhs[n:, :] = f0
    try:
        lu, piv = lu_factor(A, check_finite=False)
        sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    lam = sol[:n, :]
    return (lam * vs[:, None]).sum(0)


# ===== バリオグラム fit(exp029 の _fit_one を流用) =====
def _fit_one(lags, gamma, npairs, model):
    m = npairs > 0
    lags, gamma, w = lags[m], gamma[m], npairs[m].astype(float)
    if len(lags) < 3:
        return {"model": model, "c0": 0.0, "c": float(np.mean(gamma) if len(gamma) else 1.0),
                "a": float(lags.max() if len(lags) else 1000.0), "rmse": np.inf}
    f = MODELS[model]; gmax = gamma.max()
    a_grid = np.linspace(lags.min() * 0.5, lags.max() * 2.0, 40)
    c0_grid = np.linspace(0.0, gmax, 16)
    best = None
    for a in a_grid:
        for c0 in c0_grid:
            basis = f(lags, 0.0, 1.0, a)
            num = np.sum(w * (gamma - c0) * basis)
            den = np.sum(w * basis * basis) + 1e-12
            c = max(0.0, min(num / den, gmax * 1.5))
            err = np.sqrt(np.sum(w * (f(lags, c0, c, a) - gamma) ** 2) / w.sum())
            if best is None or err < best["rmse"]:
                best = {"model": model, "c0": float(c0), "c": float(c), "a": float(a), "rmse": float(err)}
    return best


def fit_v_variogram(ref, clouds, verbose=True):
    """v = TVT+Z 単一場の残差バリオグラム(局所1次平面除去後)を train 点群から global fit。"""
    if verbose:
        print("[VGM] v=TVT+Z の単一場バリオグラムを train 点群から推定中 ...")
    rng = np.random.default_rng(0)
    sample = rng.choice(ref.index.values, size=min(VGM_N_SAMPLE, len(ref)), replace=False)
    nb = len(VGM_BINS) - 1
    s = np.zeros(nb); cnt = np.zeros(nb, int); lsum = np.zeros(nb)
    for w in sample:
        tx, ty = ref.at[w, "mx"], ref.at[w, "my"]
        oth = ref.drop(index=w)
        dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
        nbw = oth.index.values[np.argsort(dd)[:K]]
        X = np.concatenate([clouds[n]["X"] for n in nbw])
        Y = np.concatenate([clouds[n]["Y"] for n in nbw])
        v = np.concatenate([clouds[n]["v"] for n in nbw])
        if len(X) > VGM_CLOUD_CAP:
            ssel = rng.choice(len(X), VGM_CLOUD_CAP, replace=False)
            X, Y, v = X[ssel], Y[ssel], v[ssel]
        m = np.isfinite(v)
        if m.sum() < MIN_NB_PTS:
            continue
        Xc, Yc, vc = X[m], Y[m], v[m]
        A = np.c_[Xc, Yc, np.ones(len(Xc))]
        coef, *_ = np.linalg.lstsq(A, vc, rcond=None)
        r = vc - A @ coef
        iu, ju = np.triu_indices(len(Xc), k=1)
        if len(iu) > 400_000:
            pick = rng.choice(len(iu), 400_000, replace=False); iu, ju = iu[pick], ju[pick]
        h = np.hypot(Xc[iu] - Xc[ju], Yc[iu] - Yc[ju])
        sv = 0.5 * (r[iu] - r[ju]) ** 2
        idx = np.digitize(h, VGM_BINS) - 1
        for b in range(nb):
            mb = idx == b; c = int(mb.sum())
            if c:
                s[b] += sv[mb].sum(); cnt[b] += c; lsum[b] += h[mb].sum()
    g = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    lag = np.where(cnt > 0, lsum / np.maximum(cnt, 1), np.nan)
    vg = min((_fit_one(lag, g, cnt, mdl) for mdl in ("exp", "sph")), key=lambda d: d["rmse"])
    if verbose:
        print(f"[VGM] v: model={vg['model']} c0={vg['c0']:.1f} c={vg['c']:.1f} a={vg['a']:.0f}"
              f"  (nugget割合 c0/(c0+c)={vg['c0']/max(vg['c0']+vg['c'],1e-9):.3f})")
    return vg


def load_ancc_variogram():
    """比較用: exp029 の partA(ANCC form_f 残差)バリオグラムを読む。"""
    jp = HERE.parent / "exp029" / "partA_variogram.json"
    d = json.loads(jp.read_text())
    return d["forms"]["ANCC"]["resid_fit"]


# ===== オフセット reference(train 坑井のみ。v=TVT+Z を保持) =====
def build_reference(files):
    recs = []
    cX, cY, cW, cV = [], [], [], []
    clouds = {}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y", "Z", "TVT"])
        df = df.dropna(subset=["X", "Y", "Z", "TVT"])
        recs.append({"w": w, "mx": df.X.median(), "my": df.Y.median()})
        ds = df.iloc[::STEP]
        v = (ds.TVT.values + ds.Z.values).astype(float)
        n = len(ds)
        cX.append(ds.X.values.astype(float)); cY.append(ds.Y.values.astype(float))
        cW.append(np.array([w] * n)); cV.append(v)
        clouds[w] = {"X": ds.X.values.astype(float), "Y": ds.Y.values.astype(float), "v": v}
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY),
             "W": np.concatenate(cW), "v": np.concatenate(cV)}
    return ref, cloud, clouds


def _cap_idx(idx_arr):
    n = len(idx_arr)
    if n <= N_CAP:
        return idx_arr
    return idx_arr[::int(np.ceil(n / N_CAP))]


# ===== 1坑井の予測(exp029 と同一機構, ただし v を 1 回だけクリギング) =====
def predict_well(df, w, ref, cloud, vgm, k=K, blend_l=BLEND_L):
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]
    anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(d)[:k]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = _cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn

    v = cloud["v"][sel]
    m = np.isfinite(v)
    if m.sum() < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn

    # === ここが exp029 との差分: 6地層 form_f ループ → v=TVT+Z を 1 回補間 ===
    V_all = krige_uk(nX[m], nY[m], v[m], Xe, Ye, vgm)
    base = -Ze + V_all                 # = TVT 推定(レベル未校正): krige(TVT+Z) - Z
    p = anchor + base - base[aidx]     # anchor 補正(exp029 と同一)

    drift = np.clip(p - anchor, -DRIFT_CAP, DRIFT_CAP)
    p = anchor + drift
    knerr = rmse(p[kn], TVTin[kn])
    damp = float(np.clip(1.0 - (knerr - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * p + (1.0 - wgt) * anchor
    return pred, anchor, kn


# ===== CV =====
_G = {}


def _init(ref, cloud, vgm):
    _G["ref"], _G["cloud"], _G["vgm"] = ref, cloud, vgm


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    out = predict_well(df, w, _G["ref"], _G["cloud"], _G["vgm"])
    if out is None:
        return None
    pred, anchor, kn = out
    ev = ~kn
    return rmse(pred[ev], df.TVT.values[ev]), pred[ev], df.TVT.values[ev], anchor, int(ev.sum())


def run_cv(limit=None, procs=0, vgm_source="v", verbose=True):
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if limit:
        files = files[:limit]
    if verbose:
        print(f"[CV] reference を {len(files)} 坑井から構築中 (K={K}, L={BLEND_L:g}, DIRECT TVT+Z) ...")
    ref, cloud, clouds = build_reference(files)
    if vgm_source == "ancc":
        vgm = load_ancc_variogram()
        if verbose:
            print(f"[VGM] 比較: ANCC form_f 残差バリオグラム流用 c0={vgm['c0']:.1f} a={vgm['a']:.0f}")
    else:
        vgm = fit_v_variogram(ref, clouds, verbose=verbose)

    pp, pt, fp, perwell, flatwell = [], [], [], [], []
    if procs and procs > 1:
        from multiprocessing import Pool
        with Pool(procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
            results = [r for r in pool.imap_unordered(_work, files, chunksize=4) if r]
    else:
        _init(ref, cloud, vgm)
        results = [r for r in (_work(f) for f in files) if r]

    for pwe, sp, true, anchor, nev in results:
        pp.append(sp); pt.append(true); fp.append(np.full(nev, anchor))
        perwell.append(pwe); flatwell.append(rmse(np.full(nev, anchor), true))

    pp = np.concatenate(pp); pt = np.concatenate(pt); fp = np.concatenate(fp)
    perwell = np.array(perwell); flatwell = np.array(flatwell)
    pooled = rmse(pp, pt); pooled_flat = rmse(fp, pt)
    res = {
        "n_wells": len(results), "eval_points": int(pt.size),
        "pooled_rmse": pooled, "pooled_rmse_flat": pooled_flat,
        "delta_vs_flat_pct": 100.0 * (pooled - pooled_flat) / pooled_flat,
        "per_well_median": float(np.median(perwell)),
        "per_well_median_flat": float(np.median(flatwell)),
        "wins_vs_flat": int(np.sum(perwell < flatwell)),
    }
    if verbose:
        print(f"[CV] wells={res['n_wells']}  eval_points={res['eval_points']}")
        print(f"[CV] pooled RMSE (direct TVT+Z)   = {res['pooled_rmse']:.4f}   "
              f"(exp029 form_f K=4 = 10.6410)")
        print(f"[CV] pooled RMSE (flat baseline)  = {res['pooled_rmse_flat']:.4f}"
              f"   ({res['delta_vs_flat_pct']:+.2f}%)")
        print(f"[CV] per-well median  DIRECT={res['per_well_median']:.4f}"
              f"  flat={res['per_well_median_flat']:.4f}")
        print(f"[CV] wins vs flat = {res['wins_vs_flat']}/{res['n_wells']}")
    return res


def run_submit(out: Path, verbose=True):
    train_files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    test_files = sorted(glob.glob(str(INPUT / "test" / "*__horizontal_well.csv")))
    if verbose:
        print(f"[SUBMIT] reference を train {len(train_files)} 坑井から構築中 ...")
    ref, cloud, clouds = build_reference(train_files)
    vgm = fit_v_variogram(ref, clouds, verbose=verbose)

    ids, vals = [], []
    for f in test_files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f)
        eval_idx = np.flatnonzero(df.TVT_input.isna().values)
        if eval_idx.size == 0:
            continue
        out_pred = predict_well(df, w, ref, cloud, vgm)
        if out_pred is None:
            continue
        pred, anchor, kn = out_pred
        p = pred[eval_idx]
        p = np.where(np.isfinite(p), p, anchor)
        ids.extend(f"{w}_{i}" for i in eval_idx)
        vals.extend(p.tolist())

    sub = pd.DataFrame({"id": ids, "tvt": vals})
    sample_path = INPUT / "sample_submission.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path)
        sub = sample[["id"]].merge(sub, on="id", how="left")
        missing = int(sub["tvt"].isna().sum())
        if missing:
            print(f"[WARN] {missing} 件の id 欠損 -> 0 補完")
            sub["tvt"] = sub["tvt"].fillna(0.0)
    sub.to_csv(out, index=False)
    print(f"[SUBMIT] wrote {out}  rows={len(sub)}")


def main():
    ap = argparse.ArgumentParser(description="exp048 direct TVT+Z UK predictor")
    ap.add_argument("--mode", choices=["cv", "submit"], default="cv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--vgm-source", choices=["v", "ancc"], default="v",
                    help="v=TVT+Z場で再fit(既定) / ancc=exp029のANCC変動図を流用(比較)")
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR / "submission.csv")
    args = ap.parse_args()
    if args.mode == "cv":
        run_cv(limit=args.limit, procs=args.procs, vgm_source=args.vgm_source)
    else:
        run_submit(args.out)


if __name__ == "__main__":
    main()
