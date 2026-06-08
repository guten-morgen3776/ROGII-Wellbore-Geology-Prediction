"""
ROGII - Wellbore Geology Prediction
exp029: オフセット井 UK 予測 — **exp021 の K=4 版**(近傍数のみ変更)

exp021_offset_uk.py(K=3)と完全に同一で、**近傍オフセット井数 K を 3→4 に変えただけ**。
exp029 の全773 honest CV / typewell-group holdout 検証で、近傍数スイープの最小が K=4 と判明:
  pooled final RMSE: K=3=10.864 / **K=4=10.641(最小, K=3比 −0.22)** / K=5=10.702 / K=8=10.769 / K=20=11.118。
  「外挿ほど近傍を増やす」適応Kは holdout で全滅(最適Kは外挿度と無相関の学習不能ノイズ)→ 固定 K=4 が頑健。
  ※ バリオグラムは exp021 と同じ partA_variogram.json(K=3 fit)を同梱・読込(CV=10.641 を再現するため)。
  詳細: EXP/exp029/README.md。CV≫LB([[rogii-exp010-edge-extrap]])のため最終採否は実LBで確認。

--- 以下 exp021 と同一の説明 ---
exp004(`EXP/exp004/exp004_offset_spatial.py`)の物理関係と機構はそのままに、地層面
`form_f(X,Y)` の推定だけを「IDW 重み付き1次平面」から **Universal Kriging(UK)** に置換する。

    TVT = -Z + form_f(X,Y) + b_f
          └既知┘  └**UK**で近傍他坑井から復元┘  └既知ゾーンで校正(anchor)┘

UK は  Z(x)=Σ_k β_k f_k(x) + ε(x),  トレンド f=[1,X,Y](=exp004 の平面と同じ族) に
**残差 ε のクリギング**(バリオグラムで表した空間相関で最適内挿)を足したもの。残差が無相関
(純ナゲット)なら UK は GLS 平面≈exp004 に縮退し、残差に空間構造があればその分を上乗せ補正する。

なぜ UK か(exp021 の検証, 全773 honest CV / 詳細は EXP/exp021/README.md):
  pooled RMSE  平面(exp004)=12.29 → **UK=10.86(-1.43ft, うちリーク非依存~1.12ft)**。
  Ordinary Kriging=12.11(平面と有意差なし; 生場バリオグラムが発散=トレンド支配で定常前提が破綻)。
  異方性は坑井方位由来のアーティファクトで悪化 → **等方・残差バリオグラムの UK** を採用。

機構(exp004 と同一・据え置き):
  PS アンカー / 6地層を既知フィット品質 knerr で加重 / drift cap ±100ft /
  外挿距離で flat へブレンド(L=40000) / 既知フィット悪→flat 寄り damp。

リーク制御(exp004 と同一):
  reference(オフセット点群)とバリオグラムは **train 坑井のみ**から構築。対象坑井自身は近傍から除外。
  バリオグラムは train 全体からの **global 3パラメータ fit**(exp004 が K/L を全773で決めるのと同じ
  class の global tuning であり、対象坑井ごとの leakage ではない)。

使い方:
  python EXP/exp029/exp029_offset_uk_k4.py --mode cv --procs 9   # 全773 pooled RMSE(期待 final=10.641)
  python EXP/exp029/exp029_offset_uk_k4.py --mode submit --out submission.csv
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

# =============================================================================
# 環境設定: ローカル / Kaggle でパスを分ける(exp004 と同じ流儀)
# =============================================================================
IS_KAGGLE = Path("/kaggle").exists()
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()

if IS_KAGGLE:
    INPUT = Path("/kaggle/input/rogii-wellbore-geology-prediction")  # TODO: 実データセット名
    OUTPUT_DIR = Path("/kaggle/working")
else:
    ROOT = HERE.parents[1]                # EXP/exp029/ -> プロジェクトルート
    INPUT = ROOT / "input"
    OUTPUT_DIR = ROOT

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

# ---- exp004 ハイパーパラメータ ----
K = 4              # ★近傍オフセット井の数(exp029: K=3→4, 全773 honest CV最小 final=10.641)
BLEND_L = 40000.0  # 長距離外挿で flat へ戻すブレンド長(ft)
STEP = 25          # 点群ダウンサンプル間隔(行)
DRIFT_CAP = 100.0  # アンカーからの |予測ドリフト| 上限(ft)
MIN_NB_PTS = 10    # 1地層の推定に必要な最小点数
# ---- UK 追加パラメータ ----
N_CAP = 200        # クリギング点群の上限(等間隔間引き; CV検証値, 計算量と精度の両立)
RIDGE = 1e-6       # クリギング行列の数値安定化リッジ
# バリオグラム global 推定の設定(Part A と同一)
VGM_N_SAMPLE = 250
VGM_CLOUD_CAP = 250
VGM_BINS = np.array([0, 50, 100, 150, 200, 300, 400, 500, 600, 800,
                     1000, 1250, 1500, 2000, 2500, 3000, 4000], float)


def rmse(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# =============================================================================
# クリギング核(EXP/exp021/geostat.py の監査済コードを自己完結化のため転記)
#   バリオグラム: 指数モデル γ(h)=c0 + c(1-exp(-h/a)),  γ(0)=0(h>0 でナゲット c0)
# =============================================================================
def vgm_exp(h, c0, c, a):
    h = np.asarray(h, float)
    g = c0 + c * (1.0 - np.exp(-h / max(a, 1e-9)))
    return np.where(h <= 0, 0.0, g)


def vgm_sph(h, c0, c, a):
    h = np.asarray(h, float)
    a = max(a, 1e-9)
    hr = np.clip(h / a, 0.0, 1.0)
    g = c0 + c * (1.5 * hr - 0.5 * hr ** 3)
    g = np.where(h >= a, c0 + c, g)
    return np.where(h <= 0, 0.0, g)


MODELS = {"exp": vgm_exp, "sph": vgm_sph}


def krige_uk(Xs, Ys, vs, Xt, Yt, vgm, ridge=RIDGE):
    """Universal Kriging(1次トレンド f=[1,X,Y])。targets 全点を一括ソルブ。
    座標は実値(~3e6)だと UK 行列が特異化するため **中心化が必須**(検証で確認済)。"""
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    n = len(Xs); M = len(Xt)
    f = MODELS[vgm["model"]]
    # data-data variogram
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    G = f(Hdd, vgm["c0"], vgm["c"], vgm["a"])
    np.fill_diagonal(G, 0.0)
    # data-target variogram
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :])
    g0 = f(Hdt, vgm["c0"], vgm["c"], vgm["a"])
    cx, cy = Xs.mean(), Ys.mean()
    F = np.c_[np.ones(n), Xs - cx, Ys - cy]          # n x 3
    p = F.shape[1]
    A = np.zeros((n + p, n + p))
    A[:n, :n] = G + ridge * np.eye(n)
    A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T        # p x M
    rhs = np.zeros((n + p, M))
    rhs[:n, :] = g0
    rhs[n:, :] = f0
    try:
        lu, piv = lu_factor(A, check_finite=False)
        sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    lam = sol[:n, :]
    return (lam * vs[:, None]).sum(0)


# =============================================================================
# global 残差バリオグラムの推定(train 点群から; Part A と同一手順)
# =============================================================================
def _fit_one(lags, gamma, npairs, model):
    m = npairs > 0
    lags, gamma, w = lags[m], gamma[m], npairs[m].astype(float)
    if len(lags) < 3:
        return {"model": model, "c0": 0.0, "c": float(np.mean(gamma) if len(gamma) else 1.0),
                "a": float(lags.max() if len(lags) else 1000.0), "rmse": np.inf}
    f = MODELS[model]
    gmax = gamma.max()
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
                best = {"model": model, "c0": float(c0), "c": float(c),
                        "a": float(a), "rmse": float(err)}
    return best


def fit_global_variograms(ref, clouds, verbose=True):
    """各地層の残差バリオグラム(局所1次平面除去後)を train 点群から global fit。
    返り値: {form: {model,c0,c,a}}。partA_variogram.json があればそれを使う(再現性)。"""
    jp = HERE / "partA_variogram.json"
    if jp.exists():
        try:
            d = json.loads(jp.read_text())
            vg = {c: d["forms"][c]["resid_fit"] for c in FORMS}
            if verbose:
                print(f"[VGM] partA_variogram.json から読込: "
                      + ", ".join(f"{c}(c0={vg[c]['c0']:.0f},a={vg[c]['a']:.0f})" for c in FORMS[:2]) + " ...")
            return vg
        except Exception:
            pass
    if verbose:
        print(f"[VGM] train 点群から global 残差バリオグラムを推定中 ...")
    rng = np.random.default_rng(0)
    sample = rng.choice(ref.index.values, size=min(VGM_N_SAMPLE, len(ref)), replace=False)
    nb = len(VGM_BINS) - 1
    acc = {c: [np.zeros(nb), np.zeros(nb, int), np.zeros(nb)] for c in FORMS}  # sum, cnt, lagsum
    for w in sample:
        tx, ty = ref.at[w, "mx"], ref.at[w, "my"]
        oth = ref.drop(index=w)
        dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
        nbw = oth.index.values[np.argsort(dd)[:K]]
        X = np.concatenate([clouds[n]["X"] for n in nbw])
        Y = np.concatenate([clouds[n]["Y"] for n in nbw])
        if len(X) > VGM_CLOUD_CAP:
            sel = rng.choice(len(X), VGM_CLOUD_CAP, replace=False)
            X, Y = X[sel], Y[sel]
        else:
            sel = None
        for c in FORMS:
            v = np.concatenate([clouds[n][c] for n in nbw])
            if sel is not None:
                v = v[sel]
            m = np.isfinite(v)
            if m.sum() < MIN_NB_PTS:
                continue
            Xc, Yc, vc = X[m], Y[m], v[m]
            A = np.c_[Xc, Yc, np.ones(len(Xc))]
            coef, *_ = np.linalg.lstsq(A, vc, rcond=None)
            r = vc - A @ coef
            iu, ju = np.triu_indices(len(Xc), k=1)
            if len(iu) > 400_000:
                pick = rng.choice(len(iu), 400_000, replace=False)
                iu, ju = iu[pick], ju[pick]
            h = np.hypot(Xc[iu] - Xc[ju], Yc[iu] - Yc[ju])
            sv = 0.5 * (r[iu] - r[ju]) ** 2
            idx = np.digitize(h, VGM_BINS) - 1
            for b in range(nb):
                mb = idx == b
                cnt = int(mb.sum())
                if cnt:
                    acc[c][0][b] += sv[mb].sum()
                    acc[c][1][b] += cnt
                    acc[c][2][b] += h[mb].sum()
    vg = {}
    for c in FORMS:
        s, cnt, lsum = acc[c]
        g = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
        lag = np.where(cnt > 0, lsum / np.maximum(cnt, 1), np.nan)
        vg[c] = min((_fit_one(lag, g, cnt, mdl) for mdl in ("exp", "sph")),
                    key=lambda d: d["rmse"])
    if verbose:
        print("[VGM] " + ", ".join(
            f"{c}({vg[c]['model']} c0={vg[c]['c0']:.0f} a={vg[c]['a']:.0f})" for c in FORMS))
    return vg


# =============================================================================
# オフセット reference(train 坑井のみから構築) — exp004 と同一
# =============================================================================
def build_reference(files):
    recs = []
    cX, cY, cW = [], [], []
    cF = {c: [] for c in FORMS}
    clouds = {}                       # well -> per-well points(バリオグラム推定用)
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::STEP]
        n = len(ds)
        cX.append(ds.X.values); cY.append(ds.Y.values); cW.append(np.array([w] * n))
        clouds[w] = {"X": ds.X.values.astype(float), "Y": ds.Y.values.astype(float),
                     **{c: ds[c].values.astype(float) for c in FORMS}}
        for c in FORMS:
            cF[c].append(ds[c].values)
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud, clouds


def _cap_idx(idx_arr):
    n = len(idx_arr)
    if n <= N_CAP:
        return idx_arr
    return idx_arr[::int(np.ceil(n / N_CAP))]


# =============================================================================
# 1坑井の予測(機構は exp004 と同一, form_f の推定だけ UK)
# =============================================================================
def predict_well(df, w, ref, cloud, vgm, k=K, blend_l=BLEND_L):
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values

    aidx = np.where(kn)[0][-1]
    anchor = TVTin[aidx]
    ax, ay = Xe[aidx], Ye[aidx]

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(d)[:k]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = _cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn

    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]
        m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        # === ここだけが exp004 との差分: IDW平面 → Universal Kriging ===
        form_all = krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])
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


# =============================================================================
# CV(任意で多プロセス並列。UK は重いので既定 procs=並列)
# =============================================================================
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


def run_cv(limit=None, procs=0, verbose=True):
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if limit:
        files = files[:limit]
    if verbose:
        print(f"[CV] reference を {len(files)} 坑井から構築中 (K={K}, L={BLEND_L:g}, UK) ...")
    ref, cloud, clouds = build_reference(files)
    vgm = fit_global_variograms(ref, clouds, verbose=verbose)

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
        print(f"[CV] pooled RMSE (offset-UK)      = {res['pooled_rmse']:.4f}")
        print(f"[CV] pooled RMSE (flat baseline)  = {res['pooled_rmse_flat']:.4f}"
              f"   ({res['delta_vs_flat_pct']:+.2f}%)")
        print(f"[CV] per-well median  UK={res['per_well_median']:.4f}"
              f"  flat={res['per_well_median_flat']:.4f}")
        print(f"[CV] wins vs flat = {res['wins_vs_flat']}/{res['n_wells']}")
    return res


# =============================================================================
# Submit: test から submission.csv 生成(reference/バリオグラムは train から) — exp004 と同一構造
# =============================================================================
def run_submit(out: Path, verbose=True):
    train_files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    test_files = sorted(glob.glob(str(INPUT / "test" / "*__horizontal_well.csv")))
    if verbose:
        print(f"[SUBMIT] reference を train {len(train_files)} 坑井から構築中 ...")
    ref, cloud, clouds = build_reference(train_files)
    vgm = fit_global_variograms(ref, clouds, verbose=verbose)

    ids, vals = [], []
    for f in test_files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f)           # 行 index は submission id に直結 -> drop/並べ替え禁止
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
            print(f"[WARN] {missing} 件の id が予測に存在せず欠損 -> 0 で補完")
            sub["tvt"] = sub["tvt"].fillna(0.0)
    sub.to_csv(out, index=False)
    print(f"[SUBMIT] wrote {out}  rows={len(sub)}")
    print(sub.head().to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description="exp021 offset-well Universal-Kriging predictor")
    ap.add_argument("--mode", choices=["cv", "submit"], default="cv")
    ap.add_argument("--limit", type=int, default=None, help="CVで使う坑井数の上限(動作確認用)")
    ap.add_argument("--procs", type=int, default=0,
                    help="CVの並列プロセス数(0/1=逐次)。ローカルは 9 推奨")
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR / "submission.csv")
    args = ap.parse_args()
    if args.mode == "cv":
        run_cv(limit=args.limit, procs=args.procs)
    else:
        run_submit(args.out)


if __name__ == "__main__":
    main()
