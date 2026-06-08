"""
viz_offset_kri / kriging_engine.py — exp021 の「オフセット井 Universal Kriging」予測を
*忠実に再現* しつつ、**exp004(IDW 平面)との差分**を 1 本の坑井で並べて露出させる
教育用エンジン。

復元する式(exp004 と同一・不変)
--------------------------------
    TVT = -Z + form_f(X,Y) + b_f
          └既知┘   └**地層トップ面の推定器**┘   └PSでアンカー(既知ゾーン校正)┘

変わったのは form_f(X,Y) の **推定器だけ**:
  - exp004 : 近傍点群へ **IDW 重み付き1次平面** depth ≈ aX+bY+c を WLS フィット
             (点群の "平面からの残差" は捨てている)。
  - exp021 : 同じ点群を **Universal Kriging**(バリオグラムで空間相関を表した最適内挿)で復元。
             厳密分解 → UK = f0·β̂(GLS の1次トレンド面) + γ0ᵀΓ⁻¹r(残差クリギング補正)。
             残差が純ナゲットなら UK は GLS 平面に縮退し、残差に空間構造があればその分を上乗せ。

`predict_well_traced()` は exp021.predict_well と **同じ計算**(同じ N_CAP 点・同じバリオグラム)で
UK 予測を作りつつ、**まったく同じ点で** exp004 の IDW 平面予測も作る = 推定器だけが違う厳密な A/B。
近傍探索 → 点群キャップ → バリオグラム → 平面/UK の form_f → トレンド+残差分解 →
クリギング重み → 軌跡復元 → 6地層統合 → 後処理(cap/blend/damp) の途中値をすべて dict で返す。

ロジック・定数は EXP/exp021/exp021_offset_uk.py と一致(K=3, L=40000, STEP=25, DRIFT_CAP=100,
MIN_NB_PTS=10, N_CAP=200, RIDGE=1e-6, バリオグラムは EXP/exp021/partA_variogram.json)。
最終予測 pred_final_uk は exp021.predict_well と一致する(__main__ のスモークテスト参照)。
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.linalg import lu_factor, lu_solve

# -----------------------------------------------------------------------------
# パス(viz/viz_offset_kri/ -> プロジェクトルート)
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "input"
CACHE = Path(__file__).resolve().parent / ".cache"
CACHE.mkdir(parents=True, exist_ok=True)
EXP021 = ROOT / "EXP" / "exp021"

# 6 主要地層トップ列(浅い→深い順)
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

# 地層カラー(viz/viz_offset と統一)
FORM_COLORS = {
    "ANCC": "#e6194b", "ASTNU": "#f58231", "ASTNL": "#911eb4",
    "EGFDU": "#3cb44b", "EGFDL": "#46f0f0", "BUDA": "#f032e6",
}

# -----------------------------------------------------------------------------
# ハイパーパラメータ(exp021 採用値・不変)
# -----------------------------------------------------------------------------
K = 3              # 近傍オフセット井の数
BLEND_L = 40000.0  # 長距離外挿で flat へ戻すブレンド長(ft)
STEP = 25          # 各坑井の点群ダウンサンプル間隔(行)
DRIFT_CAP = 100.0  # アンカーからの |予測ドリフト| 上限(ft)
MIN_NB_PTS = 10    # 1地層の推定に必要な最小点数
N_CAP = 200        # クリギング点群の上限(等間隔間引き; A/B 共通)
RIDGE = 1e-6       # クリギング行列の数値安定化リッジ


def rmse(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# =============================================================================
# バリオグラム核(exp021 と同一の指数/球モデル)
#   γ(h)=c0 + c(1-exp(-h/a)),  γ(0)=0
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


def vgm_curve(vgm: dict, h):
    """バリオグラムモデル γ(h) を h(配列)で評価。可視化用。"""
    return MODELS[vgm["model"]](h, vgm["c0"], vgm["c"], vgm["a"])


# =============================================================================
# Universal Kriging(exp021 と同一) + 厳密なトレンド/残差分解 + 重み露出
# =============================================================================
def krige_uk(Xs, Ys, vs, Xt, Yt, vgm, ridge=RIDGE):
    """exp021 と完全一致の UK(予測のみ)。スモークテストの照合用に温存。"""
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    n = len(Xs); M = len(Xt)
    f = MODELS[vgm["model"]]
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    G = f(Hdd, vgm["c0"], vgm["c"], vgm["a"]); np.fill_diagonal(G, 0.0)
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :])
    g0 = f(Hdt, vgm["c0"], vgm["c"], vgm["a"])
    cx, cy = Xs.mean(), Ys.mean()
    F = np.c_[np.ones(n), Xs - cx, Ys - cy]
    p = F.shape[1]
    A = np.zeros((n + p, n + p))
    A[:n, :n] = G + ridge * np.eye(n)
    A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T
    rhs = np.zeros((n + p, M)); rhs[:n, :] = g0; rhs[n:, :] = f0
    try:
        lu, piv = lu_factor(A, check_finite=False)
        sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    lam = sol[:n, :]
    return (lam * vs[:, None]).sum(0)


def krige_uk_full(Xs, Ys, vs, Xt, Yt, vgm, ridge=RIDGE):
    """UK 予測に加え、可視化用の中間量を返す:
      pred   : UK 予測(=krige_uk と一致)            shape (M,)
      lam    : 各データ点の各 target への重み λ        shape (n, M)
      beta   : GLS で推定した1次トレンド係数 (b0,b1,b2)(中心化座標)
      trend0 : f0·β̂(UK のトレンド成分=平面族)        shape (M,)
      resid0 : γ0ᵀΓ⁻¹r(残差クリギング補正; UK−trend)  shape (M,)
      center : (cx, cy) 中心化に使った重心
    厳密恒等式 UK = f0·β̂ + γ0ᵀΓ⁻¹(vs − F β̂) を使う(導出は README)。"""
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    n = len(Xs); M = len(Xt)
    f = MODELS[vgm["model"]]
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    G = f(Hdd, vgm["c0"], vgm["c"], vgm["a"]); np.fill_diagonal(G, 0.0)
    Gr = G + ridge * np.eye(n)
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :])
    g0 = f(Hdt, vgm["c0"], vgm["c"], vgm["a"])              # n x M
    cx, cy = Xs.mean(), Ys.mean()
    F = np.c_[np.ones(n), Xs - cx, Ys - cy]                 # n x 3
    p = F.shape[1]
    # --- 拡大系で λ を解く(exp021 と同一の予測値を保証) ---
    A = np.zeros((n + p, n + p))
    A[:n, :n] = Gr; A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T              # 3 x M
    rhs = np.zeros((n + p, M)); rhs[:n, :] = g0; rhs[n:, :] = f0
    try:
        lu, piv = lu_factor(A, check_finite=False)
        sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    lam = sol[:n, :]                                        # n x M
    pred = (lam * vs[:, None]).sum(0)
    # --- 厳密なトレンド/残差分解 ---
    Ginv = np.linalg.inv(Gr)
    FtGi = F.T @ Ginv                                       # 3 x n
    beta = np.linalg.solve(FtGi @ F, FtGi @ vs)            # GLS トレンド係数
    trend0 = f0.T @ beta                                   # M : 大域1次トレンド
    r = vs - F @ beta                                       # データ点の残差
    resid0 = g0.T @ (Ginv @ r)                              # M : 残差クリギング補正
    return pred, lam, beta, trend0, resid0, (float(cx), float(cy))


# =============================================================================
# global 残差バリオグラム(EXP/exp021/partA_variogram.json から読込)
# =============================================================================
def _variogram_json_path() -> Path | None:
    for p in (EXP021 / "partA_variogram.json",
              Path(__file__).resolve().parent / "partA_variogram.json"):
        if p.exists():
            return p
    return None


def load_variograms() -> tuple[dict, dict]:
    """UK が使う残差バリオグラム(resid_fit)を地層別に返す。
    返り値: (vgm, meta)
      vgm  : {form: {model,c0,c,a,rmse}}(=UK 用 resid_fit)
      meta : json 全体(raw_fit, nugget_ratio, eff_range_ft, anisotropy 等; 可視化用)
    """
    jp = _variogram_json_path()
    if jp is None:
        raise FileNotFoundError(
            "partA_variogram.json が見つかりません(EXP/exp021/ に必要)。"
            "先に exp021 の Part A を実行してください。")
    d = json.loads(jp.read_text())
    vgm = {c: d["forms"][c]["resid_fit"] for c in FORMS}
    return vgm, d


# =============================================================================
# オフセット reference(train 坑井のみから構築)— exp004/exp021 と同一
# =============================================================================
def build_reference(files, step: int = STEP,
                    progress: Callable[[float, str], None] | None = None):
    recs = []
    cX, cY, cW = [], [], []
    cF = {c: [] for c in FORMS}
    n = len(files)
    for i, f in enumerate(files):
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::step]
        m = len(ds)
        cX.append(ds.X.values); cY.append(ds.Y.values); cW.append(np.array([w] * m))
        for c in FORMS:
            cF[c].append(ds[c].values)
        if progress is not None and (i % 25 == 0 or i == n - 1):
            progress((i + 1) / n, f"reference 構築中… {i + 1}/{n}")
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud


def load_reference(use_cache: bool = True,
                   progress: Callable[[float, str], None] | None = None):
    """train 全坑井から reference を構築(or キャッシュ読み込み)。返り値: (ref, cloud)。"""
    ref_path = CACHE / "ref.parquet"
    cloud_path = CACHE / "cloud.parquet"
    if use_cache and ref_path.exists() and cloud_path.exists():
        ref = pd.read_parquet(ref_path)
        cdf = pd.read_parquet(cloud_path)
        cloud = {"X": cdf["X"].values, "Y": cdf["Y"].values, "W": cdf["W"].values}
        for c in FORMS:
            cloud[c] = cdf[c].values
        return ref, cloud
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    ref, cloud = build_reference(files, progress=progress)
    try:
        ref.to_parquet(ref_path)
        cdf = pd.DataFrame({"X": cloud["X"], "Y": cloud["Y"], "W": cloud["W"],
                            **{c: cloud[c] for c in FORMS}})
        cdf.to_parquet(cloud_path)
    except Exception:
        pass
    return ref, cloud


def _cap_idx(idx_arr, n_cap: int = N_CAP):
    """exp021 と同一の等間隔間引き(A/B 共通の点群キャップ)。"""
    n = len(idx_arr)
    if n <= n_cap:
        return idx_arr
    return idx_arr[::int(np.ceil(n / n_cap))]


# =============================================================================
# 幾何ヘルパ(可視化用)
# =============================================================================
def azimuth_rad(x: np.ndarray, y: np.ndarray) -> float:
    xf, yf = x[np.isfinite(x)], y[np.isfinite(y)]
    if xf.size < 2:
        return 0.0
    dx, dy = xf[-1] - xf[0], yf[-1] - yf[0]
    if dx == 0 and dy == 0:
        return 0.0
    return float(np.arctan2(dx, dy))


def along_azimuth(x: np.ndarray, y: np.ndarray, az: float | None = None) -> np.ndarray:
    if az is None:
        az = azimuth_rad(x, y)
    x0 = x[np.isfinite(x)][0] if np.isfinite(x).any() else 0.0
    y0 = y[np.isfinite(y)][0] if np.isfinite(y).any() else 0.0
    return (x - x0) * np.sin(az) + (y - y0) * np.cos(az)


# =============================================================================
# 後処理(exp004/exp021 と同一)を plane / UK の双方に共通適用するヘルパ
# =============================================================================
def _finish(preds: list, knerr: list, forms_used: list, anchor: float,
            Xe, Ye, ax, ay, drift_cap: float, blend_l: float) -> dict:
    """各地層 p_f の加重平均 → drift cap → flat ブレンド → damp。中間量つき dict を返す。"""
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred_blend = (preds * wts[:, None]).sum(0)
    drift_raw = pred_blend - anchor
    drift_capped = np.clip(drift_raw, -drift_cap, drift_cap)
    pred_capped = anchor + drift_capped
    best_kn = float(knerr.min())
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred_final = wgt * pred_capped + (1.0 - wgt) * anchor
    return {
        "wts": {c: float(w) for c, w in zip(forms_used, wts)},
        "knerr": {c: float(e) for c, e in zip(forms_used, knerr)},
        "pred_blend": pred_blend, "drift_raw": drift_raw, "drift_capped": drift_capped,
        "pred_capped": pred_capped, "best_kn": best_kn, "damp": damp,
        "dist": dist, "wgt": wgt, "pred_final": pred_final,
    }


# =============================================================================
# 1坑井の予測(UK と plane を同一点で並行計算)— exp021.predict_well と一致
# =============================================================================
def predict_well_traced(df: pd.DataFrame, w: str, ref: pd.DataFrame, cloud: dict,
                        vgm: dict, k: int = K, blend_l: float = BLEND_L,
                        drift_cap: float = DRIFT_CAP, n_cap: int = N_CAP) -> dict:
    """対象坑井 1本の UK 予測と exp004 平面予測、全途中値を dict(trace)で返す。"""
    tr: dict = {"well": w, "k": k, "blend_l": float(blend_l),
                "drift_cap": float(drift_cap), "n_cap": int(n_cap)}

    kn = df.TVT_input.notna().values
    ev = ~kn
    tr["kn"], tr["ev"] = kn, ev
    if ev.sum() == 0 or kn.sum() == 0:
        tr["ok"] = False
        tr["reason"] = "評価ゾーンが無い、または既知ゾーンが無い"
        return tr

    MD = df.MD.values if "MD" in df.columns else np.arange(len(df), dtype=float)
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    TVTin = df.TVT_input.values
    tr.update(MD=MD, Xe=Xe, Ye=Ye, Ze=Ze, TVTin=TVTin)
    tr["TVT_true"] = df.TVT.values if "TVT" in df.columns and df.TVT.notna().any() else None

    aidx = int(np.where(kn)[0][-1])
    anchor = float(TVTin[aidx])
    ax, ay = float(Xe[aidx]), float(Ye[aidx])
    tr.update(aidx=aidx, anchor=anchor, ax=ax, ay=ay)
    tr["s"] = along_azimuth(Xe, Ye)

    # --- K 最近傍のオフセット井 ---
    tx, ty = float(df.X.median()), float(df.Y.median())
    tr["tx"], tr["ty"] = tx, ty
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(d)
    neighbors = list(oth.index.values[order[:k]])
    nbw = set(neighbors)
    tr["neighbors"] = neighbors
    tr["dist_table"] = (
        pd.DataFrame({"well": oth.index.values, "dist": d,
                      "mx": oth.mx.values, "my": oth.my.values})
        .sort_values("dist").reset_index(drop=True))

    # --- 近傍点群を抽出し、N_CAP で等間隔間引き(A/B 共通) ---
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    full_idx = np.where(mask)[0]
    sel = _cap_idx(full_idx, n_cap)
    nX, nY, nW = cloud["X"][sel], cloud["Y"][sel], cloud["W"][sel]
    tr.update(nX=nX, nY=nY, nW=nW)
    tr["nX_full"] = cloud["X"][full_idx]      # キャップ前の全点(③ で間引きを可視化)
    tr["nY_full"] = cloud["Y"][full_idx]
    tr["nW_full"] = cloud["W"][full_idx]
    tr["n_full_pts"] = int(len(full_idx))
    tr["n_cap_pts"] = int(len(sel))
    tr["cloud_forms"] = {c: cloud[c][sel] for c in FORMS}

    if len(nX) < MIN_NB_PTS:
        tr["ok"] = True
        tr["degenerate"] = True
        tr["reason"] = "近傍点数が不足 → 全行 flat(anchor)"
        tr["pred_final_uk"] = np.full(len(df), anchor)
        tr["pred_final_plane"] = np.full(len(df), anchor)
        return tr
    tr["degenerate"] = False

    # IDW 距離重み(exp004 平面が使う; キャップ後の点で計算)
    rr = np.hypot(nX - tx, nY - ty)
    pw = np.exp(-rr / (rr.std() + 1e-9))
    tr["pw"] = pw; tr["pw_r"] = rr

    # --- 各地層で plane(exp004) と UK(exp021) を同一点で計算 ---
    forms_used = []
    npts_d = {}
    # plane 側
    coefs, form_plane_d, base_plane_d, p_plane_d, knerr_plane = {}, {}, {}, {}, []
    # UK 側
    vgm_used = {}
    form_uk_d, base_uk_d, p_uk_d, knerr_uk = {}, {}, {}, []
    uk_trend_d, uk_resid_d, uk_beta_d, uk_lam_d, uk_center_d = {}, {}, {}, {}, {}

    for c in FORMS:
        fv = cloud[c][sel]
        m = np.isfinite(fv)
        npts_d[c] = int(m.sum())
        if m.sum() < MIN_NB_PTS:
            continue
        Xm, Ym, vm = nX[m], nY[m], fv[m]

        # ---- exp004: IDW 重み付き1次平面 ----
        A = np.c_[Xm, Ym, np.ones(m.sum())]
        sw = np.sqrt(pw[m])
        try:
            coef, *_ = np.linalg.lstsq(A * sw[:, None], vm * sw, rcond=None)
        except np.linalg.LinAlgError:
            continue
        form_plane = coef[0] * Xe + coef[1] * Ye + coef[2]
        base_pl = -Ze + form_plane
        p_pl = anchor + base_pl - base_pl[aidx]

        # ---- exp021: Universal Kriging(+ トレンド/残差分解, 重み) ----
        pred_uk, lam, beta, trend0, resid0, center = krige_uk_full(
            Xm, Ym, vm, Xe, Ye, vgm[c])
        form_uk = pred_uk
        base_uk = -Ze + form_uk
        p_uk = anchor + base_uk - base_uk[aidx]

        forms_used.append(c)
        coefs[c] = coef
        form_plane_d[c] = form_plane; base_plane_d[c] = base_pl; p_plane_d[c] = p_pl
        knerr_plane.append(rmse(p_pl[kn], TVTin[kn]))

        vgm_used[c] = vgm[c]
        form_uk_d[c] = form_uk; base_uk_d[c] = base_uk; p_uk_d[c] = p_uk
        knerr_uk.append(rmse(p_uk[kn], TVTin[kn]))
        uk_trend_d[c] = trend0; uk_resid_d[c] = resid0
        uk_beta_d[c] = beta; uk_lam_d[c] = lam.astype(np.float32); uk_center_d[c] = center

    tr["npts"] = npts_d
    tr["forms_used"] = forms_used

    if not forms_used:
        tr["ok"] = True
        tr["degenerate"] = True
        tr["reason"] = "全地層で点数不足 → 全行 flat(anchor)"
        tr["pred_final_uk"] = np.full(len(df), anchor)
        tr["pred_final_plane"] = np.full(len(df), anchor)
        return tr

    # plane 側まとめ
    tr["coefs"] = coefs
    tr["form_plane"] = form_plane_d
    tr["base_plane"] = base_plane_d
    tr["pred_per_form_plane"] = p_plane_d
    # UK 側まとめ
    tr["vgm_used"] = vgm_used
    tr["form_uk"] = form_uk_d
    tr["base_uk"] = base_uk_d
    tr["pred_per_form_uk"] = p_uk_d
    tr["uk_trend"] = uk_trend_d
    tr["uk_resid"] = uk_resid_d
    tr["uk_beta"] = uk_beta_d
    tr["uk_lam"] = uk_lam_d
    tr["uk_center"] = uk_center_d

    # 後処理を plane / UK それぞれ独立に通す(機構は同一・knerr が違うだけ)
    fin_pl = _finish([p_plane_d[c] for c in forms_used], knerr_plane, forms_used,
                     anchor, Xe, Ye, ax, ay, drift_cap, blend_l)
    fin_uk = _finish([p_uk_d[c] for c in forms_used], knerr_uk, forms_used,
                     anchor, Xe, Ye, ax, ay, drift_cap, blend_l)
    for key, val in fin_pl.items():
        tr[f"{key}_plane"] = val
    for key, val in fin_uk.items():
        tr[f"{key}_uk"] = val

    tr["ok"] = True

    # スコア(train で TVT 真値があれば評価ゾーンの RMSE)
    if tr["TVT_true"] is not None:
        true = tr["TVT_true"]
        m = ev & np.isfinite(true)
        if m.any():
            tr["rmse_uk"] = rmse(fin_uk["pred_final"][m], true[m])
            tr["rmse_plane"] = rmse(fin_pl["pred_final"][m], true[m])
            tr["rmse_flat"] = rmse(np.full(int(m.sum()), anchor), true[m])
    return tr


# =============================================================================
# スモークテスト: exp021.predict_well と pred_final_uk が一致するか
# =============================================================================
if __name__ == "__main__":
    import sys
    well = sys.argv[1] if len(sys.argv) > 1 else "0a57a29c"
    print(f"[smoke] well={well} : reference 構築中(初回は数十秒)…")
    ref, cloud = load_reference(use_cache=True,
                                progress=lambda p, m: print(f"  {m}", end="\r"))
    print()
    vgm, meta = load_variograms()
    print(f"[smoke] vgm: " + ", ".join(
        f"{c}({vgm[c]['model']} c0={vgm[c]['c0']:.0f} a={vgm[c]['a']:.0f})" for c in FORMS))
    f = INPUT / "train" / f"{well}__horizontal_well.csv"
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    tr = predict_well_traced(df, well, ref, cloud, vgm)
    print(f"[smoke] ok={tr['ok']}  neighbors={tr.get('neighbors')}")
    print(f"[smoke] anchor={tr['anchor']:.2f}  forms_used={tr.get('forms_used')}")
    print(f"[smoke] n_full={tr.get('n_full_pts')} -> n_cap={tr.get('n_cap_pts')}")
    print(f"[smoke] knerr_uk   ={ {k: round(v,3) for k,v in tr.get('knerr_uk',{}).items()} }")
    print(f"[smoke] knerr_plane={ {k: round(v,3) for k,v in tr.get('knerr_plane',{}).items()} }")
    if "rmse_uk" in tr:
        print(f"[smoke] eval RMSE  UK={tr['rmse_uk']:.4f}  "
              f"plane={tr['rmse_plane']:.4f}  flat={tr['rmse_flat']:.4f}")

    # 1) トレンド+残差 == UK の厳密分解チェック
    dmax = 0.0
    for c in tr["forms_used"]:
        recon = tr["uk_trend"][c] + tr["uk_resid"][c]
        dmax = max(dmax, float(np.max(np.abs(recon - tr["form_uk"][c]))))
    print(f"[smoke] max|trend+resid - UK_form_f| = {dmax:.3e}  "
          f"({'OK' if dmax < 1e-4 else 'MISMATCH'})")

    # 2) exp021 オリジナル実装と pred_final 照合
    sys.path.insert(0, str(EXP021))
    try:
        import exp021_offset_uk as exp021  # noqa: E402
        files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
        ref2, cloud2, clouds2 = exp021.build_reference(files)
        vgm2 = exp021.fit_global_variograms(ref2, clouds2, verbose=False)
        out = exp021.predict_well(df, well, ref2, cloud2, vgm2)
        if out is not None:
            pred_ref = out[0]
            diff = float(np.max(np.abs(pred_ref - tr["pred_final_uk"])))
            print(f"[smoke] max|pred_final_uk - exp021.predict_well| = {diff:.6e}  "
                  f"({'OK 一致' if diff < 1e-6 else 'MISMATCH'})")
    except Exception as e:
        print(f"[smoke] exp021 照合スキップ: {e}")
