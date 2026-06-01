"""
viz_offset / offset_engine.py — exp004 の「オフセット井 空間構造」予測を *忠実に再現* し、
各ステップの中間生成物(trace)を露出させる教育用エンジン。

復元する式
----------
    TVT = -Z + form_f(X,Y) + b_f
          └既知┘   └近傍オフセット井の地層トップに当てた距離重み付き1次平面┘   └PSでアンカー(既知ゾーン校正)┘

  - `-Z`        : 評価ゾーンでも既知(TVD を符号反転)。
  - `form_f(X,Y)`: 地層 f の構造トップ深度。近傍 K 坑井の (X,Y,地層深度) 点群へ
                   距離重み付き1次平面 `depth ≈ aX+bY+c` を当てて復元する。
  - `b_f`       : 坑井内ほぼ定数のバイアス。PS点(最後の既知 TVT_input)を
                  アンカーにして消す(= flat persistence と連続にする)。

`predict_well_traced()` は exp004.predict_well と **同じ計算** をしつつ、近傍探索 →
点群抽出 → 平面フィット → 軌跡への復元 → 地層統合 → 後処理(cap/blend/damp)の
途中値をすべて dict で返す。app.py はこの dict を1ステップずつ描画する。

ロジック・定数は EXP/exp004/exp004_offset_spatial.py と一致させてあるため、
最終予測 `pred_final` は exp004.predict_well と一致する(__main__ のスモークテスト参照)。
"""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# パス(viz/viz_offset/ -> プロジェクトルート)
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "input"
CACHE = Path(__file__).resolve().parent / ".cache"
CACHE.mkdir(parents=True, exist_ok=True)

# 6 主要地層トップ列(浅い→深い順, 水平坑井 train のみが持つ)
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

# 地層カラー(viz/wellbore_data.py と統一)
FORM_COLORS = {
    "ANCC": "#e6194b", "ASTNU": "#f58231", "ASTNL": "#911eb4",
    "EGFDU": "#3cb44b", "EGFDL": "#46f0f0", "BUDA": "#f032e6",
}

# -----------------------------------------------------------------------------
# ハイパーパラメータ(exp004 採用値。K と L は分離スイープ済み, README 参照)
# -----------------------------------------------------------------------------
K = 3              # 近傍オフセット井の数(pooled RMSE 最小; K≤2 は平面退化)
BLEND_L = 40000.0  # 長距離外挿で flat へ戻すブレンド長(ft; ≳16000 で plateau)
STEP = 25          # 各坑井の点群ダウンサンプル間隔(行)
DRIFT_CAP = 100.0  # アンカーからの |予測ドリフト| 上限(ft, 安全弁)
MIN_NB_PTS = 10    # 1地層の平面フィットに必要な最小点数


def rmse(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# =============================================================================
# オフセット reference(train 坑井のみから構築)
# =============================================================================
def build_reference(files, step: int = STEP, progress: Callable[[float, str], None] | None = None):
    """各坑井の median (X,Y) + 6地層トップ中央値(ref)と、
    step 行ごとにダウンサンプルした地層トップ点群(cloud)を返す。exp004 と同一。"""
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
        cX.append(ds.X.values)
        cY.append(ds.Y.values)
        cW.append(np.array([w] * m))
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
    """train 全坑井から reference を構築(or キャッシュ読み込み)。

    返り値: (ref, cloud)
      ref   : index=well, cols = mx, my, ANCC..BUDA(各坑井の中央値)
      cloud : dict {X, Y, W, ANCC..BUDA}(全坑井の間引き点群を連結)
    """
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


# =============================================================================
# 幾何ヘルパ(可視化の断面横軸 s 用)
# =============================================================================
def azimuth_rad(x: np.ndarray, y: np.ndarray) -> float:
    """heel→toe の水平変位から方位 [rad](北基準・東正)。"""
    xf, yf = x[np.isfinite(x)], y[np.isfinite(y)]
    if xf.size < 2:
        return 0.0
    dx, dy = xf[-1] - xf[0], yf[-1] - yf[0]
    if dx == 0 and dy == 0:
        return 0.0
    return float(np.arctan2(dx, dy))


def along_azimuth(x: np.ndarray, y: np.ndarray, az: float | None = None) -> np.ndarray:
    """(X,Y) を方位ベクトルへ射影した沿軸水平距離 s [ft]。始点を 0 とする。"""
    if az is None:
        az = azimuth_rad(x, y)
    x0 = x[np.isfinite(x)][0] if np.isfinite(x).any() else 0.0
    y0 = y[np.isfinite(y)][0] if np.isfinite(y).any() else 0.0
    return (x - x0) * np.sin(az) + (y - y0) * np.cos(az)


# =============================================================================
# 1坑井の予測(中間生成物つき)— exp004.predict_well と同一ロジック
# =============================================================================
def predict_well_traced(df: pd.DataFrame, w: str, ref: pd.DataFrame, cloud: dict,
                        k: int = K, blend_l: float = BLEND_L,
                        drift_cap: float = DRIFT_CAP) -> dict:
    """対象坑井 1本の予測と全途中値を dict(trace)で返す。

    df は X,Y,Z,TVT_input(可能なら TVT)を持つフレーム(並べ替え禁止)。
    返る dict の 'ok' が False の場合は予測不能(理由は 'reason')。
    """
    tr: dict = {"well": w, "k": k, "blend_l": float(blend_l), "drift_cap": float(drift_cap)}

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

    # PS アンカー = 最後の既知 TVT_input
    aidx = int(np.where(kn)[0][-1])
    anchor = float(TVTin[aidx])
    ax, ay = float(Xe[aidx]), float(Ye[aidx])
    tr.update(aidx=aidx, anchor=anchor, ax=ax, ay=ay)
    tr["s"] = along_azimuth(Xe, Ye)  # 断面横軸(可視化用)

    # --- K 最近傍のオフセット井(self は ref index から除外) ---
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
        .sort_values("dist").reset_index(drop=True)
    )

    # 近傍井に属する点群を抽出
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    nX, nY, nW = cloud["X"][mask], cloud["Y"][mask], cloud["W"][mask]
    tr.update(nX=nX, nY=nY, nW=nW)
    tr["cloud_forms"] = {c: cloud[c][mask] for c in FORMS}

    if len(nX) < MIN_NB_PTS:
        tr["ok"] = True
        tr["degenerate"] = True
        tr["reason"] = "近傍点数が不足 → 全行 flat(anchor)"
        tr["pred_final"] = np.full(len(df), anchor)
        return tr
    tr["degenerate"] = False

    # 距離重み: 対象坑井の足跡(tx,ty)に近い点ほど重視
    rr = np.hypot(nX - tx, nY - ty)
    pw = np.exp(-rr / (rr.std() + 1e-9))
    tr["pw"] = pw
    tr["pw_r"] = rr

    # --- 各地層で距離重み付き1次平面 depth ≈ aX+bY+c を WLS フィット ---
    preds, knerr, forms_used = [], [], []
    coefs, form_all_d, base_d, p_d = {}, {}, {}, {}
    npts_d = {}
    for c in FORMS:
        fv = cloud[c][mask]
        m = np.isfinite(fv)
        npts_d[c] = int(m.sum())
        if m.sum() < MIN_NB_PTS:
            continue
        A = np.c_[nX[m], nY[m], np.ones(m.sum())]
        sw = np.sqrt(pw[m])
        try:
            coef, *_ = np.linalg.lstsq(A * sw[:, None], fv[m] * sw, rcond=None)
        except np.linalg.LinAlgError:
            continue
        form_all = coef[0] * Xe + coef[1] * Ye + coef[2]   # form_f(X,Y) を軌跡上で評価
        base = -Ze + form_all                              # -Z + form_f
        p = anchor + base - base[aidx]                     # PS でアンカー(b_f を消す)
        preds.append(p)
        knerr.append(rmse(p[kn], TVTin[kn]))               # 既知ゾーンの形状フィット品質
        forms_used.append(c)
        coefs[c] = coef
        form_all_d[c] = form_all
        base_d[c] = base
        p_d[c] = p
    tr["npts"] = npts_d
    tr["forms_used"] = forms_used
    tr["coefs"] = coefs
    tr["form_all"] = form_all_d
    tr["base"] = base_d
    tr["pred_per_form"] = p_d

    if not preds:
        tr["ok"] = True
        tr["degenerate"] = True
        tr["reason"] = "全地層で点数不足 → 全行 flat(anchor)"
        tr["pred_final"] = np.full(len(df), anchor)
        return tr

    preds = np.array(preds)
    knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0)                              # 既知フィットが良い地層を重視
    wts /= wts.sum()
    tr["knerr"] = {c: float(e) for c, e in zip(forms_used, knerr)}
    tr["wts"] = {c: float(wt) for c, wt in zip(forms_used, wts)}

    pred = (preds * wts[:, None]).sum(0)                   # 6地層の加重平均
    tr["pred_blend"] = pred.copy()                         # cap 前(加重平均そのもの)

    # 後処理①: アンカーからの予測ドリフトを cap
    drift_raw = pred - anchor
    drift = np.clip(drift_raw, -drift_cap, drift_cap)
    pred_capped = anchor + drift
    tr["drift_raw"] = drift_raw
    tr["drift_capped"] = drift
    tr["pred_capped"] = pred_capped

    # 後処理②: 外挿距離で flat へブレンド + 既知フィット悪→damp
    best_kn = float(knerr.min())
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)                      # PS からの水平外挿距離
    wgt = damp * np.exp(-dist / blend_l)
    pred_final = wgt * pred_capped + (1.0 - wgt) * anchor
    tr.update(best_kn=best_kn, damp=damp, dist=dist, wgt=wgt)
    tr["pred_final"] = pred_final

    tr["ok"] = True

    # スコア(train で TVT 真値があれば評価ゾーンの RMSE を計算)
    if tr["TVT_true"] is not None:
        true = tr["TVT_true"]
        m = ev & np.isfinite(true)
        if m.any():
            tr["rmse_spatial"] = rmse(pred_final[m], true[m])
            tr["rmse_flat"] = rmse(np.full(m.sum(), anchor), true[m])
    return tr


# =============================================================================
# スモークテスト: exp004.predict_well と pred_final が一致するか
# =============================================================================
if __name__ == "__main__":
    import sys
    well = sys.argv[1] if len(sys.argv) > 1 else "0a57a29c"
    print(f"[smoke] well={well} : reference 構築中(初回は数十秒)…")
    ref, cloud = load_reference(use_cache=True,
                                progress=lambda p, m: print(f"  {m}", end="\r"))
    print()
    f = INPUT / "train" / f"{well}__horizontal_well.csv"
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    tr = predict_well_traced(df, well, ref, cloud)
    print(f"[smoke] ok={tr['ok']}  neighbors={tr.get('neighbors')}")
    print(f"[smoke] anchor={tr['anchor']:.2f}  forms_used={tr.get('forms_used')}")
    print(f"[smoke] knerr={ {k: round(v, 3) for k, v in tr.get('knerr', {}).items()} }")
    print(f"[smoke] wts  ={ {k: round(v, 3) for k, v in tr.get('wts', {}).items()} }")
    if "rmse_spatial" in tr:
        print(f"[smoke] eval RMSE  spatial={tr['rmse_spatial']:.4f}  flat={tr['rmse_flat']:.4f}")

    # exp004 のオリジナル実装と照合
    sys.path.insert(0, str(ROOT / "EXP" / "exp004"))
    try:
        import exp004_offset_spatial as exp004  # noqa: E402
        ref2, cloud2 = exp004.build_reference(
            sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv"))))
        out = exp004.predict_well(df, well, ref2, cloud2)
        if out is not None:
            pred_ref = out[0]
            diff = float(np.max(np.abs(pred_ref - tr["pred_final"])))
            print(f"[smoke] max|pred_final - exp004.predict_well| = {diff:.6e}  "
                  f"({'OK 一致' if diff < 1e-6 else 'MISMATCH'})")
    except Exception as e:
        print(f"[smoke] exp004 照合スキップ: {e}")
