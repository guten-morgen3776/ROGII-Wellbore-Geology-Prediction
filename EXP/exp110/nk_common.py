"""
exp110 Neural Kriging — 共通基盤 (nk_common)

- 環境/パス解決 (local / Kaggle) と torch device 選択 (MPS優先・CPUフォールバック)
- 定数 (exp029 と同一)
- exp029 から **verbatim 流用** する関数:
    build_reference  … offset reference / point-cloud 構築
    vgm_exp/vgm_sph  … バリオグラムモデル
    krige_uk, _cap_idx, load_partA_vgm … UK-on-5fold 公平ベースライン用
- 物理機構の後段 (anchor/knerr加重/drift cap/damp/flat blend) を NK と UK で
  **同一**にするための共有ヘルパ combine_and_blend / physics_tail。

実装計画書: EXP/exp110/neural_kriging_impl_plan.md
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# 環境/パス
# =============================================================================
IS_KAGGLE = Path("/kaggle").exists()
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()

if IS_KAGGLE:
    INPUT = Path("/kaggle/input/rogii-wellbore-geology-prediction")
    OUTPUT_DIR = Path("/kaggle/working")
else:
    ROOT = HERE.parents[1]                 # EXP/exp110/ -> プロジェクトルート
    INPUT = ROOT / "input"
    OUTPUT_DIR = ROOT

ARTIFACTS = HERE / "artifacts"
PARTA_JSON = HERE.parents[0] / "exp029" / "partA_variogram.json"  # 参照のみ (sanity)

# =============================================================================
# 定数 (exp029 と同一)
# =============================================================================
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
STEP = 25            # 点群ダウンサンプル間隔(行)
N_CAP = 200          # UK ベースラインのクリギング点群上限
K_WELLS = 4          # UK の最近傍“井”数 (NK の K_feat=最近傍“点”数 とは別物)
BLEND_L = 40000.0    # flat へ戻すブレンド長(ft)
DRIFT_CAP = 100.0    # アンカーからの |予測ドリフト| 上限(ft)
MIN_NB_PTS = 10      # 1地層の推定に必要な最小点数
RIDGE = 1e-6
VGM_BINS = np.array([0, 50, 100, 150, 200, 300, 400, 500, 600, 800,
                     1000, 1250, 1500, 2000, 2500, 3000, 4000], float)
FLAT_POOLED_CHECKSUM = 15.9099   # 全773 flat persistence pooled RMSE (集計の正しさ検算)


def rmse(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def get_device(prefer="mps"):
    """MPS優先・CPUフォールバック (CLAUDE.md)。torch 未導入なら 'cpu' 文字列のみ返す。"""
    try:
        import torch
    except Exception:
        return "cpu"
    if prefer == "mps" and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def train_files(limit=None):
    fs = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    return fs[:limit] if limit else fs


def test_files():
    return sorted(glob.glob(str(INPUT / "test" / "*__horizontal_well.csv")))


def well_id(path):
    return os.path.basename(path).split("__")[0]


# =============================================================================
# offset reference / point-cloud (exp029 build_reference を verbatim 流用)
# =============================================================================
def build_reference(files):
    recs = []
    cX, cY, cW = [], [], []
    cF = {c: [] for c in FORMS}
    clouds = {}
    for f in files:
        w = well_id(f)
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
        cloud[c] = np.concatenate(cF[c]).astype(float)
    return ref, cloud, clouds


# =============================================================================
# バリオグラム (exp029 verbatim) — UK-on-5fold ベースライン + γ再fit で共用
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
    """Universal Kriging (1次トレンド f=[1,X,Y])。exp029 verbatim。中心化必須。"""
    from scipy.linalg import lu_factor, lu_solve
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


def _cap_idx(idx_arr):
    n = len(idx_arr)
    if n <= N_CAP:
        return idx_arr
    return idx_arr[::int(np.ceil(n / N_CAP))]


def load_partA_vgm():
    """exp029 partA_variogram.json の resid_fit を {form:{model,c0,c,a}} で返す (UKベースライン用・参照)。"""
    d = json.loads(Path(PARTA_JSON).read_text())
    return {c: d["forms"][c]["resid_fit"] for c in FORMS}


# =============================================================================
# 物理機構の後段 (NK と UK で完全に同一の機構を共有)
#   入力: 各地層の anchored 予測 p_c (= anchor + base - base[aidx]) と knerr。
#   exp029 predict_well 末尾 (L321-332) と 1:1 対応。
# =============================================================================
def combine_and_blend(Xe, Ye, kn, TVTin, preds, knerr, blend_l=BLEND_L):
    """preds: list of (len(df),) anchored 予測 / knerr: list of float。
    戻り: (pred_full, anchor)。preds 空なら flat。"""
    aidx = np.where(kn)[0][-1]
    anchor = float(TVTin[aidx])
    ax, ay = Xe[aidx], Ye[aidx]
    if not preds:
        return np.full(len(Xe), anchor), anchor
    preds = np.asarray(preds)
    knerr = np.asarray(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP)
    pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor


def anchored_pred(form_all, Ze, kn, TVTin):
    """1地層の form_all から anchored 予測 p と knerr を作る (exp029 L314-317 相当)。"""
    aidx = np.where(kn)[0][-1]
    base = -Ze + form_all
    p = TVTin[aidx] + base - base[aidx]
    knerr = rmse(p[kn], TVTin[kn])
    return p, knerr
