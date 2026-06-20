"""exp092 — CNN-SDF の「型井GR × 水平GR 2D相関パネル」を周波数帯ごとに分解する土台。

exp042/cnn_sdf_core.py のデータ前処理(resample / crop / panel 構築)を torch/cv2 抜きで
再現し、加えて「ネイティブ解像度の1D GR」も返すことで、帯域分解を
  (a) CNN-SDF が実際に見るグリッド(型井0.5ft × 水平16ft)上、
  (b) 高解像度グリッド(型井0.5ft × 水平 任意ft)上、
の両方で実施できるようにする。

帯域分解は exp091/_match.bandpass と同じ「波長(ft)で帯域通過」方式。fs は軸ごとに異なる
(型井 0.5ft → fs=2.0 cyc/ft, 水平 step ft → fs=1/step cyc/ft)ので軸別に渡す。
"""
import os
import glob
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, butter, sosfiltfilt, detrend

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA_DIR = os.path.join(REPO, "input")
META_CSV = os.path.join(REPO, "pub_nb", "cnn-sdf-example", "meta_df.typewell.csv")
META_DF = pd.read_csv(META_CSV)

# --- CNN-SDF(exp042)のクロップ寸法 ---
H_GR_FILTER = 50
NN_SCALE = 4
T_H, T_F = 128, 128            # 型井 history/future(0.5ft刻み)→ T=256 行
H_H, H_F = 16 * NN_SCALE, 768 - 16 * NN_SCALE  # 水平 history/future → H=768 列

# --- 帯域定義(波長 ft)。exp091 BANDS を踏襲し短波長側を少し増やした ---
#   (name, lo_wl=長波長カット=高域通過, hi_wl=短波長カット=低域通過)
BANDS = [
    ("broadband", None, None),
    ("LP>32",     None, 32),   # 長波長(大局トレンド)
    ("BP16-32",   32,   16),
    ("BP8-16",    16,   8),
    ("BP4-8",     8,    4),
    ("HP<8",      8,    None),  # 短波長(細かい刻み)
]


def bandpass(x, lo_wl=None, hi_wl=None, fs=2.0):
    """波長(ft)で帯域通過。lo_wl=長波長側カット(高域通過), hi_wl=短波長側カット(低域通過)。
    NaN は線形補間してから処理し端へ戻す。broadband(両None)は detrend のみ返す。"""
    v = np.asarray(x, float).copy()
    nan = np.isnan(v)
    if nan.all():
        return v
    idx = np.arange(len(v))
    if nan.any():
        v[nan] = np.interp(idx[nan], idx[~nan], v[~nan])
    v = detrend(v)
    nyq = fs / 2.0
    lo = (1.0 / lo_wl) if lo_wl else None
    hi = (1.0 / hi_wl) if hi_wl else None
    # Nyquist を超える指定はクリップ(可視化を壊さない)
    if hi is not None and hi >= nyq:
        hi = 0.99 * nyq
    if lo is not None and lo >= nyq:
        lo = 0.95 * nyq
    if lo and hi:
        if lo >= hi:
            return np.full_like(v, np.nan)
        sos = butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    elif lo:
        sos = butter(4, lo, btype="high", fs=fs, output="sos")
    elif hi:
        sos = butter(4, hi, btype="low", fs=fs, output="sos")
    else:
        return v  # broadband = detrend のみ
    y = sosfiltfilt(sos, v)
    y[nan] = np.nan
    return y


def _resample_typewell(t, step, target_step=0.5):
    t_tvt = t["TVT"].values.astype(float)
    t_gr = t["GR"].values.astype(float)
    ratio = step / target_step
    if not np.isclose(ratio, 1.0):
        if ratio < 1.0:
            g = int(round(1 / ratio))
            pad = (-len(t_tvt)) % g
            if pad:
                t_tvt = np.pad(t_tvt, (0, pad), mode="edge")
                t_gr = np.pad(t_gr, (0, pad), mode="edge")
            t_tvt = t_tvt.reshape(-1, g).mean(1)
            t_gr = t_gr.reshape(-1, g).mean(1)
        else:
            up = int(round(ratio))
            old = np.arange(len(t))
            new = np.linspace(0, len(t) - 1, (len(t) - 1) * up + 1)
            t_tvt = np.interp(new, old, t_tvt)
            t_gr = np.interp(new, old, t_gr)
    return t_tvt, t_gr


def _resample_horizontal(h, target_step):
    """PS で前後に分け、target_step 点ずつ平均ダウンサンプル(exp042 移植)。
    target_step=1 なら平滑のみ(ダウンサンプルなし)で 1ft 解像度を保つ。"""
    h_gr_filled = h["GR"].interpolate().bfill().ffill().values
    h_gr_smooth = savgol_filter(h_gr_filled, H_GR_FILTER, 2)
    h = h.copy()
    h["GR_smooth"] = h_gr_smooth
    h_ps = int(np.flatnonzero(h["TVT_input"].notna().values)[-1])
    col = ["TVT", "GR_smooth"]
    before = h[col].iloc[:h_ps + 1].values
    after = h[col].iloc[h_ps + 1:].values
    if target_step > 1:
        for arr_name in ("before", "after"):
            arr = before if arr_name == "before" else after
            pad = (-len(arr)) % target_step
            if pad < target_step // 2:
                if arr_name == "before":
                    before = np.pad(arr, ((pad, 0), (0, 0)), mode="edge")
                else:
                    after = np.pad(arr, ((0, pad), (0, 0)), mode="edge")
            else:
                cut = target_step - pad
                if arr_name == "before":
                    before = arr[cut:]
                else:
                    after = arr[:-cut] if cut else arr
        before = before.reshape(len(before) // target_step, target_step, -1).mean(1)
        after = after.reshape(len(after) // target_step, target_step, -1).mean(1)
    return before[:, 0], after[:, 0], before[:, 1], after[:, 1]


def _crop_pad(n, center, history, future):
    raw0, raw1 = center - history, center + future
    i0, i1 = max(raw0, 0), min(raw1, n)
    return i0, i1, max(0, -raw0), max(0, raw1 - n)


def build_panel(sample_id, h_step=64, n_h_cols=None):
    """CNN-SDF パネルを構築。
    h_step: 水平ダウンサンプルの元ステップ(NN_SCALE で割られる)。64→16ft 列。
    n_h_cols: future 側の列数上限(None=H_F=704)。可視化用に PS 近傍へ絞れる。
    戻り: dict(型井/水平 GR・TVT, matched トラジェクトリ, 解像度メタ)。"""
    meta = META_DF[META_DF["sample_id"] == sample_id].iloc[0]
    H_S = h_step // NN_SCALE                       # 水平 1 列あたりの元 ft
    t = pd.read_csv(os.path.join(DATA_DIR, "train", f"{sample_id}__typewell.csv"))
    t_tvt, t_gr = _resample_typewell(t, step=meta["t_step"], target_step=0.5)
    h = pd.read_csv(os.path.join(DATA_DIR, "train", f"{sample_id}__horizontal_well.csv"))
    h_tvt0, h_tvt1, h_gr0, h_gr1 = _resample_horizontal(h, target_step=H_S)

    # 型井 crop: PS 時点 TVT に最も近い型井深度を中心に ±(T_H,T_F)
    last_tvt = h_tvt0[-1]
    last_idx = int(np.abs(t_tvt - last_tvt).argmin())
    j0, j1, pl, pr = _crop_pad(len(t_tvt), last_idx + 1, T_H, T_F)
    t_seg_tvt = np.pad(t_tvt[j0:j1], (pl, pr), constant_values=np.nan)
    t_seg_gr = np.pad(t_gr[j0:j1], (pl, pr), constant_values=np.nan)
    t_seg_mask = np.pad(np.ones(j1 - j0), (pl, pr))

    # 水平 crop: PS 手前 H_H 列 + PS 先 future 列
    hf = H_F if n_h_cols is None else min(n_h_cols, H_F)
    j0, j1, pl, pr = _crop_pad(len(h_tvt0), len(h_tvt0), H_H, 0)
    h0_tvt = np.pad(h_tvt0[j0:j1], (pl, pr), constant_values=np.nan)
    h0_gr = np.pad(h_gr0[j0:j1], (pl, pr), constant_values=np.nan)
    h0_mask = np.pad(np.ones(j1 - j0), (pl, pr))
    j0, j1, pl, pr = _crop_pad(len(h_tvt1), 0, 0, hf)
    h1_tvt = np.pad(h_tvt1[j0:j1], (pl, pr), constant_values=np.nan)
    h1_gr = np.pad(h_gr1[j0:j1], (pl, pr), constant_values=np.nan)
    h1_mask = np.pad(np.ones(j1 - j0), (pl, pr))

    h_seg_tvt = np.concatenate([h0_tvt, h1_tvt])
    h_seg_gr = np.concatenate([h0_gr, h1_gr])
    h_seg_mask = np.concatenate([h0_mask, h1_mask])
    ps_col = len(h0_tvt)  # PS 直後の列インデックス(history と future の境界)

    # 正解トラジェクトリ: 各水平列 j で TVT 最近接の型井行 i
    valid_t = np.isfinite(t_seg_tvt)
    matched = np.full(len(h_seg_tvt), -1)
    matched_mask = np.zeros(len(h_seg_tvt))
    tvt_t = np.where(valid_t, t_seg_tvt, np.inf)
    for jc in range(len(h_seg_tvt)):
        if not (np.isfinite(h_seg_tvt[jc]) and h_seg_mask[jc] > 0):
            continue
        d = np.abs(tvt_t - h_seg_tvt[jc])
        i = int(d.argmin())
        matched[jc] = i
        matched_mask[jc] = 1.0 if d[i] < 1.0 else 0.0

    return {
        "id": sample_id,
        "t_gr": t_seg_gr, "t_tvt": t_seg_tvt, "t_mask": t_seg_mask,
        "h_gr": h_seg_gr, "h_tvt": h_seg_tvt, "h_mask": h_seg_mask,
        "matched": matched, "matched_mask": matched_mask,
        "ps_col": ps_col, "t_step_ft": 0.5, "h_step_ft": float(H_S),
        "T": len(t_seg_gr), "H": len(h_seg_gr),
    }


def diff_panel(t_gr, h_gr, scale=40.0):
    """GR 差ヒートマップ (h[None,:]-t[:,None])/scale — CNN-SDF の元パネル。"""
    return (h_gr[None, :] - t_gr[:, None]) / scale


def covar_panel(t_gr, h_gr):
    """共変動(マッチ)ヒートマップ: z 標準化した GR の外積 z_t[i]*z_h[j]。
    正の尾根 = 両曲線が同符号に振れる = 対応候補。NaN は 0。"""
    def z(v):
        v = v.copy()
        m = np.isfinite(v)
        if m.sum() < 2:
            return np.zeros_like(v)
        mu, sd = np.nanmean(v), np.nanstd(v)
        v = (v - mu) / (sd + 1e-9)
        v[~m] = 0.0
        return v
    zt, zh = z(t_gr), z(h_gr)
    return zt[:, None] * zh[None, :]


def band_decompose(panel_dict, bands=BANDS):
    """型井(0.5ft, fs=2.0)・水平(h_step_ft, fs=1/step)を各帯域に分解し、
    帯域別の diff/covar パネルを返す。戻り: {band_name: {t_b, h_b, diff, covar}}。"""
    t_gr, h_gr = panel_dict["t_gr"], panel_dict["h_gr"]
    fs_t = 1.0 / panel_dict["t_step_ft"]
    fs_h = 1.0 / panel_dict["h_step_ft"]
    out = {}
    for name, lo, hi in bands:
        t_b = bandpass(t_gr, lo, hi, fs=fs_t)
        h_b = bandpass(h_gr, lo, hi, fs=fs_h)
        out[name] = {
            "t_b": t_b, "h_b": h_b,
            "diff": diff_panel(t_b, h_b),
            "covar": covar_panel(t_b, h_b),
        }
    return out
