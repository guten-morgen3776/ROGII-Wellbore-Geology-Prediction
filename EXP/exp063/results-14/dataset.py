
# dataset.py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d   # exp061: smoothing for dGR / chain-rule
import cv2
from pathlib import Path
from config import Config

def resample_typewell_by_step(t, target_step=0.5, is_train=False):
    # exp045: exp044's train-only GR-noise augmentation removed (effectiveness not shown).
    # is_train kept in the signature for call-site compatibility but no longer alters GR.
    t_tvt = t["TVT"].values.astype(np.float64)
    t_gr  = t["GR"].values.astype(np.float64)

    gr_s = pd.Series(t_gr)
    gr_roll10 = gr_s.rolling(10, center=True, min_periods=1).mean().values
    gr_roll50 = gr_s.rolling(50, center=True, min_periods=1).mean().values
    dgr = np.gradient(t_gr, t_tvt, edge_order=1)
    dgr = np.nan_to_num(dgr, 0.0)

    t_feat = np.stack([t_gr, gr_roll10, gr_roll50, dgr], axis=1)

    diffs = np.abs(np.diff(t_tvt))
    diffs = diffs[diffs > 0]
    step = np.median(diffs) if len(diffs) > 0 else 0.5
    ratio = step / target_step

    if np.isclose(ratio, 1.0):
        pass
    elif ratio < 1.0:
        group_size = int(round(1 / ratio))
        n = len(t_tvt)
        pad_len = (-n) % group_size
        if pad_len > 0:
            t_tvt = np.pad(t_tvt, (0, pad_len), mode="edge")
            t_feat = np.pad(t_feat, ((0, pad_len), (0, 0)), mode="edge")
        t_tvt = t_tvt.reshape(-1, group_size).mean(axis=1)
        t_feat = t_feat.reshape(-1, group_size, t_feat.shape[1]).mean(axis=1)
    else:
        up_factor = int(round(ratio))
        old_idx = np.arange(len(t_tvt))
        new_idx = np.linspace(0, len(t_tvt) - 1, (len(t_tvt) - 1) * up_factor + 1)
        new_tvt = np.interp(new_idx, old_idx, t_tvt)
        new_feat = np.stack([np.interp(new_idx, old_idx, t_feat[:, k]) for k in range(t_feat.shape[1])], axis=1)
        t_tvt = new_tvt
        t_feat = new_feat

    return t_tvt, t_feat


def resample_horizontal_by_step(h, target_step=32, offset=0, is_train=False):
    h = h.copy()
    
    h_gr_raw = h["GR"].astype(float).interpolate().bfill().ffill().fillna(85.0).values
    # exp045: exp044's train-only horizontal GR-noise augmentation removed (effectiveness not shown).
    if len(h_gr_raw) > Config.H_GR_FILTER:
        h_gr_smooth = savgol_filter(h_gr_raw, Config.H_GR_FILTER, 2)
    else:
        h_gr_smooth = h_gr_raw.copy()
    
    gr_s = pd.Series(h_gr_smooth)
    gr_roll10 = gr_s.rolling(10, center=True, min_periods=1).mean().values
    gr_roll50 = gr_s.rolling(50, center=True, min_periods=1).mean().values
    dgr = np.gradient(h_gr_smooth)
    dgr = np.nan_to_num(dgr, 0.0)

    Z = h["Z"].values.astype(float) if "Z" in h.columns else np.zeros(len(h))
    MD = h["MD"].values.astype(float) if "MD" in h.columns else np.arange(len(h), dtype=float)
    X = h["X"].values.astype(float) if "X" in h.columns else np.zeros(len(h))
    Y = h["Y"].values.astype(float) if "Y" in h.columns else np.zeros(len(h))
    
    dz = np.gradient(Z); dz = np.nan_to_num(dz, 0.0)
    dmd = np.gradient(MD); dmd = np.nan_to_num(dmd, 1.0)
    dz_dmd = dz / (np.abs(dmd) + 1e-8)
    dx = np.gradient(X); dx = np.nan_to_num(dx, 0.0)
    dy = np.gradient(Y); dy = np.nan_to_num(dy, 0.0)
    azimuth = np.arctan2(dy, dx + 1e-8)
    relative_md = MD - MD.min()
    relative_md = relative_md / (relative_md.max() + 1e-8)
    
    tvt_input = h["TVT_input"].values.astype(float) if "TVT_input" in h.columns else np.full(len(h), np.nan)
    c_est = tvt_input + Z
    c_est = pd.Series(c_est).interpolate(limit_direction='both').ffill().bfill().fillna(0.0).values
    c_est = (c_est - c_est.mean()) / (c_est.std() + 1e-8)

    # FIXED Fallback logic for test set evaluation
    if "TVT" in h.columns and h["TVT"].notna().sum() > 0:
        tvt_vals = h["TVT"].values.astype(float)
    elif "TVT_input" in h.columns and h["TVT_input"].notna().sum() > 0:
        tvt_vals = h["TVT_input"].astype(float).ffill().bfill().fillna(0.0).values
    else:
        tvt_vals = h["Z"].values.astype(float)
    
    data = np.stack([
        h_gr_smooth,   # 0: GR_smooth
        dz,            # 1: dZ
        dmd,           # 2: dMD
        dz_dmd,        # 3: dZ/dMD
        dx,            # 4: dX
        dy,            # 5: dY
        azimuth,       # 6: azimuth
        gr_roll10,     # 7: GR_roll10
        gr_roll50,     # 8: GR_roll50
        dgr,           # 9: dGR
        relative_md,   # 10: relative_md
        c_est,         # 11: C_estimate
    ], axis=1)

    if "TVT_input" in h.columns and h["TVT_input"].notna().sum() > 0:
        h_ps = int(np.flatnonzero(h["TVT_input"].notna().values)[-1]) + offset
    else:
        h_ps = len(h) // 2

    tvt_all = tvt_vals
    before_tvt = tvt_all[:h_ps+1]
    after_tvt  = tvt_all[h_ps+1:]
    before_feat = data[:h_ps+1]
    after_feat  = data[h_ps+1:]

    def bin_avg(arr, step):
        if len(arr) == 0:
            return np.array([])
        pad_n = (-len(arr)) % step
        if pad_n < step // 2 and len(arr) > 0:
            arr = np.pad(arr, ((pad_n, 0),) + ((0, 0),) * (arr.ndim - 1), mode="edge")
        elif len(arr) > 0 and pad_n > 0:
            arr = arr[(step - pad_n):]
        if len(arr) == 0:
            return np.array([])
        new_shape = (len(arr) // step, step) + arr.shape[1:]
        return arr.reshape(new_shape).mean(axis=1)

    def bin_avg_1d(arr, step):
        if len(arr) == 0:
            return np.array([])
        pad_n = (-len(arr)) % step
        if pad_n < step // 2:
            arr = np.pad(arr, (pad_n, 0), mode="edge")
        elif pad_n > 0:
            arr = arr[(step - pad_n):]
        if len(arr) == 0:
            return np.array([])
        return arr.reshape(-1, step).mean(axis=1)

    def bin_avg_after(arr, step):
        if len(arr) == 0:
            return np.array([])
        pad_n = (-len(arr)) % step
        if pad_n < step // 2 and len(arr) > 0:
            arr = np.pad(arr, ((0, pad_n),) + ((0, 0),) * (arr.ndim - 1), mode="edge")
        elif len(arr) > 0 and pad_n > 0:
            arr = arr[:-(step - pad_n)]
        if len(arr) == 0:
            return np.array([])
        new_shape = (len(arr) // step, step) + arr.shape[1:]
        return arr.reshape(new_shape).mean(axis=1)

    def bin_avg_after_1d(arr, step):
        if len(arr) == 0:
            return np.array([])
        pad_n = (-len(arr)) % step
        if pad_n < step // 2:
            arr = np.pad(arr, (0, pad_n), mode="edge")
        elif pad_n > 0:
            arr = arr[:-(step - pad_n)]
        if len(arr) == 0:
            return np.array([])
        return arr.reshape(-1, step).mean(axis=1)

    h_tvt0  = bin_avg_1d(before_tvt, target_step)
    h_feat0 = bin_avg(before_feat, target_step)
    h_tvt1  = bin_avg_after_1d(after_tvt, target_step)
    h_feat1 = bin_avg_after(after_feat, target_step)
    
    K_H = 12
    if h_feat0.ndim != 2: h_feat0 = np.zeros((0, K_H))
    if h_feat1.ndim != 2: h_feat1 = np.zeros((0, K_H))

    return h_tvt0, h_tvt1, h_feat0, h_feat1


def get_crop_index_and_pad_1d(n, center, history, future):
    raw_i0 = center - history
    raw_i1 = center + future
    i0 = max(raw_i0, 0)
    i1 = min(raw_i1, n)
    pad_left = max(0, -int(raw_i0))
    pad_right = max(0, int(raw_i1 - n))
    return i0, i1, pad_left, pad_right


def build_fine_horizontal_gr(h_df, h_ps, H_S, H_H, H_F, savgol_window=Config.H_GR_FILTER):
    """exp060 §7.1: RAW ~1 ft horizontal GR, column-aligned to the W = H_H + H_F panel columns.

    Returns a flat array of length W*H_S where block c (= panel column c) holds the H_S raw
    smoothed-GR samples spanning that column's original-index extent. The column centers use the
    SAME formula as map_h_to_original (train.py/infer.py), so block-pooling these H_S samples lands
    exactly on the panel columns -- but, unlike the pre-blurred panel h_gr, the descriptor now sees
    the fine wiggles inside each 16 ft column (the disambiguating detail the explicit match needs).

    LEAK-FREE: uses only GR (observed everywhere, PS-前後すべて); no TVT. Ordered in MD (increasing
    original index across columns), so a plain [::-1] is the correct horizontal flip.
    """
    raw = h_df["GR"].astype(float).interpolate().bfill().ffill().fillna(85.0).values
    if len(raw) > savgol_window:
        smooth = savgol_filter(raw, savgol_window, 2)
    else:
        smooth = raw.copy()
    n = len(smooth)
    W = H_H + H_F

    centers = np.empty(W, dtype=np.float64)
    k_hist = np.arange(H_H)                       # history col h_idx = H_H-1-k
    centers[H_H - 1 - k_hist] = h_ps - k_hist * H_S - (H_S - 1) / 2.0
    k_fut = np.arange(H_F)                         # future col h_idx = H_H+k
    centers[H_H + k_fut] = h_ps + 1 + k_fut * H_S + (H_S - 1) / 2.0

    offsets = np.arange(H_S) - (H_S - 1) / 2.0     # (H_S,) symmetric around each column center
    positions = centers[:, None] + offsets[None, :]            # (W, H_S)
    # np.interp clamps out-of-range x to endpoint values == edge padding for crop overhang.
    fine = np.interp(positions.ravel(), np.arange(n), smooth)  # (W*H_S,) MD-ordered, col-major blocks
    return fine.astype(np.float32)


# ----------------------------------------------------------------------------
# exp061 修正A/B helpers — GR change-rate (dGR) + chain-rule smoothed curves
# ----------------------------------------------------------------------------
def _smooth_grad(arr, sigma_samples):
    """gaussian-smooth (sigma in array samples) THEN central-difference gradient (exp050 processing)."""
    sm = gaussian_filter1d(np.asarray(arr, dtype=float), max(float(sigma_samples), 0.5), mode="nearest")
    return np.gradient(sm).astype(np.float32)


def _col_centers(h_ps, H_S, H_H, H_F):
    """panel column centers in original-index space (same formula as map_h_to_original)."""
    W = H_H + H_F
    c = np.empty(W, dtype=np.float64)
    kh = np.arange(H_H); c[H_H - 1 - kh] = h_ps - kh * H_S - (H_S - 1) / 2.0
    kf = np.arange(H_F); c[H_H + kf] = h_ps + 1 + kf * H_S + (H_S - 1) / 2.0
    return c


def build_fine_dgr(h_df, h_ps, H_S, H_H, H_F, sigma_ft):
    """exp061: fine (~1ft) horizontal dGR, column-aligned (W*H_S). raw GR -> gaussian(sigma_ft) -> gradient
    -> sample at fine positions. Leak-free (GR only). Raw is ~1ft/sample so sigma_ft≈sigma_samples."""
    raw = h_df["GR"].astype(float).interpolate().bfill().ffill().fillna(85.0).values
    dgr = _smooth_grad(raw, sigma_ft)
    n = len(dgr)
    centers = _col_centers(h_ps, H_S, H_H, H_F)
    offsets = np.arange(H_S) - (H_S - 1) / 2.0
    pos = (centers[:, None] + offsets[None, :]).ravel()
    return np.interp(pos, np.arange(n), dgr).astype(np.float32)   # (W*H_S,), MD-ordered


def build_smoothed_col_gr(h_df, h_ps, H_S, H_H, H_F, sigma_ft):
    """exp061 chain-rule: sigma-smoothed observed horizontal GR sampled at each panel column center (W,).
    Leak-free (GR only). Used for ΔGR_obs = h_gr_chain[j+d] - h_gr_chain[j]."""
    raw = h_df["GR"].astype(float).interpolate().bfill().ffill().fillna(85.0).values
    sm = gaussian_filter1d(raw, max(float(sigma_ft), 0.5), mode="nearest")
    n = len(sm)
    centers = _col_centers(h_ps, H_S, H_H, H_F)
    return np.interp(centers, np.arange(n), sm).astype(np.float32)   # (W,)


class WellboreSDFDataset(Dataset):
    K_T = 4
    K_H = 12

    def __init__(self, well_files, config=Config, is_train=True, offset=0, h_step=64):
        self.well_files = well_files
        self.config = config
        self.is_train = is_train
        self.offset = offset
        self.h_step = h_step
        self.H_S = self.h_step // self.config.NN_SCALE

    def __len__(self):
        return len(self.well_files)

    def __getitem__(self, idx):
        horiz_path = self.well_files[idx]
        sample_id = horiz_path.name.split("__")[0]

        h = pd.read_csv(horiz_path)
        typewell_path = horiz_path.parent / f"{sample_id}{self.config.TYPEWELL_SUFFIX}"
        t = pd.read_csv(typewell_path)

        # exp045: exp044's per-sample PS-jitter augmentation removed (effectiveness not shown).
        off = self.offset

        t_tvt, t_feat = resample_typewell_by_step(t, target_step=0.5, is_train=self.is_train)
        h_tvt0, h_tvt1, h_feat0, h_feat1 = resample_horizontal_by_step(
            h, target_step=self.H_S, offset=off, is_train=self.is_train)

        if len(h_tvt0) > 0:
            last_tvt = h_tvt0[-1]
            last_idx = np.abs(t_tvt - last_tvt).argmin()
        else:
            last_idx = len(t_tvt) // 2

        j0, j1, pl, pr = get_crop_index_and_pad_1d(
            len(t_tvt), last_idx + 1, history=self.config.T_H, future=self.config.T_F)

        t_seg_mask = np.pad(np.ones(j1 - j0), (pl, pr))
        t_seg_tvt  = np.pad(t_tvt[j0:j1], (pl, pr), mode="edge")
        t_seg_feat = np.pad(t_feat[j0:j1], ((pl, pr), (0, 0)), mode="edge") if len(t_feat) > 0 \
            else np.zeros((self.config.T_H + self.config.T_F, self.K_T))
        t_seg_gr = t_seg_feat[:, 0]

        j0_h0, j1_h0, pl_h0, pr_h0 = get_crop_index_and_pad_1d(
            len(h_tvt0), len(h_tvt0), history=self.config.H_H, future=0)

        h_seg_mask0 = np.pad(np.ones(j1_h0 - j0_h0), (pl_h0, pr_h0))
        h_seg_tvt0  = np.pad(h_tvt0[j0_h0:j1_h0], (pl_h0, pr_h0), mode="edge") \
            if len(h_tvt0) > 0 else np.zeros(self.config.H_H)
        h_seg_feat0 = np.pad(h_feat0[j0_h0:j1_h0], ((pl_h0, pr_h0), (0, 0)), mode="edge") \
            if len(h_feat0) > 0 else np.zeros((self.config.H_H, self.K_H))

        j0_h1, j1_h1, pl_h1, pr_h1 = get_crop_index_and_pad_1d(
            len(h_tvt1), 0, history=0, future=self.config.H_F)

        h_seg_mask1 = np.pad(np.ones(j1_h1 - j0_h1), (pl_h1, pr_h1))
        h_seg_tvt1  = np.pad(h_tvt1[j0_h1:j1_h1], (pl_h1, pr_h1), mode="edge") \
            if len(h_tvt1) > 0 else np.zeros(self.config.H_F)
        h_seg_feat1 = np.pad(h_feat1[j0_h1:j1_h1], ((pl_h1, pr_h1), (0, 0)), mode="edge") \
            if len(h_feat1) > 0 else np.zeros((self.config.H_F, self.K_H))

        h_seg_mask = np.concatenate([h_seg_mask0, h_seg_mask1])
        h_seg_tvt  = np.concatenate([h_seg_tvt0, h_seg_tvt1])
        h_seg_feat = np.concatenate([h_seg_feat0, h_seg_feat1], axis=0)
        h_seg_gr   = h_seg_feat[:, 0]

        history_mask = np.zeros(self.config.H_H + self.config.H_F, dtype=np.float32)
        true_h0_len = j1_h0 - j0_h0
        if true_h0_len > 0:
            history_mask[pl_h0: pl_h0 + true_h0_len] = 1.0

        eval_mask_h = np.zeros(self.config.H_H + self.config.H_F, dtype=np.float32)
        true_h1_len = j1_h1 - j0_h1
        if true_h1_len > 0:
            eval_mask_h[self.config.H_H + pl_h1: self.config.H_H + pl_h1 + true_h1_len] = 1.0

        sdf = (h_seg_tvt[None, :] - t_seg_tvt[:, None]) / 40.0
        sdf = np.clip(sdf, -3, 3)

        diff = np.abs(t_seg_tvt[:, None] - h_seg_tvt[None, :])
        matched = diff.argmin(0)
        matched_mask = (diff.min(0) < 1).astype(np.float32) * h_seg_mask

        H = len(h_seg_gr)
        T = len(t_seg_gr)
        label = np.zeros((T, H), dtype=np.float32)
        for i in range(H - 1):
            if matched_mask[i] == 0 or matched_mask[i + 1] == 0:
                continue
            cv2.line(label, (i, matched[i]), (i + 1, matched[i + 1]), 1.0, 6, cv2.LINE_AA)

        history = label.copy()
        history[:, self.config.H_H + 1:] = 0
        target = matched

        # exp060: dead-reckoning (dip-continuation) prediction of future TVT, per panel column.
        # LEAK-FREE: uses ONLY history columns (history_mask==1, == the known TVT_input zone). This is
        # the PF skeleton -- extrapolate the recent dip-rate so that, where the GR match is ambiguous,
        # the model's cheap fallback is "continue the recent dip" instead of "stay flat" (which is what
        # the Viterbi movement penalty otherwise biases toward, = persistence). The model.py
        # dead_reckoning_prior_volume turns this into an SDF prior channel. Built PRE-flip and flipped
        # together with the H-axis arrays below, so it stays column-aligned under augmentation.
        h_tvt_pred = h_seg_tvt.copy().astype(np.float32)
        _hist_cols = np.flatnonzero(history_mask > 0.5)
        if len(_hist_cols) >= 2:
            _last_c = int(_hist_cols[-1])
            _n_last = int(min(getattr(self.config, "CV_PRIOR_NLAST", 30), len(_hist_cols) - 1))
            _recent = _hist_cols[-(_n_last + 1):]
            _dtvt = np.diff(h_seg_tvt[_recent])
            _dcol = np.maximum(np.diff(_recent).astype(np.float64), 1.0)
            _slope = float(np.median(_dtvt / _dcol))            # TVT per panel column (~16 ft of MD)
            _last_tvt = float(h_seg_tvt[_last_c])
            _fut = np.arange(_last_c + 1, len(h_tvt_pred))
            h_tvt_pred[_fut] = _last_tvt + _slope * (_fut - _last_c)
        # (history cols keep their known TVT; <2 history cols -> prediction stays = h_seg_tvt)

        # h_ps (panel split point in original-index space); needed for the fine-GR column centers AND
        # the H->original mapping at eval/infer time. Same formula as resample_horizontal_by_step.
        if "TVT_input" in h.columns and h["TVT_input"].notna().sum() > 0:
            h_ps = int(np.flatnonzero(h["TVT_input"].notna().values)[-1]) + off
        else:
            h_ps = len(h) // 2

        # exp060 §7.1: raw fine-resolution horizontal GR for the descriptor (only when CV_FINE_HORIZ).
        # Length W*H_S, column-aligned, leak-free (GR only). Built PRE-flip; flipped with the H axis.
        if getattr(self.config, "CV_FINE_HORIZ", False):
            h_gr_fine = build_fine_horizontal_gr(
                h, h_ps, self.H_S, self.config.H_H, self.config.H_F, self.config.H_GR_FILTER)
        else:
            h_gr_fine = None

        # ★exp061 修正A: GR change-rate (dGR) channels for the cost volume. dGR = grad(gaussian_smooth(GR,sigma)).
        #   Leak-free (GR only). dGR FLIPS WITH SIGN: d/d(reversed MD) = -(dGR reversed).
        t_dgr = h_dgr = None
        if getattr(self.config, "CV_USE_DGR", False):
            s_dgr = float(getattr(self.config, "CV_DGR_SMOOTH_SIGMA", 6.0))
            t_dgr = _smooth_grad(t_seg_gr, s_dgr / 0.5)                         # typewell 0.5ft/row (T axis)
            if getattr(self.config, "CV_FINE_HORIZ", False):
                h_dgr = build_fine_dgr(h, h_ps, self.H_S, self.config.H_H, self.config.H_F, s_dgr)  # (W*H_S)
            else:
                h_dgr = _smooth_grad(h_seg_gr, max(s_dgr / self.H_S, 0.5))      # coarse panel (W)

        # ★exp061 修正B: smoothed GR curves for the chain-rule consistency loss (only when CHAIN_W>0).
        #   ★FIX①: per-well STANDARDIZE (zero-mean, unit-std) so ΔGR_pred and ΔGR_obs are in the same
        #   unit-variance units -> the loss compares them directly (no self-normalization explosion).
        t_gr_chain = h_gr_chain = None
        if float(getattr(self.config, "CHAIN_W", 0.0)) > 0.0:
            s_ch = float(getattr(self.config, "CHAIN_SMOOTH_SIGMA", 6.0))
            t_gr_chain = gaussian_filter1d(t_seg_gr.astype(float), max(s_ch / 0.5, 0.5),
                                           mode="nearest").astype(np.float32)   # typewell GR curve (T)
            h_gr_chain = build_smoothed_col_gr(h, h_ps, self.H_S, self.config.H_H, self.config.H_F, s_ch)  # (W)
            if getattr(self.config, "CHAIN_STANDARDIZE", True):
                t_gr_chain = ((t_gr_chain - t_gr_chain.mean()) / (t_gr_chain.std() + 1e-6)).astype(np.float32)
                h_gr_chain = ((h_gr_chain - h_gr_chain.mean()) / (h_gr_chain.std() + 1e-6)).astype(np.float32)

        # Horizontal Flip Data Augmentation (Only during training to avoid overfitting)
        if self.is_train and np.random.rand() < 0.5:
            h_seg_mask = h_seg_mask[::-1].copy()
            h_seg_tvt = h_seg_tvt[::-1].copy()
            h_seg_feat = h_seg_feat[::-1, :].copy()
            h_seg_gr = h_seg_gr[::-1].copy()
            history_mask = history_mask[::-1].copy()
            eval_mask_h = eval_mask_h[::-1].copy()
            sdf = sdf[:, ::-1].copy()
            label = label[:, ::-1].copy()
            history = history[:, ::-1].copy()
            target = target[::-1].copy()
            matched = matched[::-1].copy()
            matched_mask = matched_mask[::-1].copy()
            h_tvt_pred = h_tvt_pred[::-1].copy()
            if h_gr_fine is not None:
                h_gr_fine = h_gr_fine[::-1].copy()   # MD-ordered -> plain reverse == horizontal flip
            if h_dgr is not None:
                h_dgr = (-h_dgr[::-1]).copy()        # ★dGR: reverse AND negate (d/d reversed-MD)
            if h_gr_chain is not None:
                h_gr_chain = h_gr_chain[::-1].copy() # GR values -> plain reverse
            # t_dgr / t_gr_chain are on the T (typewell) axis -> unaffected by the H flip

        orig_tvt = h["TVT"].values if ("TVT" in h.columns and h["TVT"].notna().sum() > 0) \
            else np.zeros(len(h))
        orig_len = len(orig_tvt)
        padded_orig = np.zeros(self.config.ORIG_PAD_LEN, dtype=np.float32)
        use_len = min(orig_len, self.config.ORIG_PAD_LEN)
        padded_orig[:use_len] = orig_tvt[:use_len]

        # The math anchor index is mathematically constant: self.config.T_H - 1
        anchor_t_idx = self.config.T_H - 1

        out = {
            "id": sample_id,
            "t_gr":   torch.tensor(t_seg_gr, dtype=torch.float32),
            "h_gr":   torch.tensor(h_seg_gr, dtype=torch.float32),
            "t_feat": torch.tensor(t_seg_feat, dtype=torch.float32).T,
            "h_feat": torch.tensor(h_seg_feat, dtype=torch.float32).T,
            "history":      torch.tensor(history, dtype=torch.float32).unsqueeze(0),
            "label":        torch.tensor(label, dtype=torch.float32).unsqueeze(0),
            "target":       torch.tensor(target, dtype=torch.int64),
            "h_mask":       torch.tensor(h_seg_mask, dtype=torch.float32),
            "t_mask":       torch.tensor(t_seg_mask, dtype=torch.float32),
            "sdf":          torch.tensor(sdf, dtype=torch.float32).unsqueeze(0),
            "eval_mask":    torch.tensor(eval_mask_h, dtype=torch.float32),
            "t_seg_tvt":    torch.tensor(t_seg_tvt, dtype=torch.float32),
            "h_seg_tvt":    torch.tensor(h_seg_tvt, dtype=torch.float32),
            "history_mask": torch.tensor(history_mask, dtype=torch.float32),
            "matched_idx":  torch.tensor(matched, dtype=torch.int64),
            # exp045: per-column validity for the ranking loss. 1 where the true zero-crossing
            # row falls inside the typewell crop (|min diff|<1ft) AND the column is real.
            # Computed pre-flip and flipped together with matched/sdf, so it stays consistent.
            "matched_mask": torch.tensor(matched_mask, dtype=torch.float32),
            # exp060: leak-free dead-reckoning future-TVT prediction (per panel column) for the
            # dead_reckoning_prior_volume channel. History cols = known TVT; future cols = dip extrapolation.
            "h_tvt_pred":   torch.tensor(h_tvt_pred, dtype=torch.float32),
            "orig_tvt":     torch.tensor(padded_orig, dtype=torch.float32),
            "orig_len":     torch.tensor(orig_len, dtype=torch.int64),
            "h_ps":         torch.tensor(h_ps, dtype=torch.int64),
            "anchor_t_idx": torch.tensor(anchor_t_idx, dtype=torch.int64),
        }
        # exp060 §7.1: raw fine horizontal GR (only present when CV_FINE_HORIZ). Uniform across the
        # batch because every sample uses the same Config -> default collate stays happy.
        if h_gr_fine is not None:
            out["h_gr_fine"] = torch.tensor(h_gr_fine, dtype=torch.float32)
        # ★exp061 修正A: GR change-rate descriptor inputs (present only when CV_USE_DGR).
        if t_dgr is not None:
            out["t_dgr"] = torch.tensor(t_dgr, dtype=torch.float32)
            out["h_dgr"] = torch.tensor(h_dgr, dtype=torch.float32)   # fine (W*H_S) if CV_FINE_HORIZ else (W)
        # ★exp061 修正B: smoothed GR curves for the chain-rule loss (present only when CHAIN_W>0).
        if t_gr_chain is not None:
            out["t_gr_chain"] = torch.tensor(t_gr_chain, dtype=torch.float32)
            out["h_gr_chain"] = torch.tensor(h_gr_chain, dtype=torch.float32)
        return out
