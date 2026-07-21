#!/usr/bin/env python3
"""Competition submission: ModelB-f3 loose PairGate with full249_warp (WARP35), KEEP=60.

ModelB-f3 = keep=60 exp249-anchor sg/member + warp sg (+cross) (= keep60 ModelB-v3).
Gate anchor = WARP35 = 0.65*full249 + 0.35*WARP (not exp249).
Gate: alpha=1, cap=12, margin=0, gap=0. Local OOF CV ~6.408145.
Requires GPU for inline HMM-exp224.
"""
from __future__ import annotations

import glob
import hashlib
import importlib
import json
import os
import shutil
import sys
import time
import warnings
import zipfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

os.environ["MODE"] = "infer"
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("N_JOBS", os.environ.get("ROGII_N_JOBS", "4"))
os.environ.setdefault("LOG_WELL_EVERY", "1")
os.environ.setdefault("TRAIN_XGB_DEVICE", "cpu")
os.environ.setdefault("XGB_GPU_FALLBACK", "1")
os.environ.setdefault("INFER_LGB_DEVICE", "cpu")

LOCAL_ROOT = Path("/root/rogii")
WARP_WEIGHT = 0.35  # gate anchor WARP35 = 0.65*full249 + 0.35*WARP
EXP249_W_FULL249 = 0.60
EXP249_W_WARP = 0.20
EXP249_W_HMM = 0.20
HMM_BUDGET_GB = float(os.environ.get("ROGII_HMM_BUDGET_GB", "6.0") or "6.0")
HMM_TPB = int(os.environ.get("ROGII_HMM_TPB", "128") or "128")

LOCAL_DATASET = LOCAL_ROOT / "datasets/rogii-wellbore-geology-prediction"
BASE_ASSET_CANDS = [
    Path("/kaggle/input/rogii-public-train19-lgb5fold-assets"),
    Path("/kaggle/input/datasets/yiyu0716/rogii-public-train19-lgb5fold-assets"),
    LOCAL_ROOT / "datasets_upload/rogii-public-train19-lgb5fold-assets",
]
MEMBER_ASSET_CANDS = [
    Path("/kaggle/input/rogii-online-common-memberpath-assets-v001"),
    Path("/kaggle/input/datasets/yiyu0716/rogii-online-common-memberpath-assets-v001"),
    LOCAL_ROOT / "datasets_upload/rogii-online-common-memberpath-assets-v001",
]
KEEP = 60
FINAL_ASSET_CANDS = [
    Path("/kaggle/input/rogii-modelb-v3-exp249-keep60-warpsg-assets-v001"),
    Path("/kaggle/input/datasets/yiyu0716/rogii-modelb-v3-exp249-keep60-warpsg-assets-v001"),
    Path("/kaggle/input/rogii-modelb-f3-exp249-keep60-warpsg-assets-v001"),
    Path("/kaggle/input/datasets/yiyu0716/rogii-modelb-f3-exp249-keep60-warpsg-assets-v001"),
    LOCAL_ROOT / "datasets_upload/rogii-modelb-v3-exp249-keep60-warpsg-assets-v001",
    LOCAL_ROOT / "datasets_upload/rogii-modelb-f3-exp249-keep60-warpsg-assets-v001",
]
WARP_ASSET_CANDS = [
    Path("/kaggle/input/rogii-warp-arm-v001"),
    Path("/kaggle/input/datasets/yiyu0716/rogii-warp-arm-v001"),
    LOCAL_ROOT / "my_explainer_submissions/datasets/exp207-warp",
]
FINAL_FOLD_MARKER = "final_lgb_modelb_v3_exp249_sgmember_warpsg_rel_folds/fold1.txt"
FINAL_FOLD_DIR = "final_lgb_modelb_v3_exp249_sgmember_warpsg_rel_folds"

OUT_PATH = Path("/kaggle/working/submission.csv") if Path("/kaggle/working").exists() else Path(__file__).resolve().parent / "submission.csv"
SUMMARY_PATH = OUT_PATH.with_name("submission_summary.json")
GATE_DIAG_PATH = OUT_PATH.with_name("modelb_v3_pairgate_diag.csv")

GATE_ALPHA = 1.0
GATE_CAP = 12.0
GATE_MARGIN = 0.0
GATE_GAP = 0.0
GATE_REQ_WINS = 1
GATE_W_TRAJ = 0.5
GATE_W_GR = 1.0

if LOCAL_DATASET.exists() and not Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction").exists():
    os.environ.setdefault("DATA_DIR", str(LOCAL_DATASET))


# =====================================================================
# HMM exp224 (inlined from team_rogii_exp249 notebook cells 3-4).
# CUDA fused forward-backward kernels (preferred) with a torch fallback.
# Only the batched CUDA path is exposed; the single-well torch path from the
# original file is trimmed. Two `run_batch` defs and duplicated `NEG`/imports
# in the source are resolved here: numpy/torch tables use HMM_NEG64, the CUDA
# kernels use a float32 module-global NEG.
# =====================================================================
import math

HMM_NEG64 = -1.0e18


def _hmm_prep(hw, tw, step=0.20, n_rates=41, rate_span=0.10, sig_r=0.002, sig_p=0.02,
              df=4.0, emission="gauss", lam=1.0, sigma_mode="std", start_sig=0.75,
              r0_sig=0.01, band_pad=150.0, mom=0.998, rate_center="zero"):
    """numpy preprocessing for one well (verbatim from exp224 _prep)."""
    if sigma_mode != "std":
        raise NotImplementedError(f'_hmm_prep only implements sigma_mode="std" (got {sigma_mode!r})')
    tw_tvt = tw["TVT"].to_numpy(float)
    tw_gr = tw["GR"].ffill().bfill().to_numpy(float)
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0:
        return None

    ktvt = kn["TVT_input"].to_numpy(float)
    tw_at_k = np.interp(ktvt, tw_tvt, tw_gr)
    tail = kn.tail(30)
    dt = np.diff(tail["TVT_input"].values); dzz = np.diff(tail["Z"].values); dmm = np.diff(tail["MD"].values)
    m = dmm > 0
    ir = float(np.median((dt + dzz)[m] / dmm[m])) if m.sum() >= 3 else 0.0

    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10., 60.))
    a_use, b_use = 1.0, 0.0

    last = kn.iloc[-1]
    last_tvt = float(last["TVT_input"])
    gmin = max(tw_tvt.min() - 40.0, last_tvt - band_pad)
    gmax = min(tw_tvt.max() + 40.0, last_tvt + band_pad)
    grid = np.arange(gmin, gmax + step, step)
    gr_grid = a_use * np.interp(grid, tw_tvt, tw_gr) + b_use

    md = ev["MD"].to_numpy(float)
    z = ev["Z"].to_numpy(float)
    gr = hw["GR"].interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr))).to_numpy(float)[ev.index]
    dm = np.maximum(np.diff(np.concatenate([[float(last["MD"])], md])), 1.0)
    dz = np.diff(np.concatenate([[float(last["Z"])], z]))

    zsc = (gr[:, None] - gr_grid[None, :]) / gs
    if emission == "t":
        em = (-0.5 * (df + 1.0) * np.log1p(zsc ** 2 / df)).astype(np.float32)
    else:
        em = (-0.5 * np.minimum(zsc ** 2, 600.0)).astype(np.float32)

    if rate_center == "zero":
        span = max(rate_span, abs(ir) + 0.04)
        rates = np.linspace(-span, span, n_rates)
    else:
        span = rate_span
        rates = ir + np.linspace(-span, span, n_rates)
    start_p = float((last_tvt - gmin) / step)

    return dict(em=em, dm=dm, dz=dz, grid=grid.astype(np.float64), rates=rates.astype(np.float64),
                sp=float(step), sig_r=float(sig_r), sig_p=float(sig_p), start_p=start_p,
                start_sig=float(start_sig), r0=float(ir), r0_sig=float(r0_sig), lam=float(lam),
                mom=float(mom), ev_index=ev.index.values, n_full=len(hw),
                tvt_input=hw["TVT_input"].to_numpy(float))


def _lse_np(a, axis, keepdims=False):
    mx = np.max(a, axis=axis, keepdims=True)
    out = mx + np.log(np.sum(np.exp(a - mx), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def _hmm_build_tables(S):
    """Transition tables logM[T,R,R], b0[T,R], lp[T,R,5] (numpy f64)."""
    dm, dz, rates = S["dm"], S["dz"], S["rates"]
    sp, sig_r, sig_p, mom = S["sp"], S["sig_r"], S["sig_p"], S["mom"]
    T, R = len(dm), len(rates)
    sr = rates[1] - rates[0]
    logM = np.full((T, R, R), HMM_NEG64, np.float64)
    b0 = np.zeros((T, R), np.int64)
    lp = np.zeros((T, R, 5), np.float64)
    ridx = np.arange(R)
    for t in range(T):
        v_r = (sig_r * np.sqrt(dm[t]) / sr) ** 2
        m_r = -(1.0 - mom) * rates * dm[t] / sr
        pp = 0.5 * (v_r + m_r); pm = 0.5 * (v_r - m_r)
        pp = np.maximum(pp, 1e-12); pm = np.maximum(pm, 1e-12)
        tot = pp + pm
        big = tot > 0.9
        pp = np.where(big, pp * 0.9 / tot, pp)
        pm = np.where(big, pm * 0.9 / tot, pm)
        mid = 1.0 - pp - pm
        up = ridx[:-1]
        logM[t, up, up + 1] = np.log(pp[up])
        logM[t, ridx, ridx] = np.log(mid)
        dn = ridx[1:]
        logM[t, dn, dn - 1] = np.log(pm[dn])
        spe = sig_p if sig_p > 0.35 * sp else 0.35 * sp
        mu = rates * dm[t] - dz[t]
        b0t = np.floor(mu / sp + 0.5).astype(np.int64)
        k = np.arange(5)
        d = (b0t[:, None] - 2 + k[None, :]) * sp - mu[:, None]
        lpt = -0.5 * (d / spe) ** 2
        lpt = lpt - _lse_np(lpt, axis=1, keepdims=True)
        b0[t] = b0t; lp[t] = lpt
    return logM, b0, lp


def _hmm_identity_pad_tables(S, T_max, R):
    logM, b0, lp = _hmm_build_tables(S)
    Tw = logM.shape[0]
    LM = np.full((T_max, R, R), HMM_NEG64, np.float64)
    LM[:Tw] = logM
    if Tw < T_max:
        idx = np.arange(R)
        LM[Tw:, idx, idx] = 0.0
    B0 = np.zeros((T_max, R), np.int64); B0[:Tw] = b0
    LP = np.full((T_max, R, 5), HMM_NEG64, np.float64); LP[:Tw] = lp
    if Tw < T_max:
        LP[Tw:, :, 2] = 0.0
    return LM, B0, LP, Tw


def _hmm_fb_torch_batch(S_list, device):
    """Batched forward-backward in torch (fallback when numba.cuda is unavailable)."""
    import torch

    dev = torch.device(device); f32 = torch.float32
    B = len(S_list)
    Tw = [len(S["dm"]) for S in S_list]
    Pw = [S["em"].shape[1] for S in S_list]
    R = len(S_list[0]["rates"])
    T_max, P_max = max(Tw), max(Pw)
    sp = S_list[0]["sp"]; lam = S_list[0]["lam"]

    em = np.zeros((B, T_max, P_max), np.float32)
    LM = np.empty((B, T_max, R, R), np.float32)
    B0 = np.empty((B, T_max, R), np.int64)
    LP = np.empty((B, T_max, R, 5), np.float32)
    grid = np.zeros((B, P_max), np.float32)
    start_p = np.zeros(B, np.float32); r0 = np.zeros(B, np.float32)
    rates_np = np.empty((B, R), np.float64)
    for b, S in enumerate(S_list):
        lm, b0, lpp, tw = _hmm_identity_pad_tables(S, T_max, R)
        LM[b] = lm; B0[b] = b0; LP[b] = lpp
        em[b, :, Pw[b]:] = HMM_NEG64
        em[b, :tw, :Pw[b]] = S["em"]
        grid[b, :Pw[b]] = S["grid"]
        start_p[b] = S["start_p"]; r0[b] = S["r0"]
        rates_np[b] = S["rates"]
    start_sig = S_list[0]["start_sig"]; r0_sig = S_list[0]["r0_sig"]
    rates = torch.from_numpy(rates_np).to(dev, f32)

    em = torch.from_numpy(em).to(dev, f32)
    LM = torch.from_numpy(LM).to(dev, f32)
    B0 = torch.from_numpy(B0).to(dev)
    LP = torch.from_numpy(LP).to(dev, f32)
    grid = torch.from_numpy(grid).to(dev, f32)
    Pw_t = torch.tensor(Pw, device=dev).view(B, 1, 1, 1)
    p_idx = torch.arange(P_max, device=dev).view(1, P_max, 1, 1)
    koff = torch.arange(5, device=dev).view(1, 1, 1, 5)

    pcol = torch.arange(P_max, device=dev, dtype=f32).view(1, P_max)
    dpos = (pcol - torch.from_numpy(start_p).to(dev, f32).view(B, 1)) * sp
    lp0 = -0.5 * (dpos / start_sig) ** 2
    skip = lp0 < -60.0
    rate_term = -0.5 * ((rates - torch.from_numpy(r0).to(dev, f32).view(B, 1)) / r0_sig) ** 2
    A = lp0[:, :, None] + rate_term[:, None, :]
    ppad = torch.arange(P_max, device=dev).view(1, P_max) >= Pw_t.view(B, 1)
    A = torch.where((skip | ppad)[:, :, None], torch.full_like(A, HMM_NEG64), A)

    alpha = torch.empty((T_max, B, P_max, R), device=dev, dtype=f32)

    def pos_gather(src_field, b0t):
        shifts = b0t.view(B, 1, R, 1) - 2 + koff
        src = p_idx - shifts
        valid = (src >= 0) & (src < Pw_t)
        src_cl = src.clamp(0, P_max - 1)
        g = torch.gather(src_field.unsqueeze(-1).expand(B, P_max, R, 5), 1, src_cl)
        return g, valid

    for t in range(T_max):
        tmp = torch.logsumexp(A.unsqueeze(-1) + LM[:, t].unsqueeze(1), dim=2)
        g, valid = pos_gather(tmp, B0[:, t])
        val = (g + LP[:, t].unsqueeze(1)).masked_fill(~valid, HMM_NEG64)
        cur = torch.logsumexp(val, dim=3) + lam * em[:, t].unsqueeze(-1)
        A = cur; alpha[t] = cur

    mean = torch.empty((T_max, B), device=dev, dtype=f32)
    var = torch.empty((T_max, B), device=dev, dtype=f32)

    def readout(t, beta):
        lj = torch.logsumexp(alpha[t] + beta, dim=-1)
        w = torch.softmax(lj, dim=-1)
        mm = (w * grid).sum(-1)
        vv = (w * grid ** 2).sum(-1) - mm ** 2
        mean[t] = mm; var[t] = vv

    beta = torch.zeros((B, P_max, R), device=dev, dtype=f32)
    readout(T_max - 1, beta)
    for t in range(T_max - 1, 0, -1):
        contrib = lam * em[:, t].unsqueeze(-1) + beta
        shifts = B0[:, t].view(B, 1, R, 1) - 2 + koff
        src2 = p_idx + shifts
        valid = (src2 >= 0) & (src2 < Pw_t)
        src2_cl = src2.clamp(0, P_max - 1)
        g = torch.gather(contrib.unsqueeze(-1).expand(B, P_max, R, 5), 1, src2_cl)
        btmp = torch.logsumexp((g + LP[:, t].unsqueeze(1)).masked_fill(~valid, HMM_NEG64), dim=3)
        bcur = torch.logsumexp(btmp.unsqueeze(2) + LM[:, t].unsqueeze(1), dim=3)
        beta = bcur
        readout(t - 1, beta)

    mean = mean.detach().to("cpu").numpy()
    std = np.sqrt(np.maximum(var.detach().to("cpu").numpy(), 0.0))
    return [(mean[:Tw[b], b].astype(np.float64), std[:Tw[b], b].astype(np.float64)) for b in range(B)]


# float32 sentinel used inside the numba.cuda kernels and _hmm_batch_arrays.
NEG = np.float32(-1.0e18)


def _hmm_batch_arrays(S_list):
    """Build batched numpy arrays + A0 init (identical layout to the torch batch path)."""
    B = len(S_list)
    Tw = [len(S["dm"]) for S in S_list]
    Pw = [S["em"].shape[1] for S in S_list]
    R = len(S_list[0]["rates"])
    T_max, P_max = max(Tw), max(Pw)
    sp = S_list[0]["sp"]; lam = S_list[0]["lam"]
    start_sig = S_list[0]["start_sig"]; r0_sig = S_list[0]["r0_sig"]

    em = np.zeros((B, T_max, P_max), np.float32)
    LM = np.empty((B, T_max, R, R), np.float32)
    B0 = np.empty((B, T_max, R), np.int32)
    LP = np.empty((B, T_max, R, 5), np.float32)
    grid = np.zeros((B, P_max), np.float32)
    A0 = np.full((B, P_max, R), NEG, np.float32)
    for b, S in enumerate(S_list):
        lm, b0, lpp, tw = _hmm_identity_pad_tables(S, T_max, R)
        LM[b] = lm; B0[b] = b0.astype(np.int32); LP[b] = lpp
        em[b, :, Pw[b]:] = NEG
        em[b, :tw, :Pw[b]] = S["em"]
        grid[b, :Pw[b]] = S["grid"]
        pcol = np.arange(Pw[b])
        dpos = (pcol - S["start_p"]) * sp
        lp0 = -0.5 * (dpos / start_sig) ** 2
        skip = lp0 < -60.0
        rterm = -0.5 * ((S["rates"].astype(np.float64) - S["r0"]) / r0_sig) ** 2
        a0 = lp0[:, None] + rterm[None, :]
        a0[skip, :] = NEG
        A0[b, :Pw[b], :] = a0.astype(np.float32)
    return dict(em=em, LM=LM, B0=B0, LP=LP, grid=grid, A0=A0,
                Pw=np.array(Pw, np.int32), Tw=Tw, B=B, T_max=T_max, P_max=P_max, R=R, lam=np.float32(lam))


_HMM_CUDA_KERNELS_OK = False
_HMM_CUDA_IMPORT_ERR = ""
try:
    from numba import cuda

    @cuda.jit
    def _fwd_kernel(ALPHA, s, LM, B0, LP, em, Pw, lam):
        idx = cuda.grid(1)
        B, P, R = ALPHA.shape[1], ALPHA.shape[2], ALPHA.shape[3]
        if idx >= B * P * R:
            return
        b = idx // (P * R); rem = idx - b * (P * R); p2 = rem // R; r2 = rem - p2 * R
        pw = Pw[b]
        if p2 >= pw:
            ALPHA[s + 1, b, p2, r2] = NEG
            return
        b0 = B0[b, s, r2]
        m = NEG
        for k in range(5):
            p1 = p2 - (b0 - 2 + k)
            if p1 < 0 or p1 >= pw:
                continue
            lpk = LP[b, s, r2, k]
            for rr in range(r2 - 1, r2 + 2):
                if rr < 0 or rr >= R:
                    continue
                v = ALPHA[s, b, p1, rr] + LM[b, s, rr, r2] + lpk
                if v > m:
                    m = v
        if m <= -5.0e17:
            ALPHA[s + 1, b, p2, r2] = NEG
            return
        ss = 0.0
        for k in range(5):
            p1 = p2 - (b0 - 2 + k)
            if p1 < 0 or p1 >= pw:
                continue
            lpk = LP[b, s, r2, k]
            for rr in range(r2 - 1, r2 + 2):
                if rr < 0 or rr >= R:
                    continue
                ss += math.exp(ALPHA[s, b, p1, rr] + LM[b, s, rr, r2] + lpk - m)
        ALPHA[s + 1, b, p2, r2] = m + math.log(ss) + lam * em[b, s, p2]

    @cuda.jit
    def _bwd_kernel(beta_in, beta_out, t, LM, B0, LP, em, Pw, lam):
        idx = cuda.grid(1)
        B, P, R = beta_in.shape
        if idx >= B * P * R:
            return
        b = idx // (P * R); rem = idx - b * (P * R); p = rem // R; r = rem - p * R
        pw = Pw[b]
        if p >= pw:
            beta_out[b, p, r] = NEG
            return
        m = NEG
        for r2 in range(r - 1, r + 2):
            if r2 < 0 or r2 >= R:
                continue
            lmv = LM[b, t, r, r2]
            b0 = B0[b, t, r2]
            for k in range(5):
                p2 = p + (b0 - 2 + k)
                if p2 < 0 or p2 >= pw:
                    continue
                v = lmv + LP[b, t, r2, k] + lam * em[b, t, p2] + beta_in[b, p2, r2]
                if v > m:
                    m = v
        if m <= -5.0e17:
            beta_out[b, p, r] = NEG
            return
        ss = 0.0
        for r2 in range(r - 1, r + 2):
            if r2 < 0 or r2 >= R:
                continue
            lmv = LM[b, t, r, r2]
            b0 = B0[b, t, r2]
            for k in range(5):
                p2 = p + (b0 - 2 + k)
                if p2 < 0 or p2 >= pw:
                    continue
                ss += math.exp(lmv + LP[b, t, r2, k] + lam * em[b, t, p2] + beta_in[b, p2, r2] - m)
        beta_out[b, p, r] = m + math.log(ss)

    @cuda.jit
    def _logjoint_kernel(ALPHA, ai, beta, logjoint, Pw):
        idx = cuda.grid(1)
        B, P = logjoint.shape
        R = beta.shape[2]
        if idx >= B * P:
            return
        b = idx // P; p = idx - b * P
        if p >= Pw[b]:
            logjoint[b, p] = NEG
            return
        m = NEG
        for r in range(R):
            v = ALPHA[ai, b, p, r] + beta[b, p, r]
            if v > m:
                m = v
        ss = 0.0
        for r in range(R):
            ss += math.exp(ALPHA[ai, b, p, r] + beta[b, p, r] - m)
        logjoint[b, p] = m + math.log(ss)

    @cuda.jit
    def _readout_kernel(logjoint, grid, mean_out, var_out, ti, Pw):
        b = cuda.grid(1)
        if b >= logjoint.shape[0]:
            return
        pw = Pw[b]
        m = NEG
        for p in range(pw):
            if logjoint[b, p] > m:
                m = logjoint[b, p]
        Z = 0.0
        for p in range(pw):
            Z += math.exp(logjoint[b, p] - m)
        s1 = 0.0; s2 = 0.0
        for p in range(pw):
            w = math.exp(logjoint[b, p] - m) / Z
            g = grid[b, p]
            s1 += w * g; s2 += w * g * g
        mean_out[ti, b] = s1
        var_out[ti, b] = s2 - s1 * s1

    def run_hmm_batch_cuda(S_list, tpb=128):
        A = _hmm_batch_arrays(S_list)
        B, T, P, R = A["B"], A["T_max"], A["P_max"], A["R"]
        try:
            d_alpha = cuda.device_array((T + 1, B, P, R), np.float32)
            d_alpha[0].copy_to_device(np.ascontiguousarray(A["A0"]))
        except Exception:
            ALPHA = np.empty((T + 1, B, P, R), np.float32)
            ALPHA[0] = A["A0"]
            d_alpha = cuda.to_device(ALPHA)
        d_LM = cuda.to_device(A["LM"]); d_B0 = cuda.to_device(A["B0"]); d_LP = cuda.to_device(A["LP"])
        d_em = cuda.to_device(A["em"]); d_grid = cuda.to_device(A["grid"]); d_Pw = cuda.to_device(A["Pw"])
        d_beta = cuda.to_device(np.zeros((B, P, R), np.float32))
        d_beta2 = cuda.device_array((B, P, R), np.float32)
        d_lj = cuda.device_array((B, P), np.float32)
        d_mean = cuda.device_array((T, B), np.float32)
        d_var = cuda.device_array((T, B), np.float32)
        lam = A["lam"]
        ncell = B * P * R; blk = (ncell + tpb - 1) // tpb
        nbp = B * P; blk2 = (nbp + tpb - 1) // tpb
        blkB = (B + tpb - 1) // tpb

        for s in range(T):
            _fwd_kernel[blk, tpb](d_alpha, s, d_LM, d_B0, d_LP, d_em, d_Pw, lam)
        _logjoint_kernel[blk2, tpb](d_alpha, T, d_beta, d_lj, d_Pw)
        _readout_kernel[blkB, tpb](d_lj, d_grid, d_mean, d_var, T - 1, d_Pw)
        cur, nxt = d_beta, d_beta2
        for t in range(T - 1, 0, -1):
            _bwd_kernel[blk, tpb](cur, nxt, t, d_LM, d_B0, d_LP, d_em, d_Pw, lam)
            cur, nxt = nxt, cur
            _logjoint_kernel[blk2, tpb](d_alpha, t, cur, d_lj, d_Pw)
            _readout_kernel[blkB, tpb](d_lj, d_grid, d_mean, d_var, t - 1, d_Pw)

        mean = d_mean.copy_to_host(); var = d_var.copy_to_host()
        std = np.sqrt(np.maximum(var, 0.0))
        Tw = A["Tw"]
        return [(mean[:Tw[b], b].astype(np.float64), std[:Tw[b], b].astype(np.float64)) for b in range(B)]

    _HMM_CUDA_KERNELS_OK = True
except Exception as _hmm_exc:  # numba/cuda unavailable at import time
    _HMM_CUDA_IMPORT_ERR = repr(_hmm_exc)


def _hmm_buckets(preps, budget_gb):
    order = sorted(range(len(preps)), key=lambda i: len(preps[i]["dm"]))
    buckets, cur = [], []
    for i in order:
        cur.append(i)
        Tmax = max(len(preps[j]["dm"]) for j in cur)
        Pmax = max(preps[j]["em"].shape[1] for j in cur)
        if (Tmax + 1) * len(cur) * Pmax * 41 * 4 > budget_gb * 1e9 and len(cur) > 1:
            buckets.append(cur[:-1]); cur = [i]
    if cur:
        buckets.append(cur)
    return buckets


HMM_CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
               sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")


def compute_hmm_exp224_drift(test_df: pd.DataFrame, data_root: Path) -> np.ndarray:
    """HMM-exp224 smoother -> drift aligned to test_df rows (TVT_hmm - last_tvt, 0 for missing).

    Prefers the numba.cuda fused kernels; falls back to a batched torch path, and
    finally to persistence (all-zero drift) if neither backend is usable.
    """
    t0 = time.time()
    test_dir = data_root / "test"
    wells = test_df["well"].astype(str).to_numpy()
    unique_wells = pd.unique(wells)
    last_tvt = test_df["last_tvt"].to_numpy(np.float64)

    preps = []
    for wid in unique_wells:
        hw = pd.read_csv(test_dir / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(test_dir / f"{wid}__typewell.csv")
        S = _hmm_prep(hw, tw, **HMM_CFG)
        if S is None:
            print(f"[hmm] prep failed (persistence fallback): {wid}", flush=True)
            continue
        S["_wid"] = str(wid)
        preps.append(S)

    if not preps:
        print("[hmm] no valid wells; drift=0 for all rows", flush=True)
        return np.zeros(len(test_df), dtype=np.float32)

    use_cuda = False
    if _HMM_CUDA_KERNELS_OK:
        try:
            use_cuda = bool(cuda.is_available())
        except Exception:
            use_cuda = False
    backend = "cuda" if use_cuda else "torch"
    if not use_cuda and _HMM_CUDA_IMPORT_ERR:
        print(f"[hmm] cuda kernels unavailable ({_HMM_CUDA_IMPORT_ERR}); using torch fallback", flush=True)

    torch_device = "cpu"
    if not use_cuda:
        try:
            import torch
            torch_device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            torch_device = "cpu"

    buckets = _hmm_buckets(preps, HMM_BUDGET_GB)
    print(
        f"[hmm] backend={backend}{'' if use_cuda else ':'+torch_device} wells={len(preps)} "
        f"buckets={len(buckets)} (sizes {min(len(b) for b in buckets)}-{max(len(b) for b in buckets)})",
        flush=True,
    )

    hmm_tvt_map: dict[str, float] = {}
    for bi, b in enumerate(buckets):
        sub = [preps[i] for i in b]
        if use_cuda:
            res = run_hmm_batch_cuda(sub, tpb=HMM_TPB)
        else:
            res = _hmm_fb_torch_batch(sub, torch_device)
        for S, (mean, _std) in zip(sub, res):
            for idx, val in zip(S["ev_index"], mean):
                v = float(val)
                if np.isfinite(v):
                    hmm_tvt_map[f"{S['_wid']}_{int(idx)}"] = v
        if (bi + 1) % 10 == 0 or bi == 0:
            print(f"[hmm] bucket {bi + 1}/{len(buckets)} {time.time() - t0:.0f}s", flush=True)

    ids = test_df["id"].astype(str).to_numpy()
    hmm_tvt = np.array([hmm_tvt_map.get(i, np.nan) for i in ids], dtype=np.float64)
    n_missing = int(np.isnan(hmm_tvt).sum())
    drift = np.where(np.isnan(hmm_tvt), 0.0, hmm_tvt - last_tvt).astype(np.float32)
    print(
        f"[hmm] drift mean={float(np.mean(drift)):.6f} std={float(np.std(drift)):.6f} "
        f"| persistence {n_missing}/{len(ids)} rows ({100.0 * n_missing / max(len(ids), 1):.2f}%) "
        f"| {time.time() - t0:.0f}s",
        flush=True,
    )
    if n_missing >= 0.25 * len(ids):
        raise RuntimeError(f"HMM missing too many rows ({n_missing}/{len(ids)}); id-format mismatch suspected")
    return drift


# =====================================================================
# Asset / source discovery and prediction helpers (shared with P00).
# =====================================================================
def stamp(label: str, start: float) -> float:
    now = time.time()
    print(f"[timing] {label}={now - start:.2f}s total={now - T0:.2f}s", flush=True)
    return now


def file_hash(items: list[str]) -> str:
    return hashlib.md5(",".join(items).encode()).hexdigest()[:8]


def find_root(cands: list[Path], marker: str, label: str) -> Path:
    markers = [marker]
    # allow zip sibling for fold dirs packed by kaggle datasets create --dir-mode zip
    if marker.endswith("/fold1.txt"):
        markers.append(marker.rsplit("/", 1)[0] + ".zip")
    elif marker.endswith("fold1.txt") and "/" in marker:
        markers.append(marker.replace("/fold1.txt", ".zip"))
    for root in cands:
        for m in markers:
            if (root / m).exists():
                print(f"[asset] {label}={root} marker={m}", flush=True)
                return root
    for m in markers:
        for marker_path in glob.glob(f"/kaggle/input/**/{m}", recursive=True):
            root = Path(marker_path).parent
            print(f"[asset] {label}={root} via glob marker={m}", flush=True)
            return root
    raise FileNotFoundError(f"{label} asset not found marker={marker}")


def configure_feature_env(manifest: dict[str, object]) -> None:
    feature_env = manifest.get("public_train19_feature_env", {})
    if not isinstance(feature_env, dict):
        feature_env = {}
    defaults = {
        "LIKPF_MSEED": 8,
        "MULTISCALE": 0,
        "POSTERIOR": 0,
        "DIPFUSE": 0,
        "TRAJ": 0,
        "LINMDZ": 0,
        "GRFEATS2": 0,
        "PMF": 1,
        "REPSECTION": 0,
        "SELFCORR": 0,
        "GEOSPECTRUM": 0,
        "RATEFEAT": 0,
        "DETERMINISTIC": 0,
        "EVALCAL": 0,
        "GLOBALDECODE": 0,
        "GEOPEARSON": 0,
        "NMODES": 3,
        "MODESK": 1,
        "MODECONF": 1,
        "PNS": 48,
        "PNP": 400,
    }
    for key, value in {**defaults, **feature_env}.items():
        os.environ[str(key)] = str(value)


def materialize_source(asset_root: Path, name: str) -> Path:
    candidates = [Path(__file__).resolve().with_name(name), asset_root / name, LOCAL_ROOT / "cv" / name]
    for src in candidates:
        if src.exists():
            if str(src).startswith("/kaggle/input/"):
                dst_dir = Path("/tmp/rogii_modelb_v3_sources")
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / name
                shutil.copy2(src, dst)
                return dst
            return src
    raise FileNotFoundError(f"{name} not found")


def load_public_source(base_asset: Path):
    source_path = materialize_source(base_asset, "public_xgb_train19_source.py")
    source_dir = str(source_path.parent)
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    print(f"[source] public={source_path}", flush=True)
    return importlib.import_module("public_xgb_train19_source")



def patch_keep(k: int = 60) -> None:
    """Monkeypatch online libs so vp_score top-K uses k instead of hardcoded 24."""
    import member_path_online_lib as memb
    import sg_path_online_lib as sg
    from sg_path_online_lib import (
        PREFIX_COST_COLS,
        _entropy_norm,
        _mean_cost,
        _path_for_row,
        _softmax,
        _well_slices,
        apply_ramped_move,
        build_candidate_pool,
        build_cluster_table,
        make_typewell_sequence,
        score_clusters_with_selector,
        segmented_posterior_path,
    )

    def sg_proposal_keep(test_df, data_root, scored, well_index, path_drift, base):
        slices = _well_slices(test_df["well"].astype(str).to_numpy())
        out = np.asarray(base, dtype=np.float64).copy()
        meta_rows = []
        meta_by_wi = well_index.set_index("well_index", drop=False)
        for wi, group in scored.groupby("well_index", sort=True):
            if int(wi) not in meta_by_wi.index:
                continue
            meta = meta_by_wi.loc[int(wi)]
            wid = str(meta["well_id"])
            if wid not in slices:
                continue
            start, end = slices[wid]
            n = int(end - start)
            keep = group.sort_values(
                ["vp_score", "score_rank", "candidate_idx"], ascending=[False, True, True]
            ).head(int(k))
            if len(keep) < 2:
                continue
            paths = np.asarray([_path_for_row(row, path_drift, n) for _, row in keep.iterrows()], dtype=np.float64)
            scores = pd.to_numeric(keep["vp_score"], errors="coerce").fillna(-1e9).to_numpy(np.float64)
            try:
                tw = pd.read_csv(Path(data_root) / "test" / f"{wid}__typewell.csv")
                seq = make_typewell_sequence(tw)
            except Exception:
                seq = None
            posterior_path = segmented_posterior_path(
                paths, scores, seq, float(meta["last_known"]),
                segment_len=64, score_weight=0.15, geology_beta=0.4,
                transition_sigma=2.0, jump_sigma=18.0, temperature=1.0,
            )
            ramped = apply_ramped_move(base[start:end], posterior_path, alpha=0.64, clip=12.0)
            move = float(np.mean(np.abs(ramped - base[start:end])))
            top_scores = np.sort(scores)[::-1][: min(8, len(scores))]
            weights = _softmax(top_scores, 1.0)
            entropy = _entropy_norm(weights)
            applied = bool(entropy <= 1.01 and move <= 30.0)
            if applied:
                out[start:end] = ramped
            meta_rows.append(
                {
                    "well": wid,
                    "n_candidates": int(len(group)),
                    "n_keep": int(len(keep)),
                    "move_mae": move,
                    "cluster_entropy_norm": entropy,
                    "top_cluster_prob": float(weights[0]) if len(weights) else 1.0,
                    "applied": float(applied),
                }
            )
        return out.astype(np.float32), pd.DataFrame(meta_rows)

    def member_paths_keep(test_df, data_root, scored, clusters, well_index, path_drift, base):
        from member_path_online_lib import MEMBER_WEIGHT_NAMES, MEMBER_WEIGHTS, _cluster_metrics

        slices = _well_slices(test_df["well"].astype(str).to_numpy())
        metrics = _cluster_metrics(clusters).set_index("well_index", drop=False)
        meta_by_wi = well_index.set_index("well_index", drop=False)
        paths_out = {MEMBER_WEIGHT_NAMES[w]: np.asarray(base, dtype=np.float64).copy() for w in MEMBER_WEIGHTS}
        meta_rows = []
        for wi, group0 in scored.groupby("well_index", sort=True):
            if int(wi) not in meta_by_wi.index:
                continue
            meta = meta_by_wi.loc[int(wi)]
            wid = str(meta["well_id"])
            if wid not in slices:
                continue
            start, end = slices[wid]
            n = int(end - start)
            if n <= 0:
                continue
            entropy = float(metrics.loc[int(wi), "cluster_entropy_norm"]) if int(wi) in metrics.index else 1.0
            top_prob = float(metrics.loc[int(wi), "top_cluster_prob"]) if int(wi) in metrics.index else 0.0
            try:
                tw = pd.read_csv(Path(data_root) / "test" / f"{wid}__typewell.csv")
                seq = make_typewell_sequence(tw)
            except Exception:
                seq = None
            for weight in MEMBER_WEIGHTS:
                name = MEMBER_WEIGHT_NAMES[weight]
                group = group0.copy()
                group["vp_score"] = (
                    pd.to_numeric(group["tab_score"], errors="coerce").fillna(0.0).to_numpy(np.float64)
                    + 0.05 * pd.to_numeric(group["member_score"], errors="coerce").fillna(0.0).to_numpy(np.float64)
                    + float(weight)
                    * pd.to_numeric(group["member_tab_score"], errors="coerce").fillna(0.0).to_numpy(np.float64)
                )
                keep = group.sort_values(
                    ["vp_score", "score_rank", "candidate_idx"], ascending=[False, True, True]
                ).head(int(k))
                if len(keep) < 2:
                    continue
                cand_paths = np.asarray(
                    [_path_for_row(row, path_drift, n) for _, row in keep.iterrows()], dtype=np.float64
                )
                scores = pd.to_numeric(keep["vp_score"], errors="coerce").fillna(-1e9).to_numpy(np.float64)
                posterior_path = segmented_posterior_path(
                    cand_paths, scores, seq, float(meta["last_known"]),
                    segment_len=64, score_weight=0.15, geology_beta=0.4,
                    transition_sigma=2.0, jump_sigma=18.0, temperature=1.0,
                )
                direct_move = float(np.mean(np.abs(posterior_path - base[start:end])))
                if entropy <= 1.01 and top_prob >= 0.0 and direct_move <= 30.0:
                    paths_out[name][start:end] = apply_ramped_move(
                        base[start:end], posterior_path, alpha=0.64, clip=12.0
                    )
            meta_rows.append(
                {
                    "well": wid,
                    "n_candidates": int(len(group0)),
                    "cluster_entropy_norm": entropy,
                    "top_cluster_prob": top_prob,
                }
            )
        return {kk: vv.astype(np.float32) for kk, vv in paths_out.items()}, pd.DataFrame(meta_rows)

    def generate_sg_proposal_keep(test_df, data_root, asset_root, base_drift):
        candidates, well_index, arrays = build_candidate_pool(test_df, data_root, base_drift)
        if candidates.empty:
            raise RuntimeError("empty pool")
        clusters, clustered = build_cluster_table(candidates)
        clusters = score_clusters_with_selector(clusters, asset_root)
        scored = clustered.merge(
            clusters[["well_index", "cluster_id", "tab_score"]], on=["well_index", "cluster_id"], how="left"
        )
        scored["tab_score"] = pd.to_numeric(scored["tab_score"], errors="coerce").fillna(
            float(clusters["tab_score"].median())
        )
        scored["member_score"] = -_mean_cost(scored, PREFIX_COST_COLS, fallback=0.5)
        scored["vp_score"] = scored["tab_score"].to_numpy(np.float64) + 0.05 * scored["member_score"].to_numpy(
            np.float64
        )
        return sg_proposal_keep(test_df, data_root, scored, well_index, arrays["path_drift"], base_drift)

    memb._sg_proposal_from_scored = sg_proposal_keep
    memb._member_paths_from_scored = member_paths_keep
    sg.generate_sg_proposal = generate_sg_proposal_keep
    print(f"[patch] KEEP={k}", flush=True)


def configure_online_modules(member_asset: Path) -> None:
    for name in ["live_v2_candidate_generator.py", "sg_path_online_lib.py", "member_path_online_lib.py"]:
        path = materialize_source(member_asset, name)
        d = str(path.parent)
        if d not in sys.path:
            sys.path.insert(0, d)
    import live_v2_candidate_generator as livevp

    livevp._SURFACE_PRIOR_CACHE.clear()
    if hasattr(livevp, "VP_DIVERSE_TOPK"):
        livevp.VP_DIVERSE_TOPK = int(os.environ.get("ROGII_SGPATH_DIVERSE_TOPK", "60") or "60")
    if os.environ.get("ROGII_KEEP_SURFACE_EVENT_COSTS", "0") != "1":
        def _skip_surface_event_cost_columns(records, paths, hw, surface_tops, row_idx):
            return records
        livevp._add_surface_event_cost_columns = _skip_surface_event_cost_columns
        print("[source] skipped unused pseudo_event_* surface cost columns", flush=True)
    print(f"[source] live_v2={Path(livevp.__file__).resolve()}", flush=True)
    patch_keep(KEEP)


def make_visible_comp_root(comp_root: Path, *, max_wells: int) -> tuple[Path, list[str]]:
    test_dir = comp_root / "test"
    wells = sorted(p.name.split("__horizontal_well.csv")[0] for p in test_dir.glob("*__horizontal_well.csv"))
    if int(max_wells) <= 0:
        print(f"[visible-root] using full test root wells={len(wells)} root={comp_root}", flush=True)
        return comp_root, wells
    keep = wells[: int(max_wells)]
    if len(wells) <= len(keep):
        return comp_root, keep
    out_root = Path("/tmp/rogii_visible_modelb_v3_comp")
    if out_root.exists():
        shutil.rmtree(out_root)
    out_test = out_root / "test"
    out_test.mkdir(parents=True, exist_ok=True)
    train_src = comp_root / "train"
    if train_src.exists():
        os.symlink(train_src, out_root / "train", target_is_directory=True)
    for wid in keep:
        for suffix in ("horizontal_well", "typewell"):
            src = test_dir / f"{wid}__{suffix}.csv"
            if src.exists():
                shutil.copy2(src, out_test / src.name)
    sample = test_dir / "sample_submission.csv"
    if not sample.exists() and (comp_root / "sample_submission.csv").exists():
        sample = comp_root / "sample_submission.csv"
    if sample.exists():
        sub = pd.read_csv(sample)
        mask = sub["id"].astype(str).str.split("_").str[0].isin(keep)
        sub_visible = sub.loc[mask].copy()
        sub_visible.to_csv(out_test / "sample_submission.csv", index=False)
        sub_visible.to_csv(out_root / "sample_submission.csv", index=False)
    print(f"[visible-root] source_wells={len(wells)} keep={len(keep)} root={out_root} ids={keep}", flush=True)
    return out_root, keep


def ensure_fold_dir(root: Path, subdir: str, zip_name: str | None = None) -> Path:
    direct = root / subdir
    if sorted(direct.glob("fold*.txt")):
        return direct
    if zip_name is not None and (root / zip_name).exists():
        out_dir = Path("/tmp") / f"rogii_{subdir}"
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(root / zip_name) as zf:
            zf.extractall(out_dir)
        for cand in [out_dir / subdir, out_dir]:
            if sorted(cand.glob("fold*.txt")):
                return cand
    raise FileNotFoundError(f"no fold*.txt in {root}/{subdir}")


def predict_lgb(model_dir: Path, features: list[str], test_df: pd.DataFrame, label: str) -> np.ndarray:
    import lightgbm as lgb

    models = sorted(model_dir.glob("fold*.txt"))
    if len(models) != 5:
        raise RuntimeError(f"{label}: expected 5 fold models, found {len(models)}")
    missing = [c for c in features if c not in test_df.columns]
    if missing:
        raise RuntimeError(f"{label}: missing generated features: {missing[:30]} count={len(missing)}")
    x = test_df[features].replace([np.inf, -np.inf], np.nan).astype(np.float32, copy=False)
    pred = np.zeros(len(x), dtype=np.float64)
    for idx, model_path in enumerate(models, 1):
        booster = lgb.Booster(model_file=str(model_path))
        p = np.asarray(booster.predict(x), dtype=np.float64)
        pred += p / len(models)
        print(f"[predict:{label}] fold={idx}/5 mean={float(np.mean(p)):.6f} std={float(np.std(p)):.6f}", flush=True)
    print(f"[predict:{label}] ensemble mean={float(np.mean(pred)):.6f} std={float(np.std(pred)):.6f}", flush=True)
    return pred


def compute_warp_drift(test_df: pd.DataFrame, data_root: Path, warp_asset: Path) -> np.ndarray:
    sys.path.insert(0, str(warp_asset))
    import deploy_warp as warp

    device = "cpu"
    print(f"[warp] device={device} asset={warp_asset}", flush=True)
    models = warp.load_bundle(warp_asset / "warp_raw_bundle.pt", device)
    wells = test_df["well"].astype(str).to_numpy()
    drift = np.zeros(len(test_df), dtype=np.float32)
    unique_wells = pd.unique(wells)
    for wi, wid in enumerate(unique_wells, 1):
        mask = wells == wid
        hw = pd.read_csv(data_root / "test" / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(data_root / "test" / f"{wid}__typewell.csv")
        sample = warp.build_gr_features_one(hw, tw)
        if sample is not None:
            pred_tvt = warp.predict_ensemble(models, sample, device)
            drift[mask] = (pred_tvt - sample["last_tvt"]).astype(np.float32)
        if wi % 20 == 0 or wi == 1:
            print(f"[warp] wells={wi}/{len(unique_wells)}", flush=True)
    print(f"[warp] drift mean={float(np.mean(drift)):.6f} std={float(np.std(drift)):.6f}", flush=True)
    return drift


def add_cross_features(work: pd.DataFrame) -> list[str]:
    """Cross-source features recomputed against exp249 (public_lgb_base_d == exp249).

    Mirrors public_train19_exp249_modelb_v3.add_cross_features: the *_exp249_base
    names replace P00's *_full249_base names, and blend035_exp249sg_warpsg_d
    replaces blend035_fullsg_warpsg_d. Math is unchanged; only the anchor column
    (now exp249) and the resulting feature names differ.
    """
    cols: list[str] = []

    def add(name: str, values: np.ndarray | pd.Series) -> None:
        work[name] = np.asarray(values, dtype=np.float32)
        cols.append(name)

    sg = work["sg_prop_d"].to_numpy(np.float32)
    warp_sg = work["warp_sg_prop_d"].to_numpy(np.float32)
    memb_best = work["memb_prop_best_d"].to_numpy(np.float32)
    memb_mean = work["memb_prop_mean_d"].to_numpy(np.float32)
    exp249 = work["public_lgb_base_d"].to_numpy(np.float32)
    warp_base = work["warp_base_d"].to_numpy(np.float32)
    pf = work["pf_ancc_d"].to_numpy(np.float32)
    beam = work["beam_mean_d"].to_numpy(np.float32)
    sc = work["sc_ens_d"].to_numpy(np.float32)

    add("warp_sg_minus_sg_prop", warp_sg - sg)
    add("abs_warp_sg_minus_sg_prop", np.abs(warp_sg - sg))
    add("warp_sg_minus_memb_best", warp_sg - memb_best)
    add("abs_warp_sg_minus_memb_best", np.abs(warp_sg - memb_best))
    add("warp_sg_minus_memb_mean", warp_sg - memb_mean)
    add("abs_warp_sg_minus_memb_mean", np.abs(warp_sg - memb_mean))
    add("warp_sg_minus_exp249_base", warp_sg - exp249)
    add("abs_warp_sg_minus_exp249_base", np.abs(warp_sg - exp249))
    add("warp_sg_minus_warp_base", warp_sg - warp_base)
    add("sg_prop_minus_exp249_base", sg - exp249)

    blend035 = (0.65 * sg + 0.35 * warp_sg).astype(np.float32)
    add("blend035_exp249sg_warpsg_d", blend035)
    add("blend035_minus_exp249_base", blend035 - exp249)
    add("blend035_minus_memb_best", blend035 - memb_best)
    add("abs_blend035_minus_sg_prop", np.abs(blend035 - sg))

    stack = np.vstack([sg, warp_sg, memb_best, memb_mean, exp249, warp_base, pf, beam, sc]).astype(np.float32)
    add("src_stack_warp_sg_std", np.nanstd(stack, axis=0))
    add("src_stack_warp_sg_range", np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0))
    add("src_stack_warp_sg_mean", np.nanmean(stack, axis=0))
    print(f"[cross] added={len(cols)}", flush=True)
    return cols


def _fill_series(arr: np.ndarray | pd.Series, default: float = 85.0) -> np.ndarray:
    s = pd.Series(arr, dtype="float64")
    if s.notna().sum() == 0:
        return np.full(len(s), default, dtype=np.float64)
    return s.interpolate(limit_direction="both").ffill().bfill().fillna(default).to_numpy(np.float64)


def _prep_typewell(tw: pd.DataFrame, gr_window: int = 5) -> tuple[np.ndarray, np.ndarray]:
    tvt = pd.to_numeric(tw["TVT"], errors="coerce").to_numpy(np.float64)
    gr = _fill_series(pd.to_numeric(tw["GR"], errors="coerce"), 85.0)
    ok = np.isfinite(tvt) & np.isfinite(gr)
    tvt = tvt[ok]
    gr = gr[ok]
    order = np.argsort(tvt)
    tvt = tvt[order]
    gr = gr[order]
    if gr_window and gr_window > 1 and len(gr) >= gr_window:
        gr = pd.Series(gr).rolling(gr_window, center=True, min_periods=1).mean().to_numpy(np.float64)
    return tvt, gr


def _fit_affine(known_tvt: np.ndarray, known_gr: np.ndarray, tw_tvt: np.ndarray, tw_gr: np.ndarray) -> tuple[float, float, float]:
    mask = np.isfinite(known_tvt) & np.isfinite(known_gr)
    if int(mask.sum()) < 8 or len(tw_tvt) < 8:
        return 1.0, 0.0, 30.0
    x = np.interp(known_tvt[mask], tw_tvt, tw_gr)
    y = known_gr[mask]
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) < 16 or float(np.std(x)) < 1e-6:
        b = float(np.nanmedian(y - x)) if len(x) else 0.0
        resid = y - (x + b) if len(x) else np.asarray([30.0], dtype=np.float64)
        return 1.0, b, float(np.clip(np.nanstd(resid), 8.0, 55.0))
    a, b = np.polyfit(x, y, 1)
    for _ in range(2):
        resid = y - (a * x + b)
        med = float(np.nanmedian(resid))
        mad = float(np.nanmedian(np.abs(resid - med))) + 1e-6
        keep = np.abs(resid - med) < 4.0 * 1.4826 * mad
        if int(keep.sum()) < 16:
            break
        x = x[keep]
        y = y[keep]
        a, b = np.polyfit(x, y, 1)
    resid = y - (a * x + b)
    return float(np.clip(a, 0.35, 2.5)), float(b), float(np.clip(np.nanstd(resid), 8.0, 55.0))


def _well_slices(wells: np.ndarray) -> list[tuple[str, int, int]]:
    arr = np.asarray(wells).astype(str)
    out: list[tuple[str, int, int]] = []
    start = 0
    while start < len(arr):
        end = start + 1
        while end < len(arr) and arr[end] == arr[start]:
            end += 1
        out.append((str(arr[start]), start, end))
        start = end
    return out


def _segment_endpoints(n: int, seg_rows: int = 128, max_segments: int = 16) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    k = min(max_segments, max(1, int(np.ceil(n / max(1, seg_rows)))))
    return np.unique(np.linspace(0, n - 1, k + 1, dtype=np.int64)[1:]).astype(np.int64)


def _trajectory_cost(cand: np.ndarray, md: np.ndarray, dz: np.ndarray) -> float:
    ends = _segment_endpoints(len(cand), 128, 16)
    if len(ends) == 0:
        return 0.0
    md_s = np.r_[0.0, np.asarray(md, dtype=np.float64)[ends]]
    dz_s = np.r_[0.0, np.asarray(dz, dtype=np.float64)[ends]]
    tvt_s = np.r_[0.0, np.asarray(cand, dtype=np.float64)[ends]]
    h = np.diff(md_s)
    ok = np.isfinite(h) & (h > 1e-6)
    if int(ok.sum()) == 0:
        return 999.0
    rate = np.diff(tvt_s)[ok] / h[ok]
    drilled = -np.diff(dz_s)[ok] / h[ok]
    resid = rate - drilled
    persist = float(np.mean(np.log1p((np.diff(resid) / 0.012) ** 2))) if len(resid) > 1 else 0.0
    mag = float(np.mean(np.log1p((resid / 0.035) ** 2)))
    sign_bad = float(np.mean((np.sign(rate) != 0) & (np.sign(drilled) != 0) & (np.sign(rate) != np.sign(drilled))))
    return float(persist + 0.25 * mag + 0.30 * sign_bad)


def _datum_cost(cand: np.ndarray, gr: np.ndarray, last_tvt: float, tw_tvt: np.ndarray, tw_gr_cal: np.ndarray, sigma: float) -> float:
    n = len(cand)
    if n == 0:
        return 999.0
    idx = np.arange(0, n, 8, dtype=np.int64)
    if len(idx) == 0 or idx[-1] != n - 1:
        idx = np.r_[idx, n - 1]
    tvt_abs = float(last_tvt) + np.asarray(cand, dtype=np.float64)[idx]
    exp = np.interp(tvt_abs, tw_tvt, tw_gr_cal)
    obs = np.asarray(gr, dtype=np.float64)[idx]
    resid = obs - exp
    return float(np.nanmean(np.log1p((resid / max(float(sigma), 1e-6)) ** 2)))


def _zscore_costs(costs: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = costs.copy()
    for col in cols:
        vals = out[col].to_numpy(np.float64)
        med = float(np.nanmedian(vals))
        iqr = float(np.nanquantile(vals, 0.75) - np.nanquantile(vals, 0.25))
        scale = iqr if iqr > 1e-9 else float(np.nanstd(vals) + 1e-9)
        out[col + "_z"] = (vals - med) / scale
    return out




def apply_modelb_v3_pair_gate(
    work: pd.DataFrame,
    data_root: Path,
    gate_anchor: np.ndarray,
    modelb_v3: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Loose pair-gate: protected anchor vs ModelB-v3 challenger.

    Slot name 'full249' in costs keeps historical naming; values are the WARP35
    gate_anchor (same convention as P00).
    """
    wells = work["well"].astype(str).to_numpy()
    costs: list[dict[str, object]] = []
    for wid, start, end in _well_slices(wells):
        g = work.iloc[start:end]
        hw = pd.read_csv(data_root / "test" / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(data_root / "test" / f"{wid}__typewell.csv")
        known_mask = hw["TVT_input"].notna().to_numpy()
        known_tvt = pd.to_numeric(hw.loc[known_mask, "TVT_input"], errors="coerce").to_numpy(np.float64)
        known_gr = _fill_series(pd.to_numeric(hw.loc[known_mask, "GR"], errors="coerce"), 85.0)
        tw_tvt, tw_gr = _prep_typewell(tw, gr_window=5)
        a, b, sigma = _fit_affine(known_tvt, known_gr, tw_tvt, tw_gr)
        tw_gr_cal = a * tw_gr + b
        gr = _fill_series(g["gr"].to_numpy(np.float64), 85.0)
        md = g["md_since"].to_numpy(np.float64)
        dz = g["dz"].to_numpy(np.float64)
        last_tvt = float(g["last_tvt"].iloc[0])
        for name, arr in [("full249", gate_anchor[start:end]), ("modelb_v3", modelb_v3[start:end])]:
            costs.append(
                {
                    "well": wid,
                    "candidate": name,
                    "traj_cost": _trajectory_cost(arr, md, dz),
                    "gr_cost": _datum_cost(arr, gr, last_tvt, tw_tvt, tw_gr_cal, sigma),
                }
            )
    cost_df = _zscore_costs(pd.DataFrame(costs), ["traj_cost", "gr_cost"])
    cost_by_well = {str(w): g.copy() for w, g in cost_df.groupby("well", sort=False)}
    pred = np.asarray(gate_anchor, dtype=np.float64).copy()
    rows: list[dict[str, object]] = []
    for wid, start, end in _well_slices(wells):
        sc = cost_by_well[wid].copy()
        sc["score"] = GATE_W_TRAJ * sc["traj_cost_z"].to_numpy(np.float64) + GATE_W_GR * sc["gr_cost_z"].to_numpy(np.float64)
        ordered = sc.sort_values(["score", "candidate"], ascending=[True, True]).reset_index(drop=True)
        full_row = ordered.loc[ordered["candidate"] == "full249"].iloc[0]
        cand_row = ordered.loc[ordered["candidate"] == "modelb_v3"].iloc[0]
        top = ordered.iloc[0]
        margin = float(full_row["score"] - cand_row["score"])
        top_gap = float(ordered.iloc[1]["score"] - ordered.iloc[0]["score"])
        wins = int(float(cand_row["traj_cost_z"]) < float(full_row["traj_cost_z"]))
        wins += int(float(cand_row["gr_cost_z"]) < float(full_row["gr_cost_z"]))
        applied = (
            str(top["candidate"]) == "modelb_v3"
            and margin >= GATE_MARGIN
            and top_gap >= GATE_GAP
            and wins >= GATE_REQ_WINS
        )
        move = np.zeros(end - start, dtype=np.float64)
        if applied:
            move = GATE_ALPHA * np.clip(modelb_v3[start:end] - gate_anchor[start:end], -GATE_CAP, GATE_CAP)
            pred[start:end] = gate_anchor[start:end] + move
        rows.append(
            {
                "well": wid,
                "top_candidate": str(top["candidate"]),
                "applied": int(applied),
                "margin_vs_anchor": margin,
                "top_gap": top_gap,
                "wins": int(wins),
                "mean_abs_move": float(np.mean(np.abs(move))),
                "max_abs_move": float(np.max(np.abs(move))) if len(move) else 0.0,
                "anchor_score": float(full_row["score"]),
                "modelb_v3_score": float(cand_row["score"]),
            }
        )
    return pred.astype(np.float64), pd.DataFrame(rows)


def main() -> None:
    t = T0
    base_asset = find_root(BASE_ASSET_CANDS, "public_xgb_train19_source.py", "base_full249")
    member_asset = find_root(MEMBER_ASSET_CANDS, "member_selector_online_common_lgb.txt", "memberpath")
    final_asset = find_root(FINAL_ASSET_CANDS, FINAL_FOLD_MARKER, "modelb_v3")
    warp_asset = find_root(WARP_ASSET_CANDS, "deploy_warp.py", "warp")
    base_manifest = json.loads((base_asset / "manifest.json").read_text(encoding="utf-8"))
    manifest = json.loads((final_asset / "manifest.json").read_text(encoding="utf-8"))
    final_features = json.loads((final_asset / "feature_columns.json").read_text(encoding="utf-8"))
    base_features = json.loads((base_asset / "feature_columns.json").read_text(encoding="utf-8"))
    configure_feature_env(base_manifest)
    print(
        f"[asset] final_recipe={manifest.get('recipe')} local_cv={manifest.get('local_replay_cv_rmse') or manifest.get('local_cv_rmse')} "
        f"base_features={len(base_features)} final_features={len(final_features)} hash={file_hash(final_features)}",
        flush=True,
    )
    base_model_dir = ensure_fold_dir(base_asset, "lgb_public_train19_folds", "lgb_public_train19_folds.zip")
    final_model_dir = ensure_fold_dir(final_asset, FINAL_FOLD_DIR, f"{FINAL_FOLD_DIR}.zip")
    public = load_public_source(base_asset)
    configure_online_modules(member_asset)
    print(f"[data] DATA={public.DATA} KAGGLE={public.KAGGLE}", flush=True)
    t = stamp("asset_and_source_load", t)

    max_wells = int(os.environ.get("ROGII_MAX_TEST_WELLS", "0") or "0")
    full_data_root = public.DATA.parent if public.DATA.name == "test" else public.DATA
    if not ((full_data_root / "train").exists() and (full_data_root / "test").exists()):
        full_data_root = public.DATA.parent
    data_root, visible_wells = make_visible_comp_root(full_data_root, max_wells=max_wells)
    si, dfield = public._build_imputers(T0)
    test_df = public._build_full(data_root / "test", False, si, dfield, T0, "test")
    test_df = test_df[test_df["well"].astype(str).isin(visible_wells)].reset_index(drop=True)
    print(f"[features] visible_df={test_df.shape} wells={len(visible_wells)} ids={visible_wells}", flush=True)
    t = stamp("public_feature_build_and_filter", t)

    # 1) full249 (kept for WARP35 gate anchor)
    full249_d = predict_lgb(base_model_dir, base_features, test_df, "base_full249").astype(np.float32)
    test_df["full249_d"] = full249_d
    t = stamp("base_full249_lgb_predict", t)

    # 2) WARP
    warp_d = compute_warp_drift(test_df, data_root, warp_asset).astype(np.float32)
    test_df["warp_base_d"] = warp_d
    t = stamp("warp_predict", t)

    # 3) HMM-exp224
    hmm_d = compute_hmm_exp224_drift(test_df, data_root).astype(np.float32)
    test_df["hmm_d"] = hmm_d
    t = stamp("hmm_exp224_predict", t)

    # 4) exp249 sidecar base (ModelB-v3 feature semantics)
    exp249 = (EXP249_W_FULL249 * full249_d + EXP249_W_WARP * warp_d + EXP249_W_HMM * hmm_d).astype(np.float32)
    test_df["public_lgb_base_d"] = exp249
    print(
        f"[exp249] w=({EXP249_W_FULL249},{EXP249_W_WARP},{EXP249_W_HMM}) "
        f"mean={float(np.mean(exp249)):.6f} std={float(np.std(exp249)):.6f}",
        flush=True,
    )
    t = stamp("exp249_blend", t)

    from member_path_online_lib import build_sg_and_member_path_features
    from sg_path_online_lib import build_sg_path_features

    # 5) sg + member against exp249
    sg_side, member_side = build_sg_and_member_path_features(
        test_df, data_root, member_asset, base_source="public_lgb_base_d"
    )
    test_df = pd.concat(
        [test_df.reset_index(drop=True), sg_side.reset_index(drop=True), member_side.reset_index(drop=True)],
        axis=1,
    )
    t = stamp("sg_and_member_path_features_exp249", t)

    # 6) independent WARP-anchor sg_path
    warp_sg_side = build_sg_path_features(test_df, data_root, member_asset, base_source="warp_base_d")
    warp_sg_side = warp_sg_side.add_prefix("warp_")
    test_df = pd.concat([test_df.reset_index(drop=True), warp_sg_side.reset_index(drop=True)], axis=1)

    # 7) cross features with exp249_* names
    add_cross_features(test_df)
    t = stamp("warp_sg_path_and_cross_features", t)

    for col in ("sg_abs_move_d", "memb_prop_best_d", "memb_path_mtw4_d", "memb_candidate_disagree_std"):
        arr = pd.to_numeric(test_df[col], errors="coerce").to_numpy(float)
        print(f"[audit] {col}: mean={np.nanmean(arr):.6f} std={np.nanstd(arr):.6f}", flush=True)
    missing = [c for c in final_features if c not in test_df.columns]
    print(f"[audit] feature_missing_count={len(missing)}", flush=True)
    if missing:
        raise RuntimeError(f"feature mismatch: {missing[:40]}")

    # 8) ModelB-v3
    modelb_v3_drift = predict_lgb(final_model_dir, final_features, test_df, "modelb_v3_exp249_warpsg_rel")
    t = stamp("modelb_v3_predict", t)

    # 9) WARP35 gate anchor (uses full249, NOT exp249)
    gate_anchor = ((1.0 - WARP_WEIGHT) * full249_d.astype(np.float64) + WARP_WEIGHT * warp_d.astype(np.float64)).astype(
        np.float64
    )
    print(
        f"[warp35-anchor] weight={WARP_WEIGHT} mean={float(np.mean(gate_anchor)):.6f} "
        f"std={float(np.std(gate_anchor)):.6f} "
        f"mean_abs_vs_full249={float(np.mean(np.abs(gate_anchor - full249_d))):.6f} "
        f"mean_abs_vs_exp249={float(np.mean(np.abs(gate_anchor - exp249))):.6f}",
        flush=True,
    )
    drift, gate_diag = apply_modelb_v3_pair_gate(test_df, data_root, gate_anchor, modelb_v3_drift)
    gate_diag.to_csv(GATE_DIAG_PATH, index=False)
    print(
        f"[gate] applied={int(gate_diag['applied'].sum())}/{len(gate_diag)} "
        f"mean_abs_vs_anchor={float(np.mean(np.abs(drift - gate_anchor))):.6f} "
        f"params=alpha{GATE_ALPHA}_cap{GATE_CAP}_m{GATE_MARGIN}_g{GATE_GAP}_w{GATE_REQ_WINS}",
        flush=True,
    )

    tvt = test_df["last_tvt"].to_numpy(np.float64) + drift
    out_full = pd.DataFrame({"id": test_df["id"].to_numpy(), "tvt": tvt})
    sample_path = data_root / "sample_submission.csv"
    if not sample_path.exists():
        sample_path = data_root / "test" / "sample_submission.csv"
    sample = pd.read_csv(sample_path)
    out = sample[["id"]].merge(out_full, on="id", how="left")
    missing_pred = int(out["tvt"].isna().sum())
    if missing_pred:
        raise RuntimeError(f"submission has {missing_pred} missing predictions")
    out.to_csv(OUT_PATH, index=False)
    summary = {
        "recipe": "modelb_f3_pairgate_full249_warp_keep60_cv6408145",
        "semantic_local_cv": 6.408145,
        "modelb_f3_direct_cv": 5.675662,
        "warp35_direct_cv": 7.362776,
        "keep": KEEP,
        "anchor": "full249_warp_WARP35",
        "sidecar_base": "exp249_60_20_20",
        "warp_weight": WARP_WEIGHT,
        "exp249_weights": {
            "full249": EXP249_W_FULL249,
            "warp": EXP249_W_WARP,
            "hmm": EXP249_W_HMM,
        },
        "candidate": "modelb_f3_exp249_sgmember_warpsg_rel_keep60",
        "gate_params": {
            "alpha": GATE_ALPHA,
            "cap": GATE_CAP,
            "margin": GATE_MARGIN,
            "gap": GATE_GAP,
            "req_wins": GATE_REQ_WINS,
            "w_traj": GATE_W_TRAJ,
            "w_gr": GATE_W_GR,
        },
        "rows": int(len(out)),
        "wells": int(test_df["well"].nunique()),
        "applied_wells": int(gate_diag["applied"].sum()),
        "mean_abs_vs_anchor": float(np.mean(np.abs(drift - gate_anchor))),
        "mean_abs_vs_full249": float(np.mean(np.abs(drift - full249_d))),
        "mean_abs_vs_modelb_v3": float(np.mean(np.abs(drift - modelb_v3_drift))),
        "private_safe": "Uses official test visible columns, full hidden GR, known heel TVT_input calibration, pretrained assets, and inline HMM-exp224 only.",
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    perwell_std = float(pd.DataFrame({"well": test_df["well"].to_numpy(), "tvt": tvt}).groupby("well")["tvt"].std().median())
    print(
        f"[sanity] rows={len(out)} wells={test_df['well'].nunique()} pred_mean={float(np.nanmean(tvt)):.6f} "
        f"pred_std={float(np.nanstd(tvt)):.6f} perwell_std_med={perwell_std:.6f}",
        flush=True,
    )
    stamp("final_predict_gate_and_write", t)
    print(f"[done] wrote {OUT_PATH} summary={SUMMARY_PATH} total_elapsed={time.time() - T0:.2f}s", flush=True)


T0 = time.time()

if __name__ == "__main__":
    main()
