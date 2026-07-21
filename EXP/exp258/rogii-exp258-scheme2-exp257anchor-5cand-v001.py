#!/usr/bin/env python3
"""EXP258 (exp257-anchor, 5候補): Strict Scheme2 gate anchored on the exp257 3-arm blend.

Anchor key remains 'full249' but its VALUE is the exp257 blend:
    gate_anchor = 0.60*full249 + 0.20*film_e6(2seed) + 0.20*HMM
(= exp249 の 0.60/0.20/0.20 のまま、WARP 枠だけ exp253 の 2-seed film_e6 に差し替えた exp257 比率)

Only the anchor changes; the gate (alpha=0.70, cap=6, margin=0.75, gap=0.05, req_wins=1) and the
5-candidate pool (sg_prop, upf_sg_modelb, upf_level, modelb_v2, full249) are untouched.

★WARP 系は 2 系統を両方走らせる(役割が別):
  - predict_geom_drift (film_e6 2seed, deploy_geom)  -> アンカーの 0.20 枠 **のみ**
  - predict_warp_drift (exp207 WARP, deploy_warp)    -> modelb_v2 の入力特徴 **のみ**
    ModelB-v2 の manifest anchor_policy が "Test must use ... deployed WARP path before generating
    sidecars" / requires_warp_asset="exp207-warp ..." と明示しており、warp_base_d と warp_sg_* は
    exp207 WARP の OOF で学習済み。film_e6 を流すと train/test 分布不一致になるため据え置く。
  アンカーに入るのは film_e6 だけなので二重計上は無い。

HMM (exp224 GPU fused kernel; exp235 batched-rates bug fixed) has no trained weights and is
self-contained per well; it runs on numba.cuda (scheme2 kernel already has enable_gpu:true).

Set ROGII_MAX_TEST_WELLS to a positive number only for local smoke/runtime tests.
Set ROGII_HMM_STRICT=0 to fall back to persistence (drift_hmm=0) if GPU/HMM is unavailable.
"""

from __future__ import annotations

import glob
import hashlib
import importlib
import json
import math
import os
import shutil
import sys
import time
import warnings
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

T0 = time.time()

os.environ["MODE"] = "infer"
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("N_JOBS", os.environ.get("ROGII_N_JOBS", "4"))
os.environ.setdefault("LOG_WELL_EVERY", "1")
os.environ.setdefault("TRAIN_XGB_DEVICE", "cpu")
os.environ.setdefault("XGB_GPU_FALLBACK", "1")
os.environ.setdefault("INFER_LGB_DEVICE", "cpu")


LOCAL_ROOT = Path("/root/rogii")
LOCAL_DATASET = LOCAL_ROOT / "datasets/rogii-wellbore-geology-prediction"
LOCAL_ASSET = LOCAL_ROOT / "datasets_upload/rogii-public-train19-lgb5fold-assets"
KAGGLE_ASSET = Path("/kaggle/input/rogii-public-train19-lgb5fold-assets")
LOCAL_UPF_ASSET = LOCAL_ROOT / "datasets_upload/rogii-full249-upflevel-lgb5fold-assets-v001"
KAGGLE_UPF_ASSET = Path("/kaggle/input/rogii-full249-upflevel-lgb5fold-assets-v001")
LOCAL_SG_ASSET = LOCAL_ROOT / "datasets_upload/rogii-public-train19-sgpath-lgb5fold-assets"
KAGGLE_SG_ASSET = Path("/kaggle/input/rogii-public-train19-sgpath-lgb5fold-assets")
LOCAL_UPF_SG_MODELB_ASSET = LOCAL_ROOT / "datasets_upload/rogii-upflevel-sgpath-modelb-assets-v001"
KAGGLE_UPF_SG_MODELB_ASSET = Path("/kaggle/input/rogii-upflevel-sgpath-modelb-assets-v001")
LOCAL_WARP_ASSET = LOCAL_ROOT / "my_explainer_submissions/datasets/exp207-warp"
KAGGLE_WARP_ASSET = Path("/kaggle/input/rogii-warp-arm-v001")
LOCAL_MEMBER_ASSET = LOCAL_ROOT / "datasets_upload/rogii-online-common-memberpath-assets-v001"
KAGGLE_MEMBER_ASSET = Path("/kaggle/input/rogii-online-common-memberpath-assets-v001")
LOCAL_MODELB_ASSET = LOCAL_ROOT / "datasets_upload/rogii-modelb-v2-full249-sgmember-warpsg-assets-v001"
KAGGLE_MODELB_ASSET = Path("/kaggle/input/rogii-modelb-v2-warpsg-assets-v001")
SOURCE_NAME = "public_xgb_train19_source.py"
OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(__file__).resolve().parent

# ---- film_e6(exp253 GeomFiLM)アセット: exp257 のアンカー第2アーム ----
LOCAL_GEOM_ASSET = Path(__file__).resolve().parent.parent / "exp253"
KAGGLE_GEOM_ASSET = Path("/kaggle/input/datasets/taka3776toshi/rogii-exp253-film-e5")
# seed49 + seed777 の raw bundle(★ema ではなく raw)。env で上書き可(カンマ区切り)。
GEOM_BUNDLES = tuple(
    b.strip()
    for b in os.environ.get(
        "ROGII_GEOM_BUNDLES", "warp_film_e6_raw_bundle.pt,warp_film_e6_s777_raw_bundle.pt"
    ).split(",")
    if b.strip()
)

# exp257 3-arm anchor weights (full249 / film_e6 / HMM)。★exp249 から一切動かさない(clean A/B)。
W_F249, W_GEOM, W_HMM = 0.60, 0.20, 0.20
# HMM 実行設定(exp224/exp249/exp255 と同一)。学習済み重みなし。
HMM_CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
               sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")
HMM_BUDGET_GB = 6.0
HMM_TPB = 128
HMM_STRICT = os.environ.get("ROGII_HMM_STRICT", "1") == "1"
TOP4_ANCHOR_MODE = "exp257_3arm_anchor_scheme2_gate_5cand"
TOP4_TAU = 0.7
TOP4_ALPHA = 0.8
TOP4_CLIP = 99.0
TOP4_W_TRAJ = 1.0
TOP4_W_GR = 0.5
TOP4_W_SUPPORT = 0.2
TOP4_CANDIDATES = ("sg_prop", "upf_sg_modelb", "upf_level", "modelb_v2", "full249")

GATE_ALPHA = 0.70
GATE_CAP = 6.0
GATE_MARGIN = 0.75
GATE_GAP = 0.05
GATE_REQ_WINS = 1
GATE_W_TRAJ = 0.5
GATE_W_GR = 1.0
GATE_W_SUPPORT = 0.2

if LOCAL_DATASET.exists() and not Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction").exists():
    os.environ.setdefault("DATA_DIR", str(LOCAL_DATASET))


STRUCT_SEED = 1745
STRUCT_MOM = 0.998
STRUCT_VN = 0.002
STRUCT_PN = 0.005
STRUCT_RP = 0.1
STRUCT_RR = 0.001
STRUCT_RATE_OFFSETS = (-0.004, 0.0, 0.004)
STRUCT_RATE_CLIP = 0.08


# ============================================================================
# HMM 実装(exp224: hmm2_gpu の prep/tables + hmm2_cuda 融合カーネル, inline)
#   exp249/exp257 の 3本目アーム。学習済み重みなし・各井自己完結・numba.cuda で GPU 実行。
# ============================================================================
import numpy as np
import torch

NEG = -1.0e18


def _prep(hw, tw, step=0.20, n_rates=41, rate_span=0.10, sig_r=0.002, sig_p=0.02,
          df=4.0, emission="gauss", lam=1.0, sigma_mode="std", start_sig=0.75,
          r0_sig=0.01, band_pad=150.0, mom=0.998, rate_center="zero"):
    """run_hmm2(hmm2_cpu) の numpy 前処理を逐語再現し、FB に渡す配列/定数を返す。"""
    # ★sigma_mode は "std"(a=1,b=0 の無較正 + gs=std)しか実装していない。
    #   "mad"(affine 較正)を渡しても黙って std で走るため、sweep が「振ったつもりで振れていない」事故になる。
    if sigma_mode != "std":
        raise NotImplementedError(f'_prep は sigma_mode="std" のみ実装(渡された値: {sigma_mode!r})。'
                                  'affine 較正版が要るなら hmm2_cpu.run_hmm2 の mad 分岐を移植すること')
    tw_tvt = tw["TVT"].to_numpy(float)
    tw_gr = tw["GR"].ffill().bfill().to_numpy(float)
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0:
        return None

    # --- prefix_stats(GR affine + ir) と gs(sigma_mode="std") ---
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


def _build_tables(S):
    """遷移テーブル logM_all[T,R,R], b0_all[T,R], lp_all[T,R,5] を numpy(f64)で前計算。
    CPU _hmm2_fb の per-step lrk / b0 / lp と数式一致(OU の tot>0.9 クリップ, spe 床込み)。"""
    dm, dz, rates = S["dm"], S["dz"], S["rates"]
    sp, sig_r, sig_p, mom = S["sp"], S["sig_r"], S["sig_p"], S["mom"]
    T, R = len(dm), len(rates)
    sr = rates[1] - rates[0]
    logM = np.full((T, R, R), NEG, np.float64)
    b0 = np.zeros((T, R), np.int64)
    lp = np.zeros((T, R, 5), np.float64)
    ridx = np.arange(R)
    for t in range(T):
        v_r = (sig_r * np.sqrt(dm[t]) / sr) ** 2
        m_r = -(1.0 - mom) * rates * dm[t] / sr            # [R]
        pp = 0.5 * (v_r + m_r); pm = 0.5 * (v_r - m_r)
        pp = np.maximum(pp, 1e-12); pm = np.maximum(pm, 1e-12)
        tot = pp + pm
        big = tot > 0.9
        pp = np.where(big, pp * 0.9 / tot, pp)
        pm = np.where(big, pm * 0.9 / tot, pm)
        mid = 1.0 - pp - pm
        # logM[r, r+1]=log(pp)  ; logM[r,r]=log(mid) ; logM[r,r-1]=log(pm)
        up = ridx[:-1]      # r with r+1 valid
        logM[t, up, up + 1] = np.log(pp[up])
        logM[t, ridx, ridx] = np.log(mid)
        dn = ridx[1:]       # r with r-1 valid
        logM[t, dn, dn - 1] = np.log(pm[dn])
        # position
        spe = sig_p if sig_p > 0.35 * sp else 0.35 * sp
        mu = rates * dm[t] - dz[t]                          # [R]
        b0t = np.floor(mu / sp + 0.5).astype(np.int64)      # [R]
        k = np.arange(5)
        d = (b0t[:, None] - 2 + k[None, :]) * sp - mu[:, None]   # [R,5]
        lpt = -0.5 * (d / spe) ** 2
        lpt = lpt - _lse_np(lpt, axis=1, keepdims=True)     # normalize over k
        b0[t] = b0t; lp[t] = lpt
    return logM, b0, lp


def _lse_np(a, axis, keepdims=False):
    mx = np.max(a, axis=axis, keepdims=True)
    out = mx + np.log(np.sum(np.exp(a - mx), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def _fb_torch(S, logM_all, b0_all, lp_all, device):
    """B=1 forward-backward。alpha[T,P,R] 全保持。mean[T] を返す。"""
    dev = torch.device(device)
    f32 = torch.float32
    em = torch.from_numpy(S["em"]).to(dev, f32)              # [T,P]
    grid = torch.from_numpy(S["grid"]).to(dev, f32)          # [P]
    rates = S["rates"]
    T, P = em.shape
    R = len(rates)
    lam = S["lam"]
    logM = torch.from_numpy(logM_all).to(dev, f32)           # [T,R,R]
    b0 = torch.from_numpy(b0_all).to(dev)                    # [T,R] long
    lp = torch.from_numpy(lp_all).to(dev, f32)               # [T,R,5]

    p_idx = torch.arange(P, device=dev).view(P, 1, 1)        # [P,1,1]
    koff = torch.arange(5, device=dev).view(1, 1, 5)         # [1,1,5]

    # --- init A0[P,R] ---
    dpos = (torch.arange(P, device=dev, dtype=f32) - S["start_p"]) * S["sp"]
    lp0 = -0.5 * (dpos / S["start_sig"]) ** 2                # [P]
    skip = lp0 < -60.0
    rate_term = -0.5 * ((torch.from_numpy(rates).to(dev, f32) - S["r0"]) / S["r0_sig"]) ** 2  # [R]
    A = lp0[:, None] + rate_term[None, :]                    # [P,R]
    A = torch.where(skip[:, None], torch.full_like(A, NEG), A)

    alpha = torch.empty((T, P, R), device=dev, dtype=f32)

    # ---------- forward ----------
    for t in range(T):
        # rate mix: tmp[p,r2] = logsumexp_r (A[p,r] + logM[t,r,r2])
        tmp = torch.logsumexp(A.unsqueeze(-1) + logM[t].unsqueeze(0), dim=1)   # [P,R]
        # position shift: src p1 = p2 - (b0-2+k)
        shifts = b0[t].view(1, R, 1) - 2 + koff              # [1,R,5]
        src = p_idx - shifts                                 # [P,R,5]
        valid = (src >= 0) & (src < P)
        src_cl = src.clamp(0, P - 1)
        gathered = torch.gather(tmp.unsqueeze(-1).expand(P, R, 5), 0, src_cl)  # [P,R,5]
        val = gathered + lp[t].unsqueeze(0)                  # + lp[r2,k]
        val = val.masked_fill(~valid, NEG)
        cur = torch.logsumexp(val, dim=2) + lam * em[t].unsqueeze(-1)          # [P,R]
        A = cur
        alpha[t] = cur

    # ---------- backward ----------
    mean = torch.empty(T, device=dev, dtype=f32)
    beta = torch.zeros((P, R), device=dev, dtype=f32)
    logjoint = torch.logsumexp(alpha[T - 1] + beta, dim=-1)  # [P]
    mean[T - 1] = (torch.softmax(logjoint, dim=-1) * grid).sum()
    for t in range(T - 1, 0, -1):
        contrib = lam * em[t].unsqueeze(-1) + beta           # [P,R] (em at p2)
        shifts = b0[t].view(1, R, 1) - 2 + koff              # [1,R,5]
        src2 = p_idx + shifts                                # [P,R,5] p2 = p1 + shift
        valid = (src2 >= 0) & (src2 < P)
        src2_cl = src2.clamp(0, P - 1)
        gathered = torch.gather(contrib.unsqueeze(-1).expand(P, R, 5), 0, src2_cl)  # [P,R,5]
        val = gathered + lp[t].unsqueeze(0)
        val = val.masked_fill(~valid, NEG)
        btmp = torch.logsumexp(val, dim=2)                   # [P,R]
        # rate: bcur[p,r] = logsumexp_r2 (btmp[p,r2] + logM[t,r,r2])
        bcur = torch.logsumexp(btmp.unsqueeze(1) + logM[t].unsqueeze(0), dim=2)     # [P,R]
        beta = bcur
        logjoint = torch.logsumexp(alpha[t - 1] + beta, dim=-1)
        mean[t - 1] = (torch.softmax(logjoint, dim=-1) * grid).sum()

    return mean.detach().to("cpu").numpy().astype(np.float64)


def run_hmm2_gpu(hw, tw, device="mps", **cfg):
    S = _prep(hw, tw, **cfg)
    out = hw["TVT_input"].to_numpy(float).copy()
    if S is None:
        return dict(pred=out)
    logM_all, b0_all, lp_all = _build_tables(S)
    mean = _fb_torch(S, logM_all, b0_all, lp_all, device)
    out[S["ev_index"]] = mean
    return dict(pred=out, mean_eval=mean, ev_index=S["ev_index"])


# =====================================================================
# v1: batched forward-backward (ragged T via identity-pad, ragged P via per-well Pw mask)
# =====================================================================
def _identity_pad_tables(S, T_max, R):
    """1井の実テーブル(_build_tables)を T_max まで恒等遷移で右パッド。
    恒等ステップ: rate=対角のみ0, pos=k2(shift0)のみ0, em=0 → メッセージ不変(短井の余剰ステップを無害化)。"""
    logM, b0, lp = _build_tables(S)               # [Tw,R,R],[Tw,R],[Tw,R,5]
    Tw = logM.shape[0]
    LM = np.full((T_max, R, R), NEG, np.float64)
    LM[:Tw] = logM
    if Tw < T_max:
        idx = np.arange(R)
        LM[Tw:, idx, idx] = 0.0                    # identity rate kernel
    B0 = np.zeros((T_max, R), np.int64); B0[:Tw] = b0
    LP = np.full((T_max, R, 5), NEG, np.float64); LP[:Tw] = lp
    if Tw < T_max:
        LP[Tw:, :, 2] = 0.0                        # delta at k=2 => shift 0
    return LM, B0, LP, Tw


def _fb_torch_batch(S_list, device):
    """B井を一括で forward-backward。各井の mean(長さ Tw)を list で返す。alpha[T_max,B,P_max,R] 全保持。"""
    dev = torch.device(device); f32 = torch.float32
    B = len(S_list)
    Tw = [len(S["dm"]) for S in S_list]
    Pw = [S["em"].shape[1] for S in S_list]
    R = len(S_list[0]["rates"])
    T_max, P_max = max(Tw), max(Pw)
    sp = S_list[0]["sp"]; lam = S_list[0]["lam"]

    em = np.zeros((B, T_max, P_max), np.float32)   # 0=時刻パッド(emission無), 位置パッドは後で NEG
    LM = np.empty((B, T_max, R, R), np.float32)
    B0 = np.empty((B, T_max, R), np.int64)
    LP = np.empty((B, T_max, R, 5), np.float32)
    grid = np.zeros((B, P_max), np.float32)
    start_p = np.zeros(B, np.float32); r0 = np.zeros(B, np.float32)
    rates_np = np.empty((B, R), np.float64)        # ★rates は井ごと(span=max(rate_span,|ir|+0.04))
    for b, S in enumerate(S_list):
        lm, b0, lpp, tw = _identity_pad_tables(S, T_max, R)
        LM[b] = lm; B0[b] = b0; LP[b] = lpp
        em[b, :, Pw[b]:] = NEG                      # 位置パッド(p>=Pw)は全 t で NEG
        em[b, :tw, :Pw[b]] = S["em"]
        grid[b, :Pw[b]] = S["grid"]
        start_p[b] = S["start_p"]; r0[b] = S["r0"]
        rates_np[b] = S["rates"]
    start_sig = S_list[0]["start_sig"]; r0_sig = S_list[0]["r0_sig"]
    rates = torch.from_numpy(rates_np).to(dev, f32)   # [B,R]

    em = torch.from_numpy(em).to(dev, f32)         # [B,T,P]
    LM = torch.from_numpy(LM).to(dev, f32)         # [B,T,R,R]
    B0 = torch.from_numpy(B0).to(dev)              # [B,T,R]
    LP = torch.from_numpy(LP).to(dev, f32)         # [B,T,R,5]
    grid = torch.from_numpy(grid).to(dev, f32)     # [B,P]
    Pw_t = torch.tensor(Pw, device=dev).view(B, 1, 1, 1)
    p_idx = torch.arange(P_max, device=dev).view(1, P_max, 1, 1)
    koff = torch.arange(5, device=dev).view(1, 1, 1, 5)

    # init A0[B,P,R]
    pcol = torch.arange(P_max, device=dev, dtype=f32).view(1, P_max)
    dpos = (pcol - torch.from_numpy(start_p).to(dev, f32).view(B, 1)) * sp      # [B,P]
    lp0 = -0.5 * (dpos / start_sig) ** 2
    skip = lp0 < -60.0
    rate_term = -0.5 * ((rates - torch.from_numpy(r0).to(dev, f32).view(B, 1)) / r0_sig) ** 2  # [B,R] ★per-well rates
    A = lp0[:, :, None] + rate_term[:, None, :]                                 # [B,P,R]
    ppad = torch.arange(P_max, device=dev).view(1, P_max) >= Pw_t.view(B, 1)    # [B,P]
    A = torch.where((skip | ppad)[:, :, None], torch.full_like(A, NEG), A)

    alpha = torch.empty((T_max, B, P_max, R), device=dev, dtype=f32)

    def pos_gather(src_field, b0t, add_field):
        """src_field[B,P,R] を per-column shift で 5-tap gather。add_field[B,P] を最後に足す。forward用(src=p2-shift)。"""
        shifts = b0t.view(B, 1, R, 1) - 2 + koff              # [B,1,R,5]
        src = p_idx - shifts                                  # [B,P,R,5]
        valid = (src >= 0) & (src < Pw_t)
        src_cl = src.clamp(0, P_max - 1)
        g = torch.gather(src_field.unsqueeze(-1).expand(B, P_max, R, 5), 1, src_cl)
        return g, valid

    # ---------- forward ----------
    for t in range(T_max):
        tmp = torch.logsumexp(A.unsqueeze(-1) + LM[:, t].unsqueeze(1), dim=2)   # [B,P,R]
        g, valid = pos_gather(tmp, B0[:, t], None)
        val = (g + LP[:, t].unsqueeze(1)).masked_fill(~valid, NEG)
        cur = torch.logsumexp(val, dim=3) + lam * em[:, t].unsqueeze(-1)        # [B,P,R]
        A = cur; alpha[t] = cur

    # ---------- backward ----------
    mean = torch.empty((T_max, B), device=dev, dtype=f32)
    var = torch.empty((T_max, B), device=dev, dtype=f32)

    def readout(t, beta):
        lj = torch.logsumexp(alpha[t] + beta, dim=-1)         # [B,P]
        w = torch.softmax(lj, dim=-1)                         # [B,P]
        m = (w * grid).sum(-1)
        v = (w * grid ** 2).sum(-1) - m ** 2
        mean[t] = m; var[t] = v

    beta = torch.zeros((B, P_max, R), device=dev, dtype=f32)
    readout(T_max - 1, beta)
    for t in range(T_max - 1, 0, -1):
        contrib = lam * em[:, t].unsqueeze(-1) + beta         # [B,P,R]
        shifts = B0[:, t].view(B, 1, R, 1) - 2 + koff         # [B,1,R,5]
        src2 = p_idx + shifts                                 # p2 = p1 + shift
        valid = (src2 >= 0) & (src2 < Pw_t)
        src2_cl = src2.clamp(0, P_max - 1)
        g = torch.gather(contrib.unsqueeze(-1).expand(B, P_max, R, 5), 1, src2_cl)
        btmp = torch.logsumexp((g + LP[:, t].unsqueeze(1)).masked_fill(~valid, NEG), dim=3)  # [B,P,R]
        bcur = torch.logsumexp(btmp.unsqueeze(2) + LM[:, t].unsqueeze(1), dim=3)             # [B,P,R]
        beta = bcur
        readout(t - 1, beta)

    mean = mean.detach().to("cpu").numpy()
    std = np.sqrt(np.maximum(var.detach().to("cpu").numpy(), 0.0))
    return [(mean[:Tw[b], b].astype(np.float64), std[:Tw[b], b].astype(np.float64)) for b in range(B)]


def run_batch(hw_tw_list, device="mps", **cfg):
    """[(wid,hw,tw),...] を一括処理。 {wid: dict(pred, mean_eval, std_eval, ev_index)} を返す。"""
    preps, keep = [], []
    for wid, hw, tw in hw_tw_list:
        S = _prep(hw, tw, **cfg)
        if S is not None:
            S["_wid"] = wid; S["_out"] = hw["TVT_input"].to_numpy(float).copy()
            preps.append(S); keep.append(wid)
    if not preps:
        return {}
    res = _fb_torch_batch(preps, device)
    out = {}
    for S, (mean, std) in zip(preps, res):
        o = S["_out"].copy(); o[S["ev_index"]] = mean
        out[S["_wid"]] = dict(pred=o, mean_eval=mean, std_eval=std, ev_index=S["ev_index"])
    return out


# ---------------- numba.cuda kernels ----------------
"""
exp224 v2: exp223 HMM forward-backward を numba.cuda 融合カーネルで高速化(PF流儀 = exp180/181)。

設計:
- 井をバッチ [B,P,R]。時刻T のみ逐次(kernel-per-step)。各ステップの P×R 格子更新を全スレッド並列。
- ★forward/backward とも「1ステップ=1融合カーネル」: 出力セル(p2,r2)ごとに 15項(5 pos-tap × 3 rate)を
  直接 gather して logsumexp(中間 tmp バッファ不要=launch/mem 最小)。PF が 1井=1スレッドで T ループを1カーネルに
  畳んだのと同趣旨(HMMは格子 reduction のため kernel-per-step だが融合で launch を最小化)。
- ragged T = 恒等パッド(短井の余剰ステップ無害化), ragged P = per-well Pw マスク。テーブルは f64→f32、メッセージ f32。
- ALPHA[T+1,B,P,R]: ALPHA[0]=init, ALPHA[s+1]=forward step s。marginal(index t)は ALPHA[t+1]+beta[t]。

実速度・full-773 CV等価は Kaggle T4 で測る(ローカルNVIDIA無し)。カーネル論理は verify_cuda.py が
小さな合成ケースで numpy 参照と CUDASIM 突合して検証。
"""
import numpy as np
from numba import cuda
import math

NEG = np.float32(-1.0e18)



def _batch_arrays(S_list):
    """S_list(prep dict list)から batched numpy 配列 + A0 を組む(torch _fb_torch_batch と同一構成)。"""
    B = len(S_list)
    Tw = [len(S["dm"]) for S in S_list]
    Pw = [S["em"].shape[1] for S in S_list]
    R = len(S_list[0]["rates"])
    T_max, P_max = max(Tw), max(Pw)
    sp = S_list[0]["sp"]; lam = S_list[0]["lam"]
    start_sig = S_list[0]["start_sig"]; r0_sig = S_list[0]["r0_sig"]
    # ★rates は井ごと(span=max(rate_span,|ir|+0.04) が ir 依存, 773中27井で 0.11/0.12)。
    #   A0 の rate 事前は必ず S["rates"] を使う(先頭井の格子を流用すると初期dipが誤セルに載る)。

    em = np.zeros((B, T_max, P_max), np.float32)
    LM = np.empty((B, T_max, R, R), np.float32)
    B0 = np.empty((B, T_max, R), np.int32)
    LP = np.empty((B, T_max, R, 5), np.float32)
    grid = np.zeros((B, P_max), np.float32)
    A0 = np.full((B, P_max, R), NEG, np.float32)
    for b, S in enumerate(S_list):
        lm, b0, lpp, tw = _identity_pad_tables(S, T_max, R)
        LM[b] = lm; B0[b] = b0.astype(np.int32); LP[b] = lpp
        em[b, :, Pw[b]:] = NEG
        em[b, :tw, :Pw[b]] = S["em"]
        grid[b, :Pw[b]] = S["grid"]
        # init A0[p,r]
        pcol = np.arange(Pw[b])
        dpos = (pcol - S["start_p"]) * sp
        lp0 = -0.5 * (dpos / start_sig) ** 2
        skip = lp0 < -60.0
        rterm = -0.5 * ((S["rates"].astype(np.float64) - S["r0"]) / r0_sig) ** 2  # [R] ★井ごとの rates
        a0 = lp0[:, None] + rterm[None, :]
        a0[skip, :] = NEG
        A0[b, :Pw[b], :] = a0.astype(np.float32)
    return dict(em=em, LM=LM, B0=B0, LP=LP, grid=grid, A0=A0,
                Pw=np.array(Pw, np.int32), Tw=Tw, B=B, T_max=T_max, P_max=P_max, R=R, lam=np.float32(lam))


# ======================= CUDA kernels =======================
@cuda.jit
def _fwd_kernel(ALPHA, s, LM, B0, LP, em, Pw, lam):
    """ALPHA[s] -> ALPHA[s+1]。cur[b,p2,r2] = lam*em[b,s,p2] + logsumexp_{k,r}(ALPHA[s,b,p1,r]+logM[b,s,r,r2]+lp[b,s,r2,k]),
    p1 = p2-(b0-2+k), r in {r2-1,r2,r2+1}。"""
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
    """bcur[b,p,r] = logsumexp_{r2,k}( logM[b,t,r,r2] + lp[b,t,r2,k] + lam*em[b,t,p2] + beta_in[b,p2,r2] ),
    p2 = p+(b0[r2]-2+k), r2 in {r-1,r,r+1}。beta_out=bcur。"""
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
    """logjoint[b,p] = logsumexp_r( ALPHA[ai,b,p,r] + beta[b,p,r] )。p>=Pw は NEG。"""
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
    """1スレッド=1井。softmax_p(logjoint)・加重平均/分散 → mean_out[ti,b], var_out[ti,b]。"""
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


# ======================= host driver =======================
def run_batch_cuda(S_list, tpb=128):
    A = _batch_arrays(S_list)
    B, T, P, R = A["B"], A["T_max"], A["P_max"], A["R"]
    # ALPHA[0]=init, ALPHA[s+1]=forward step s(1..T は全て kernel が書く)。
    # ★ホスト側に (T+1,B,P,R) を確保して丸ごと H2D すると、**未初期化の ~8GB を毎バケット転送**する
    #   (773井1configで ~940GB の PCIe トラフィック + ホスト RSS 8GB スパイク)。
    #   device 上で確保し、A0 スライスだけ転送する。数値は完全に同一(t>=1 は必ず上書きされる)。
    try:
        d_alpha = cuda.device_array((T + 1, B, P, R), np.float32)
        d_alpha[0].copy_to_device(np.ascontiguousarray(A["A0"]))
    except Exception:   # 万一の numba API 差異でも 8h ラン全体を落とさない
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
    # marginal at T-1: ALPHA[T] + beta0
    _logjoint_kernel[blk2, tpb](d_alpha, T, d_beta, d_lj, d_Pw)
    _readout_kernel[blkB, tpb](d_lj, d_grid, d_mean, d_var, T - 1, d_Pw)
    cur, nxt = d_beta, d_beta2
    for t in range(T - 1, 0, -1):
        _bwd_kernel[blk, tpb](cur, nxt, t, d_LM, d_B0, d_LP, d_em, d_Pw, lam)
        cur, nxt = nxt, cur
        _logjoint_kernel[blk2, tpb](d_alpha, t, cur, d_lj, d_Pw)   # ALPHA[t] + beta[t-1]
        _readout_kernel[blkB, tpb](d_lj, d_grid, d_mean, d_var, t - 1, d_Pw)

    mean = d_mean.copy_to_host(); var = d_var.copy_to_host()
    std = np.sqrt(np.maximum(var, 0.0))
    Tw = A["Tw"]
    return [(mean[:Tw[b], b].astype(np.float64), std[:Tw[b], b].astype(np.float64)) for b in range(B)]


def run_batch(hw_tw_list, tpb=128, **cfg):
    preps = []
    for wid, hw, tw in hw_tw_list:
        S = _prep(hw, tw, **cfg)
        if S is not None:
            S["_wid"] = wid; S["_out"] = hw["TVT_input"].to_numpy(float).copy()
            preps.append(S)
    if not preps:
        return {}
    res = run_batch_cuda(preps, tpb=tpb)
    out = {}
    for S, (mean, std) in zip(preps, res):
        o = S["_out"].copy(); o[S["ev_index"]] = mean
        out[S["_wid"]] = dict(pred=o, mean_eval=mean, std_eval=std, ev_index=S["ev_index"])
    return out


@dataclass(frozen=True)
class FamilyConfig:
    name: str
    prior: float
    tau: float
    n_seeds: int
    n_particles: int
    obs_power: float
    resamp_frac: float
    rate_noise_scale: float = 1.0
    resample_rate_noise_scale: float = 1.0
    init_rate_noise_scale: float = 1.0
    init_pos_noise_scale: float = 1.0
    early_rate_noise_scale: float = 1.0
    early_rate_frac: float = 0.0


FAMILIES = (
    FamilyConfig("struct", 1.0 / 6.0, 3.0, 16, 120, 1.00, 0.50),
    FamilyConfig("softobs", 1.0 / 6.0, 3.0, 32, 300, 0.55, 0.35),
    FamilyConfig("rate075", 1.0 / 3.0, 8.0, 16, 120, 0.60, 0.35, rate_noise_scale=0.75, resample_rate_noise_scale=0.75),
    FamilyConfig(
        "starttight",
        1.0 / 3.0,
        8.0,
        16,
        120,
        0.60,
        0.35,
        rate_noise_scale=0.75,
        resample_rate_noise_scale=0.75,
        init_rate_noise_scale=0.50,
        init_pos_noise_scale=0.75,
        early_rate_noise_scale=0.55,
        early_rate_frac=0.25,
    ),
)

UPF_FEATURES = [
    "upf_path_d",
    "upf_level_d",
    "upf_level_vs_full249_base",
    "upf_level_vs_pf_ancc",
    "upf_mode_std",
    "upf_mode_range",
    "upf_entropy",
    "upf_top_prob",
    "upf_top2_gap_ft",
    "upf_neartie_10_25",
]


def stamp(label: str, start: float) -> float:
    now = time.time()
    print(f"[timing] {label}={now - start:.2f}s total={now - T0:.2f}s", flush=True)
    return now


def file_hash(items: list[str]) -> str:
    return hashlib.md5(",".join(items).encode()).hexdigest()[:8]


def find_comp_root() -> Path:
    candidates = [
        Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction"),
        Path("/kaggle/input/rogii-wellbore-geology-prediction"),
        Path(os.environ.get("DATA_DIR", "")),
        LOCAL_DATASET,
    ]
    for root in candidates:
        if root and (root / "train").exists() and (root / "test").exists():
            return root
    raise FileNotFoundError("competition data root not found")


def make_visible_comp_root(comp_root: Path, max_wells: int) -> tuple[Path, list[str]]:
    test_dir = comp_root / "test"
    wells = sorted(p.name.split("__horizontal_well.csv")[0] for p in test_dir.glob("*__horizontal_well.csv"))
    keep = wells[: int(max_wells)]
    if len(keep) == len(wells):
        print(f"[visible-root] source already has {len(keep)} test wells: {keep}", flush=True)
        return comp_root, keep

    out_root = Path("/tmp/rogii_visible_upflevel_comp")
    if out_root.exists():
        shutil.rmtree(out_root)
    out_test = out_root / "test"
    out_test.mkdir(parents=True, exist_ok=True)
    os.symlink(comp_root / "train", out_root / "train", target_is_directory=True)
    for wid in keep:
        for suffix in ("horizontal_well", "typewell"):
            src = test_dir / f"{wid}__{suffix}.csv"
            if src.exists():
                shutil.copy2(src, out_test / src.name)
    sample = comp_root / "sample_submission.csv"
    if not sample.exists():
        sample = test_dir / "sample_submission.csv"
    if sample.exists():
        sub = pd.read_csv(sample)
        mask = sub["id"].astype(str).str.split("_").str[0].isin(keep)
        sub_visible = sub.loc[mask].copy()
        sub_visible.to_csv(out_root / "sample_submission.csv", index=False)
        sub_visible.to_csv(out_test / "sample_submission.csv", index=False)
    print(f"[visible-root] source_wells={len(wells)} keep={len(keep)} root={out_root} ids={keep}", flush=True)
    return out_root, keep


def find_asset_root() -> Path:
    candidates = []
    env_asset = os.environ.get("ROGII_PUBLIC_TRAIN19_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend([KAGGLE_ASSET, LOCAL_ASSET])
    for root in candidates:
        if (root / "feature_columns.json").exists() and (root / "manifest.json").exists():
            return root
    for fj in glob.glob("/kaggle/input/**/feature_columns.json", recursive=True):
        root = Path(fj).parent
        mani = root / "manifest.json"
        if not mani.exists():
            continue
        try:
            recipe = json.loads(mani.read_text(encoding="utf-8")).get("recipe", "")
        except Exception:
            recipe = ""
        if recipe == "public_train19_features_lgb_5fold_raw_drift":
            return root
    raise FileNotFoundError("public train19 LGB asset root not found")


def find_upf_asset_root() -> Path:
    candidates = []
    env_asset = os.environ.get("ROGII_UPFLEVEL_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend([KAGGLE_UPF_ASSET, LOCAL_UPF_ASSET])
    for root in candidates:
        if (root / "feature_columns.json").exists() and (root / "manifest.json").exists():
            try:
                recipe = json.loads((root / "manifest.json").read_text(encoding="utf-8")).get("recipe", "")
            except Exception:
                recipe = ""
            if recipe == "full249_plus_upf_level10_cached_gap6_lgb5fold":
                return root
    for fj in glob.glob("/kaggle/input/**/feature_columns.json", recursive=True):
        root = Path(fj).parent
        mani = root / "manifest.json"
        if not mani.exists():
            continue
        try:
            recipe = json.loads(mani.read_text(encoding="utf-8")).get("recipe", "")
        except Exception:
            recipe = ""
        if recipe == "full249_plus_upf_level10_cached_gap6_lgb5fold":
            return root
    raise FileNotFoundError("full249+UPF final LGB asset root not found")


def find_sg_asset_root() -> Path:
    candidates = []
    env_asset = os.environ.get("ROGII_SGPATH_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend([KAGGLE_SG_ASSET, LOCAL_SG_ASSET])
    for root in candidates:
        if (root / "sg_path_online_lib.py").exists() and (root / "live_v2_candidate_generator.py").exists():
            return root
    for src in glob.glob("/kaggle/input/**/sg_path_online_lib.py", recursive=True):
        root = Path(src).parent
        if (root / "live_v2_candidate_generator.py").exists():
            return root
    raise FileNotFoundError("sg_path online asset root not found")


def find_upf_sg_modelb_asset_root() -> Path:
    candidates = []
    env_asset = os.environ.get("ROGII_UPF_SG_MODELB_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend([KAGGLE_UPF_SG_MODELB_ASSET, LOCAL_UPF_SG_MODELB_ASSET])
    for root in candidates:
        if (root / "feature_columns.json").exists() and (root / "manifest.json").exists():
            try:
                recipe = json.loads((root / "manifest.json").read_text(encoding="utf-8")).get("recipe", "")
            except Exception:
                recipe = ""
            if recipe == "full249_upf_level10_gap6_anchor_sgpath_modelb_lgb5fold":
                return root
    for fj in glob.glob("/kaggle/input/**/feature_columns.json", recursive=True):
        root = Path(fj).parent
        mani = root / "manifest.json"
        if not mani.exists():
            continue
        try:
            recipe = json.loads(mani.read_text(encoding="utf-8")).get("recipe", "")
        except Exception:
            recipe = ""
        if recipe == "full249_upf_level10_gap6_anchor_sgpath_modelb_lgb5fold":
            return root
    raise FileNotFoundError("UPF sg_path Model-B asset root not found")


def find_warp_asset_root() -> Path:
    candidates = []
    env_asset = os.environ.get("ROGII_WARP_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend(
        [
            KAGGLE_WARP_ASSET,
            Path("/kaggle/input/datasets/yiyu0716/rogii-warp-arm-v001"),
            LOCAL_WARP_ASSET,
        ]
    )
    for root in candidates:
        if (root / "deploy_warp.py").exists() and (root / "warp_raw_bundle.pt").exists():
            return root
    for marker in glob.glob("/kaggle/input/**/deploy_warp.py", recursive=True):
        root = Path(marker).parent
        if (root / "warp_raw_bundle.pt").exists():
            return root
    raise FileNotFoundError("WARP asset root not found (deploy_warp.py + warp_raw_bundle.pt)")


def find_member_asset_root() -> Path:
    candidates = []
    env_asset = os.environ.get("ROGII_MEMBER_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend(
        [
            KAGGLE_MEMBER_ASSET,
            Path("/kaggle/input/datasets/yiyu0716/rogii-online-common-memberpath-assets-v001"),
            LOCAL_MEMBER_ASSET,
        ]
    )
    for root in candidates:
        if (root / "member_selector_online_common_lgb.txt").exists() or (root / "member_path_online_lib.py").exists():
            return root
    for marker in glob.glob("/kaggle/input/**/member_path_online_lib.py", recursive=True):
        return Path(marker).parent
    raise FileNotFoundError("online common memberpath asset root not found")


def find_modelb_asset_root() -> Path:
    candidates = []
    env_asset = os.environ.get("ROGII_MODELB_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend(
        [
            KAGGLE_MODELB_ASSET,
            Path("/kaggle/input/datasets/yiyu0716/rogii-modelb-v2-warpsg-assets-v001"),
            Path("/kaggle/input/rogii-modelb-v2-full249-sgmember-warpsg-assets-v001"),
            LOCAL_MODELB_ASSET,
        ]
    )
    for root in candidates:
        folds = root / "final_lgb_modelb_v2_warpsg_rel_folds"
        if (root / "feature_columns.json").exists() and (
            folds.exists() or (root / "final_lgb_modelb_v2_warpsg_rel_folds.zip").exists()
        ):
            return root
    for fj in glob.glob("/kaggle/input/**/feature_columns.json", recursive=True):
        root = Path(fj).parent
        if (root / "final_lgb_modelb_v2_warpsg_rel_folds").exists() or (
            root / "final_lgb_modelb_v2_warpsg_rel_folds.zip"
        ).exists():
            return root
    raise FileNotFoundError("ModelB-v2 warpsg asset root not found")


def ensure_modelb_model_dir(asset_root: Path) -> Path:
    direct = asset_root / "final_lgb_modelb_v2_warpsg_rel_folds"
    if sorted(direct.glob("fold*.txt")):
        return direct
    zpath = asset_root / "final_lgb_modelb_v2_warpsg_rel_folds.zip"
    if zpath.exists():
        out_dir = Path("/tmp/rogii_modelb_v2_warpsg_folds")
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(out_dir)
        for cand in (out_dir / "final_lgb_modelb_v2_warpsg_rel_folds", out_dir):
            if sorted(cand.glob("fold*.txt")):
                return cand
    raise FileNotFoundError(f"no ModelB-v2 fold*.txt under {asset_root}")


def materialize_member_source(asset_root: Path, name: str) -> Path:
    candidates = [Path(__file__).resolve().with_name(name), asset_root / name, LOCAL_MEMBER_ASSET / name]
    for src in candidates:
        if src.exists():
            if str(src).startswith("/kaggle/input/"):
                dst_dir = Path("/tmp/rogii_memberpath_sources")
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / name
                shutil.copy2(src, dst)
                return dst
            return src
    raise FileNotFoundError(f"{name} not found in member asset root {asset_root}")


def configure_member_modules(asset_root: Path) -> None:
    for name in ("live_v2_candidate_generator.py", "sg_path_online_lib.py", "member_path_online_lib.py"):
        path = materialize_member_source(asset_root, name)
        d = str(path.parent)
        if d not in sys.path:
            sys.path.insert(0, d)
        # Force re-import from this asset when switching between member vs UPF sg libs.
        mod = name.replace(".py", "")
        if mod in sys.modules:
            del sys.modules[mod]
    print(f"[source] member modules from {asset_root}", flush=True)


def add_modelb_cross_features(work: pd.DataFrame) -> list[str]:
    cols: list[str] = []

    def add(name: str, values) -> None:
        work[name] = np.asarray(values, dtype=np.float32)
        cols.append(name)

    sg = work["sg_prop_d"].to_numpy(np.float32)
    warp_sg = work["warp_sg_prop_d"].to_numpy(np.float32)
    memb_best = work["memb_prop_best_d"].to_numpy(np.float32)
    memb_mean = work["memb_prop_mean_d"].to_numpy(np.float32)
    full_base = work["public_lgb_base_d"].to_numpy(np.float32)
    warp_base = work["warp_base_d"].to_numpy(np.float32)
    pf = work["pf_ancc_d"].to_numpy(np.float32) if "pf_ancc_d" in work.columns else full_base
    beam = work["beam_mean_d"].to_numpy(np.float32) if "beam_mean_d" in work.columns else full_base
    sc = work["sc_ens_d"].to_numpy(np.float32) if "sc_ens_d" in work.columns else full_base

    add("warp_sg_minus_sg_prop", warp_sg - sg)
    add("abs_warp_sg_minus_sg_prop", np.abs(warp_sg - sg))
    add("warp_sg_minus_memb_best", warp_sg - memb_best)
    add("abs_warp_sg_minus_memb_best", np.abs(warp_sg - memb_best))
    add("warp_sg_minus_memb_mean", warp_sg - memb_mean)
    add("abs_warp_sg_minus_memb_mean", np.abs(warp_sg - memb_mean))
    add("warp_sg_minus_full249_base", warp_sg - full_base)
    add("abs_warp_sg_minus_full249_base", np.abs(warp_sg - full_base))
    add("warp_sg_minus_warp_base", warp_sg - warp_base)
    add("sg_prop_minus_full249_base", sg - full_base)

    blend035 = (0.65 * sg + 0.35 * warp_sg).astype(np.float32)
    add("blend035_fullsg_warpsg_d", blend035)
    add("blend035_minus_full249_base", blend035 - full_base)
    add("blend035_minus_memb_best", blend035 - memb_best)
    add("abs_blend035_minus_sg_prop", np.abs(blend035 - sg))

    stack = np.vstack([sg, warp_sg, memb_best, memb_mean, full_base, warp_base, pf, beam, sc]).astype(np.float32)
    add("src_stack_warp_sg_std", np.nanstd(stack, axis=0))
    add("src_stack_warp_sg_range", np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0))
    add("src_stack_warp_sg_mean", np.nanmean(stack, axis=0))
    print(f"[cross] added={len(cols)}", flush=True)
    return cols


def predict_modelb_v2_drift(
    test_df: pd.DataFrame,
    data_root: Path,
    base_pred: np.ndarray,
    warp_pred: np.ndarray,
    member_asset: Path,
    modelb_asset: Path,
) -> np.ndarray:
    """Build ModelB-v2 features on an isolated frame so Scheme2 UPF-sg columns stay clean."""
    mb_df = test_df.copy()
    mb_df["public_lgb_base_d"] = np.asarray(base_pred, dtype=np.float32)
    mb_df["warp_base_d"] = np.asarray(warp_pred, dtype=np.float32)
    configure_member_modules(member_asset)
    from member_path_online_lib import build_sg_and_member_path_features
    from sg_path_online_lib import build_sg_path_features

    sg_side, member_side = build_sg_and_member_path_features(
        mb_df, data_root, member_asset, base_source="public_lgb_base_d"
    )
    mb_df = pd.concat([mb_df.reset_index(drop=True), sg_side.reset_index(drop=True), member_side.reset_index(drop=True)], axis=1)
    warp_sg_side = build_sg_path_features(mb_df, data_root, member_asset, base_source="warp_base_d")
    warp_sg_side = warp_sg_side.add_prefix("warp_")
    mb_df = pd.concat([mb_df.reset_index(drop=True), warp_sg_side.reset_index(drop=True)], axis=1)
    add_modelb_cross_features(mb_df)

    final_features = json.loads((modelb_asset / "feature_columns.json").read_text(encoding="utf-8"))
    model_dir = ensure_modelb_model_dir(modelb_asset)
    missing = [c for c in final_features if c not in mb_df.columns]
    if missing:
        raise RuntimeError(f"ModelB-v2 missing features: {missing[:40]}")
    pred = predict_lgb(model_dir, final_features, mb_df, "modelb_v2_warpsg_rel")
    print(
        f"[modelb_v2] drift mean={float(np.mean(pred)):.6f} std={float(np.std(pred)):.6f}",
        flush=True,
    )
    return pred.astype(np.float64)


def predict_warp_drift(warp_asset: Path, test_df: pd.DataFrame, data_root: Path) -> np.ndarray:
    """Online WARP drift on official test wells (CPU; matches warp-v001 kernel)."""
    sys.path.insert(0, str(warp_asset))
    import deploy_warp as warp  # noqa: WPS433

    device = "cpu"
    print(f"[warp] asset={warp_asset} device={device}", flush=True)
    models = warp.load_bundle(warp_asset / "warp_raw_bundle.pt", device)
    wells = test_df["well"].astype(str).to_numpy()
    drift_warp = np.zeros(len(test_df), dtype=np.float32)
    uw = np.unique(wells)
    for wi, wid in enumerate(uw):
        m = wells == wid
        hw_path = data_root / "test" / f"{wid}__horizontal_well.csv"
        tw_path = data_root / "test" / f"{wid}__typewell.csv"
        hw = pd.read_csv(hw_path)
        tw = pd.read_csv(tw_path)
        S = warp.build_gr_features_one(hw, tw)
        if S is not None:
            pred_tvt = warp.predict_ensemble(models, S, device)
            drift_warp[m] = (pred_tvt - S["last_tvt"]).astype(np.float32)
        if (wi + 1) % 20 == 0:
            print(f"[warp] {wi + 1}/{len(uw)} wells", flush=True)
    print(
        f"[warp] drift mean={float(drift_warp.mean()):.6f} std={float(drift_warp.std()):.6f}",
        flush=True,
    )
    return drift_warp.astype(np.float64)


def find_geom_asset_root() -> Path:
    """film_e6(exp253)の deploy_geom.py + bundle 2本 を持つデータセットを探す。"""
    candidates = []
    env_asset = os.environ.get("ROGII_GEOM_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend(
        [
            KAGGLE_GEOM_ASSET,
            Path("/kaggle/input/rogii-exp253-film-e5"),
            Path("/kaggle/input/exp253-film-e6"),
            LOCAL_GEOM_ASSET,
        ]
    )
    for root in candidates:
        if (root / "deploy_geom.py").exists() and all((root / b).exists() for b in GEOM_BUNDLES):
            return root
    raise FileNotFoundError(
        f"film_e6 asset root not found (deploy_geom.py + {list(GEOM_BUNDLES)}); "
        "set ROGII_GEOM_ASSET"
    )


def predict_geom_drift(geom_asset: Path, test_df: pd.DataFrame, data_root: Path) -> np.ndarray:
    """exp257 arm2: film_e6(exp253 GeomFiLM)の 2-seed x 5-fold = 10モデル平均 drift。

    build_gr_features_one / predict_ensemble のシグネチャは deploy_warp と同一(exp253
    verify_deploy.py で特徴ビルダーが exp204 cache と bit 一致を確認済)なので、
    ループ本体は predict_warp_drift と 1 文字も違わない。
    """
    sys.path.insert(0, str(geom_asset))
    import deploy_geom as geom  # noqa: WPS433

    device = "cpu"  # Kaggle GPU にこのモデル用 sm80 カーネルが無い(exp253/exp257 の判断を踏襲)
    print(f"[geom] asset={geom_asset} device={device} bundles={list(GEOM_BUNDLES)}", flush=True)
    # ★load_bundles(複数形)には依存しない = 古い deploy_geom.py でも動くようインライン連結
    models = [m for _b in GEOM_BUNDLES for m in geom.load_bundle(geom_asset / _b, device)]
    if len(models) != 5 * len(GEOM_BUNDLES):
        raise RuntimeError(f"film_e6 モデル数が想定外: {len(models)} (expected {5 * len(GEOM_BUNDLES)})")
    print(
        f"[geom] loaded {len(models)} models = {len(GEOM_BUNDLES)} seed x 5 fold (film_e6)",
        flush=True,
    )

    wells = test_df["well"].astype(str).to_numpy()
    drift_geom = np.zeros(len(test_df), dtype=np.float32)
    uw = np.unique(wells)
    n_null = 0
    for wi, wid in enumerate(uw):
        m = wells == wid
        hw = pd.read_csv(data_root / "test" / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(data_root / "test" / f"{wid}__typewell.csv")
        S = geom.build_gr_features_one(hw, tw)
        if S is not None:
            pred_tvt = geom.predict_ensemble(models, S, device)
            drift_geom[m] = (pred_tvt - S["last_tvt"]).astype(np.float32)
        else:
            n_null += 1
        if (wi + 1) % 20 == 0:
            print(f"[geom] {wi + 1}/{len(uw)} wells ({time.time() - T0:.0f}s)", flush=True)
    print(
        f"[geom] drift mean={float(drift_geom.mean()):.6f} std={float(drift_geom.std()):.6f} "
        f"| persistence(S is None) {n_null}/{len(uw)} wells",
        flush=True,
    )
    return drift_geom.astype(np.float64)


def _hmm_buckets(preps, budget_gb):
    """alpha メモリ予算で井をバケット化(exp249 driver と同一)。"""
    order = sorted(range(len(preps)), key=lambda i: len(preps[i]["dm"]))
    buckets, cur = [], []
    for i in order:
        cur.append(i)
        Tmax = max(len(preps[j]["dm"]) for j in cur)
        Pmax = max(preps[j]["em"].shape[1] for j in cur)
        if (Tmax + 1) * len(cur) * Pmax * 41 * 4 > budget_gb * 1e9 and len(cur) > 1:
            buckets.append(cur[:-1])
            cur = [i]
    if cur:
        buckets.append(cur)
    return buckets


def predict_hmm_drift(test_df: pd.DataFrame, data_root: Path) -> np.ndarray:
    """exp249/exp257 arm3: HMM の絶対 TVT を drift(= tvt - last_tvt)へ。欠けは persistence(0)。"""
    from numba import cuda

    if not cuda.is_available():
        if HMM_STRICT:
            raise RuntimeError("HMM requires GPU (numba.cuda) but cuda.is_available()=False")
        print("[hmm] cuda unavailable -> persistence fallback (drift_hmm=0)", flush=True)
        return np.zeros(len(test_df), dtype=np.float64)

    test_dir = Path(data_root) / "test"
    wells = test_df["well"].astype(str).to_numpy()
    last_tvt = test_df["last_tvt"].to_numpy(np.float64)
    uw = np.unique(wells)
    t0 = time.time()
    preps = []
    for w in uw:
        try:
            hw = pd.read_csv(test_dir / f"{w}__horizontal_well.csv")
            tw = pd.read_csv(test_dir / f"{w}__typewell.csv")
            S = _prep(hw, tw, **HMM_CFG)
        except Exception as exc:  # noqa: BLE001
            print(f"[hmm] prep failed (skip, persistence): {w}: {type(exc).__name__}: {exc}", flush=True)
            S = None
        if S is None:
            continue
        S["_wid"] = w
        preps.append(S)

    if not preps:
        if HMM_STRICT:
            raise RuntimeError("HMM produced no usable preps")
        print("[hmm] no preps -> persistence fallback", flush=True)
        return np.zeros(len(test_df), dtype=np.float64)

    buckets = _hmm_buckets(preps, HMM_BUDGET_GB)
    print(f"[hmm] {len(preps)} wells, {len(buckets)} buckets", flush=True)

    hmm_tvt_map: dict[str, float] = {}
    for bi, b in enumerate(buckets):
        res = run_batch_cuda([preps[i] for i in b], tpb=HMM_TPB)
        for i, (mean, _std) in zip(b, res):
            S = preps[i]
            for idx, val in zip(S["ev_index"], mean):
                v = float(val)
                if np.isfinite(v):
                    hmm_tvt_map[f"{S['_wid']}_{int(idx)}"] = v
        if (bi + 1) % 10 == 0:
            print(f"[hmm] bucket {bi + 1}/{len(buckets)} {time.time() - t0:.0f}s", flush=True)
    print(f"[hmm] done: {len(hmm_tvt_map)} preds in {time.time() - t0:.0f}s", flush=True)

    ids = test_df["id"].astype(str).to_numpy()
    hmm_tvt = np.array([hmm_tvt_map.get(i, np.nan) for i in ids], dtype=np.float64)
    n_missing = int(np.isnan(hmm_tvt).sum())
    drift_hmm = np.where(np.isnan(hmm_tvt), 0.0, hmm_tvt - last_tvt)
    print(
        f"[hmm] drift mean={drift_hmm.mean():.4f} std={drift_hmm.std():.4f} "
        f"| persistence {n_missing}/{len(ids)} ({100 * n_missing / len(ids):.2f}%)",
        flush=True,
    )
    if n_missing >= 0.25 * len(ids):
        msg = f"HMM missing too high ({n_missing}/{len(ids)}) -- id format mismatch?"
        if HMM_STRICT:
            raise RuntimeError("🔴 " + msg)
        print("[hmm] ⚠ " + msg, flush=True)
    return drift_hmm.astype(np.float64)



def ensure_model_dir(asset_root: Path) -> Path:
    direct = asset_root / "lgb_public_train19_folds"
    if sorted(direct.glob("fold*.txt")):
        return direct
    zpath = asset_root / "lgb_public_train19_folds.zip"
    if zpath.exists():
        out_dir = Path("/tmp/rogii_public_train19_lgb5fold_assets")
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(out_dir)
        for cand in (out_dir / "lgb_public_train19_folds", out_dir):
            if sorted(cand.glob("fold*.txt")):
                return cand
    raise FileNotFoundError(f"no fold*.txt models under {asset_root}")


def ensure_final_model_dir(asset_root: Path) -> Path:
    direct = asset_root / "final_lgb_folds"
    if sorted(direct.glob("model_fold*.txt")):
        return direct
    zpath = asset_root / "final_lgb_folds.zip"
    if zpath.exists():
        out_dir = Path("/tmp/rogii_full249_upflevel_lgb5fold_assets")
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(out_dir)
        for cand in (out_dir / "final_lgb_folds", out_dir):
            if sorted(cand.glob("model_fold*.txt")):
                return cand
    raise FileNotFoundError(f"no model_fold*.txt models under {asset_root}")


def ensure_upf_sg_modelb_dir(asset_root: Path) -> Path:
    direct = asset_root / "upf_sg_modelb_folds"
    if sorted(direct.glob("model_fold*.txt")):
        return direct
    raise FileNotFoundError(f"no model_fold*.txt models under {direct}")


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


def materialize_public_source(asset_root: Path) -> Path:
    candidates = [Path(__file__).resolve().with_name(SOURCE_NAME), asset_root / SOURCE_NAME, LOCAL_ASSET / SOURCE_NAME]
    for src in candidates:
        if src.exists():
            if str(src).startswith("/kaggle/input/"):
                dst_dir = Path("/tmp/rogii_public_train19_source")
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / SOURCE_NAME
                shutil.copy2(src, dst)
                return dst
            return src
    raise FileNotFoundError(f"{SOURCE_NAME} not found")


def load_public_source(asset_root: Path):
    source_path = materialize_public_source(asset_root)
    source_dir = str(source_path.parent)
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    print(f"[source] using {source_path}", flush=True)
    return importlib.import_module("public_xgb_train19_source")


def materialize_sg_source(asset_root: Path, name: str) -> Path:
    candidates = [Path(__file__).resolve().with_name(name), asset_root / name, LOCAL_SG_ASSET / name]
    for src in candidates:
        if src.exists():
            if str(src).startswith("/kaggle/input/"):
                dst_dir = Path("/tmp/rogii_sgpath_sources")
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / name
                shutil.copy2(src, dst)
                return dst
            return src
    raise FileNotFoundError(f"{name} not found in sg asset root {asset_root}")


def configure_sg_modules(asset_root: Path) -> None:
    for name in ("live_v2_candidate_generator.py", "sg_path_online_lib.py"):
        path = materialize_sg_source(asset_root, name)
        d = str(path.parent)
        if d not in sys.path:
            sys.path.insert(0, d)
    import live_v2_candidate_generator as livevp

    if hasattr(livevp, "_SURFACE_PRIOR_CACHE"):
        livevp._SURFACE_PRIOR_CACHE.clear()
    if hasattr(livevp, "VP_DIVERSE_TOPK"):
        livevp.VP_DIVERSE_TOPK = int(os.environ.get("ROGII_SGPATH_DIVERSE_TOPK", "60") or "60")
    print(f"[source] live_v2={Path(livevp.__file__).resolve()}", flush=True)


def predict_lgb(model_dir: Path, features: list[str], test_df: pd.DataFrame, label: str) -> np.ndarray:
    import lightgbm as lgb

    models = sorted(model_dir.glob("fold*.txt")) or sorted(model_dir.glob("model_fold*.txt"))
    if len(models) != 5:
        raise RuntimeError(f"expected 5 fold models, found {len(models)}")
    miss = [c for c in features if c not in test_df.columns]
    if miss:
        raise RuntimeError(f"missing generated features: {miss[:30]}")
    x = test_df[features].replace([np.inf, -np.inf], np.nan).astype(np.float32, copy=False)
    pred = np.zeros(len(x), dtype=np.float64)
    for idx, model_path in enumerate(models, 1):
        booster = lgb.Booster(model_file=str(model_path))
        p = np.asarray(booster.predict(x), dtype=np.float64)
        pred += p / len(models)
        print(f"[predict:{label}] fold={idx}/5 mean={float(np.mean(p)):.6f} std={float(np.std(p)):.6f}", flush=True)
    return pred


def _robust_rate(tvt: np.ndarray, z: np.ndarray, md: np.ndarray) -> float | None:
    u = np.asarray(tvt, dtype=np.float64) + np.asarray(z, dtype=np.float64)
    md = np.asarray(md, dtype=np.float64)
    du = np.diff(u)
    dm = np.diff(md)
    ok = np.isfinite(du) & np.isfinite(dm) & (dm > 0)
    if int(ok.sum()) < 3:
        return None
    vals = du[ok] / dm[ok]
    vals = vals[np.isfinite(vals)]
    if len(vals) < 3:
        return None
    lo, hi = np.nanquantile(vals, [0.05, 0.95])
    vals = vals[(vals >= lo) & (vals <= hi)]
    if len(vals) == 0:
        return None
    return float(np.nanmedian(vals))


def _rate_bank(hw: pd.DataFrame) -> np.ndarray:
    known = hw[hw["TVT_input"].notna()]
    hs = int(len(known))
    tvt = hw["TVT_input"].to_numpy(np.float64)
    z = hw["Z"].to_numpy(np.float64)
    md = hw["MD"].to_numpy(np.float64)
    base_rates: list[float] = []
    for win in (30, 60, 120, 300, 800, hs):
        start = max(0, hs - int(win))
        rate = _robust_rate(tvt[start:hs], z[start:hs], md[start:hs])
        if rate is not None and np.isfinite(rate):
            base_rates.append(rate)
    if not base_rates:
        base_rates = [0.0]
    bank: list[float] = []
    for rate in base_rates[:4]:
        for off in STRUCT_RATE_OFFSETS:
            val = float(np.clip(rate + off, -STRUCT_RATE_CLIP, STRUCT_RATE_CLIP))
            if not any(abs(val - prev) < 1e-6 for prev in bank):
                bank.append(val)
    return np.asarray(bank or [0.0], dtype=np.float64)


def _run_pf_family_bank(
    hw: pd.DataFrame,
    tw: pd.DataFrame,
    rates: np.ndarray,
    cfg: FamilyConfig,
    seed_base: int,
) -> tuple[np.ndarray, np.ndarray]:
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].to_numpy(np.float64)
    tw_gr = tw_s["GR"].astype(float).interpolate(limit_direction="both").fillna(tw_s["GR"].mean()).to_numpy(np.float64)
    known = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    s_count = int(cfg.n_seeds)
    if len(ev) == 0:
        return np.empty((s_count, 0), dtype=np.float32), np.zeros(s_count, dtype=np.float64)

    last = known.iloc[-1]
    last_tvt = float(last["TVT_input"])
    last_z = float(last["Z"])
    prev_md = float(last["MD"])
    tw_at_k = np.interp(known["TVT_input"].to_numpy(np.float64), tw_tvt, tw_gr)
    gr_known = known["GR"].astype(float).interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr))).to_numpy(np.float64)
    gs = float(np.clip(np.nanstd(gr_known - tw_at_k), 10.0, 60.0))
    if not np.isfinite(gs) or gs <= 0:
        gs = 30.0

    n = int(cfg.n_particles)
    seed = int((STRUCT_SEED + 104729 * (FAMILIES.index(cfg) + 1) + int(seed_base)) % (2**32 - 1))
    rng = np.random.default_rng(seed)
    rate_mu = np.asarray([float(rates[i % len(rates)]) for i in range(s_count)], dtype=np.float64)
    pos = last_tvt + last_z + 2.0 * cfg.init_pos_noise_scale * rng.standard_normal((s_count, n))
    rate = rate_mu[:, None] + 0.01 * cfg.init_rate_noise_scale * rng.standard_normal((s_count, n))
    weights = np.ones((s_count, n), dtype=np.float64) / n
    gr_all = hw["GR"].astype(float).interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr))).to_numpy(np.float64)
    out = np.empty((s_count, len(ev)), dtype=np.float32)
    log_lik = np.zeros(s_count, dtype=np.float64)
    ev_indices = list(ev.index)
    denom = max(len(ev_indices) - 1, 1)

    for step_i, ridx in enumerate(ev_indices):
        md_i = float(hw.at[ridx, "MD"])
        z_i = float(hw.at[ridx, "Z"])
        gr_i = float(gr_all[ridx])
        dm_step = max(md_i - prev_md, 1.0)
        local_rate_scale = cfg.rate_noise_scale
        if cfg.early_rate_frac > 0.0 and (step_i / denom) <= cfg.early_rate_frac:
            local_rate_scale *= cfg.early_rate_noise_scale
        rate_n = STRUCT_MOM * rate + (1.0 - STRUCT_MOM) * rate_mu[:, None]
        rate_n = rate_n + STRUCT_VN * local_rate_scale * rng.standard_normal((s_count, n))
        pos_n = pos + rate_n * dm_step + STRUCT_PN * rng.standard_normal((s_count, n))
        tvt_p = np.clip(pos_n - z_i, tw_tvt[0] - 100.0, tw_tvt[-1] + 100.0)
        pos_n = tvt_p + z_i

        expected_gr = np.interp(tvt_p.ravel(), tw_tvt, tw_gr).reshape(s_count, n)
        d = (gr_i - expected_gr) / gs
        lk = np.exp(-0.5 * cfg.obs_power * np.minimum(d * d, 80.0))
        lk = np.maximum(lk, 1e-30)
        avg_lk = np.sum(weights * lk, axis=1)
        log_lik += np.log(np.maximum(avg_lk, 1e-30))
        weights_n = weights * lk
        sw = np.sum(weights_n, axis=1)
        ok = sw > 0
        weights_n[ok] = weights_n[ok] / sw[ok, None]
        if np.any(~ok):
            weights_n[~ok] = 1.0 / n
        n_eff = 1.0 / np.sum(weights_n * weights_n, axis=1)
        resample = n_eff < cfg.resamp_frac * n
        if np.any(resample):
            for si in np.flatnonzero(resample):
                cum = np.cumsum(weights_n[si])
                u0 = rng.uniform(0, 1.0 / n)
                idx = np.clip(np.searchsorted(cum, u0 + np.arange(n) / n), 0, n - 1)
                pos[si] = pos_n[si, idx] + STRUCT_RP * rng.standard_normal(n)
                rate[si] = rate_n[si, idx] + STRUCT_RR * cfg.resample_rate_noise_scale * rng.standard_normal(n)
                weights[si] = 1.0 / n
            keep = ~resample
            pos[keep] = pos_n[keep]
            rate[keep] = rate_n[keep]
            weights[keep] = weights_n[keep]
        else:
            pos = pos_n
            rate = rate_n
            weights = weights_n
        out[:, step_i] = np.sum(weights * (pos - z_i), axis=1).astype(np.float32)
        prev_md = md_i
    return out, log_lik


def _softmax_lik(liks: np.ndarray, tau: float) -> np.ndarray:
    liks = np.asarray(liks, dtype=np.float64)
    if len(liks) == 0:
        return liks
    x = (liks - float(np.nanmax(liks))) / float(tau)
    w = np.exp(np.clip(x, -700.0, 0.0))
    sw = float(w.sum())
    return w / sw if sw > 0 else np.ones_like(w) / len(w)


def _cluster_modes(levels: np.ndarray, weights: np.ndarray, cluster_gap: float) -> tuple[np.ndarray, np.ndarray]:
    if len(levels) == 0:
        return np.asarray([0.0], dtype=np.float64), np.asarray([1.0], dtype=np.float64)
    order = np.argsort(levels)
    levels_s = levels[order]
    weights_s = weights[order]
    clusters: list[list[int]] = []
    cur = [0]
    for i in range(1, len(levels_s)):
        if float(levels_s[i] - levels_s[i - 1]) > float(cluster_gap):
            clusters.append(cur)
            cur = [i]
        else:
            cur.append(i)
    clusters.append(cur)
    mode_levels = []
    mode_probs = []
    for idx in clusters:
        ww = weights_s[idx]
        pp = float(ww.sum())
        if pp <= 0:
            continue
        mode_probs.append(pp)
        mode_levels.append(float(np.sum(ww * levels_s[idx]) / pp))
    probs = np.asarray(mode_probs, dtype=np.float64)
    vals = np.asarray(mode_levels, dtype=np.float64)
    probs = probs / float(probs.sum()) if probs.sum() > 0 else np.ones_like(probs) / len(probs)
    return vals, probs


def _well_upf_features(
    well: str,
    g: pd.DataFrame,
    data_root: Path,
    base_pred: np.ndarray,
    cluster_gap: float,
) -> pd.DataFrame:
    hw = pd.read_csv(data_root / "test" / f"{well}__horizontal_well.csv")
    tw = pd.read_csv(data_root / "test" / f"{well}__typewell.csv")
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) != len(g):
        raise RuntimeError(f"{well}: event rows mismatch hw={len(ev)} feature_table={len(g)}")
    known = hw[hw["TVT_input"].notna()]
    last_tvt = float(known["TVT_input"].iloc[-1]) if len(known) else float(g["last_tvt"].iloc[0])
    rates = _rate_bank(hw)
    well_seed_base = zlib.crc32(str(well).encode("utf-8")) & 0xFFFFFFFF

    all_paths: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    fam_stats: dict[str, object] = {}
    for cfg in FAMILIES:
        t_family = time.time()
        path_abs, fam_liks = _run_pf_family_bank(hw, tw, rates, cfg, well_seed_base)
        paths = (path_abs.astype(np.float32) - np.float32(last_tvt)).astype(np.float32)
        seed_w = _softmax_lik(np.asarray(fam_liks, dtype=np.float64), cfg.tau)
        all_paths.append(paths)
        all_weights.append((cfg.prior * seed_w).astype(np.float64))
        fam_stats[cfg.name] = {
            "sec": float(time.time() - t_family),
            "seeds": int(cfg.n_seeds),
            "particles": int(cfg.n_particles),
            "rows": int(len(ev)),
        }
        print(
            f"[upf] well={well} family={cfg.name} seeds={cfg.n_seeds} particles={cfg.n_particles} "
            f"rows={len(ev)} sec={time.time() - t_family:.2f}",
            flush=True,
        )

    paths = np.concatenate(all_paths, axis=0).astype(np.float32)
    weights = np.concatenate(all_weights, axis=0).astype(np.float64)
    weights = weights / float(weights.sum())
    levels = paths.mean(axis=1).astype(np.float64)
    upf_path = (weights[:, None] * paths.astype(np.float64)).sum(axis=0)
    upf_level = float(np.sum(weights * levels))

    mode_levels, mode_probs = _cluster_modes(levels, weights, cluster_gap)
    by_prob = np.argsort(mode_probs)[::-1]
    mode_levels = mode_levels[by_prob]
    mode_probs = mode_probs[by_prob]
    if len(mode_probs) > 1:
        top2_gap = float(abs(mode_levels[0] - mode_levels[1]))
        near_tie = float(10.0 <= top2_gap <= 25.0 and mode_probs[1] >= 0.60 * mode_probs[0] and mode_probs[1] >= 0.20)
    else:
        top2_gap = 0.0
        near_tie = 0.0
    mode_std = float(np.sqrt(np.sum(mode_probs * (mode_levels - upf_level) ** 2)))
    if len(mode_probs) <= 1:
        entropy = 0.0
    else:
        entropy = float(-np.sum(mode_probs * np.log(np.maximum(mode_probs, 1e-12))) / math.log(len(mode_probs)))
    csum = np.cumsum(mode_probs)
    keep = (mode_probs > 0.03) | (csum <= 0.95)
    if len(keep):
        keep[0] = True
    kept_levels = mode_levels[keep] if np.any(keep) else mode_levels[:1]
    mode_range = float(np.max(kept_levels) - np.min(kept_levels)) if len(kept_levels) else 0.0
    base_level = float(np.mean(base_pred[g.index.to_numpy()]))
    pf_ancc_level = float(np.mean(g["pf_ancc_d"].to_numpy(np.float64)))

    part = pd.DataFrame(
        {
            "upf_path_d": upf_path.astype(np.float32),
            "upf_level_d": np.float32(upf_level),
            "upf_level_vs_full249_base": np.float32(upf_level - base_level),
            "upf_level_vs_pf_ancc": np.float32(upf_level - pf_ancc_level),
            "upf_mode_std": np.float32(mode_std),
            "upf_mode_range": np.float32(mode_range),
            "upf_entropy": np.float32(entropy),
            "upf_top_prob": np.float32(mode_probs[0] if len(mode_probs) else 1.0),
            "upf_top2_gap_ft": np.float32(top2_gap),
            "upf_neartie_10_25": np.float32(near_tie),
        },
        index=g.index,
    )
    return part


def build_upf_sidecar(test_df: pd.DataFrame, data_root: Path, base_pred: np.ndarray) -> pd.DataFrame:
    t0 = time.time()
    cluster_gap = float(os.environ.get("ROGII_UPF_CLUSTER_GAP", "6"))
    parts = []
    for pos, (well, g) in enumerate(test_df.groupby(test_df["well"].astype(str), sort=False), 1):
        t_well = time.time()
        part = _well_upf_features(str(well), g, data_root, base_pred, cluster_gap)
        parts.append(part)
        print(
            f"[upf] well_done {pos}/{test_df['well'].nunique()} {well} rows={len(g)} "
            f"sec={time.time() - t_well:.2f} elapsed={time.time() - t0:.2f}",
            flush=True,
        )
    side = pd.concat(parts).sort_index().replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    if len(side) != len(test_df):
        raise RuntimeError(f"UPF sidecar length mismatch: {len(side)} != {len(test_df)}")
    return side


def _fill_series(values: np.ndarray | pd.Series, fallback: float = 85.0) -> np.ndarray:
    return (
        pd.Series(np.asarray(values, dtype=np.float64))
        .interpolate(limit_direction="both")
        .bfill()
        .ffill()
        .fillna(float(fallback))
        .to_numpy(np.float64)
    )


def _moving_mean_edge(values: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if int(window) <= 1 or len(arr) == 0:
        return arr.copy()
    w = int(window)
    if w % 2 == 0:
        w += 1
    w = min(w, len(arr) if len(arr) % 2 == 1 else max(1, len(arr) - 1))
    if w <= 1:
        return arr.copy()
    pad = w // 2
    return np.convolve(np.pad(arr, (pad, pad), mode="edge"), np.ones(w, dtype=np.float64) / w, mode="valid")


def _prep_typewell(tw: pd.DataFrame, gr_window: int = 5) -> tuple[np.ndarray, np.ndarray]:
    tvt = pd.to_numeric(tw["TVT"], errors="coerce").to_numpy(np.float64)
    gr = _fill_series(pd.to_numeric(tw["GR"], errors="coerce"), 85.0)
    mask = np.isfinite(tvt) & np.isfinite(gr)
    tvt = tvt[mask]
    gr = gr[mask]
    if len(tvt) < 2:
        return np.array([0.0, 1.0], dtype=np.float64), np.array([85.0, 85.0], dtype=np.float64)
    order = np.argsort(tvt)
    tvt = tvt[order]
    gr = gr[order]
    uniq, idx = np.unique(tvt, return_index=True)
    gr = gr[idx]
    if gr_window > 1:
        gr = _moving_mean_edge(gr, int(gr_window))
    return uniq.astype(np.float64), gr.astype(np.float64)


def _fit_affine(known_tvt: np.ndarray, known_gr: np.ndarray, tw_tvt: np.ndarray, tw_gr: np.ndarray) -> tuple[float, float, float]:
    mask = np.isfinite(known_tvt) & np.isfinite(known_gr)
    if int(mask.sum()) < 16:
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
    if max_segments > 0:
        k = min(max_segments, max(1, int(math.ceil(n / max(1, seg_rows)))))
        ends = np.unique(np.linspace(0, n - 1, k + 1, dtype=np.int64)[1:])
    else:
        ends = np.arange(min(seg_rows, n) - 1, n, seg_rows, dtype=np.int64)
        if len(ends) == 0 or ends[-1] != n - 1:
            ends = np.r_[ends, n - 1]
    return ends.astype(np.int64)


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
    if len(resid) > 1:
        dp = np.diff(resid)
        persist = float(np.mean(np.log1p((dp / 0.012) ** 2)))
    else:
        persist = 0.0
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
    sig = max(float(sigma), 1e-6)
    return float(np.nanmean(np.log1p((resid / sig) ** 2)))


def _support_cost(name: str, cand: np.ndarray, paths: dict[str, np.ndarray], families: dict[str, str]) -> float:
    fam = families.get(name, "unknown")
    dists: list[float] = []
    for other in TOP4_CANDIDATES:
        if other == name or other not in paths:
            continue
        if families.get(other, "unknown") == fam:
            continue
        diff = np.asarray(cand, dtype=np.float64) - np.asarray(paths[other], dtype=np.float64)
        dists.append(float(np.nanmedian(np.abs(diff))))
    if not dists:
        return 0.0
    best = min(dists)
    return float(np.log1p((best / 10.0) ** 2))


def _zscore_costs(costs: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = costs.copy()
    for col in cols:
        vals = out[col].to_numpy(np.float64)
        med = float(np.nanmedian(vals))
        iqr = float(np.nanquantile(vals, 0.75) - np.nanquantile(vals, 0.25))
        scale = iqr if iqr > 1e-9 else float(np.nanstd(vals) + 1e-9)
        out[col + "_z"] = (vals - med) / scale
    return out


def _softmax_neg(scores: np.ndarray, tau: float) -> np.ndarray:
    vals = np.asarray(scores, dtype=np.float64)
    vals = vals - float(np.nanmin(vals))
    z = -vals / max(float(tau), 1e-9)
    z -= float(np.nanmax(z))
    w = np.exp(np.clip(z, -80.0, 0.0))
    return w / max(float(w.sum()), 1e-12)


def semantic_top4_drift(work: pd.DataFrame, data_root: Path, candidates: dict[str, np.ndarray], anchor_name: str) -> tuple[np.ndarray, pd.DataFrame]:
    n = len(work)
    for name in TOP4_CANDIDATES:
        if name not in candidates:
            raise RuntimeError(f"missing top4 candidate {name}")
        if len(candidates[name]) != n:
            raise RuntimeError(f"candidate {name} length mismatch {len(candidates[name])} != {n}")
    families = {
        "sg_prop": "sg_path",
        "upf_sg_modelb": "gbdt_pf_sg",
        "upf_level": "pf",
        "modelb_v2": "gbdt_sgmember_warp",
        "full249": "warp_anchor",
    }
    costs: list[dict[str, object]] = []
    wells = work["well"].astype(str).to_numpy()
    for wid, start, end in _well_slices(wells):
        g = work.iloc[start:end]
        hpath = data_root / "test" / f"{wid}__horizontal_well.csv"
        twpath = data_root / "test" / f"{wid}__typewell.csv"
        hw = pd.read_csv(hpath)
        tw = pd.read_csv(twpath)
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
        local_paths = {name: np.asarray(arr[start:end], dtype=np.float64) for name, arr in candidates.items()}
        for name in TOP4_CANDIDATES:
            cand = local_paths[name]
            costs.append(
                {
                    "well": wid,
                    "candidate": name,
                    "traj_cost": _trajectory_cost(cand, md, dz),
                    "gr_cost": _datum_cost(cand, gr, last_tvt, tw_tvt, tw_gr_cal, sigma),
                    "support_cost": _support_cost(name, cand, local_paths, families),
                }
            )
    cost_df = _zscore_costs(pd.DataFrame(costs), ["traj_cost", "gr_cost", "support_cost"])
    cost_by_well = {str(w): g.copy() for w, g in cost_df.groupby("well", sort=False)}
    anchor = np.asarray(candidates[anchor_name], dtype=np.float64)
    pred = anchor.copy()
    diag_rows: list[dict[str, object]] = []
    for wid, start, end in _well_slices(wells):
        scores_df = cost_by_well[wid].copy()
        scores_df["score"] = (
            TOP4_W_TRAJ * scores_df["traj_cost_z"].to_numpy(np.float64)
            + TOP4_W_GR * scores_df["gr_cost_z"].to_numpy(np.float64)
            + TOP4_W_SUPPORT * scores_df["support_cost_z"].to_numpy(np.float64)
        )
        scores_df = scores_df.set_index("candidate").loc[list(TOP4_CANDIDATES)].reset_index()
        scores = scores_df["score"].to_numpy(np.float64)
        weights = _softmax_neg(scores, TOP4_TAU)
        mat = np.vstack([np.asarray(candidates[name][start:end], dtype=np.float64) for name in TOP4_CANDIDATES])
        raw = weights @ mat
        move = raw - anchor[start:end]
        if TOP4_CLIP < 98.0:
            move = np.clip(move, -TOP4_CLIP, TOP4_CLIP)
        pred[start:end] = anchor[start:end] + TOP4_ALPHA * move
        order = np.argsort(scores)
        diag_rows.append(
            {
                "well": wid,
                "top1": TOP4_CANDIDATES[int(order[0])],
                "weights": json.dumps({TOP4_CANDIDATES[i]: float(weights[i]) for i in range(len(TOP4_CANDIDATES))}, sort_keys=True),
                "mean_abs_move": float(np.mean(np.abs(pred[start:end] - anchor[start:end]))),
            }
        )
    return pred.astype(np.float64), pd.DataFrame(diag_rows)


def full249_conservative_gate_drift(
    work: pd.DataFrame,
    data_root: Path,
    candidates: dict[str, np.ndarray],
) -> tuple[np.ndarray, pd.DataFrame]:
    n = len(work)
    for name in TOP4_CANDIDATES:
        if name not in candidates:
            raise RuntimeError(f"missing gate candidate {name}")
        if len(candidates[name]) != n:
            raise RuntimeError(f"candidate {name} length mismatch {len(candidates[name])} != {n}")
    families = {
        "sg_prop": "sg_path",
        "upf_sg_modelb": "gbdt_pf_sg",
        "upf_level": "pf",
        "modelb_v2": "gbdt_sgmember_warp",
        "full249": "warp_anchor",
    }
    costs: list[dict[str, object]] = []
    wells = work["well"].astype(str).to_numpy()
    for wid, start, end in _well_slices(wells):
        g = work.iloc[start:end]
        hpath = data_root / "test" / f"{wid}__horizontal_well.csv"
        twpath = data_root / "test" / f"{wid}__typewell.csv"
        hw = pd.read_csv(hpath)
        tw = pd.read_csv(twpath)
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
        local_paths = {name: np.asarray(arr[start:end], dtype=np.float64) for name, arr in candidates.items()}
        for name in TOP4_CANDIDATES:
            cand = local_paths[name]
            costs.append(
                {
                    "well": wid,
                    "candidate": name,
                    "traj_cost": _trajectory_cost(cand, md, dz),
                    "gr_cost": _datum_cost(cand, gr, last_tvt, tw_tvt, tw_gr_cal, sigma),
                    "support_cost": _support_cost(name, cand, local_paths, families),
                }
            )

    cost_df = _zscore_costs(pd.DataFrame(costs), ["traj_cost", "gr_cost", "support_cost"])
    cost_by_well = {str(w): g.copy() for w, g in cost_df.groupby("well", sort=False)}
    anchor = np.asarray(candidates["full249"], dtype=np.float64)
    pred = anchor.copy()
    diag_rows: list[dict[str, object]] = []
    for wid, start, end in _well_slices(wells):
        scores_df = cost_by_well[wid].copy()
        scores_df["score"] = (
            GATE_W_TRAJ * scores_df["traj_cost_z"].to_numpy(np.float64)
            + GATE_W_GR * scores_df["gr_cost_z"].to_numpy(np.float64)
            + GATE_W_SUPPORT * scores_df["support_cost_z"].to_numpy(np.float64)
        )
        scores_df = scores_df.set_index("candidate").loc[list(TOP4_CANDIDATES)].reset_index()
        ordered = scores_df.sort_values(["score", "candidate"], ascending=[True, True]).reset_index(drop=True)
        full_row = ordered.loc[ordered["candidate"] == "full249"].iloc[0]
        top = ordered.iloc[0]
        second_score = float(ordered.iloc[1]["score"]) if len(ordered) > 1 else float(top["score"])
        chosen = "full249"
        wins = 0
        margin = float(full_row["score"] - top["score"])
        top_gap = float(second_score - top["score"])
        move = np.zeros(end - start, dtype=np.float64)
        if str(top["candidate"]) != "full249":
            wins = int(float(top["traj_cost_z"]) < float(full_row["traj_cost_z"]))
            wins += int(float(top["gr_cost_z"]) < float(full_row["gr_cost_z"]))
            wins += int(float(top["support_cost_z"]) < float(full_row["support_cost_z"]))
            if margin >= GATE_MARGIN and top_gap >= GATE_GAP and wins >= GATE_REQ_WINS:
                chosen = str(top["candidate"])
                raw = np.asarray(candidates[chosen][start:end], dtype=np.float64)
                move = GATE_ALPHA * np.clip(raw - anchor[start:end], -GATE_CAP, GATE_CAP)
                pred[start:end] = anchor[start:end] + move
        diag_rows.append(
            {
                "well": wid,
                "top_candidate": str(top["candidate"]),
                "chosen": chosen,
                "margin_vs_full249": margin,
                "top_gap": top_gap,
                "wins": int(wins),
                "mean_abs_move": float(np.mean(np.abs(move))),
                "max_abs_move": float(np.max(np.abs(move))) if len(move) else 0.0,
                "applied": float(chosen != "full249"),
                "weights": json.dumps(
                    {
                        "w_traj": GATE_W_TRAJ,
                        "w_gr": GATE_W_GR,
                        "w_support": GATE_W_SUPPORT,
                    },
                    sort_keys=True,
                ),
            }
        )
    return pred.astype(np.float64), pd.DataFrame(diag_rows)


def main() -> None:
    step = time.time()
    max_wells = int(os.environ.get("ROGII_MAX_TEST_WELLS", "0"))
    comp_root = find_comp_root()
    if max_wells > 0:
        data_root, keep_wells = make_visible_comp_root(comp_root, max_wells=max_wells)
        step = stamp("data_visible_root", step)
    else:
        data_root = comp_root
        keep_wells = sorted(p.name.split("__horizontal_well.csv")[0] for p in (data_root / "test").glob("*__horizontal_well.csv"))
        print(f"[data-root] full test root={data_root} wells={len(keep_wells)}", flush=True)
        step = stamp("data_root", step)

    asset_root = find_asset_root()
    manifest = json.loads((asset_root / "manifest.json").read_text(encoding="utf-8"))
    features = json.loads((asset_root / "feature_columns.json").read_text(encoding="utf-8"))
    configure_feature_env(manifest)
    model_dir = ensure_model_dir(asset_root)
    upf_asset_root = find_upf_asset_root()
    upf_manifest = json.loads((upf_asset_root / "manifest.json").read_text(encoding="utf-8"))
    final_features = json.loads((upf_asset_root / "feature_columns.json").read_text(encoding="utf-8"))
    upf_features = json.loads((upf_asset_root / "upf_features.json").read_text(encoding="utf-8"))
    if upf_features != UPF_FEATURES:
        raise RuntimeError(f"UPF feature mismatch: asset={upf_features} code={UPF_FEATURES}")
    final_model_dir = ensure_final_model_dir(upf_asset_root)
    sg_asset_root = find_sg_asset_root()
    upf_sg_modelb_asset_root = find_upf_sg_modelb_asset_root()
    warp_asset_root = find_warp_asset_root()
    geom_asset_root = find_geom_asset_root()
    member_asset_root = find_member_asset_root()
    modelb_asset_root = find_modelb_asset_root()
    upf_sg_modelb_manifest = json.loads((upf_sg_modelb_asset_root / "manifest.json").read_text(encoding="utf-8"))
    upf_sg_modelb_features = json.loads((upf_sg_modelb_asset_root / "feature_columns.json").read_text(encoding="utf-8"))
    upf_sg_modelb_dir = ensure_upf_sg_modelb_dir(upf_sg_modelb_asset_root)
    modelb_manifest = json.loads((modelb_asset_root / "manifest.json").read_text(encoding="utf-8"))
    print(
        f"[asset] root={asset_root} recipe={manifest.get('recipe')} local_cv={manifest.get('local_cv_rmse')} "
        f"features={len(features)} hash={file_hash(features)} model_dir={model_dir}",
        flush=True,
    )
    print(
        f"[asset-final] root={upf_asset_root} recipe={upf_manifest.get('recipe')} cv={upf_manifest.get('cv_rmse')} "
        f"features={len(final_features)} hash={file_hash(final_features)} model_dir={final_model_dir}",
        flush=True,
    )
    print(
        f"[asset-sg] root={sg_asset_root} has_online_lib={(sg_asset_root / 'sg_path_online_lib.py').exists()}",
        flush=True,
    )
    print(
        f"[asset-upf-sg-modelb] root={upf_sg_modelb_asset_root} recipe={upf_sg_modelb_manifest.get('recipe')} "
        f"cv={upf_sg_modelb_manifest.get('local_cv_rmse')} features={len(upf_sg_modelb_features)} "
        f"hash={file_hash(upf_sg_modelb_features)} model_dir={upf_sg_modelb_dir}",
        flush=True,
    )
    print(
        f"[asset-warp] root={warp_asset_root} (modelb_v2 特徴専用) | "
        f"[asset-geom] root={geom_asset_root} bundles={list(GEOM_BUNDLES)} (アンカー専用) | "
        f"anchor_w=(f249={W_F249},geom={W_GEOM},hmm={W_HMM})",
        flush=True,
    )
    print(
        f"[asset-modelb] root={modelb_asset_root} recipe={modelb_manifest.get('recipe')} "
        f"cv={modelb_manifest.get('local_cv_rmse')} member={member_asset_root}",
        flush=True,
    )
    print(
        "[upf-config] "
        + json.dumps([cfg.__dict__ for cfg in FAMILIES], sort_keys=True)
        + f" cluster_gap={os.environ.get('ROGII_UPF_CLUSTER_GAP', '6')}",
        flush=True,
    )
    step = stamp("asset_load", step)

    public = load_public_source(asset_root)
    public.DATA = data_root
    os.environ["DATA_DIR"] = str(data_root)
    print(f"[data] public.DATA={public.DATA} keep_wells={keep_wells}", flush=True)
    si, dfield = public._build_imputers(T0)
    step = stamp("public_imputers", step)

    test_df = public._build_full(public.DATA / "test", False, si, dfield, T0, "test")
    test_df = test_df.reset_index(drop=True)
    print(
        f"[features] full249 test_df={test_df.shape} wells={test_df['well'].nunique()} "
        f"feature_hash_expected={file_hash(features)}",
        flush=True,
    )
    for col in ["last_tvt", "pf_ancc_d", "cal_proj", "noc_proj"]:
        if col in test_df.columns:
            arr = test_df[col].to_numpy(float)
            print(f"[audit] {col}: mean={np.nanmean(arr):.6f} std={np.nanstd(arr):.6f}", flush=True)
    step = stamp("public_full249_feature_build", step)

    base_pred = predict_lgb(model_dir, features, test_df, "public_base")
    step = stamp("public_lgb5_predict", step)

    # ★exp207 WARP: アンカーには入れない。modelb_v2 の warp_base_d / warp_sg_* 専用
    #   (ModelB-v2 manifest anchor_policy = deployed WARP path で学習済のため据え置き)。
    warp_pred = predict_warp_drift(warp_asset_root, test_df, data_root)
    step = stamp("warp_exp207_for_modelb", step)

    # ★exp257 アンカー: full249 + film_e6(2seed) + HMM
    geom_pred = predict_geom_drift(geom_asset_root, test_df, data_root)
    step = stamp("geom_film_e6_predict", step)
    hmm_drift = predict_hmm_drift(test_df, data_root)
    gate_anchor = (
        W_F249 * base_pred.astype(np.float64)
        + W_GEOM * geom_pred.astype(np.float64)
        + W_HMM * hmm_drift.astype(np.float64)
    ).astype(np.float64)
    print(
        f"[exp257-anchor] w=(f249={W_F249},geom={W_GEOM},hmm={W_HMM}) "
        f"mean={float(np.mean(gate_anchor)):.6f} std={float(np.std(gate_anchor)):.6f} "
        f"mean_abs_vs_full249={float(np.mean(np.abs(gate_anchor - base_pred))):.6f} "
        f"mean_abs_geom_vs_warp207={float(np.mean(np.abs(geom_pred - warp_pred))):.6f}",
        flush=True,
    )
    step = stamp("exp257_anchor", step)

    modelb_v2_drift = predict_modelb_v2_drift(
        test_df, data_root, base_pred, warp_pred, member_asset_root, modelb_asset_root
    )
    step = stamp("modelb_v2_predict", step)

    upf = build_upf_sidecar(test_df, data_root, base_pred)
    for col in UPF_FEATURES:
        arr = upf[col].to_numpy(float)
        print(f"[upf-audit] {col}: mean={np.nanmean(arr):.6f} std={np.nanstd(arr):.6f}", flush=True)
    step = stamp("online_upf_level10", step)

    work = test_df.copy()
    for col in UPF_FEATURES:
        work[col] = upf[col].to_numpy(np.float32)
    missing_final = [c for c in final_features if c not in work.columns]
    if missing_final:
        raise RuntimeError(f"missing final model features: {missing_final[:30]}")

    final_drift = predict_lgb(final_model_dir, final_features, work, "full249_upf")
    step = stamp("final_lgb5_predict", step)

    work["full249_upf_base_d"] = final_drift.astype(np.float32)
    # Re-bind Scheme2 UPF-sg lib after ModelB member modules polluted sys.modules.
    for mod in ("live_v2_candidate_generator", "sg_path_online_lib", "member_path_online_lib"):
        if mod in sys.modules:
            del sys.modules[mod]
    configure_sg_modules(sg_asset_root)
    from sg_path_online_lib import build_sg_path_features

    sg = build_sg_path_features(work, data_root, sg_asset_root, base_source="full249_upf_base_d")
    work = pd.concat([work.reset_index(drop=True), sg.reset_index(drop=True)], axis=1)
    for col in ["sg_base_d", "sg_prop_d", "sg_abs_move_d", "sg_candidate_disagree_std", "sg_candidate_disagree_range"]:
        arr = pd.to_numeric(work[col], errors="coerce").to_numpy(float)
        print(f"[sg-audit-main] {col}: mean={np.nanmean(arr):.6f} std={np.nanstd(arr):.6f}", flush=True)
    if float(pd.to_numeric(work["sg_abs_move_d"], errors="coerce").fillna(0.0).mean()) <= 1e-6:
        raise RuntimeError("sg_path proposal is degenerate; refusing semantic top4 submission")
    step = stamp("sg_path_upf_anchor", step)

    upf_sg_modelb_drift = predict_lgb(upf_sg_modelb_dir, upf_sg_modelb_features, work, "upf_sg_modelb")
    step = stamp("upf_sg_modelb_lgb5_predict", step)

    candidates = {
        "sg_prop": pd.to_numeric(work["sg_prop_d"], errors="coerce").fillna(0.0).to_numpy(np.float64),
        "upf_sg_modelb": upf_sg_modelb_drift.astype(np.float64),
        "upf_level": final_drift.astype(np.float64),
        "modelb_v2": modelb_v2_drift,
        # exp257-anchor: key stays 'full249'; value is the exp257 3-arm blend (full249+film_e6 2seed+HMM).
        "full249": gate_anchor,
    }
    semantic_drift, semantic_diag = full249_conservative_gate_drift(work, data_root, candidates)
    diag_path = OUT_DIR / "full249_gate_diag.csv"
    semantic_diag.to_csv(diag_path, index=False)
    print(
        f"[exp258-exp257anchor-scheme2-5cand] mode={TOP4_ANCHOR_MODE} candidates={TOP4_CANDIDATES} "
        f"alpha={GATE_ALPHA} cap={GATE_CAP} margin={GATE_MARGIN} gap={GATE_GAP} reqwins={GATE_REQ_WINS} "
        f"weights=({GATE_W_TRAJ},{GATE_W_GR},{GATE_W_SUPPORT}) "
        f"mean_abs_vs_anchor={float(np.mean(np.abs(semantic_drift - candidates['full249']))):.6f} "
        f"applied={int(semantic_diag['applied'].sum())}/{len(semantic_diag)} "
        f"diag={diag_path}",
        flush=True,
    )
    for name, arr in candidates.items():
        print(
            f"[candidate] {name}: mean={float(np.nanmean(arr)):.6f} std={float(np.nanstd(arr)):.6f} "
            f"mean_abs_vs_gate={float(np.nanmean(np.abs(arr - semantic_drift))):.6f}",
            flush=True,
        )
    step = stamp("full249_conservative_gate", step)

    tvt = work["last_tvt"].to_numpy(np.float64) + semantic_drift
    out_df = pd.DataFrame({"id": work["id"].to_numpy(), "tvt": tvt})
    sample = pd.read_csv(public.DATA / "sample_submission.csv")
    sub = sample[["id"]].merge(out_df, on="id", how="left")
    n_missing = int(sub["tvt"].isna().sum())
    perwell_std = float(pd.DataFrame({"well": work["well"], "tvt": tvt}).groupby("well")["tvt"].std().median())
    print(
        f"[sanity] rows={len(sub)} missing={n_missing} pred_mean={float(np.nanmean(tvt)):.6f} "
        f"pred_std={float(np.nanstd(tvt)):.6f} perwell_std_med={perwell_std:.6f}",
        flush=True,
    )
    if n_missing:
        raise RuntimeError(f"submission has {n_missing} missing predictions")
    if not np.isfinite(sub["tvt"].to_numpy(float)).all():
        raise RuntimeError("submission contains non-finite predictions")
    if perwell_std <= 0.1:
        raise RuntimeError(f"degenerate per-well std: {perwell_std}")
    out_path = OUT_DIR / "submission.csv"
    sub.to_csv(out_path, index=False)

    summary = {
        "rows": int(len(work)),
        "wells": int(work["well"].nunique()),
        "keep_wells": keep_wells,
        "elapsed_sec": float(time.time() - T0),
        "base_features": int(len(features)),
        "base_feature_hash": file_hash(features),
        "final_features": int(len(final_features)),
        "final_feature_hash": file_hash(final_features),
        "final_cv": upf_manifest.get("cv_rmse"),
        "semantic_local_cv_rmse": None,
        "semantic_recipe": (
            "exp257 3-arm anchor (full249 + film_e6 2seed + HMM) + strict Scheme2 gate "
            "(5-way incl. ModelB-v2; ModelB-v2 keeps exp207-WARP sidecars)"
        ),
        "semantic_private_safe": (
            "Online uses only official test horizontal/typewell visible columns, hidden GR, "
            "known TVT_input heel calibration, pretrained OOF-trained model assets, and no hidden target."
        ),
        "semantic_params": {
            "anchor_mode": TOP4_ANCHOR_MODE,
            "sg_base_source": "full249_upf_base_d",
            "posterior_anchor": "full249_key_exp257_3arm_value",
            "anchor_weights": {"full249": W_F249, "geom_film_e6": W_GEOM, "hmm": W_HMM},
            "geom_bundles": list(GEOM_BUNDLES),
            "warp_exp207_role": "modelb_v2_sidecar_only (not in anchor)",
            "hmm_cfg": HMM_CFG,
            "candidates": list(TOP4_CANDIDATES),
            "alpha": GATE_ALPHA,
            "cap": GATE_CAP,
            "margin": GATE_MARGIN,
            "gap": GATE_GAP,
            "reqwins": GATE_REQ_WINS,
            "w_traj": GATE_W_TRAJ,
            "w_gr": GATE_W_GR,
            "w_support": GATE_W_SUPPORT,
        },
        "upf_features": UPF_FEATURES,
        "upf_config": [cfg.__dict__ for cfg in FAMILIES],
        "sg_asset_root": str(sg_asset_root),
        "upf_sg_modelb_asset_root": str(upf_sg_modelb_asset_root),
        "warp_asset_root": str(warp_asset_root),
        "geom_asset_root": str(geom_asset_root),
        "member_asset_root": str(member_asset_root),
        "modelb_asset_root": str(modelb_asset_root),
        "output": str(out_path),
    }
    summary_path = OUT_DIR / "submission_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[done] wrote {out_path} rows={len(sub)}", flush=True)
    print(f"[done] summary {summary_path}", flush=True)
    print(f"[timing] total={time.time() - T0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
