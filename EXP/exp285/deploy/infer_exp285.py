#!/usr/bin/env python3
"""exp262 — ModelB v4 単体(direct) 推論スクリプト。

パイプライン:
  full249(5fold平均) → WARP(bundle ensemble) → HMM-exp224(GPU/CPU) → exp249 blend
  → sg+member path → warp_sg path → **hmm_sg path(新規)** → cross(warp+hmm 38列)
  → **ModelB v4(368特徴)** → **direct**: tvt = last_tvt + v4_drift → submission.csv

★v3 との差分（本ファイルの改造点）:
  ① hmm_sg pass を追加（warp_sg pass と同型, base_source="hmm_base_d", add_prefix("hmm_")）。
  ② cross は build_cross_features.add_cross_features(with_hmm=True, anchor_label="exp249") で
     生成（yiyu の add_cross_features は warp 版のみ。数式の正 = build_cross_features.py）。
  ③ ModelB v3 → v4 に差し替え（features.json 368列 / model_fold{1-5}.txt）。
  ④ PairGate 削除 → direct（apply_modelb_v3_pair_gate を呼ばない）。
  ⑤ WARP_VARIANT={e207,e229} で bundle と v4 モデルを版ごとに切替。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
アタッチが必要な外部データセット（Kaggle）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  1. コンペデータ      : /kaggle/input/competitions/rogii-wellbore-geology-prediction  [必須]
  2. full249 LGB 5fold : public_xgb_train19_source.py + feature_columns.json(249)
                         + manifest.json + models/fold{1-5}.txt                         [必須]
  3. memberpath assets : online libs(sg/member/live_v2/strong_base/rawpfmean)
                         + selector(et.joblib, lgb_selector.txt, member_selector_*.txt)  [必須]
  4. ModelB v4 モデル  : features.json(368) + model_fold{1-5}.txt
                         e207版=…/v4_full773 / e229版=…/_e229_archive/…/v4_full773        [必須]
  5. WARP アーム       : deploy_warp.py + bundle
                         e207=warp_raw_bundle.pt / e229=warp_multiseed_bundle.pt          [必須]
  6. cross ライブラリ  : build_cross_features.py（案A: bit一致保証）                       [必須]
  ※ HMM-exp224 は本ファイルにインライン（追加データ不要）。

Accelerator : GPU(T4) 推奨（HMM CUDA 融合カーネル）。CPU フォールバックあり(遅い)。
出力        : submission.csv（/kaggle/working/ 優先, なければスクリプト隣）
スモーク    : ROGII_MAX_TEST_WELLS=N で先頭 N 井のみ実行。
版切替      : WARP_VARIANT=e207(既定) / e229。
検証        : python3 infer_modelb_v4.py --verify-cross でローカル(torch不要)cross検証。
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

# exp249 blend weights (固定, 学習と一致)
EXP249_W_FULL249 = 0.60
EXP249_W_WARP = 0.20
EXP249_W_HMM = 0.20
HMM_BUDGET_GB = float(os.environ.get("ROGII_HMM_BUDGET_GB", "6.0") or "6.0")
HMM_TPB = int(os.environ.get("ROGII_HMM_TPB", "128") or "128")

WARP_VARIANT = os.environ.get("WARP_VARIANT", "e207").strip().lower()
if WARP_VARIANT not in ("e207", "e229"):
    raise SystemExit(f"WARP_VARIANT must be e207 or e229 (got {WARP_VARIANT!r})")
WARP_DEVICE = os.environ.get("ROGII_WARP_DEVICE", "cpu").strip()  # cpu で yiyu deploy と一致

REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")

T0 = time.time()


# =====================================================================
# CONFIG — 1箇所集約。Kaggle 標準パス優先・無ければローカルにフォールバック。
# 版切替(e207/e229)で変わるのは V4_ASSET と WARP_BUNDLE の2つだけ。
# =====================================================================
def _first_existing(cands: list[Path], label: str, required: bool = True) -> Path | None:
    for c in cands:
        if c.exists():
            print(f"[cfg] {label:12s} OK       {c}", flush=True)
            return c
    print(f"[cfg] {label:12s} ⚠ MISSING (tried: {[str(c) for c in cands]})", flush=True)
    if required:
        raise FileNotFoundError(f"{label} not found")
    return None


def build_config() -> dict[str, Path]:
    v4_local = (
        REPO / "EXP/exp262/artifacts/modelb/v4_full773"
        if WARP_VARIANT == "e207"
        else REPO / "EXP/exp262/artifacts/_e229_archive/modelb/v4_full773"
    )
    warp_bundle_name = "warp_raw_bundle.pt" if WARP_VARIANT == "e207" else "warp_multiseed_bundle.pt"
    warp_bundle_local = (
        REPO / "EXP/exp207/warp_raw_bundle.pt"
        if WARP_VARIANT == "e207"
        else REPO / "EXP/exp229/idea5/results-5/warp_multiseed_bundle.pt"
    )

    cfg: dict[str, Path] = {}
    cfg["COMP_DIR"] = _first_existing(
        [
            Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction"),
            Path("/kaggle/input/rogii-wellbore-geology-prediction"),
            REPO / "EXP/exp262/artifacts/pseudo_root",
        ],
        "COMP_DIR",
    )
    cfg["BASE_ASSET"] = _first_existing(  # full249: source + feature_columns(249) + manifest + models/
        [
            Path("/kaggle/input/rogii-public-train19-lgb5fold-assets"),
            Path("/kaggle/input/rogii-full249-lgb5fold"),
            REPO / "yiyu_/full249",
        ],
        "BASE_ASSET",
    )
    cfg["MEMBER_ASSET"] = _first_existing(  # online libs + selectors
        [
            Path("/kaggle/input/rogii-online-common-memberpath-assets-v001"),
            REPO / "yiyu_/rogii_memberpath_modelb_v2_assets_pack_20260718/assets/rogii-online-common-memberpath-assets-v001",
        ],
        "MEMBER_ASSET",
    )
    # ★exp285: variant(t1/u1)ごとの ModelB 資産。features.json + model_fold{1-5}.txt
    _v = os.environ.get("EXP285_VARIANT", "t1").strip().lower()
    _sub = {"t1": "t1_avg", "u1": "u1_conf"}[_v]
    cfg["V5NA_ASSET"] = _first_existing(
        [
            Path(f"/kaggle/input/rogii-exp285-modelb/{_sub}"),
            REPO / f"EXP/exp285/deploy/datasets/rogii-exp285-modelb/{_sub}",
        ],
        "MODELB_ASSET",
    )
    cfg["SDF_ASSET"] = _first_existing(  # ★exp269: CNN-SDF v3.1 (code/ + weights/fold_{0..4}_best.pth)
        [
            Path("/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1"),
            REPO / "wody_wody/kaggle_infer_v3.1",
        ],
        "SDF_ASSET",
    )
    cfg["SDF_ASSET2"] = _first_existing(  # ★exp285: CNN-SDF v3.51(weights のみ使う。code は v3.1 と同一)
        [
            Path("/kaggle/input/rogii-cnn-sdf-v351/kaggle_infer_v3.51"),
            REPO / "wody_wody/kaggle_infer_v3.51",
        ],
        "SDF_ASSET2",
    )
    cfg["WARP_CODE"] = _first_existing(  # dir containing deploy_warp.py (model class)
        [
            Path(f"/kaggle/input/rogii-warp-{WARP_VARIANT}"),
            Path("/kaggle/input/rogii-warp-arm-v001"),
            REPO / "EXP/exp207",
        ],
        "WARP_CODE",
    )
    cfg["WARP_BUNDLE"] = _first_existing(  # bundle file (name differs by variant)
        [
            Path(f"/kaggle/input/rogii-warp-{WARP_VARIANT}/{warp_bundle_name}"),
            Path("/kaggle/input/rogii-warp-arm-v001") / warp_bundle_name,
            cfg["WARP_CODE"] / warp_bundle_name,
            warp_bundle_local,
        ],
        "WARP_BUNDLE",
    )
    cfg["CROSS_LIB"] = _first_existing(  # ★exp269: build_cross_features.py(with_sdf 対応版が必須)
        [
            Path("/kaggle/input/rogii-exp269-cross"),
            Path(__file__).resolve().parent,   # deploy/ に同梱した exp269 版
            REPO / "EXP/exp269",
        ],
        "CROSS_LIB",
    )
    return cfg


# =====================================================================
# HMM exp224 (inlined verbatim from yiyu rogii-modelb-v3-pairgate-warp35-v001.py).
# CUDA fused forward-backward kernels (preferred) with a torch fallback.
# .ipynb 化する場合も @cuda.jit は cache 指定なしなので no-locator 問題は無い。
# =====================================================================
HMM_NEG64 = -1.0e18


def _hmm_prep(hw, tw, step=0.20, n_rates=41, rate_span=0.10, sig_r=0.002, sig_p=0.02,
              df=4.0, emission="gauss", lam=1.0, sigma_mode="std", start_sig=0.75,
              r0_sig=0.01, band_pad=150.0, mom=0.998, rate_center="zero"):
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
    """HMM-exp224 smoother -> drift aligned to test_df rows (TVT_hmm - last_tvt, 0 for missing)."""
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
# Asset / source discovery and prediction helpers.
# =====================================================================
def stamp(label: str, start: float) -> float:
    now = time.time()
    print(f"[timing] {label}={now - start:.2f}s total={now - T0:.2f}s", flush=True)
    return now


def file_hash(items: list[str]) -> str:
    return hashlib.md5(",".join(items).encode()).hexdigest()[:8]


def configure_feature_env(manifest: dict[str, object]) -> None:
    feature_env = manifest.get("public_train19_feature_env", {})
    if not isinstance(feature_env, dict):
        feature_env = {}
    defaults = {
        "LIKPF_MSEED": 8, "MULTISCALE": 0, "POSTERIOR": 0, "DIPFUSE": 0, "TRAJ": 0,
        "LINMDZ": 0, "GRFEATS2": 0, "PMF": 1, "REPSECTION": 0, "SELFCORR": 0,
        "GEOSPECTRUM": 0, "RATEFEAT": 0, "DETERMINISTIC": 0, "EVALCAL": 0,
        "GLOBALDECODE": 0, "GEOPEARSON": 0, "NMODES": 3, "MODESK": 1, "MODECONF": 1,
        "PNS": 48, "PNP": 400,
    }
    for key, value in {**defaults, **feature_env}.items():
        os.environ[str(key)] = str(value)


def materialize_source(asset_root: Path, name: str) -> Path:
    candidates = [Path(__file__).resolve().with_name(name), asset_root / name]
    for src in candidates:
        if src.exists():
            if str(src).startswith("/kaggle/input/"):
                dst_dir = Path("/tmp/rogii_modelb_v4_sources")
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / name
                shutil.copy2(src, dst)
                return dst
            return src
    raise FileNotFoundError(f"{name} not found (asset_root={asset_root})")


def load_public_source(base_asset: Path):
    source_path = materialize_source(base_asset, "public_xgb_train19_source.py")
    source_dir = str(source_path.parent)
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    print(f"[source] public={source_path}", flush=True)
    return importlib.import_module("public_xgb_train19_source")


def _install_simpleimputer_shim(sg_mod) -> None:
    """★学習(CV)と同一の ET+LGB スコアリングを deploy でも再現するための互換 shim。

    et.joblib は sklearn 1.3.2 産。sklearn>=1.6 の SimpleImputer は fit 時に
    `_fill_dtype = X.dtype` を保存し transform で読むが 1.3.2 pickle には無いため
    `AttributeError: 'SimpleImputer' object has no attribute '_fill_dtype'` で落ち、
    ライブラリは **ET を silent skip して LGB 単独スコア**になる（= 学習時と別物）。

    `_fill_dtype` は fit 時の X.dtype でしかなく、数値パイプラインでは
    `statistics_.dtype` と一致する。用途は (a) can_cast チェック
    (b) statistics.astype(_fill_dtype) の2つだけで、どちらも同値なら no-op。

    ライブラリ本体は改変せず、既存フック `_patch_sklearn_tree_pickle_compat` をラップ。
    ★学習側 build_sidecars.py:_install_simpleimputer_shim と同一実装。
    """
    try:
        from sklearn.impute import SimpleImputer
    except Exception as e:
        print(f"⚠ SimpleImputer shim を入れられない: {type(e).__name__}: {e}", flush=True)
        return

    orig = getattr(sg_mod, "_patch_sklearn_tree_pickle_compat", None)
    if orig is None:
        print("⚠ sg lib に _patch_sklearn_tree_pickle_compat が無い → shim 未適用", flush=True)
        return

    def _fix(obj) -> int:
        n = 0
        seen: set[int] = set()
        stack = [obj]
        while stack:
            o = stack.pop()
            if id(o) in seen:
                continue
            seen.add(id(o))
            if isinstance(o, SimpleImputer) and not hasattr(o, "_fill_dtype"):
                stats = getattr(o, "statistics_", None)
                if stats is not None and hasattr(stats, "dtype"):
                    o._fill_dtype = stats.dtype
                    n += 1
            for attr in ("steps", "transformers_", "estimators_", "named_steps"):
                v = getattr(o, attr, None)
                if isinstance(v, dict):
                    stack.extend(v.values())
                elif isinstance(v, (list, tuple)):
                    for it in v:
                        stack.extend(it if isinstance(it, (list, tuple)) else [it])
        return n

    def patched(model, *a, **kw):
        res = orig(model, *a, **kw)
        try:
            n = _fix(model)
            if n:
                print(f"[shim] SimpleImputer._fill_dtype を {n} 個補完 (sklearn1.3.2 pickle 互換)", flush=True)
        except Exception as e:
            print(f"⚠ SimpleImputer shim 失敗(無視して続行): {type(e).__name__}: {e}", flush=True)
        return res

    sg_mod._patch_sklearn_tree_pickle_compat = patched
    print("[shim] SimpleImputer 互換 shim を装着 (ET+LGB スコアリングを学習と一致させる)", flush=True)


def configure_online_modules(member_asset: Path) -> None:
    for name in ["live_v2_candidate_generator.py", "sg_path_online_lib.py", "member_path_online_lib.py"]:
        path = materialize_source(member_asset, name)
        d = str(path.parent)
        if d not in sys.path:
            sys.path.insert(0, d)
    import live_v2_candidate_generator as livevp
    import sg_path_online_lib as _sg

    # ★学習(CV)と同一の ET+LGB スコアリングにする。これが無いと ET が skip され別物になる。
    _install_simpleimputer_shim(_sg)

    livevp._SURFACE_PRIOR_CACHE.clear()
    if hasattr(livevp, "VP_DIVERSE_TOPK"):
        livevp.VP_DIVERSE_TOPK = int(os.environ.get("ROGII_SGPATH_DIVERSE_TOPK", "60") or "60")
    if os.environ.get("ROGII_KEEP_SURFACE_EVENT_COSTS", "0") != "1":
        def _skip_surface_event_cost_columns(records, paths, hw, surface_tops, row_idx):
            return records
        livevp._add_surface_event_cost_columns = _skip_surface_event_cost_columns
        print("[source] skipped unused pseudo_event_* surface cost columns", flush=True)
    print(f"[source] live_v2={Path(livevp.__file__).resolve()}", flush=True)


def make_visible_comp_root(comp_root: Path, *, max_wells: int) -> tuple[Path, list[str]]:
    test_dir = comp_root / "test"
    wells = sorted(p.name.split("__horizontal_well.csv")[0] for p in test_dir.glob("*__horizontal_well.csv"))
    if int(max_wells) <= 0:
        print(f"[visible-root] using full test root wells={len(wells)} root={comp_root}", flush=True)
        return comp_root, wells
    keep = wells[: int(max_wells)]
    if len(wells) <= len(keep):
        return comp_root, keep
    out_root = Path("/tmp/rogii_visible_modelb_v4_comp")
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


def resolve_fold_dir(root: Path, glob_pat: str) -> Path:
    """Return the directory holding 5 fold model files matching glob_pat.
    Checks root, root/models, root/<subdirs>; extracts a sibling .zip if needed."""
    for cand in (root, root / "models"):
        if len(sorted(cand.glob(glob_pat))) == 5:
            return cand
    for sub in sorted(p for p in root.glob("*") if p.is_dir()):
        if len(sorted(sub.glob(glob_pat))) == 5:
            return sub
    for zf in sorted(root.glob("*.zip")):
        out_dir = Path("/tmp") / f"rogii_v4_{zf.stem}"
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zf) as z:
            z.extractall(out_dir)
        for cand in (out_dir, out_dir / "models", *[p for p in out_dir.glob("*") if p.is_dir()]):
            if len(sorted(cand.glob(glob_pat))) == 5:
                return cand
    raise FileNotFoundError(f"no 5 fold files matching {glob_pat!r} under {root}")


def predict_lgb(model_dir: Path, features: list[str], test_df: pd.DataFrame, label: str,
                glob_pat: str = "fold*.txt") -> np.ndarray:
    import lightgbm as lgb

    models = sorted(model_dir.glob(glob_pat))
    if len(models) != 5:
        raise RuntimeError(f"{label}: expected 5 fold models, found {len(models)} ({glob_pat} in {model_dir})")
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


def _load_warp_e229(warp, bundle_path: Path, device):
    """e229 multiseed bundle {seed:{fold:{"raw":state,"norm":{fmean,fstd,tmean,tstd}}}}
    -> flat list[(model, fmean, fstd, tmean, tstd)] over all seed×fold (=S×5)."""
    import torch

    bundle = torch.load(bundle_path, map_location=device, weights_only=False)
    models = []
    for sr in sorted(bundle.keys()):
        for f in sorted(bundle[sr].keys()):
            b = bundle[sr][f]
            m = warp.WARP_U2Net(in_ch=15, use_typewell=True).to(device)
            m.load_state_dict(b["raw"]); m.eval()
            nrm = b["norm"]
            models.append((m, nrm["fmean"], nrm["fstd"], nrm["tmean"], nrm["tstd"]))
    return models


def compute_warp_drift(test_df: pd.DataFrame, data_root: Path, warp_code: Path,
                       bundle_path: Path, variant: str) -> np.ndarray:
    sys.path.insert(0, str(warp_code))
    import deploy_warp as warp

    device = WARP_DEVICE
    if device != "cpu":
        try:
            import torch
            if not torch.cuda.is_available():
                device = "cpu"
        except Exception:
            device = "cpu"
    print(f"[warp] variant={variant} device={device} code={warp_code} bundle={bundle_path.name}", flush=True)
    if variant == "e229":
        models = _load_warp_e229(warp, bundle_path, device)
    else:
        models = warp.load_bundle(bundle_path, device)
    print(f"[warp] n_models={len(models)}", flush=True)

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


# =====================================================================
# main
# =====================================================================
SDF_CONF_COLS = ["sdf_conf_seg_peak", "sdf_conf_seg_ent", "sdf_conf_ver_gap", "sdf_conf_seg_npeak"]


def _sdf_column_features(sdf: np.ndarray, seg: np.ndarray) -> dict:
    """★exp285: (T,H) マップ → H 本の列ごとスカラー。EXP/exp285/build_sdf_map_features.py と同一定義。"""
    a = np.abs(sdf)
    T = a.shape[0]
    t_star = np.argmin(a, axis=0)
    h_idx = np.arange(a.shape[1])
    peak = seg.max(axis=0)
    p = seg / (seg.sum(axis=0, keepdims=True) + 1e-9)
    ent = -(p * np.log(p + 1e-9)).sum(axis=0) / np.log(T)
    above = seg > (0.5 * peak[None, :] + 1e-9)
    npeak = (above.astype(np.int8)[1:] > above.astype(np.int8)[:-1]).sum(axis=0) + above[0].astype(np.int64)
    return {"t_star": t_star, "seg_peak": peak.astype(np.float32),
            "seg_ent": ent.astype(np.float32), "seg_npeak": npeak.astype(np.float32)}


def compute_sdf_drift(test_df: pd.DataFrame, data_root: Path, sdf_code: Path,
                      sdf_weight: Path, decode: str = "argmin",
                      sdf_weight2: Path | None = None, want_conf: bool = False):
    """★exp285: CNN-SDF **2バンドル(v3.1 + v3.51)** の SDF/seg 場を平均 → 復号 → drift。

    exp285 の T1 = 学習時 `sdf_avg`(= v3.1 と v3.51 の**マップ**を平均してから argmin 復号)。
    deploy では fold 分割が無いので **2版 × 5fold = 10 モデルの場を平均**する
    (exp276 deploy が 1版 5fold を平均していたのと同型の拡張)。

    want_conf=True のとき confidence 4列も返す(U1 用)。
    ★confidence は **fold 対ごとに作って 5 個平均**する(map 平均から作らない)。根拠:
      学習時の confidence は「その井を見ていない fold **1本**」の統計。マップを平均してから
      統計を取るとピークが鈍り分布が変わる(実測: seg_peak が学習 0.847 に対し map平均 0.857/
      per-fold 0.913、ver_gap は学習 3.03 に対し map平均 0.95/per-fold 2.07 ※学習井は 4/5 が
      leaky なので過小。leaky/honest 比 0.604 を確認済 → test では per-fold 平均が学習分布を再現)。
      詳細は EXP/exp285/check_conf_deploy_recipe.py / check_conf_fold_leak.py。

    戻り値: want_conf=False → drift(np.ndarray) / True → (drift, {col: np.ndarray})
    """
    import torch
    t0 = time.time()
    test_dir = data_root / "test"
    last_tvt = test_df["last_tvt"].to_numpy(np.float64)
    unique_wells = pd.unique(test_df["well"].astype(str).to_numpy())

    if str(sdf_code) not in sys.path:
        sys.path.insert(0, str(sdf_code))
    from config.cnn_sdf_config import Config as SdfConfig
    SdfConfig.TRAIN_DIR = data_root / "train"
    SdfConfig.TEST_DIR = test_dir
    sdf_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    SdfConfig.DEVICE = sdf_device
    from src.dataset import WellboreSDFDataset
    from src.model import GeoSteerNet, build_viterbi_cost_matrix
    from src.train import map_h_to_original, viterbi_decode_future

    def _load(wdir: Path, tag: str) -> list:
        ms = []
        for f in range(SdfConfig.N_FOLDS):
            mp = wdir / f"fold_{f}_best.pth"
            if not mp.exists():
                raise FileNotFoundError(f"[sdf:{tag}] missing weight {mp}")
            m = GeoSteerNet().to(sdf_device)
            m.output_type = ["inference"]
            # ★v3.1 と v3.51 は推論 forward が byte 同一・アーキ config も一致するので同じ code で載る
            inc = m.load_state_dict(torch.load(mp, map_location=sdf_device, weights_only=True), strict=True)
            if getattr(inc, "missing_keys", None) or getattr(inc, "unexpected_keys", None):
                raise RuntimeError(f"[sdf:{tag}] state_dict mismatch on {mp.name}")
            m.eval()
            ms.append(m)
        return ms

    models_a = _load(sdf_weight, "v3.1")
    models_b = _load(sdf_weight2, "v3.51") if sdf_weight2 is not None else []
    if sdf_weight2 is None:
        raise RuntimeError("[sdf] exp285 は 2バンドル必須(SDF_ASSET2 が解決できていない)")
    print(f"[sdf] device={sdf_device} decode={decode} bundles=2 folds={len(models_a)}+{len(models_b)}"
          f" want_conf={want_conf}", flush=True)

    sdf_tvt_map: dict[str, float] = {}
    conf_map: dict[str, dict] = {} if want_conf else {}
    n_skip = 0
    for wi, wid in enumerate(unique_wells):
        wf = test_dir / f"{wid}__horizontal_well.csv"
        tf = test_dir / f"{wid}__typewell.csv"
        if not (wf.exists() and tf.exists()):
            n_skip += 1
            continue
        df_w = pd.read_csv(wf)
        if "TVT_input" not in df_w.columns or df_w["TVT_input"].notna().sum() == 0:
            n_skip += 1
            continue
        sample = WellboreSDFDataset(well_files=[wf], is_train=False)[0]
        batch = {k: (v.unsqueeze(0).to(sdf_device) if torch.is_tensor(v) else v)
                 for k, v in sample.items()}
        with torch.no_grad():
            oa = [mm(batch) for mm in models_a]
            ob = [mm(batch) for mm in models_b]
        sa = [o["sdf"][0, 0].float().cpu().numpy() for o in oa]
        ga = [o["seg"][0, 0].float().cpu().numpy() for o in oa]
        sb = [o["sdf"][0, 0].float().cpu().numpy() for o in ob]
        gb = [o["seg"][0, 0].float().cpu().numpy() for o in ob]
        sdf_field = np.mean(sa + sb, axis=0)      # ★10モデル平均(2版×5fold)
        seg_field = np.mean(ga + gb, axis=0)

        if decode == "argmin":
            best_t_idx = np.argmin(np.abs(sdf_field), axis=0)
        else:
            best_t_idx = viterbi_decode_future(
                build_viterbi_cost_matrix(sdf_field, seg_field),
                anchor_t_idx=int(sample["anchor_t_idx"]),
                H_H=SdfConfig.H_H, transition_penalty=0.10)
        t_seg_tvt = sample["t_seg_tvt"].numpy()
        h_seg_tvt = sample["h_seg_tvt"].numpy()
        pred_tvt_H = t_seg_tvt[best_t_idx].copy()
        pred_tvt_H[: SdfConfig.H_H] = h_seg_tvt[: SdfConfig.H_H]
        anchor_tvt = float(df_w["TVT_input"].dropna().iloc[-1])
        o_len, h_ps, h_s = len(df_w), int(sample["h_ps"]), int(sample["h_s"])
        pred_full = map_h_to_original(
            pred_tvt_H, o_len=o_len, h_ps=h_ps, H_S=h_s,
            H_H=SdfConfig.H_H, H_F=SdfConfig.H_F, anchor_tvt=anchor_tvt)
        eval_idx = np.flatnonzero(df_w["TVT_input"].isna().to_numpy())
        for idx in eval_idx:
            v = float(pred_full[idx])
            if np.isfinite(v):
                sdf_tvt_map[f"{wid}_{int(idx)}"] = v

        if want_conf:
            # ★fold 対ごとに列統計 → 5 個のスカラーを平均(map 平均から作らない)
            per = []
            for f in range(len(models_a)):
                fa = _sdf_column_features(0.5 * (sa[f] + sb[f]), 0.5 * (ga[f] + gb[f]))
                f31 = _sdf_column_features(sa[f], ga[f])
                f351 = _sdf_column_features(sb[f], gb[f])
                gap = np.abs(t_seg_tvt[f31["t_star"]] - t_seg_tvt[f351["t_star"]]).astype(np.float32)
                per.append({"sdf_conf_seg_peak": fa["seg_peak"], "sdf_conf_seg_ent": fa["seg_ent"],
                            "sdf_conf_ver_gap": gap, "sdf_conf_seg_npeak": fa["seg_npeak"]})
            for c in SDF_CONF_COLS:
                vh = np.mean([p[c] for p in per], axis=0)
                # ★スカラー特徴なのでアンカー節点は入れない(学習側 build_sdf_map_features.py と同じ)
                vfull = map_h_to_original(vh.astype(np.float64), o_len=o_len, h_ps=h_ps, H_S=h_s,
                                          H_H=SdfConfig.H_H, H_F=SdfConfig.H_F, anchor_tvt=None)
                for idx in eval_idx:
                    conf_map.setdefault(f"{wid}_{int(idx)}", {})[c] = float(vfull[idx])

        if (wi + 1) % 20 == 0:
            print(f"[sdf] {wi + 1}/{len(unique_wells)} wells ({time.time() - t0:.0f}s)", flush=True)

    del models_a, models_b
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ids = test_df["id"].astype(str).to_numpy()
    sdf_tvt = np.array([sdf_tvt_map.get(i, np.nan) for i in ids], dtype=np.float64)
    n_missing = int(np.isnan(sdf_tvt).sum())
    drift = np.where(np.isnan(sdf_tvt), 0.0, sdf_tvt - last_tvt).astype(np.float32)
    print(
        f"[sdf] drift mean={float(np.mean(drift)):.6f} std={float(np.std(drift)):.6f} "
        f"| persistence {n_missing}/{len(ids)} rows ({100.0 * n_missing / max(len(ids), 1):.2f}%) "
        f"| skip井 {n_skip} | {time.time() - t0:.0f}s", flush=True)
    if n_missing >= 0.25 * len(ids):
        raise RuntimeError(f"SDF missing too many rows ({n_missing}/{len(ids)}); id-format/path mismatch suspected")
    if not want_conf:
        return drift
    conf = {}
    for c in SDF_CONF_COLS:
        v = np.array([conf_map.get(i, {}).get(c, np.nan) for i in ids], dtype=np.float64)
        nz = int(np.isnan(v).sum())
        # 欠損は学習時中央値でなく 0 埋めせず、列ごとの有限値の中央値で埋める(木は NaN を分岐に使えるが
        # LightGBM の predict は NaN 可。ここでは分布を壊さない中央値埋めにする)
        if nz:
            med = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
            v = np.where(np.isnan(v), med, v)
        conf[c] = v.astype(np.float32)
        print(f"[sdf:conf] {c:22s} mean={float(np.mean(conf[c])):.4f} std={float(np.std(conf[c])):.4f}"
              f" filled={nz}", flush=True)
    return drift, conf


def main() -> None:
    t = T0
    cfg = build_config()

    # public source (full249) は DATA を import 時に確定するので DATA_DIR を先に立てる。
    if not Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction").exists():
        os.environ.setdefault("DATA_DIR", str(cfg["COMP_DIR"]))

    base_asset = cfg["BASE_ASSET"]
    member_asset = cfg["MEMBER_ASSET"]
    v5na_asset = cfg["V5NA_ASSET"]
    sdf_asset = cfg["SDF_ASSET"]
    sdf_code = sdf_asset / "code"
    sdf_weight = sdf_asset / "weights"
    SDF_DECODE = os.environ.get("SDF_DECODE", "argmin").strip().lower()  # ★argmin(CV8.083)固定
    if SDF_DECODE not in ("argmin", "viterbi"):
        raise SystemExit(f"SDF_DECODE must be argmin/viterbi (got {SDF_DECODE!r})")

    base_manifest = json.loads((base_asset / "manifest.json").read_text(encoding="utf-8"))
    base_features = json.loads((base_asset / "feature_columns.json").read_text(encoding="utf-8"))
    final_features = json.loads((v5na_asset / "features.json").read_text(encoding="utf-8"))  # ★v5na = features.json(411)
    configure_feature_env(base_manifest)
    print(
        f"[asset] variant={WARP_VARIANT} base_features={len(base_features)} "
        f"final_features={len(final_features)} sdf_decode={SDF_DECODE} hash={file_hash(final_features)}",
        flush=True,
    )
    EXP285_VARIANT = os.environ.get("EXP285_VARIANT", "t1").strip().lower()
    if EXP285_VARIANT not in ("t1", "u1"):
        raise SystemExit(f"EXP285_VARIANT must be t1/u1 (got {EXP285_VARIANT!r})")
    _expect_cols = 411 if EXP285_VARIANT == "t1" else 415
    if len(final_features) != _expect_cols:
        raise RuntimeError(
            f"exp285 {EXP285_VARIANT}: features.json expected {_expect_cols} cols, got {len(final_features)}")
    _want_conf = EXP285_VARIANT == "u1"
    if _want_conf and not all(c in final_features for c in SDF_CONF_COLS):
        raise RuntimeError(f"u1 features.json に confidence 列が無い: {SDF_CONF_COLS}")
    if (not _want_conf) and any(c in final_features for c in SDF_CONF_COLS):
        raise RuntimeError("t1 features.json に confidence 列が混入している")
    print(f"[exp285] variant={EXP285_VARIANT} expect_cols={_expect_cols} want_conf={_want_conf}", flush=True)

    base_model_dir = resolve_fold_dir(base_asset, "fold*.txt")           # full249: fold{1-5}.txt
    final_model_dir = resolve_fold_dir(v5na_asset, "model_fold*.txt")    # ★v5na: model_fold{1-5}.txt
    print(f"[asset] base_model_dir={base_model_dir} final_model_dir={final_model_dir}", flush=True)

    public = load_public_source(base_asset)
    configure_online_modules(member_asset)

    # cross ライブラリ (案A: build_cross_features を import して bit 一致で hmm cross を作る)
    if str(cfg["CROSS_LIB"]) not in sys.path:
        sys.path.insert(0, str(cfg["CROSS_LIB"]))
    import build_cross_features as bcf
    print(f"[source] cross_lib={Path(bcf.__file__).resolve()}", flush=True)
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
    print(f"[features] visible_df={test_df.shape} wells={len(visible_wells)}", flush=True)
    t = stamp("public_feature_build_and_filter", t)

    # 1) full249 (5fold平均) — exp249 anchor に必要
    full249_d = predict_lgb(base_model_dir, base_features, test_df, "base_full249").astype(np.float32)
    test_df["full249_d"] = full249_d
    t = stamp("base_full249_lgb_predict", t)

    # 2) WARP (bundle ensemble, variant で bundle/loader 切替)
    warp_d = compute_warp_drift(test_df, data_root, cfg["WARP_CODE"], cfg["WARP_BUNDLE"], WARP_VARIANT).astype(np.float32)
    test_df["warp_base_d"] = warp_d
    t = stamp("warp_predict", t)

    # ★2.5) CNN-SDF (exp264) — ★HMM(numba.cuda)の前に置き torch GPU を解放してから HMM へ。
    #        v5na では SDF は特徴のみ(sdf_base_d + sdf_sg + cross_sdf)。アンカーには入れない。
    _sdf_out = compute_sdf_drift(test_df, data_root, sdf_code, sdf_weight, decode=SDF_DECODE,
                                 sdf_weight2=cfg["SDF_ASSET2"] / "weights", want_conf=_want_conf)
    if _want_conf:
        sdf_d, _conf = _sdf_out
        for _c, _v in _conf.items():
            test_df[_c] = _v.astype(np.float32)
    else:
        sdf_d = _sdf_out
    sdf_d = sdf_d.astype(np.float32)
    test_df["sdf_base_d"] = sdf_d
    t = stamp("sdf_exp285_2bundle_predict", t)

    # 3) HMM-exp224 — ★列名 hmm_base_d（cross/passthrough/hmm_sg base_source が依存）
    hmm_d = compute_hmm_exp224_drift(test_df, data_root).astype(np.float32)
    test_df["hmm_base_d"] = hmm_d
    t = stamp("hmm_exp224_predict", t)

    # 4) exp249 anchor = 0.60*full249 + 0.20*WARP + 0.20*HMM  ★v5na は exp249 アンカー(SDF は含めない)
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

    # 5) sg + member path (base_source = exp249)
    sg_side, member_side = build_sg_and_member_path_features(
        test_df, data_root, member_asset, base_source="public_lgb_base_d"
    )
    test_df = pd.concat(
        [test_df.reset_index(drop=True), sg_side.reset_index(drop=True), member_side.reset_index(drop=True)],
        axis=1,
    )
    t = stamp("sg_and_member_path_features_exp249", t)

    # 6) warp_sg path (base_source = warp_base_d, prefix "warp_")
    warp_sg_side = build_sg_path_features(test_df, data_root, member_asset, base_source="warp_base_d")
    warp_sg_side = warp_sg_side.add_prefix("warp_")
    test_df = pd.concat([test_df.reset_index(drop=True), warp_sg_side.reset_index(drop=True)], axis=1)
    t = stamp("warp_sg_path_features", t)

    # ★① hmm_sg path (base_source = hmm_base_d, prefix "hmm_") — warp_sg と完全同型
    hmm_sg_side = build_sg_path_features(test_df, data_root, member_asset, base_source="hmm_base_d")
    hmm_sg_side = hmm_sg_side.add_prefix("hmm_")
    test_df = pd.concat([test_df.reset_index(drop=True), hmm_sg_side.reset_index(drop=True)], axis=1)
    t = stamp("hmm_sg_path_features", t)

    # ★★exp269 ⑦d: sdf_sg path (base_source = sdf_base_d, prefix "sdf_") — warp_sg/hmm_sg と完全同型
    sdf_sg_side = build_sg_path_features(test_df, data_root, member_asset, base_source="sdf_base_d")
    sdf_sg_side = sdf_sg_side.add_prefix("sdf_")
    test_df = pd.concat([test_df.reset_index(drop=True), sdf_sg_side.reset_index(drop=True)], axis=1)
    t = stamp("sdf_sg_path_features", t)

    # ★② cross features (warp 17 + hmm 21 + sdf 25 = 63列) via build_cross_features (数式の正・with_sdf)
    for soft in ("pf_ancc_d", "beam_mean_d", "sc_ens_d"):
        if soft not in test_df.columns:
            print(f"[cross] ⚠ soft col {soft} absent -> anchor fallback (build_cross_features)", flush=True)
    cross_cols = bcf.add_cross_features(test_df, with_hmm=True, with_sdf=True, anchor_label="exp249")
    print(f"[cross] generated {len(cross_cols)} cols (expect 63)", flush=True)
    if len(cross_cols) != 63:
        raise RuntimeError(f"cross expected 63 cols (with_sdf), got {len(cross_cols)}")
    # 検算 (build_cross_features self_check と同じ恒等式)
    lhs = test_df["warp_sg_minus_hmm_sg"].to_numpy(np.float64)
    rhs = (test_df["warp_sg_minus_sg_prop"].to_numpy(np.float64)
           - test_df["hmm_sg_minus_sg_prop"].to_numpy(np.float64))
    assert float(np.nanmax(np.abs(lhs - rhs))) < 1e-2, "cross identity warp_sg-hmm_sg failed"
    lhs2 = test_df["warp_sg_minus_sdf_sg"].to_numpy(np.float64)
    rhs2 = (test_df["warp_sg_minus_sg_prop"].to_numpy(np.float64)
            - test_df["sdf_sg_minus_sg_prop"].to_numpy(np.float64))
    assert float(np.nanmax(np.abs(lhs2 - rhs2))) < 1e-2, "cross identity warp_sg-sdf_sg failed"
    t = stamp("cross_features", t)

    # 特徴監査 — 411列すべて存在するか(sdf_base_d/hmm_base_d passthrough 含む)
    missing = [c for c in final_features if c not in test_df.columns]
    print(f"[audit] feature_missing_count={len(missing)}", flush=True)
    if missing:
        raise RuntimeError(f"v5na feature mismatch: {missing[:40]}")

    # ★③ ModelB v5na (411特徴, model_fold{1-5}.txt)
    modelb_v4_drift = predict_lgb(final_model_dir, final_features, test_df, f"modelb_exp285_{EXP285_VARIANT}", glob_pat="model_fold*.txt")
    t = stamp("modelb_v5na_predict", t)

    # ★④ direct — PairGate を呼ばず tvt = last_tvt + v5na_drift
    drift = modelb_v4_drift.astype(np.float64)
    tvt = test_df["last_tvt"].to_numpy(np.float64) + drift

    # (debug) 検証用: 井別 v4 drift を dump（ROGII_DEBUG_DUMP=<path> のとき）。
    dbg = os.environ.get("ROGII_DEBUG_DUMP", "")
    if dbg:
        dbg_cols = {
            "id": test_df["id"].astype(str).to_numpy(),
            "well": test_df["well"].astype(str).to_numpy(),
            "last_tvt": test_df["last_tvt"].to_numpy(np.float64),
            "v4_drift": modelb_v4_drift.astype(np.float64),
            "full249_d": test_df["full249_d"].to_numpy(np.float64),
            "warp_base_d": test_df["warp_base_d"].to_numpy(np.float64),
            "hmm_base_d": test_df["hmm_base_d"].to_numpy(np.float64),
            "exp249": test_df["public_lgb_base_d"].to_numpy(np.float64),
        }
        pd.DataFrame(dbg_cols).to_parquet(dbg)
        print(f"[debug] dumped per-row v4 drift -> {dbg}", flush=True)

    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(__file__).resolve().parent
    out_path = out_dir / "submission.csv"
    summary_path = out_path.with_name("submission_summary.json")

    out_full = pd.DataFrame({"id": test_df["id"].to_numpy(), "tvt": tvt})
    sample_path = data_root / "sample_submission.csv"
    if not sample_path.exists():
        sample_path = data_root / "test" / "sample_submission.csv"
    sample = pd.read_csv(sample_path)
    out = sample[["id"]].merge(out_full, on="id", how="left")
    missing_pred = int(out["tvt"].isna().sum())
    if missing_pred and max_wells <= 0:
        raise RuntimeError(f"submission has {missing_pred} missing predictions")
    out.to_csv(out_path, index=False)

    summary = {
        "recipe": f"exp269_modelb_v5na_direct_{WARP_VARIANT}",
        "warp_variant": WARP_VARIANT,
        "sdf_decode": SDF_DECODE,
        "mode": "direct (no pairgate): tvt = last_tvt + v5na_drift",
        "sidecar_base": "exp249_60_20_20 (SDF は特徴のみ・アンカー非混入)",
        "exp249_weights": {"full249": EXP249_W_FULL249, "warp": EXP249_W_WARP, "hmm": EXP249_W_HMM},
        "n_final_features": len(final_features),
        "cv_oof_reference": 6.601385,
        "rows": int(len(out)),
        "wells": int(test_df["well"].nunique()),
        "drift_mean": float(np.mean(drift)),
        "drift_std": float(np.std(drift)),
        "pred_mean": float(np.nanmean(tvt)),
        "pred_std": float(np.nanstd(tvt)),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    perwell_std = float(
        pd.DataFrame({"well": test_df["well"].to_numpy(), "tvt": tvt}).groupby("well")["tvt"].std().median()
    )
    print(
        f"[sanity] rows={len(out)} wells={test_df['well'].nunique()} pred_mean={float(np.nanmean(tvt)):.6f} "
        f"pred_std={float(np.nanstd(tvt)):.6f} perwell_std_med={perwell_std:.6f}",
        flush=True,
    )
    stamp("final_predict_and_write", t)
    print(f"[done] wrote {out_path} summary={summary_path} total_elapsed={time.time() - T0:.2f}s", flush=True)


def verify_cross() -> int:
    """torch/lightgbm 不要のローカル cross 検証。build_cross_features の self_check + yiyu bit一致。"""
    cfg_lib = None
    for c in [Path("/kaggle/input/rogii-exp269-cross"), Path(__file__).resolve().parent, REPO / "EXP/exp269"]:
        if (c / "build_cross_features.py").exists():
            cfg_lib = c
            break
    if cfg_lib is None:
        print("[verify-cross] build_cross_features.py not found", flush=True)
        return 1
    sys.path.insert(0, str(cfg_lib))
    import build_cross_features as bcf

    ok = True
    ok &= bcf.self_check()
    ok &= bcf.verify_against_yiyu()
    ok &= bcf.verify_against_trainer()   # ★exp269: add_cross_sdf の 63列 bit一致(trainer と)
    # ★v5na features.json の cross+passthrough(63 cross + hmm_base_d + sdf_base_d = 65)が名前一致するか
    feats = None
    for c in [REPO / "EXP/exp269/artifacts/modelb/v5na_full773/features.json",
              Path("/kaggle/input/rogii-modelb-v5na/features.json")]:
        if c.exists():
            feats = json.loads(c.read_text())
            break
    if feats is not None:
        df = bcf.make_synthetic(64)
        gen = bcf.add_cross_features(df, with_hmm=True, with_sdf=True, anchor_label="exp249", verbose=False)
        expected = set(gen) | {"hmm_base_d", "sdf_base_d"}
        feat_cross_tail = feats[-65:]  # 63 cross + hmm_base_d + sdf_base_d
        name_ok = set(feat_cross_tail) == expected
        print(f"[verify-cross] gen_cross={len(gen)} feats_tail65={len(feat_cross_tail)} names_match={name_ok} "
              f"(expect gen_cross=63)", flush=True)
        ok &= name_ok
        ok &= name_ok
    print(f"[verify-cross] {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    if "--verify-cross" in sys.argv:
        raise SystemExit(verify_cross())
    main()
