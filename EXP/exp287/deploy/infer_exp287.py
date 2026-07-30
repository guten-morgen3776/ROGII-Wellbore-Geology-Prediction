#!/usr/bin/env python3
"""exp287 — ModelB(exp276 geo_v5na)を **1アーム**として HMM / WARP / CNN-SDF と線形ブレンドする推論スクリプト。

★exp276 deploy/infer_geo_v5na.py(public LB 5.939 実績)からの差分は **3点だけ**:
  (A) CNN-SDF を **2バンドル(v3.1 + v3.51)** 読み、1回の forward から
      **2種類**の drift を作る:
        - `sdf_base_d`   = v3.1 のみ・場平均 → argmin       … ModelB の特徴(exp264 正準。**値は従来と同一**)
        - `sdf_arm_d`    = 10モデル場平均 → argmin + savgol(101,3) future
                           … ★ブレンド用アーム(exp284 `avg_argmin_sg`, standalone 7.4904)
  (B) 最終段を direct(`tvt = last_tvt + modelb_drift`)から
      **4アーム凸ブレンド + row-wise Winsor + 奇3次**に差し替え。
  (C) CONFIG に `SDF_ASSET2`(v3.51 weights)を追加。

ModelB の 411特徴は**1列も変わらない**(SDF 特徴は従来どおり v3.1 argmin)。
したがって exp276 geo_v5na のモデルをそのまま使える。

ブレンド係数(exp287 P3 `e284_argmin_sg` の full-fit。773 honest CV = 6.4932):
  Winsor κ=1.25(row-wise, median ± 1.25·std)
  w = ModelB 0.4488 / WARP 0.0920 / HMM 0.0916 / SDF_arm 0.3676
  odd cubic c = [1.10231, -0.005959, 0.000131]   (pred = c1·v + c2·v|v| + c3·v³)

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

# ---------------------------------------------------------------------------
# ★exp287 最終ブレンド係数(EXP/exp287/artifacts/results.json の
#   blend["e284_argmin_sg|P3"] の fullfit_weights / fullfit_cubic をそのまま転記)
#   held-fold crossfit の 773 honest CV = 6.4932(ModelB 単体 6.7735 から −0.280)
#   ★fullfit は全 OOF 行で fit した **提出用パラメータ**であって CV ではない。
# ---------------------------------------------------------------------------
BLEND_ARMS = ("modelb", "warp", "hmm", "sdf_arm")
BLEND_KAPPA = 1.25
BLEND_W = (0.44881312930851425, 0.09198748673199132, 0.09155899789915678, 0.3676403860603376)
BLEND_CUBIC = (1.1023104272546658, -0.005959078197605541, 0.00013105427643571822)
BLEND_CV_REF = 6.493207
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
    cfg["V5NA_ASSET"] = _first_existing(  # ★exp269: features.json(411) + model_fold{1-5}.txt (v5na = exp249 anchor + SDF)
        [
            Path("/kaggle/input/rogii-modelb-v5na"),
            REPO / "EXP/exp269/artifacts/modelb/v5na_full773",
        ],
        "V5NA_ASSET",
    )
    cfg["SDF_ASSET"] = _first_existing(  # ★exp269: CNN-SDF (code/ + weights/fold_{0..4}_best.pth)
        [
            Path("/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1"),
            REPO / "wody_wody/kaggle_infer_v3.1",
        ],
        "SDF_ASSET",
    )
    cfg["SDF_ASSET2"] = _first_existing(  # ★exp287: CNN-SDF v3.51(weights のみ。code は v3.1 と同一)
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
SAVGOL_WINDOW, SAVGOL_POLY = 101, 3


def _savgol_future(pred: np.ndarray, ps: int) -> np.ndarray:
    """★exp284 run_matrix.py::savgol_future と同一。future 段のみ平滑 + アンカー連続化。

    `pred` は元 well 長に写した TVT 系列、`ps` は評価開始 index。
    window は future 長に合わせて奇数へ丸め、5 未満なら平滑しない。
    平滑後に `pred[ps] - sm[0]` を足してアンカーで連続にする。
    """
    from scipy.signal import savgol_filter

    fut = pred[ps:]
    w = min(SAVGOL_WINDOW, len(fut) if len(fut) % 2 == 1 else len(fut) - 1)
    if w < 5:
        return pred.copy()
    if w % 2 == 0:
        w -= 1
    sm = savgol_filter(fut, window_length=w, polyorder=min(SAVGOL_POLY, w - 1))
    sm = sm + (pred[ps] - sm[0])
    out = pred.copy()
    out[ps:] = sm
    return out


def compute_sdf_drift(test_df: pd.DataFrame, data_root: Path, sdf_code: Path,
                      sdf_weight: Path, decode: str = "argmin",
                      sdf_weight2: Path | None = None):
    """★exp287: 1回の forward から **2種類**の CNN-SDF drift を作る。

    戻り値: (feat_drift, arm_drift)
      feat_drift … v3.1 のみ 5fold 場平均 → argmin。**exp276 geo_v5na の `sdf_base_d` と同一値**
                   (= ModelB の 411特徴を1列も変えないための正準経路)
      arm_drift  … v3.1+v3.51 の 10モデル場平均 → argmin → **savgol(101,3) future**
                   (= exp284 `avg_argmin_sg`, standalone 7.4904。ブレンド用アーム)

    exp265 CELL_SDF と同一手順(exp264 README §6 / 監査で確定):
      (b) anchor_tvt は TVT_input の最後の既知値から(test に真値 TVT 列は無い)。
      (c) fold 平均は SDF/seg 場で行ってから復号。
      (d) 復号は argmin(CV 8.083)。
    row 整列は compute_hmm_exp224_drift と同型({wid}_{idx} マップ → test_df['id'] へ)。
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
            m.load_state_dict(torch.load(mp, map_location=sdf_device, weights_only=True), strict=True)
            m.eval()
            ms.append(m)
        return ms

    models = _load(sdf_weight, "v3.1")
    if sdf_weight2 is None:
        raise RuntimeError("[sdf] exp287 は 2バンドル必須(SDF_ASSET2 が解決できていない)")
    models2 = _load(sdf_weight2, "v3.51")
    print(f"[sdf] device={sdf_device} decode={decode} folds={len(models)}+{len(models2)} "
          f"(feat=v3.1 argmin / arm=10模型平均 argmin+savgol)", flush=True)

    sdf_tvt_map: dict[str, float] = {}
    arm_tvt_map: dict[str, float] = {}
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
            outs = [mm(batch) for mm in models]
            outs2 = [mm(batch) for mm in models2]
        sa = [o["sdf"][0, 0].float().cpu().numpy() for o in outs]
        ga = [o["seg"][0, 0].float().cpu().numpy() for o in outs]
        sb = [o["sdf"][0, 0].float().cpu().numpy() for o in outs2]
        gb = [o["seg"][0, 0].float().cpu().numpy() for o in outs2]

        t_seg_tvt = sample["t_seg_tvt"].numpy()
        h_seg_tvt = sample["h_seg_tvt"].numpy()
        anchor_tvt = float(df_w["TVT_input"].dropna().iloc[-1])                            # (b)
        o_len, h_ps, h_s = len(df_w), int(sample["h_ps"]), int(sample["h_s"])
        eval_mask = df_w["TVT_input"].isna().to_numpy()
        eval_idx = np.flatnonzero(eval_mask)
        # ★exp284 run_matrix.py:175 と同一定義 = **最後の既知行**(first eval index ではない)。
        #   savgol_future は pred[ps:] を平滑し `pred[ps] - sm[0]` で既知点に連続化するので、
        #   ここを1行ずらすと CV を測った定義と変わる。exp284 の assert も同型で置く。
        known = np.flatnonzero(~eval_mask)
        ps_idx = int(known[-1]) if len(known) else 0
        if int(sample["h_ps"]) != ps_idx:
            raise RuntimeError(f"[sdf] {wid}: h_ps={int(sample['h_ps'])} != last-known idx {ps_idx}")

        def _decode_to_full(sdf_field, seg_field):
            if decode == "argmin":
                best_t_idx = np.argmin(np.abs(sdf_field), axis=0)                          # (d)
            else:
                best_t_idx = viterbi_decode_future(
                    build_viterbi_cost_matrix(sdf_field, seg_field),
                    anchor_t_idx=int(sample["anchor_t_idx"]),
                    H_H=SdfConfig.H_H, transition_penalty=0.10)
            pred_tvt_H = t_seg_tvt[best_t_idx].copy()
            pred_tvt_H[: SdfConfig.H_H] = h_seg_tvt[: SdfConfig.H_H]
            return map_h_to_original(
                pred_tvt_H, o_len=o_len, h_ps=h_ps, H_S=h_s,
                H_H=SdfConfig.H_H, H_F=SdfConfig.H_F, anchor_tvt=anchor_tvt)

        # (1) 特徴用: v3.1 のみ 5fold 場平均 → argmin(= exp276 geo_v5na と同一値)
        pred_full = _decode_to_full(np.mean(sa, axis=0), np.mean(ga, axis=0))              # (c)
        # (2) アーム用: 10モデル場平均 → argmin → savgol future
        pred_arm = _savgol_future(_decode_to_full(np.mean(sa + sb, axis=0),
                                                  np.mean(ga + gb, axis=0)), ps_idx)

        for idx in eval_idx:
            v = float(pred_full[idx])
            if np.isfinite(v):
                sdf_tvt_map[f"{wid}_{int(idx)}"] = v
            va = float(pred_arm[idx])
            if np.isfinite(va):
                arm_tvt_map[f"{wid}_{int(idx)}"] = va
        if (wi + 1) % 20 == 0:
            print(f"[sdf] {wi + 1}/{len(unique_wells)} wells ({time.time() - t0:.0f}s)", flush=True)

    del models, models2
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ids = test_df["id"].astype(str).to_numpy()

    def _to_drift(tvt_map: dict, tag: str) -> np.ndarray:
        tvt = np.array([tvt_map.get(i, np.nan) for i in ids], dtype=np.float64)
        n_missing = int(np.isnan(tvt).sum())
        d = np.where(np.isnan(tvt), 0.0, tvt - last_tvt).astype(np.float32)
        print(
            f"[sdf:{tag}] drift mean={float(np.mean(d)):.6f} std={float(np.std(d)):.6f} "
            f"| persistence {n_missing}/{len(ids)} rows ({100.0 * n_missing / max(len(ids), 1):.2f}%) "
            f"| skip井 {n_skip} | {time.time() - t0:.0f}s", flush=True)
        if n_missing >= 0.25 * len(ids):
            raise RuntimeError(f"SDF[{tag}] missing too many rows ({n_missing}/{len(ids)}); "
                               "id-format/path mismatch suspected")
        return d

    feat_drift = _to_drift(sdf_tvt_map, "feat_v31_argmin")
    arm_drift = _to_drift(arm_tvt_map, "arm_avg_argmin_sg")
    # ★2つが同一なら savgol / 2バンドル平均のどちらかが効いていない = 配線ミス
    if float(np.max(np.abs(feat_drift - arm_drift))) < 1e-6:
        raise RuntimeError("[sdf] feat と arm が同一。2バンドル平均か savgol が効いていない")
    print(f"[sdf] feat vs arm: corr={float(np.corrcoef(feat_drift, arm_drift)[0,1]):.4f} "
          f"rms_diff={float(np.sqrt(np.mean((feat_drift-arm_drift)**2))):.4f}", flush=True)
    return feat_drift, arm_drift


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
    if len(final_features) != 411:
        raise RuntimeError(f"v5na features.json expected 411 cols, got {len(final_features)}")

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
    sdf_d, sdf_arm_d = compute_sdf_drift(test_df, data_root, sdf_code, sdf_weight, decode=SDF_DECODE,
                                         sdf_weight2=cfg["SDF_ASSET2"] / "weights")
    sdf_d = sdf_d.astype(np.float32)
    sdf_arm_d = sdf_arm_d.astype(np.float32)   # ★exp287 ブレンド用アーム(特徴には入れない)
    test_df["sdf_base_d"] = sdf_d
    t = stamp("sdf_exp264_predict", t)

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
    modelb_v4_drift = predict_lgb(final_model_dir, final_features, test_df, "modelb_v5na", glob_pat="model_fold*.txt")
    t = stamp("modelb_v5na_predict", t)

    # ★★④ exp287 — direct をやめ、ModelB を **1アーム**として 4アーム凸ブレンド
    #     row-wise Winsor(κ=1.25) → 凸重み → 奇3次。係数は exp287 P3 `e284_argmin_sg` の full-fit。
    arms = np.vstack([
        modelb_v4_drift.astype(np.float64),          # ModelB geo_v5na
        test_df["warp_base_d"].to_numpy(np.float64),  # WARP e207 bundle
        test_df["hmm_base_d"].to_numpy(np.float64),   # HMM exp224
        sdf_arm_d.astype(np.float64),                 # ★CNN-SDF exp284 avg_argmin_sg
    ])
    if arms.shape != (4, len(test_df)):
        raise RuntimeError(f"arm stack shape {arms.shape} != (4, {len(test_df)})")
    if not np.isfinite(arms).all():
        raise RuntimeError("arm stack contains non-finite values")

    med = np.median(arms, axis=0)
    sd = np.std(arms, axis=0)
    clipped = np.clip(arms, med - BLEND_KAPPA * sd, med + BLEND_KAPPA * sd)
    clip_rate = [float(np.mean(np.abs(arms[j] - clipped[j]) > 1e-9)) for j in range(4)]

    w = np.array(BLEND_W, dtype=np.float64)
    if abs(w.sum() - 1.0) > 1e-9 or (w < 0).any():
        raise RuntimeError(f"blend weights must be non-negative and sum to 1: {w} (sum={w.sum()})")
    v = w @ clipped
    c1, c2, c3 = BLEND_CUBIC
    drift = c1 * v + c2 * v * np.abs(v) + c3 * v ** 3
    tvt = test_df["last_tvt"].to_numpy(np.float64) + drift

    print(f"[blend] w={dict(zip(BLEND_ARMS, np.round(w, 4)))} kappa={BLEND_KAPPA} cubic={BLEND_CUBIC}",
          flush=True)
    for j, nm in enumerate(BLEND_ARMS):
        print(f"[blend]   {nm:8s} mean={arms[j].mean():+8.4f} std={arms[j].std():7.4f} "
              f"clip_rate={clip_rate[j]:.4f}", flush=True)
    print(f"[blend]   winsor→v mean={v.mean():+8.4f} std={v.std():7.4f} | "
          f"cubic→drift mean={drift.mean():+8.4f} std={drift.std():7.4f}", flush=True)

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
            "sdf_base_d": test_df["sdf_base_d"].to_numpy(np.float64),   # 特徴用(v3.1 argmin)
            "sdf_arm_d": sdf_arm_d.astype(np.float64),                  # ★ブレンド用(avg_argmin_sg)
            "blend_drift": drift.astype(np.float64),                    # ★最終 drift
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
        "recipe": f"exp287_modelb_v5na_as_arm_4arm_blend_{WARP_VARIANT}",
        "warp_variant": WARP_VARIANT,
        "sdf_decode": SDF_DECODE,
        "mode": "4arm convex blend: winsor(1.25) -> convex weights -> odd cubic",
        "blend": {"arms": list(BLEND_ARMS), "kappa": BLEND_KAPPA,
                  "weights": dict(zip(BLEND_ARMS, BLEND_W)), "cubic": list(BLEND_CUBIC),
                  "sdf_arm_source": "exp284 avg_argmin_sg (v3.1+v3.51 10model map-avg -> argmin -> savgol(101,3))",
                  "clip_rate": dict(zip(BLEND_ARMS, clip_rate))},
        "sidecar_base": "exp249_60_20_20 (SDF は特徴のみ・アンカー非混入)",
        "exp249_weights": {"full249": EXP249_W_FULL249, "warp": EXP249_W_WARP, "hmm": EXP249_W_HMM},
        "n_final_features": len(final_features),
        "cv_oof_reference": BLEND_CV_REF,
        "cv_modelb_standalone": 6.7735,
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
