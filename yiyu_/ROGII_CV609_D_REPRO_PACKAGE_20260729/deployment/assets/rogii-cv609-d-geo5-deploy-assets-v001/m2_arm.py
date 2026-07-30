#!/usr/bin/env python3
"""M2 arm — 局所線形 path-integral による TVT drift 予測(自己完結・numpy/pandas のみ)。

出典: 公開NB `dz-dtvt-eda.ipynb` 章9-12 の "v2"。我々の EXP/exp233 で移植・honest 評価し、
EXP/exp283 で既存スタックに第5アームとして投入した。**GR を一切使わない純幾何アーム**。

    TVT(row) = TVT_input(PS) + cumsum( kappa · ( −dZ + c_hat_seg ) )
      c_hat_seg = D_hat(x, y) · cos(az − THETA0)         … THETA0=118.4° (regional up-dip)
      D_hat     = 局所線形 ridge(最近傍50ドナー・ガウス重み h=500ft・設計[1,dx,dy]・傾きのみ α=1)
                  を 773 訓練井の「脱投影ドリフト場」上で内挿した切片
      kappa     = ドナー距離5ビン + √(ラテラル位置) 減衰 + θ_loc committee の線形係数
      gate      : |cos(az−THETA0)| < 0.35 のセグメントは増分0(flat 持続)
      committee : gate 発火 かつ |θ_loc − THETA0| < 60° のセグメントだけ、地層トップ面 ANCC の
                  局所平面フィットから得た方位 θ_loc で c_hat を作り直す

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
773井 honest CV (pooled RMSE, drift 空間)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  persistence(flat)                  15.9099
  M1 kernel-mean kNN (= exp195)        9.7576
  ★M2 局所線形+√pos+committee          9.3354   ← 本命
  M3 M2 + dual field                   9.3580   (M2 と wash。使わない)
  参考: WARP 11.0542 / HMM 11.0444 / CNN-SDF 8.0830 / full249 7.9543

★脱相関(縮み成分を除いた残差相関 vs M2): HMM 0.134 / SDF 0.177 / WARP 0.224 / full249 0.411
  → GR を使わないので GR 系アームと機序が直交する。単体スコアでなくこの脱相関が投入価値。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
honest 性の設計(★重要。ここを間違えると評価が壊れる)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
M2 が正解 TVT に触るのは3箇所だけで、いずれも対象を除外する(実行時 assert 付き):
  (1) ドナー場   build_fields のセグメント係数            → 対象を除外
  (2) ANCC 面    theta_loc の局所平面フィット              → 対象を除外
  (3) kappa      正規方程式 A=ΣGᵀG は井ごとに加法的なので  → solve(A_full − A_own, y_full − y_own)

除外の単位は2通り選べる:
  exclude="loo"     … 自井のみ除外(ドナー 772井)。**既定**。
                      提出時は test 井が train 773井すべてをドナーにできるので、
                      **772 vs 773 で deploy とほぼ同密度** = 特徴分布が train/test で一致する。
  exclude="fold"    … foldmap の同一 fold を全除外(ドナー 618井)。
                      ModelB 訓練行に val fold の情報が donor 経由で入るのを断てるが、
                      deploy より 20% 疎なので M2 を過小評価する(単体 9.3354 → 9.8692)。
★どちらにも別方向のバイアスがあるので、下流評価では両方測って併記すること。
  実測: 431列 GBDT スタックで LOO 6.5766 → fold-out 6.6355 (+0.0589 = 利得の約29%が消える)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
使い方
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  # 1) 移植が壊れていないかの自己検証(773井 LOO を回して既知値と突合。約30秒)
  python3 m2_arm.py --comp-dir <競技データ> --selftest

  # 2) 訓練 773井の honest OOF を作る(下流のブレンド/スタック用)
  python3 m2_arm.py --comp-dir <競技データ> --oof m2_oof.npz

  # 3) test 井を予測して submission を書く(M2 単体提出)
  python3 m2_arm.py --comp-dir <競技データ> --submission submission.csv

  # ライブラリとして
  import m2_arm
  fit = m2_arm.fit(COMP_DIR)                       # 773井から場と kappa を作る(約30秒)
  oof = m2_arm.oof(fit)                            # honest OOF: dict(wid, n, drift)
  p   = m2_arm.predict(fit, "<well>__horizontal_well.csv")   # test 井 1本
  #   p["drift"]      … PS からの TVT 変化(= 予測)   ※ TVT = TVT_input(PS) + drift
  #   p["materials"]  … 内部量15列(任意。後述)

★ライブラリ依存は numpy / pandas のみ。学習済み重みを持たないので、
  提出時に train 773井から場と kappa をその場でフィットする(約30-40秒)。配布物はこの .py 1本。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- ハイパラ(元NB 章9-12 と同一)
THETA0 = 118.4          # regional up-dip heading (deg)
K = 16                  # spline segments per lateral
H_KERN = 500.0          # gaussian bandwidth (= ドリフト場の相関長)
KNN_K = 15              # kernel-mean donors
LL_K = 50               # local-linear donors
LL_ALPHA = 1.0          # slope ridge
FUSED_LAM = 10.0        # 平滑場の fused-ridge 強度 (M3 のみ)
GATE = 0.35
FIELD_MIN_PROJ = 0.3
ROT_MAX = 60.0          # committee 発動の最大回転角
H_SURF = 1500.0         # ANCC 局所平面フィットの帯域
KBINS = [0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18]
NBIN = len(KBINS) - 1
REGIMES = [0.0, 1500.0]  # kappa を同時フィットする buffered regime
NCOL = {"M1": NBIN, "M2": NBIN + 2, "M3": 2 * NBIN + 2}

# 移植の再現ゲート(773井 pooled RMSE)
GATES = {"persistence": 15.9099, "M1": 9.7576, "M2": 9.3354, "M3": 9.3580}

# 内部量(任意出力)。★採用構成(exp283 v6arm)はこれを使わず drift 予測のみを使う。
MATERIAL_COLS = [
    "m2_dhat_ll_raw", "m2_dhat_ll_sm", "m2_dhat_knn", "m2_dhat_ll_minus_knn",
    "m2_dhat_raw_minus_sm", "m2_donor_dist", "m2_donor_bin", "m2_proj", "m2_gated",
    "m2_theta_loc_rot", "m2_committee", "m2_pos", "m2_g_raw", "m2_cum_g_raw", "m2_cum_g_sm",
]


# ================================================================ 井の読み込み
def load_well(fp, wi: int, is_train: bool) -> dict:
    """train: X,Y,Z,TVT,TVT_input,ANCC / test: X,Y,Z,TVT_input(トップ列は無い)"""
    cols = ["X", "Y", "Z", "TVT", "TVT_input", "ANCC"] if is_train else ["X", "Y", "Z", "TVT_input"]
    w = pd.read_csv(fp, usecols=cols)
    X, Y, Z = w["X"].to_numpy(), w["Y"].to_numpy(), w["Z"].to_numpy()
    ti = w["TVT_input"].to_numpy()
    s = int(np.where(np.isfinite(ti))[0].max())     # PS = 最後の既知行
    ndz = -np.diff(Z)[s:]
    n = len(ndz)

    edges = np.linspace(0, n, K + 1)
    segid = np.clip(np.searchsorted(edges[1:], np.arange(1, n + 1.0), side="left"), 0, K - 1)
    mid = np.empty((K, 2)); proj = np.empty(K); azr = np.empty(K)
    for j in range(K):
        f0 = s + 1 + int(edges[j])
        f1 = min(s + 1 + max(int(edges[j + 1]) - 1, int(edges[j])), len(X) - 1)
        azr[j] = np.arctan2(Y[f1] - Y[f0], X[f1] - X[f0])
        mid[j] = ((X[f0] + X[f1]) / 2, (Y[f0] + Y[f1]) / 2)
        proj[j] = np.cos(azr[j] - np.radians(THETA0))

    d = dict(wi=wi, s=s, n=n, ndz=ndz, segid=segid, mid=mid, proj=proj, azr=azr,
             anchor=ti[s], pos=np.sqrt((segid + 0.5) / K))
    if is_train:
        tvt = w["TVT"].to_numpy()
        U = np.cumsum(ndz)
        R0 = tvt[s + 1:] - tvt[s]                    # ターゲット: PS からの真の TVT 変化
        t = np.arange(1, n + 1.0)
        phi = np.column_stack([np.clip(t - edges[j], 0, edges[j + 1] - edges[j]) for j in range(K)])
        c_raw = np.linalg.lstsq(phi, R0 - U, rcond=None)[0]        # 区分定数ドリフト係数
        D1 = np.diff(np.eye(K), axis=0)
        A = phi.T @ phi
        c_sm = np.linalg.solve(A + FUSED_LAM * np.mean(np.diag(A)) * (D1.T @ D1),
                               phi.T @ (R0 - U))                    # fused-ridge 平滑版(M3 用)
        st = max(len(w) // 120, 1)                                  # ANCC 面サンプル ~120点/井
        sp = np.column_stack([X[::st], Y[::st], w["ANCC"].to_numpy()[::st],
                              np.full(len(X[::st]), wi, dtype=float)])
        d.update(U=U, R0=R0, c_raw=c_raw, c_sm=c_sm, sp=sp[np.isfinite(sp[:, 2])])
    return d


def build_fields(wells: list[dict]):
    """位置(x,y,wi)は共通、D 値だけ raw / smoothed の2系統(|proj|>0.3 のセグメントのみ)。"""
    rows, D_raw, D_sm = [], [], []
    for wd in wells:
        for j in range(K):
            if abs(wd["proj"][j]) > FIELD_MIN_PROJ:
                rows.append((wd["mid"][j, 0], wd["mid"][j, 1], wd["wi"]))
                D_raw.append(wd["c_raw"][j] / wd["proj"][j])
                D_sm.append(wd["c_sm"][j] / wd["proj"][j])
    P = np.array(rows)
    return P[:, 0].copy(), P[:, 1].copy(), P[:, 2].copy(), np.array(D_raw), np.array(D_sm)


# ================================================================ 推定器
def estimate_segment(F, keep, mid_j, R: float):
    """1セグメント分の D_hat 3種とドナー距離。keep=ドナーとして使ってよい場のブールマスク。"""
    fx, fy, _, D_raw, D_sm = F
    d2 = (fx[keep] - mid_j[0]) ** 2 + (fy[keep] - mid_j[1]) ** 2
    xs, ys, dr, ds = fx[keep], fy[keep], D_raw[keep], D_sm[keep]
    if R > 0:                                        # buffered regime: 近傍を落とす
        m = d2 >= R * R
        d2, xs, ys, dr, ds = d2[m], xs[m], ys[m], dr[m], ds[m]
    order = np.argsort(d2)[:LL_K]
    d = np.sqrt(d2[order])
    dd = float(np.median(d[:KNN_K]))                 # ドナー距離 = 15最近傍の中央値

    w15 = np.exp(np.maximum(-d[:KNN_K] ** 2 / (2 * H_KERN ** 2), -700))
    Dh_knn = float(np.sum(w15 * dr[order][:KNN_K]) / np.sum(w15))     # (a) kernel-mean

    w = np.exp(np.maximum(-d ** 2 / (2 * H_KERN ** 2), -700))         # (b) local-linear ridge
    dx = (xs[order] - mid_j[0]) / 1000.0
    dy = (ys[order] - mid_j[1]) / 1000.0
    Xd = np.column_stack([np.ones(len(order)), dx, dy])
    XtW = Xd * w[:, None]
    A = XtW.T @ Xd + np.sum(w) * np.diag([0.0, LL_ALPHA, LL_ALPHA])
    B = XtW.T @ np.column_stack([dr[order], ds[order]])
    sol = np.linalg.solve(A, B)
    return Dh_knn, float(sol[0, 0]), float(sol[0, 1]), dd


def theta_loc(SP, th_global: float, keep, mid) -> np.ndarray:
    """ANCC 面の局所平面フィット(keep=使ってよいサンプルのマスク)→ 局所ディップ方位。"""
    sx, sy, sz = SP[keep, 0], SP[keep, 1], SP[keep, 2]
    th = np.empty(K)
    rad2 = (4 * H_SURF) ** 2
    for j in range(K):
        d2 = (sx - mid[j, 0]) ** 2 + (sy - mid[j, 1]) ** 2
        m = d2 < rad2
        if m.sum() < 30:
            th[j] = th_global
            continue
        w = np.exp(-d2[m] / (2 * H_SURF * H_SURF))
        x = sx[m] - mid[j, 0]; y = sy[m] - mid[j, 1]; z = sz[m]
        A = np.array([[np.sum(w), np.sum(w * x), np.sum(w * y)],
                      [np.sum(w * x), np.sum(w * x * x), np.sum(w * x * y)],
                      [np.sum(w * y), np.sum(w * x * y), np.sum(w * y * y)]])
        r = np.array([np.sum(w * z), np.sum(w * x * z), np.sum(w * y * z)])
        b = np.linalg.solve(A, r)
        th[j] = np.arctan2(b[2], b[1])
    return th


# ================================================================ 設計行列 / 内部量
def design(wd, Dk, Dr, Ds, dd, th, model: str) -> np.ndarray:
    si = wd["segid"]; ndz = wd["ndz"]
    gated = (np.abs(wd["proj"]) < GATE)[si]
    binid = np.digitize(dd, KBINS[1:-1])[si]
    if model == "M1":
        g = np.where(gated, 0.0, ndz + (Dk * wd["proj"])[si])
        return np.column_stack([np.cumsum(np.where(binid == b, g, 0.0)) for b in range(NBIN)])

    rot = np.degrees(np.abs(np.arctan2(np.sin(th - np.radians(THETA0)),
                                       np.cos(th - np.radians(THETA0)))))
    col_com = np.cumsum(np.where(gated & (rot < ROT_MAX)[si],
                                 ndz + (Dk * np.cos(wd["azr"] - th))[si], 0.0))
    if model == "M2":
        g = np.where(gated, 0.0, ndz + (Dr * wd["proj"])[si])
        cols = [np.cumsum(np.where(binid == b, g, 0.0)) for b in range(NBIN)]
        cols += [np.cumsum(g * wd["pos"]), col_com]
        return np.column_stack(cols)
    gr = np.where(gated, 0.0, ndz + (Dr * wd["proj"])[si])
    gs = np.where(gated, 0.0, ndz + (Ds * wd["proj"])[si])
    cols = [np.cumsum(np.where(binid == b, gr, 0.0)) for b in range(NBIN)]
    cols += [np.cumsum(np.where(binid == b, gs, 0.0)) for b in range(NBIN)]
    cols += [np.cumsum(0.5 * (gr + gs) * wd["pos"]), col_com]
    return np.column_stack(cols)


def materials(wd, Dk, Dr, Ds, dd, th) -> dict:
    """内部量15列(行レベル)。★採用構成 v6arm は使わない。研究用の任意出力。"""
    si = wd["segid"]; ndz = wd["ndz"]; proj = wd["proj"]
    gated = (np.abs(proj) < GATE)[si]
    binid = np.digitize(dd, KBINS[1:-1])[si]
    rot = np.degrees(np.abs(np.arctan2(np.sin(th - np.radians(THETA0)),
                                       np.cos(th - np.radians(THETA0)))))
    g_raw = np.where(gated, 0.0, ndz + (Dr * proj)[si])
    g_sm = np.where(gated, 0.0, ndz + (Ds * proj)[si])
    return {
        "m2_dhat_ll_raw": Dr[si], "m2_dhat_ll_sm": Ds[si], "m2_dhat_knn": Dk[si],
        "m2_dhat_ll_minus_knn": (Dr - Dk)[si], "m2_dhat_raw_minus_sm": (Dr - Ds)[si],
        "m2_donor_dist": dd[si], "m2_donor_bin": binid.astype(np.float64), "m2_proj": proj[si],
        "m2_gated": gated.astype(np.float64), "m2_theta_loc_rot": rot[si],
        "m2_committee": (gated & (rot < ROT_MAX)[si]).astype(np.float64), "m2_pos": wd["pos"],
        "m2_g_raw": g_raw, "m2_cum_g_raw": np.cumsum(g_raw), "m2_cum_g_sm": np.cumsum(g_sm),
    }


def _solve(A, y):
    try:
        return np.linalg.solve(A, y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, y, rcond=None)[0]


# ================================================================ 公開 API
def fit(comp_dir, models=("M2",), exclude: str = "loo", foldmap: dict | None = None,
        verbose: bool = True) -> dict:
    """773 訓練井から ドリフト場 / ANCC面 / kappa をフィットする。

    models  : ("M1","M2","M3") の部分集合。既定は M2 のみ。
    exclude : "loo"(自井のみ除外・既定) / "fold"(foldmap の同一 fold を全除外)
    foldmap : {well_id: fold} 。exclude="fold" のとき必須。
    """
    assert exclude in ("loo", "fold"), exclude
    models = tuple(models)
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(str(comp_dir), "train", "*__horizontal_well.csv")))
    assert files, f"train が見つからない: {comp_dir}"
    wids = [os.path.basename(f).split("__")[0] for f in files]
    wells = [load_well(fp, i, True) for i, fp in enumerate(files)]
    F = build_fields(wells)
    SP = np.vstack([wd["sp"] for wd in wells])

    Xc = np.column_stack([np.ones(len(SP)), SP[:, 0] - SP[:, 0].mean(), SP[:, 1] - SP[:, 1].mean()])
    gb = np.linalg.lstsq(Xc, SP[:, 2], rcond=None)[0]
    th_global = float(np.arctan2(gb[2], gb[1]))

    # 除外の単位: LOO は井 index、fold は fold id
    if exclude == "fold":
        assert foldmap, "exclude='fold' には foldmap が要る"
        miss = [w for w in wids if w not in foldmap]
        assert not miss, f"foldmap に無い well: {miss[:5]}"
        grp = np.array([foldmap[w] for w in wids], dtype=np.int64)
    else:
        grp = np.arange(len(wells), dtype=np.int64)
    fgrp = grp[F[2].astype(int)]                       # 場の各点が属する group
    sgrp = grp[SP[:, 3].astype(int)]                   # ANCC 各点が属する group

    A_full = {m: np.zeros((NCOL[m], NCOL[m])) for m in models}
    y_full = {m: np.zeros(NCOL[m]) for m in models}
    per = []
    for wd in wells:
        g = grp[wd["wi"]]
        keepF, keepS = fgrp != g, sgrp != g
        # ★リーク assert: 自井が場にも面にも残っていないこと
        assert not keepF[F[2].astype(int) == wd["wi"]].any(), "自井がドナー場に残っている"
        assert not keepS[SP[:, 3].astype(int) == wd["wi"]].any(), "自井が ANCC 面に残っている"
        th = theta_loc(SP, th_global, keepS, wd["mid"])
        A_w = {m: np.zeros((NCOL[m], NCOL[m])) for m in models}
        y_w = {m: np.zeros(NCOL[m]) for m in models}
        G0, mat = {}, None
        for R in REGIMES:
            Dk = np.empty(K); Dr = np.empty(K); Ds = np.empty(K); dd = np.empty(K)
            for j in range(K):
                Dk[j], Dr[j], Ds[j], dd[j] = estimate_segment(F, keepF, wd["mid"][j], R)
            for m in models:
                G = design(wd, Dk, Dr, Ds, dd, th, m)
                A_w[m] += G.T @ G
                y_w[m] += G.T @ wd["R0"]
                if R == 0.0:
                    G0[m] = G
            if R == 0.0:
                mat = (Dk, Dr, Ds, dd, th)
        for m in models:
            A_full[m] += A_w[m]; y_full[m] += y_w[m]
        per.append(dict(wd=wd, g=int(g), A_w=A_w, y_w=y_w, G0=G0, mat=mat))
        if verbose and (wd["wi"] + 1) % 200 == 0:
            print(f"  [{wd['wi']+1}/{len(wells)}] {time.time()-t0:.1f}s", flush=True)

    kappa = {m: _solve(A_full[m], y_full[m]) for m in models}   # deploy 用(全773で1本)
    if verbose:
        print(f"[m2] wells={len(wells)} field={len(F[0])} ANCC={len(SP)} "
              f"exclude={exclude} ({time.time()-t0:.1f}s)", flush=True)
        for m in models:
            print(f"[m2] kappa[{m}] = {np.round(kappa[m], 3)}", flush=True)
    return dict(F=F, SP=SP, th_global=th_global, kappa=kappa, per=per, models=models,
                wids=wids, A_full=A_full, y_full=y_full, grp=grp, exclude=exclude)


def oof(fitted: dict, model: str = "M2", with_materials: bool = False) -> dict:
    """訓練 773井の honest OOF。kappa は対象 group の寄与を引いて解く(nested)。

    返り値: dict(wid=[773], n=[773], drift=[全評価行], materials=DataFrame|None)
      drift は井を wid 順に連結したもの。行順は `sorted(glob(train/*.csv))` の井順 × 井内 MD 順。
    """
    A_full, y_full = fitted["A_full"], fitted["y_full"]
    groups = sorted({r["g"] for r in fitted["per"]})
    A_g = {g: np.zeros_like(A_full[model]) for g in groups}
    y_g = {g: np.zeros_like(y_full[model]) for g in groups}
    for r in fitted["per"]:
        A_g[r["g"]] += r["A_w"][model]
        y_g[r["g"]] += r["y_w"][model]
    kap = {g: _solve(A_full[model] - A_g[g], y_full[model] - y_g[g]) for g in groups}

    drift, n, mats = [], [], {c: [] for c in MATERIAL_COLS}
    for r in fitted["per"]:
        drift.append(r["G0"][model] @ kap[r["g"]])
        n.append(r["wd"]["n"])
        if with_materials:
            mr = materials(r["wd"], *r["mat"])
            for c in MATERIAL_COLS:
                mats[c].append(np.asarray(mr[c], dtype=np.float64))
    out = dict(wid=list(fitted["wids"]), n=np.array(n, dtype=np.int64),
               drift=np.concatenate(drift), materials=None)
    if with_materials:
        out["materials"] = pd.DataFrame(
            {c: np.concatenate(mats[c]).astype(np.float32) for c in MATERIAL_COLS})
    return out


def predict(fitted: dict, csv_path, model: str = "M2", with_materials: bool = False) -> dict:
    """test 井 1本の予測。ドナーは 773井すべて(除外なし)= deploy 条件。

    返り値: dict(s, n, anchor, drift, tvt, materials)
      s      … PS の行 index(0始まり)。評価行は s+1 .. 末尾
      drift  … PS からの TVT 変化。 tvt = anchor + drift
    """
    wd = load_well(csv_path, -1, False)
    F, SP = fitted["F"], fitted["SP"]
    keepF = np.ones(len(F[0]), dtype=bool)      # test 井は場に含まれない → 除外不要
    keepS = np.ones(len(SP), dtype=bool)
    Dk = np.empty(K); Dr = np.empty(K); Ds = np.empty(K); dd = np.empty(K)
    for j in range(K):
        Dk[j], Dr[j], Ds[j], dd[j] = estimate_segment(F, keepF, wd["mid"][j], 0.0)
    th = theta_loc(SP, fitted["th_global"], keepS, wd["mid"])
    d = design(wd, Dk, Dr, Ds, dd, th, model) @ fitted["kappa"][model]
    return dict(s=wd["s"], n=wd["n"], anchor=float(wd["anchor"]), drift=d,
                tvt=wd["anchor"] + d,
                materials=materials(wd, Dk, Dr, Ds, dd, th) if with_materials else None)


# ================================================================ CLI
def _rmse(e) -> float:
    return float(np.sqrt(np.mean(np.asarray(e, np.float64) ** 2)))


def _truth(comp_dir) -> np.ndarray:
    files = sorted(glob.glob(os.path.join(str(comp_dir), "train", "*__horizontal_well.csv")))
    out = []
    for f in files:
        df = pd.read_csv(f, usecols=["TVT", "TVT_input"])
        ti, tv = df["TVT_input"].to_numpy(), df["TVT"].to_numpy()
        s = int(np.where(np.isfinite(ti))[0].max())
        out.append(tv[s + 1:] - tv[s])
    return np.concatenate(out)


def _selftest(comp_dir, exclude, foldmap) -> int:
    t0 = time.time()
    f = fit(comp_dir, models=("M1", "M2", "M3"), exclude=exclude, foldmap=foldmap)
    y = _truth(comp_dir)
    print(f"\n[selftest] exclude={exclude}  persistence={_rmse(y):.4f} (期待 {GATES['persistence']})")
    ok = abs(_rmse(y) - GATES["persistence"]) < 1e-3
    for m in ("M1", "M2", "M3"):
        got = _rmse(oof(f, m)["drift"] - y)
        d = got - GATES[m]
        if exclude == "loo":
            ok &= abs(d) < 1e-3
            tag = "PASS" if abs(d) < 1e-3 else "★FAIL"
        else:
            tag = "(fold-out は既知値と一致しないのが正常)"
        print(f"[selftest] {m} = {got:.4f}  期待 {GATES[m]:.4f}  Δ={d:+.5f}  {tag}")
    print(f"[selftest] {'PASS — 移植は忠実' if ok else '★FAIL'}  ({time.time()-t0:.1f}s)")
    return 0 if ok else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M2 arm (局所線形 path-integral)")
    ap.add_argument("--comp-dir", default=None, help="train/ と test/ を含むディレクトリ")
    ap.add_argument("--model", default="M2", choices=["M1", "M2", "M3"])
    ap.add_argument("--exclude", default="loo", choices=["loo", "fold"])
    ap.add_argument("--foldmap", type=Path, default=None,
                    help='{"fold_of": {well: fold}} か {well: fold} の JSON。--exclude fold で必須')
    ap.add_argument("--selftest", action="store_true", help="773井を回して既知値と突合")
    ap.add_argument("--oof", type=Path, default=None, help="honest OOF を .npz で出す")
    ap.add_argument("--materials", action="store_true", help="--oof に内部量15列も含める")
    ap.add_argument("--submission", type=Path, default=None, help="test を予測して csv を書く")
    a = ap.parse_args(argv)

    cd = a.comp_dir
    if cd is None:
        for c in ("/kaggle/input/competitions/rogii-wellbore-geology-prediction", "input"):
            if os.path.isdir(os.path.join(c, "train")):
                cd = c
                break
    if cd is None or not os.path.isdir(os.path.join(str(cd), "train")):
        raise SystemExit(f"--comp-dir が不正(train/ が無い): {cd}")
    print(f"[m2] comp_dir={cd}", flush=True)

    fm = None
    if a.foldmap:
        j = json.loads(a.foldmap.read_text())
        fm = j.get("fold_of", j)
    if a.exclude == "fold" and not fm:
        raise SystemExit("--exclude fold には --foldmap が要る")

    if a.selftest:
        return _selftest(cd, a.exclude, fm)

    if not (a.oof or a.submission):
        raise SystemExit("--selftest / --oof / --submission のいずれかを指定")

    f = fit(cd, models=(a.model,), exclude=a.exclude, foldmap=fm)

    if a.oof:
        o = oof(f, a.model, with_materials=a.materials)
        y = _truth(cd)
        assert len(o["drift"]) == len(y), (len(o["drift"]), len(y))
        print(f"[oof] rows={len(y)} wells={len(o['wid'])} "
              f"RMSE={_rmse(o['drift'] - y):.4f} (persistence {_rmse(y):.4f})")
        kw = dict(wid=np.array(o["wid"]), n=o["n"], drift=o["drift"].astype(np.float32))
        if o["materials"] is not None:
            kw["material_cols"] = np.array(MATERIAL_COLS)
            kw["materials"] = o["materials"].to_numpy(np.float32)
        np.savez_compressed(a.oof, **kw)
        print(f"[oof] -> {a.oof}")

    if a.submission:
        tf = sorted(glob.glob(os.path.join(str(cd), "test", "*__horizontal_well.csv")))
        assert tf, f"test が見つからない: {cd}"
        preds = {}
        for fp in tf:
            wid = os.path.basename(fp).split("__")[0]
            p = predict(f, fp, a.model)
            preds[wid] = p
            print(f"  {wid}  n={p['n']:6d}  {p['anchor']:.1f} -> {p['tvt'][-1]:.1f} "
                  f"(Δ{p['drift'][-1]:+.1f} ft)")
        sp = os.path.join(str(cd), "sample_submission.csv")
        sub = pd.read_csv(sp)
        parts = sub["id"].astype(str).str.rsplit("_", n=1)
        w, ri = parts.str[0].to_numpy(), parts.str[1].astype(int).to_numpy()
        out = np.full(len(sub), np.nan)
        for wid, p in preds.items():
            m = w == wid
            out[m] = p["tvt"][ri[m] - (p["s"] + 1)]
        assert np.isfinite(out).all(), f"未充填の id が {int((~np.isfinite(out)).sum())} 行"
        sub["tvt"] = out
        sub.to_csv(a.submission, index=False)
        print(f"[submission] -> {a.submission}  rows={len(sub)} "
              f"mean={out.mean():.2f} std={out.std():.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
