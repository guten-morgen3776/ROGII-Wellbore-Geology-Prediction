"""
exp110 Neural Kriging — γ_target (nk_variogram)

設計の核 (§6.1): partA_variogram.json は exp029 の **per-neighborhood (K=4井 pooled cloud)
lstsq 平面除去後** の残差で fit したもの。本実装の残差は **単一の fold全域 固定グローバル平面**
除去後で土俵が違う (sill/range が大きく出る)。よって L2 に使う γ_target は **本実装の残差定義で
再fit** する。partA は sanity 参照のみ。

提供:
  refit_gamma_on_global_resid(ctx) -> (gamma{form:{model,c0,c,a,rmse}}, SR_f{form: sqrt(c0+c)})
  gamma_target_torch(h, g, SR)     -> γ̃(h)=vgm(h)/SR^2  (微分可能, exp/sph dispatch)
  pair_cutoff(g)                   -> L2 ペアの距離カットオフ (exp:2a / sph:a)

集計は exp029 fit_global_variograms と同じ triu/400k/VGM_BINS 機構 (距離分布を揃える)。
"""
from __future__ import annotations

import numpy as np

from nk_common import FORMS, K_WELLS, MIN_NB_PTS, VGM_BINS, MODELS

VGM_N_SAMPLE = 250
VGM_CLOUD_CAP = 250
PAIR_CAP = 400_000


def _fit_one(lags, gamma, npairs, model):
    """exp029 _fit_one verbatim: 重み付き格子探索で (c0,c,a) を fit。"""
    m = npairs > 0
    lags, gamma, w = lags[m], gamma[m], npairs[m].astype(float)
    if len(lags) < 3:
        return {"model": model, "c0": 0.0,
                "c": float(np.mean(gamma) if len(gamma) else 1.0),
                "a": float(lags.max() if len(lags) else 1000.0), "rmse": np.inf}
    f = MODELS[model]
    gmax = gamma.max()
    a_grid = np.linspace(lags.min() * 0.5, lags.max() * 2.0, 40)
    c0_grid = np.linspace(0.0, gmax, 16)
    best = None
    for a in a_grid:
        for c0 in c0_grid:
            basis = f(lags, 0.0, 1.0, a)
            num = np.sum(w * (gamma - c0) * basis)
            den = np.sum(w * basis * basis) + 1e-12
            c = max(0.0, min(num / den, gmax * 1.5))
            err = np.sqrt(np.sum(w * (f(lags, c0, c, a) - gamma) ** 2) / w.sum())
            if best is None or err < best["rmse"]:
                best = {"model": model, "c0": float(c0), "c": float(c),
                        "a": float(a), "rmse": float(err)}
    return best


def refit_gamma_on_resid(ctx, verbose=False):
    """本実装の残差フィールド ctx.r[c] (global平面残差 or local LOESS残差) で残差バリオグラムを再fit。
    ctx.r / ctx.well_pt_idx / ctx.ref を使う (trend_mode 非依存)。train-fold のみ (リーク無)。
    exp029 fit_global_variograms と同じ K=4井 pooled / triu / 400k / VGM_BINS 機構で距離分布を揃える。"""
    rng = np.random.default_rng(0)
    ref = ctx.ref
    sample = rng.choice(ref.index.values, size=min(VGM_N_SAMPLE, len(ref)), replace=False)
    nb = len(VGM_BINS) - 1
    acc = {c: [np.zeros(nb), np.zeros(nb, int), np.zeros(nb)] for c in FORMS}

    for w in sample:
        tx, ty = ref.at[w, "mx"], ref.at[w, "my"]
        oth = ref.drop(index=w)
        d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
        nbw = oth.index.values[np.argsort(d)[:K_WELLS]]
        idxs = np.concatenate([ctx.well_pt_idx[n] for n in nbw if n in ctx.well_pt_idx])
        if len(idxs) > VGM_CLOUD_CAP:
            idxs = rng.choice(idxs, VGM_CLOUD_CAP, replace=False)
        Xc = ctx.X[idxs]; Yc = ctx.Y[idxs]
        for c in FORMS:
            rc = ctx.r[c][idxs]                     # ★残差フィールド (mode 非依存)
            m = np.isfinite(rc)
            if m.sum() < MIN_NB_PTS:
                continue
            Xm, Ym, rm = Xc[m], Yc[m], rc[m]
            iu, ju = np.triu_indices(len(Xm), k=1)
            if len(iu) > PAIR_CAP:
                pick = rng.choice(len(iu), PAIR_CAP, replace=False)
                iu, ju = iu[pick], ju[pick]
            h = np.hypot(Xm[iu] - Xm[ju], Ym[iu] - Ym[ju])
            sv = 0.5 * (rm[iu] - rm[ju]) ** 2
            bidx = np.digitize(h, VGM_BINS) - 1
            for b in range(nb):
                mb = bidx == b
                cnt = int(mb.sum())
                if cnt:
                    acc[c][0][b] += sv[mb].sum()
                    acc[c][1][b] += cnt
                    acc[c][2][b] += h[mb].sum()

    gamma, SR_f = {}, {}
    for c in FORMS:
        s, cnt, lsum = acc[c]
        g = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
        lag = np.where(cnt > 0, lsum / np.maximum(cnt, 1), np.nan)
        gamma[c] = min((_fit_one(lag, g, cnt, mdl) for mdl in ("exp", "sph")),
                       key=lambda d: d["rmse"])
        SR_f[c] = float(np.sqrt(max(gamma[c]["c0"] + gamma[c]["c"], 1e-6)))
    if verbose:
        print("[VGM-refit] " + ", ".join(
            f"{c}({gamma[c]['model']} c0={gamma[c]['c0']:.0f} c={gamma[c]['c']:.0f} "
            f"a={gamma[c]['a']:.0f} SR={SR_f[c]:.1f})" for c in FORMS))
    return gamma, SR_f


def pair_cutoff(g):
    """L2 ペアの距離カットオフ: exp なら ~2a (γ≈86%), sph なら a (sill到達)。"""
    return (2.0 if g["model"] == "exp" else 1.0) * float(g["a"])


def gamma_target_torch(h, g, SR):
    """微分可能 γ̃_target(h) = vgm_model(h; c0,c,a) / SR^2。h は torch tensor。"""
    import torch
    c0, c, a = float(g["c0"]), float(g["c"]), max(float(g["a"]), 1e-9)
    if g["model"] == "exp":
        gam = c0 + c * (1.0 - torch.exp(-h / a))
    else:
        hr = torch.clamp(h / a, 0.0, 1.0)
        gam = c0 + c * (1.5 * hr - 0.5 * hr ** 3)
    gam = torch.where(h <= 0, torch.zeros_like(gam), gam)
    return gam / (SR * SR)
