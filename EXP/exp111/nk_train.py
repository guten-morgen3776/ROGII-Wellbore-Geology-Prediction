"""
exp111 Neural Kriging + Fourier Features — 学習ループ & honest CV ハーネス (nk_train)

exp110 から **FF 関連フラグだけ追加**: --ff_scope {raw,coords,all} / --n_freq / --sigma / --learnable。
それ以外(modes, fold 分割, リーク制御, flat=15.9099 検算)は exp110 と同一。

base 構成は exp110 の最良固定: trend=local / net=shared / lam=0.3 / k_feat=8 / epochs=12。
FF を切ると(ff_scope=raw)exp110 の E0(=13.64 再現)になる。

modes:
  checksum : 全773 flat persistence pooled (= 15.9099 検算)
  uk5fold  : UK-on-5fold 公平ベースライン (11.16)
  smoke    : 小 limit で形状/loss減少を確認 (MPS)
  cv       : フル NK+FF の坑井単位 5-fold honest CV
  submit   : 全 train で1モデル学習 → submission.csv
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from nk_common import (FORMS, FLAT_POOLED_CHECKSUM, OUTPUT_DIR, get_device,
                       rmse, train_files, well_id, build_reference, load_partA_vgm)
from nk_data import NKContext
from nk_predict import predict_well_nk, predict_well_uk, run_submit


# =============================================================================
def train_full_nk(ctx, mode="shared", lam=0.3, epochs=15, lr=1e-3,
                  device="cpu", seed=0, verbose=False,
                  ff_scope="raw", n_freq=8, sigma=1.0, learnable=False):
    import torch
    from nk_model import NKModel
    from nk_loss import form_losses
    torch.manual_seed(seed)
    model = NKModel(ctx.k_feat, mode=mode, ff_scope=ff_scope, n_freq=n_freq,
                    sigma=sigma, learnable=learnable).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    balance = None
    for ep in range(epochs):
        model.train()
        agg = np.zeros(3); nb = 0
        for batch in ctx.training_batches(shuffle=True):
            XY = torch.from_numpy(batch["XY"]).to(device)
            r_true = torch.from_numpy(batch["r_true"]).to(device)
            opt.zero_grad()
            sumL1 = 0.0; sumL2 = 0.0
            for j, c in enumerate(FORMS):
                feats = torch.from_numpy(batch["feats"][c]).to(device)
                r_pred = model(feats, c)
                L1, L2 = form_losses(r_pred, r_true[:, j], XY, ctx.gamma[c], ctx.SR_f[c])
                sumL1 = sumL1 + L1; sumL2 = sumL2 + L2
            if balance is None:
                balance = float(sumL1.detach()) / (float(sumL2.detach()) + 1e-9) if lam > 0 else 0.0
            total = sumL1 + lam * balance * sumL2
            total.backward(); opt.step()
            agg += [float(total.detach()), float(sumL1.detach()), float(sumL2.detach())]; nb += 1
        if verbose:
            print(f"    ep{ep:02d} loss={agg[0]/nb:.3f} L1={agg[1]/nb:.3f} L2={agg[2]/nb:.4f} "
                  f"(balance={balance:.1f}, λ·bal·L2={lam*balance*agg[2]/nb:.3f})")
    return model


# =============================================================================
def _pool_report(OOF, label, assert_checksum):
    pp, pt, fp, perwell, flatwell = [], [], [], [], []
    for w, (pred, anchor, kn, tvt) in OOF.items():
        ev = ~kn
        if ev.sum() == 0:
            continue
        sp = pred[ev]; tr = tvt[ev]; fl = np.full(ev.sum(), anchor)
        pp.append(sp); pt.append(tr); fp.append(fl)
        perwell.append(rmse(sp, tr)); flatwell.append(rmse(fl, tr))
    pp = np.concatenate(pp); pt = np.concatenate(pt); fp = np.concatenate(fp)
    perwell = np.array(perwell); flatwell = np.array(flatwell)
    pooled = rmse(pp, pt); pooled_flat = rmse(fp, pt)
    print(f"[{label}] wells={len(OOF)} eval_points={pt.size}")
    print(f"[{label}] pooled RMSE        = {pooled:.4f}")
    print(f"[{label}] pooled RMSE (flat) = {pooled_flat:.4f}")
    print(f"[{label}] per-well median    = {np.median(perwell):.4f}  (flat {np.median(flatwell):.4f})")
    print(f"[{label}] wins vs flat       = {int((perwell < flatwell).sum())}/{len(perwell)}")
    if assert_checksum:
        assert abs(pooled_flat - FLAT_POOLED_CHECKSUM) < 1e-2, \
            f"集計バグ: flat pooled {pooled_flat:.4f} != {FLAT_POOLED_CHECKSUM}"
        print(f"[{label}] ✓ flat checksum OK ({pooled_flat:.4f} ≈ {FLAT_POOLED_CHECKSUM})")
    return pooled, pooled_flat


def _folds(nfiles, n_splits):
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=0)
    folds = list(kf.split(range(nfiles)))
    allval = set()
    for _, va in folds:
        allval |= set(int(i) for i in va)
    assert allval == set(range(nfiles)) and sum(len(v) for _, v in folds) == nfiles, "fold 被覆バグ"
    return folds


# =============================================================================
def run_cv(k_feat=8, mode="shared", lam=0.3, epochs=15, lr=1e-3, n_splits=5,
           seeds=1, limit=None, device=None, trend="local", m_trend=48, verbose=True,
           ff_scope="raw", n_freq=8, sigma=1.0, learnable=False):
    device = device or get_device()
    files = train_files(limit); nfiles = len(files)
    print(f"[CV] device={device} wells={nfiles} k_feat={k_feat} mode={mode} trend={trend} "
          f"lam={lam} epochs={epochs} seeds={seeds} | FF scope={ff_scope} n_freq={n_freq} "
          f"sigma={sigma} learnable={learnable}")
    folds = _folds(nfiles, n_splits)
    OOF = {}
    t0 = time.time()
    for fi, (tr, va) in enumerate(folds):
        ctx = NKContext([files[i] for i in tr], k_feat, trend_mode=trend, m_trend=m_trend,
                        verbose=(verbose and fi == 0))
        models = [train_full_nk(ctx, mode, lam, epochs, lr, device, seed=s,
                                verbose=(verbose and fi == 0 and s == 0),
                                ff_scope=ff_scope, n_freq=n_freq, sigma=sigma,
                                learnable=learnable) for s in range(seeds)]
        nval = 0
        for i in va:
            f = files[i]; w = well_id(f)
            df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
            seed_preds = []; anchor = None; kn = None
            for m in models:
                out = predict_well_nk(df, ctx, m, device)
                if out is None:
                    break
                pred, anchor, kn = out; seed_preds.append(pred)
            if not seed_preds:
                continue
            OOF[w] = (np.mean(seed_preds, axis=0), anchor, kn, df.TVT.values)
            nval += 1
        print(f"[CV] fold {fi+1}/{n_splits} done  val={nval}  elapsed={time.time()-t0:.0f}s")
    return _pool_report(OOF, "CV", assert_checksum=(limit is None))


def run_uk_5fold(n_splits=5, limit=None, device=None, verbose=True):
    files = train_files(limit); nfiles = len(files)
    vgm = load_partA_vgm()
    print(f"[UK5] wells={nfiles}  (partA vgm, reference=train-fold)")
    folds = _folds(nfiles, n_splits)
    OOF = {}
    t0 = time.time()
    for fi, (tr, va) in enumerate(folds):
        ref, cloud, _ = build_reference([files[i] for i in tr])
        for i in va:
            f = files[i]; w = well_id(f)
            df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
            out = predict_well_uk(df, w, ref, cloud, vgm)
            if out is None:
                continue
            pred, anchor, kn = out
            OOF[w] = (pred, anchor, kn, df.TVT.values)
        print(f"[UK5] fold {fi+1}/{n_splits} done  elapsed={time.time()-t0:.0f}s")
    return _pool_report(OOF, "UK5", assert_checksum=(limit is None))


def run_flat_checksum(limit=None):
    files = train_files(limit)
    pt, fp = [], []
    for f in files:
        df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
        kn = df.TVT_input.notna().values; ev = ~kn
        if ev.sum() == 0 or kn.sum() == 0:
            continue
        aidx = np.where(kn)[0][-1]; anchor = df.TVT_input.values[aidx]
        pt.append(df.TVT.values[ev]); fp.append(np.full(ev.sum(), anchor))
    pt = np.concatenate(pt); fp = np.concatenate(fp)
    pooled_flat = rmse(fp, pt)
    ok = abs(pooled_flat - FLAT_POOLED_CHECKSUM) < 1e-2 if limit is None else None
    print(f"[CHECKSUM] flat pooled = {pooled_flat:.4f}  (expect {FLAT_POOLED_CHECKSUM}) "
          f"eval_points={pt.size}  {'✓' if ok else ('' if ok is None else '✗')}")
    return pooled_flat


def run_submit(out=None, k_feat=8, mode="shared", lam=0.3, epochs=12, lr=1e-3,
               seeds=1, device=None, verbose=True,
               trend="local", m_trend=48,
               ff_scope="raw", n_freq=8, sigma=1.0, learnable=False):
    from nk_predict import run_submit as _submit
    device = device or get_device()
    out = out or (OUTPUT_DIR / "submission.csv")
    files = train_files()
    print(f"[SUBMIT] 全 train {len(files)} 井で NKContext + 学習 (device={device}, "
          f"trend={trend}, FF scope={ff_scope} n_freq={n_freq} sigma={sigma})")
    ctx = NKContext(files, k_feat, trend_mode=trend, m_trend=m_trend, verbose=verbose)
    model = train_full_nk(ctx, mode, lam, epochs, lr, device, seed=0, verbose=verbose,
                          ff_scope=ff_scope, n_freq=n_freq, sigma=sigma, learnable=learnable)
    _submit(ctx, model, device, out)


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="exp111 Neural Kriging + Fourier Features trainer/CV")
    ap.add_argument("--mode", choices=["checksum", "uk5fold", "smoke", "cv", "submit"], default="cv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--k_feat", type=int, default=8)
    ap.add_argument("--net", choices=["shared", "per_form"], default="shared")
    ap.add_argument("--trend", choices=["global", "local"], default="local")  # exp111 既定=local(最良)
    ap.add_argument("--m_trend", type=int, default=48)
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=12)                          # exp111 既定=12(最良)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    # --- FF フラグ ---
    ap.add_argument("--ff_scope", choices=["raw", "coords", "all"], default="raw",
                    help="FF を掛ける範囲。raw=FF無し(E0), coords=座標2chのみ(正), all=3ch全部(wrong対照)")
    ap.add_argument("--n_freq", type=int, default=8, help="Gaussian FF の周波数(行)数 m")
    ap.add_argument("--sigma", type=float, default=1.0, help="Gaussian FF の帯域 σ")
    ap.add_argument("--learnable", action="store_true", help="FF 行列 B を学習可能化(E5)")
    a = ap.parse_args()

    if a.mode == "checksum":
        run_flat_checksum(limit=a.limit)
    elif a.mode == "uk5fold":
        run_uk_5fold(limit=a.limit, device=a.device)
    elif a.mode == "smoke":
        run_cv(k_feat=a.k_feat, mode=a.net, lam=a.lam, epochs=a.epochs, lr=a.lr,
               seeds=a.seeds, limit=(a.limit or 40), device=a.device,
               trend=a.trend, m_trend=a.m_trend, verbose=True,
               ff_scope=a.ff_scope, n_freq=a.n_freq, sigma=a.sigma, learnable=a.learnable)
    elif a.mode == "cv":
        run_cv(k_feat=a.k_feat, mode=a.net, lam=a.lam, epochs=a.epochs, lr=a.lr,
               seeds=a.seeds, limit=a.limit, device=a.device,
               trend=a.trend, m_trend=a.m_trend, verbose=True,
               ff_scope=a.ff_scope, n_freq=a.n_freq, sigma=a.sigma, learnable=a.learnable)
    elif a.mode == "submit":
        run_submit(out=a.out, k_feat=a.k_feat, mode=a.net, lam=a.lam, epochs=a.epochs,
                   lr=a.lr, seeds=a.seeds, device=a.device, trend=a.trend, m_trend=a.m_trend,
                   ff_scope=a.ff_scope, n_freq=a.n_freq, sigma=a.sigma, learnable=a.learnable)


if __name__ == "__main__":
    main()
