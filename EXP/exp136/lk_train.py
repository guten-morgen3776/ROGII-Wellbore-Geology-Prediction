"""
exp136 — Learnable Kriging (attention over ~M nearest points) 学習 & honest CV ハーネス

exp110 ハーネス据え置き(local IDW trend / γ / 物理機構 / 坑井単位5-fold / flat=15.9099検算 /
UK-on-5fold 併走)。差し替えは「近傍 8点 flat MLP」→「最近傍 M≈2000点(self井除外)に対する
置換不変 multi-head attention(=学習可能クリギング)」。

modes: checksum / uk5fold / smoke / cv
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from nk_common import (FORMS, FLAT_POOLED_CHECKSUM, get_device, rmse, train_files,
                       well_id, build_reference, load_partA_vgm,
                       anchored_pred, combine_and_blend)
from nk_data import NKContext
from nk_predict import predict_well_uk


# =============================================================================
# 近傍プール (最近傍 M 点, self井除外) → 幾何テンソル
# =============================================================================
def pool_geom(ctx, qx, qy, M, self_well):
    qx = np.asarray(qx, float); qy = np.asarray(qy, float)
    idx = ctx._knn(qx, qy, M, self_well=self_well)          # (Nq, M) cloud index
    dxn = (ctx.X[idx] - qx[:, None]) / ctx.SX
    dyn = (ctx.Y[idx] - qy[:, None]) / ctx.SY
    dist = np.sqrt(dxn * dxn + dyn * dyn)
    geom = np.stack([dxn, dyn, dist], axis=2).astype(np.float32)   # (Nq, M, 3)
    return idx, geom


# =============================================================================
# 学習
# =============================================================================
def train_lk(ctx, M=2000, epochs=12, lr=1e-3, device="cpu", heads=4, hidden=64,
             value_transform=True, q_sub=160, seed=0, verbose=False):
    import torch
    from lk_model import LearnableKriging
    torch.manual_seed(seed)
    model = LearnableKriging(hidden=hidden, heads=heads, value_transform=value_transform).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    wells = list(ctx.ref.index)
    for ep in range(epochs):
        rng = np.random.default_rng(1000 + ep)
        order = wells[:]; rng.shuffle(order)
        agg = 0.0; nb = 0
        for w in order:
            pts = ctx.well_pt_idx[w]
            if q_sub and len(pts) > q_sub:
                pts = rng.choice(pts, q_sub, replace=False)
            qx, qy = ctx.X[pts], ctx.Y[pts]
            idx, geom = pool_geom(ctx, qx, qy, M, self_well=np.full(len(pts), w))
            g = torch.from_numpy(geom).to(device)
            opt.zero_grad()
            attn = model.attn_weights(g)                        # 地層非依存 → 1回
            loss = 0.0
            for c in FORMS:
                val = torch.from_numpy((ctx.r[c][idx] / ctx.SR_f[c]).astype(np.float32)).to(device)
                rt = torch.from_numpy((ctx.r[c][pts] / ctx.SR_f[c]).astype(np.float32)).to(device)
                pred = model.predict(attn, g, val)
                loss = loss + torch.mean((pred - rt) ** 2)
            loss.backward(); opt.step()
            agg += float(loss.detach()); nb += 1
        if verbose:
            print(f"    ep{ep:02d} loss={agg/nb:.4f}", flush=True)
    return model


def predict_well_lk(df, ctx, model, M, device, chunk=1024):
    import torch
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    trend = ctx.trend_all(Xe, Ye, self_well=None)
    rpred = {c: np.empty(len(df)) for c in FORMS}
    model.eval()
    with torch.no_grad():
        for s in range(0, len(df), chunk):
            sl = slice(s, min(s + chunk, len(df)))
            idx, geom = pool_geom(ctx, Xe[sl], Ye[sl], M, self_well=None)
            g = torch.from_numpy(geom).to(device)
            attn = model.attn_weights(g)
            for c in FORMS:
                val = torch.from_numpy((ctx.r[c][idx] / ctx.SR_f[c]).astype(np.float32)).to(device)
                rpred[c][sl] = model.predict(attn, g, val).cpu().numpy()
    preds, knerr = [], []
    for c in FORMS:
        form_all = trend[c] + rpred[c] * ctx.SR_f[c]
        if not np.isfinite(form_all).all():
            continue
        p, ke = anchored_pred(form_all, Ze, kn, TVTin)
        if not np.isfinite(ke):
            continue
        preds.append(p); knerr.append(ke)
    pred, anchor = combine_and_blend(Xe, Ye, kn, TVTin, preds, knerr)
    pred = np.where(np.isfinite(pred), pred, anchor)
    return pred, anchor, kn


# =============================================================================
# CV ハーネス
# =============================================================================
def _folds(nfiles, n_splits):
    from sklearn.model_selection import KFold
    folds = list(KFold(n_splits=n_splits, shuffle=True, random_state=0).split(range(nfiles)))
    allval = set()
    for _, va in folds:
        allval |= set(int(i) for i in va)
    assert allval == set(range(nfiles)) and sum(len(v) for _, v in folds) == nfiles, "fold 被覆バグ"
    return folds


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
            f"集計バグ: flat {pooled_flat:.4f} != {FLAT_POOLED_CHECKSUM}"
        print(f"[{label}] ✓ flat checksum OK")
    return pooled, pooled_flat


def run_cv(M=2000, epochs=12, lr=1e-3, heads=4, hidden=64, value_transform=True,
           q_sub=160, n_splits=5, limit=None, device=None, verbose=True):
    device = device or get_device()
    files = train_files(limit); nfiles = len(files)
    print(f"[CV] device={device} wells={nfiles} M={M} heads={heads} hidden={hidden} "
          f"vt={value_transform} q_sub={q_sub} epochs={epochs}")
    folds = _folds(nfiles, n_splits)
    OOF = {}
    t0 = time.time()
    for fi, (tr, va) in enumerate(folds):
        ctx = NKContext([files[i] for i in tr], k_feat=8, trend_mode="local",
                        verbose=(verbose and fi == 0))
        model = train_lk(ctx, M=M, epochs=epochs, lr=lr, device=device, heads=heads,
                         hidden=hidden, value_transform=value_transform, q_sub=q_sub,
                         verbose=(verbose and fi == 0))
        for i in va:
            f = files[i]; w = well_id(f)
            df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
            out = predict_well_lk(df, ctx, model, M, device)
            if out is None:
                continue
            pred, anchor, kn = out
            OOF[w] = (pred, anchor, kn, df.TVT.values)
        print(f"[CV] fold {fi+1}/{n_splits} done  elapsed={time.time()-t0:.0f}s", flush=True)
    return _pool_report(OOF, "CV", assert_checksum=(limit is None))


def run_uk_5fold(n_splits=5, limit=None):
    files = train_files(limit); nfiles = len(files)
    vgm = load_partA_vgm()
    folds = _folds(nfiles, n_splits)
    OOF = {}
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
    print(f"[CHECKSUM] flat pooled = {rmse(fp, pt):.4f} (expect {FLAT_POOLED_CHECKSUM})")


def main():
    ap = argparse.ArgumentParser(description="exp136 Learnable Kriging (attention)")
    ap.add_argument("--mode", choices=["checksum", "uk5fold", "smoke", "cv"], default="cv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--M", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--q_sub", type=int, default=160)
    ap.add_argument("--no_vt", action="store_true", help="value_transform を切る(純・学習重みのみ)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    vt = not a.no_vt
    if a.mode == "checksum":
        run_flat_checksum(limit=a.limit)
    elif a.mode == "uk5fold":
        run_uk_5fold(limit=a.limit)
    elif a.mode == "smoke":
        run_cv(M=a.M, epochs=a.epochs, heads=a.heads, hidden=a.hidden, value_transform=vt,
               q_sub=a.q_sub, lr=a.lr, limit=(a.limit or 60), device=a.device, verbose=True)
    elif a.mode == "cv":
        run_cv(M=a.M, epochs=a.epochs, heads=a.heads, hidden=a.hidden, value_transform=vt,
               q_sub=a.q_sub, lr=a.lr, limit=a.limit, device=a.device, verbose=True)


if __name__ == "__main__":
    main()
