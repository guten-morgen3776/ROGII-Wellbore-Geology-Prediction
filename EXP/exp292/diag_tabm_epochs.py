#!/usr/bin/env python3
"""exp292 診断 — 「TabM は過少学習か」を epoch 曲線で決着させる.

§13-9 で「TabM probe の standalone 7.31-7.48 は過少学習の可能性が高い」と書いたが、
probe が保存していた **最終 train 損失 0.0303(標準化 y)= 約 2.75ft 相当**に対し
**val RMSE は 7.38ft** で、MSE 比 7倍の乖離がある。これは過少ではなく**過学習**の署名に見える。
主張を裏付けでなく **反証を許す形**で測り直す。

測るもの(epoch ごと):
  1. train 損失(dropout ON・エポック内の走行平均)= 学習中に見えていた値
  2. **train RMSE(dropout OFF・部分集合で再評価)** ← 1 は dropout とラグで歪むので別に取る
  3. **val RMSE(held fold)** ← これが下がり続けるなら「もっと回せば良くなる」= 過少学習

★LR は cosine で T_max = epochs*nstep なので、epochs を変えるとスケジュール自体が変わる。
  よって「10 epoch 版の続き」ではなく **epochs を完走させた別の run** として比較する
  (10 epoch 完走 = 7.3794 と、本 run の 40 epoch 完走を突き合わせる)。

出力: artifacts/diag_tabm_epochs.json + exp292_tabm_epochs.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import QuantileTransformer

E = Path(__file__).resolve().parent
REPO = E.parents[1]
ART = E / "artifacts"
sys.path.insert(0, str(E))
from tabm import TabM, pick_device, predict  # noqa: E402


def load(cols_tag: str):
    if cols_tag == "421":
        meta = json.loads((ART / "meta421.json").read_text())
        X = np.memmap(ART / "X421.f32.memmap", dtype=np.float32, mode="r",
                      shape=(meta["nrow"], meta["ncol"]))
        y = np.load(ART / "y421.npy").astype(np.float64)
        fold = np.load(ART / "fold421.npy")
    else:
        A = REPO / "EXP/exp280/artifacts"
        meta = json.loads((A / "meta.json").read_text())
        X = np.memmap(A / "X.f32.memmap", dtype=np.float32, mode="r",
                      shape=(meta["nrow"], meta["ncol"]))
        y = np.load(A / "y.npy").astype(np.float64)
        fold = np.load(A / "fold.npy")
    return X, y, fold, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cols", default="421", choices=["411", "421"])
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or f"c{args.cols}_e{args.epochs}_do{args.dropout}"

    X, y, fold, meta = load(args.cols)
    n = meta["nrow"]
    U = np.arange(0, n, args.stride)
    Xu = np.ascontiguousarray(X[U])
    yu, foldu = y[U], fold[U]
    trm, vam = foldu != args.fold, foldu == args.fold
    print(f"[cfg] cols={meta['ncol']} rows={len(U):,} train={trm.sum():,} val={vam.sum():,} "
          f"device={pick_device()} tag={tag}", flush=True)

    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                             subsample=200_000, random_state=args.seed)
    Ztr = qt.fit_transform(Xu[trm].astype(np.float64)).astype(np.float32)
    Zva = qt.transform(Xu[vam].astype(np.float64)).astype(np.float32)
    ytr, yva = yu[trm], yu[vam]
    del Xu

    # dropout OFF の train 評価用の部分集合(全 train を毎エポック評価すると高い)
    rs = np.random.default_rng(0).choice(len(Ztr), min(120_000, len(Ztr)), replace=False)
    Zts, yts = Ztr[rs], ytr[rs]

    dev = pick_device()
    torch.manual_seed(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    mu, sd = float(ytr.mean()), float(ytr.std())
    Xt = torch.as_tensor(Ztr, dtype=torch.float32)
    yt = torch.as_tensor((ytr - mu) / sd, dtype=torch.float32)

    model = TabM(Ztr.shape[1], k=args.k, width=args.width, dropout=args.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    nstep = max(1, len(Xt) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * nstep)

    hist = []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for s in range(0, nstep * args.batch, args.batch):
            idx = perm[s:s + args.batch]
            xb, yb = Xt[idx].to(dev), yt[idx].to(dev)
            loss = ((model(xb) - yb[None, :]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(idx)
        run_loss = tot / (nstep * args.batch)
        tr_rmse = float(np.sqrt(np.mean((predict(model, Zts, dev) * sd + mu - yts) ** 2)))
        va_rmse = float(np.sqrt(np.mean((predict(model, Zva, dev) * sd + mu - yva) ** 2)))
        hist.append({"epoch": ep + 1, "run_loss": run_loss, "train_rmse": tr_rmse,
                     "val_rmse": va_rmse, "lr": sched.get_last_lr()[0]})
        print(f"  ep{ep+1:02d}  run_loss={run_loss:.5f}  train_rmse={tr_rmse:6.4f}  "
              f"val_rmse={va_rmse:6.4f}  gap={va_rmse-tr_rmse:+6.4f}  lr={sched.get_last_lr()[0]:.2e}  "
              f"{time.time()-t0:.0f}s", flush=True)

    best = min(hist, key=lambda h: h["val_rmse"])
    out = {"tag": tag, "args": vars(args), "ncol": meta["ncol"], "rows": int(len(U)),
           "hist": hist, "final_val": hist[-1]["val_rmse"], "best_val": best["val_rmse"],
           "best_epoch": best["epoch"]}
    p = ART / f"diag_tabm_epochs_{tag}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n[ok] {p}\n  final(ep{args.epochs}) val={hist[-1]['val_rmse']:.4f} / "
          f"best ep{best['epoch']} val={best['val_rmse']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
