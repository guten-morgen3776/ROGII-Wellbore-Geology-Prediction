#!/usr/bin/env python
"""exp089 — 学習曲線(per-epoch の train loss / held-out RMSE・Δ・corr)。

単一 train/val split(GroupKFold fold0 を val)で、各 epoch ごとに
  - train loss(minibatch 平均)
  - val pooled RMSE(+ persistence)・train pooled RMSE(過学習ギャップ)
  - Δ(val − persistence)
  - dir_corr / level_corr
を記録して図化する。過学習(train↓ val↑)か signal 飽和(val が persistence に張り付き)かを判定。
"""
from __future__ import annotations
import argparse, time
import numpy as np
import torch
import seq_data as SD
import run_tcn as R
from tcn import DilatedTCN, integrate


def train_one_epoch(model, opt, seqs, tr_idx, fg, scale, args, seed):
    model.train()
    order = np.random.RandomState(seed).permutation(tr_idx)
    tot, nb = 0.0, 0
    for k in range(0, len(order), args.bs):
        idx = order[k:k + args.bs]
        X, Y, FM, VM, ps = R.make_batch(seqs, idx, fg)
        vel = model(X)
        pred = integrate(vel, ps, VM, scale)
        loss = ((pred - Y) ** 2 * FM).sum() / (FM.sum() + 1e-6)
        if args.tv_lambda > 0:
            dv = (vel[:, 1:] - vel[:, :-1]) * VM[:, 1:]
            loss = loss + args.tv_lambda * (dv ** 2).sum() / (VM[:, 1:].sum() + 1e-6)
        if args.vl2 > 0:
            loss = loss + args.vl2 * (vel ** 2 * VM).sum() / (VM.sum() + 1e-6)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item(); nb += 1
    return tot / max(nb, 1)


def run_curve(seqs, groups, fg, args):
    folds = R.group_kfold(groups, args.folds)
    va = np.where(folds == 0)[0]
    tr = np.where(folds != 0)[0]
    tr_eval = tr[::max(1, len(tr) // 50)]              # train RMSE 用サンプル(~50井)
    scale = 0.001 * args.stride
    torch.manual_seed(args.seed)
    in_ch = R.stack_dim(seqs[tr[0]], fg)
    model = DilatedTCN(in_ch, hidden=args.hidden, n_blocks=args.blocks,
                       dropout=args.dropout).to(R.DEV)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    hist = {k: [] for k in ("ep", "train_loss", "val_rmse", "tr_rmse", "pers",
                            "delta", "dir_corr", "level_corr")}
    for ep in range(1, args.epochs + 1):
        tl = train_one_epoch(model, opt, seqs, tr, fg, scale, args, args.seed + ep)
        mv = R.score(seqs, R.predict(model, seqs, va, fg, scale))
        mt = R.score(seqs, R.predict(model, seqs, tr_eval, fg, scale))
        hist["ep"].append(ep); hist["train_loss"].append(tl)
        hist["val_rmse"].append(mv["rmse"]); hist["tr_rmse"].append(mt["rmse"])
        hist["pers"].append(mv["pers"]); hist["delta"].append(mv["delta"])
        hist["dir_corr"].append(mv["dir_corr_median"]); hist["level_corr"].append(mv["level_corr"])
        print(f"  ep{ep:3d} loss={tl:.4f} val={mv['rmse']:.3f}(Δ{mv['delta']:+.3f}) "
              f"tr={mt['rmse']:.3f} dir={mv['dir_corr_median']:.3f} lvl={mv['level_corr']:.3f}")
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-wells", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--tv-lambda", type=float, default=1e-3)
    ap.add_argument("--vl2", type=float, default=5e-3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"[env] device={R.DEV} loading {args.n_wells} wells stride={args.stride}")
    seqs, groups = R.build_dataset(args.n_wells, args.stride)
    print(f"[data] {len(seqs)} wells, {len(set(groups))} groups")

    plans = {"base+geom+gr": ["base", "geom", "gr"], "base(momentum)": ["base"]}
    hists = {}
    for name, fg in plans.items():
        print(f"[run] {name}")
        t0 = time.time()
        hists[name] = run_curve(seqs, groups, fg, args)
        print(f"      ({time.time()-t0:.1f}s)")

    plot(hists, args)


def plot(hists, args):
    import matplotlib.pyplot as plt
    import japanize_matplotlib  # noqa
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    cols = {"base+geom+gr": "C0", "base(momentum)": "C7"}
    h0 = next(iter(hists.values()))
    pers = h0["pers"][0]

    a = ax[0, 0]
    for name, h in hists.items():
        a.plot(h["ep"], h["train_loss"], color=cols[name], label=name)
    a.set_title("① train loss(minibatch平均)"); a.set_xlabel("epoch"); a.set_yscale("log"); a.legend()

    a = ax[0, 1]
    for name, h in hists.items():
        a.plot(h["ep"], h["val_rmse"], color=cols[name], lw=2, label=f"{name} val")
        a.plot(h["ep"], h["tr_rmse"], color=cols[name], ls="--", lw=1, alpha=.7, label=f"{name} train")
    a.axhline(pers, color="C3", ls=":", lw=1.5, label=f"persistence={pers:.2f}")
    a.set_title("② RMSE(実線=val held-out / 破線=train) ← 乖離=過学習")
    a.set_xlabel("epoch"); a.set_ylabel("pooled RMSE (ft)"); a.legend(fontsize=8)

    a = ax[1, 0]
    for name, h in hists.items():
        a.plot(h["ep"], h["delta"], color=cols[name], lw=2, label=name)
    a.axhline(0, color="C3", ls=":", lw=1.5, label="persistence")
    a.set_title("③ Δ vs persistence(負=改善)"); a.set_xlabel("epoch"); a.set_ylabel("Δ RMSE (ft)"); a.legend(fontsize=8)

    a = ax[1, 1]
    h = hists["base+geom+gr"]
    a.plot(h["ep"], h["dir_corr"], color="C0", lw=2, label="dir_corr")
    a.plot(h["ep"], h["level_corr"], color="C1", lw=2, label="level_corr")
    a.axhline(0.2, color="C3", ls="--", lw=1, label="0.2目安")
    a.axhline(0.43, color="C2", ls=":", lw=1, label="exp088手作り=0.43")
    a.set_title("④ 識別性(base+geom+gr)"); a.set_xlabel("epoch"); a.set_ylabel("corr"); a.legend(fontsize=8)

    fig.suptitle(f"exp089 学習曲線 (val=GroupKFold fold0, {args.n_wells}井, stride{args.stride})", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(R.OUT / "fig_learning_curve.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("[fig] fig_learning_curve.png")


if __name__ == "__main__":
    main()
