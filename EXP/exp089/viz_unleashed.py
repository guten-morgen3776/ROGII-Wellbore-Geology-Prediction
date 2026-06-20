#!/usr/bin/env python
"""exp089 — 「解放した(unleashed)」版の推論軌道を複数井で可視化。

解放=vl2=0(velocity L2 なし)+tv_lambda=0(TV平滑なし)+head_init=0.3(初期から振幅)。
比較に正則化版(reg: vl2=3e-3, tv=1e-3, init小=自己shrink)を同じ井に重ね、
「shrink を外すと滑らかなドリフト追従 → 大振幅オーバーシュート/発散」になる様子を直接見せる。

各パネル: 赤=真TVT / 灰点=persistence / 青=解放TCN / 緑細=正則化TCN。
タイトルに per-well RMSE(解放/正則化/persistence)を表示。

使い方(絶対パス推奨, background 起動は project root cwd):
  PY=/Users/.../EXP/exp042/.venv/bin/python
  $PY /Users/.../EXP/exp089/viz_unleashed.py --n-wells 200 --stride 6 --epochs 20 --folds 4 --ncols 4 --nrows 3
"""
from __future__ import annotations
import argparse
import numpy as np
import seq_data as SD
import run_tcn as R


def oof_for(seqs, groups, fg, args):
    folds = R.group_kfold(groups, args.folds)
    scale = 0.001 * args.stride
    oof = {}
    for f in range(args.folds):
        tr = np.where(folds != f)[0]; va = np.where(folds == f)[0]
        if len(va) == 0 or len(tr) == 0:
            continue
        model = R.train_fold(seqs, tr, fg, args, scale, args.seed + f)
        oof.update(R.predict(model, seqs, va, fg, scale))
    return oof


def eval_pred(s, rel):
    """coarse 相対予測 -> 1ft 評価行の予測TVT。"""
    tvt_pred_c = s["tvt_ps"] + rel * SD.TVT_SCALE
    return np.interp(s["eval_md"], s["md_c"], tvt_pred_c)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-wells", type=int, default=200)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nrows", type=int, default=3)
    ap.add_argument("--ncols", type=int, default=4)
    args = ap.parse_args()
    fg = ["base", "geom", "gr"]

    print(f"[env] device={R.DEV} loading {args.n_wells} wells stride={args.stride}")
    seqs, groups = R.build_dataset(args.n_wells, args.stride)
    print(f"[data] {len(seqs)} wells, {len(set(groups))} groups")

    # --- 解放(unleashed) ---
    args.vl2, args.tv_lambda, args.head_init = 0.0, 0.0, 0.3
    print("[run] 解放 unleashed (vl2=0, tv=0, head_init=0.3) ...")
    oof_un = oof_for(seqs, groups, fg, args)
    # --- 正則化(reg, 自己shrink) ---
    args.vl2, args.tv_lambda, args.head_init = 3e-3, 1e-3, 1e-3
    print("[run] 正則化 reg (vl2=3e-3, tv=1e-3, init小) ...")
    oof_reg = oof_for(seqs, groups, fg, args)

    # 表示する井: 解放の per-well wander 振幅で並べ、大→小を等間隔サンプル(多様性確保)
    common = [i for i in oof_un if i in oof_reg]
    span = {i: float(np.ptp(eval_pred(seqs[i], oof_un[i]))) for i in common}
    order = sorted(common, key=lambda i: -span[i])
    npanel = args.nrows * args.ncols
    sel = order[:: max(1, len(order) // npanel)][:npanel]

    import matplotlib.pyplot as plt
    import japanize_matplotlib  # noqa
    fig, axes = plt.subplots(args.nrows, args.ncols,
                             figsize=(4.2 * args.ncols, 3.0 * args.nrows))
    for ax, i in zip(axes.ravel(), sel):
        s = seqs[i]
        pe_un = eval_pred(s, oof_un[i])
        pe_reg = eval_pred(s, oof_reg[i])
        pers = np.full_like(s["eval_true"], s["tvt_ps"])
        ax.plot(s["eval_md"], s["eval_true"], color="C3", lw=1.8, label="真TVT")
        ax.axhline(s["tvt_ps"], color="0.5", ls=":", lw=1.1, label="persistence")
        ax.plot(s["eval_md"], pe_reg, color="C2", lw=1.1, alpha=0.8, label="正則化TCN")
        ax.plot(s["eval_md"], pe_un, color="C0", lw=1.7, label="解放TCN")
        ev = s["eval_true"]
        lo = min(ev.min(), pe_un.min()); hi = max(ev.max(), pe_un.max())
        pad = 0.08 * (hi - lo + 1e-6)
        ax.set_ylim(hi + pad, lo - pad)             # TVT は下向き
        ax.set_xlim(s["eval_md"].min(), s["eval_md"].max())
        r_un, r_reg, r_p = rmse(pe_un, ev), rmse(pe_reg, ev), rmse(pers, ev)
        ax.set_title(f"{s['case'][:8]}  RMSE 解放={r_un:.1f} 正則={r_reg:.1f} pers={r_p:.1f}",
                     fontsize=8.5)
        ax.tick_params(labelsize=7)
    axes.ravel()[0].legend(fontsize=7, loc="best")
    fig.suptitle("exp089 解放(unleashed)版の推論軌道 — 赤=真 / 灰点=persistence / 緑=正則化 / 青=解放\n"
                 "(解放=vl2 0・TV 0・大初期化 → 大振幅で振れ発散, 正則化=滑らかにドリフト追従)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = R.OUT / "fig_unleashed_examples.png"
    fig.savefig(p, dpi=115, bbox_inches="tight"); plt.close(fig)
    print("[fig]", p)


if __name__ == "__main__":
    main()
