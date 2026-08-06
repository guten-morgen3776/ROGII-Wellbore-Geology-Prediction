#!/usr/bin/env python3
"""exp292 — TabM の epoch 曲線を描く(過少学習 vs 過学習の判定)."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401,E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

E = Path(__file__).resolve().parent
ART = E / "artifacts"
PROBE10 = 7.3794      # probe の 10 epoch 完走値(411列, fold0, stride6)


def main() -> int:
    files = sorted(glob.glob(str(ART / "diag_tabm_epochs_*.json")))
    if not files:
        print("結果 json が無い")
        return 1
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for f in files:
        d = json.loads(Path(f).read_text())
        h = d["hist"]
        ep = [x["epoch"] for x in h]
        tag = d["tag"]
        ax[0].plot(ep, [x["run_loss"] for x in h], marker=".", label=f"{tag}")
        ax[1].plot(ep, [x["train_rmse"] for x in h], marker=".", ls="--", label=f"{tag} train")
        ax[1].plot(ep, [x["val_rmse"] for x in h], marker=".", label=f"{tag} val")
        ax[2].plot(ep, [x["val_rmse"] - x["train_rmse"] for x in h], marker=".", label=tag)
        b = d["best_epoch"]
        ax[1].axvline(b, color="gray", lw=.8, ls=":")
        ax[1].annotate(f"best ep{b}\n{d['best_val']:.4f}", (b, d["best_val"]),
                       textcoords="offset points", xytext=(6, 10), fontsize=8)

    ax[1].axhline(PROBE10, color="#c53030", lw=1.2, ls="-.",
                  label=f"probe 10epoch 完走 = {PROBE10}")
    ax[0].set_title("train 損失(dropout ON・走行平均)")
    ax[0].set_ylabel("標準化 MSE")
    ax[1].set_title("RMSE(dropout OFF で再評価)")
    ax[1].set_ylabel("RMSE (ft)")
    ax[2].set_title("汎化ギャップ val − train")
    ax[2].set_ylabel("ft")
    ax[2].axhline(0, color="k", lw=.8)
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=.3)
        a.legend(fontsize=8)
    fig.suptitle("exp292 — TabM は過少学習か過学習か(421列 / fold0 / stride6)", fontsize=13)
    fig.tight_layout()
    out = E / "exp292_tabm_epochs.png"
    fig.savefig(out, dpi=130)
    print(f"[plot] {out}")

    for f in files:
        d = json.loads(Path(f).read_text())
        h = d["hist"]
        v = np.array([x["val_rmse"] for x in h])
        t = np.array([x["train_rmse"] for x in h])
        print(f"\n== {d['tag']}  ({d['ncol']}列)")
        print(f"   ep1   train={t[0]:.4f} val={v[0]:.4f}")
        print(f"   ep10  train={t[9]:.4f} val={v[9]:.4f}" if len(v) >= 10 else "")
        print(f"   最終  train={t[-1]:.4f} val={v[-1]:.4f}  gap={v[-1]-t[-1]:+.4f}")
        print(f"   best  ep{d['best_epoch']} val={d['best_val']:.4f}")
        print(f"   probe 10epoch 完走 {PROBE10} との差 = {d['final_val']-PROBE10:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
