#!/usr/bin/env python3
"""exp267 の結果図。res_<tag>.json を読んで4パネル png を出す."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

import japanize_matplotlib  # noqa: F401
_TTF = Path(japanize_matplotlib.__file__).parent / "fonts" / "ipaexg.ttf"
if _TTF.exists():
    font_manager.fontManager.addfont(str(_TTF))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(_TTF)).get_name()

HERE = Path(__file__).resolve().parent
# exp207(旧 recovered_fold)の実測。fold サイズ 169/89/212/149/154
LEGACY = dict(raw=11.3089, ema=11.4567, flat=15.9099,
              best_raw=[9.3834, 10.8668, 10.5616, 13.3006, 12.3114],
              flat_by_fold=[14.2705, 17.5858, 13.5826, 18.3906, 16.8140])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="csv")
    args = ap.parse_args()
    d = json.load(open(HERE / f"res_{args.tag}.json"))
    info = {int(k): v for k, v in d["info"].items()}
    folds = sorted(info)

    fig, ax = plt.subplots(2, 2, figsize=(13.5, 9))

    # (1) standalone OOF
    a = ax[0, 0]
    names = ["exp207 raw\n(旧 recovered_fold)", "★exp267 raw\n(共有 typewell fold)",
             "exp207 ema\n(旧)", "exp267 ema\n(新)"]
    vals = [LEGACY["raw"], d["raw"]["cv"], LEGACY["ema"], d["ema"]["cv"]]
    cols = ["#e76f51", "#2a9d8f", "#f4a68c", "#7fc5bb"]
    b = a.bar(names, vals, color=cols)
    a.bar_label(b, fmt="%.4f", fontsize=11)
    a.set_ylim(min(vals) - 0.6, max(vals) + 0.6)
    a.set_ylabel("773 honest OOF pooled RMSE [ft] (絶対TVT空間)")
    a.set_title("WARP standalone — 分割が違うので新旧の直接比較は不可", fontsize=11)
    a.tick_params(axis="x", labelsize=8.5)

    # (2) fold 別 bestRAW と flat
    a = ax[0, 1]
    w = 0.2
    x = np.arange(5)
    for i, (lab, v, c) in enumerate([
            ("旧 bestRAW", LEGACY["best_raw"], "#e76f51"),
            ("旧 flat", LEGACY["flat_by_fold"], "#f6cfc2"),
            ("新 bestRAW", [info[f]["best_raw"] for f in folds], "#2a9d8f"),
            ("新 flat", [info[f]["flat"] for f in folds], "#b9dfd9")]):
        a.bar(x + (i - 1.5) * w, v, width=w, color=c, label=lab)
    a.set_xticks(x, [f"fold{i}" for i in range(5)])
    a.set_ylabel("RMSE [ft]")
    a.set_title("fold 別 bestRAW と persistence 床 — fold の中身が別物", fontsize=11)
    a.legend(fontsize=8, ncol=2)

    # (3) fold 難易度で正規化した skill。同じ新 fold の full249(exp266) と並べる
    a = ax[1, 0]
    skill_new = [1 - info[f]["best_raw"] / info[f]["flat"] for f in folds]
    skill_old = [1 - LEGACY["best_raw"][i] / LEGACY["flat_by_fold"][i] for i in range(5)]
    series = [("WARP 旧 fold", skill_old, "#e76f51"), ("★WARP 新 fold", skill_new, "#2a9d8f")]

    # exp266 の full249(同じ新 fold)を参照系列として重ねる
    f249 = Path(__file__).resolve().parents[1] / "exp266" / "artifacts" / "main" / "results.json"
    if f249.exists():
        r = json.load(open(f249)).get("csv")
        if r:
            flat_new = [info[f]["flat"] for f in folds]
            series.append(("full249 新 fold(exp266)",
                           [1 - fr["rmse"] / flat_new[i] for i, fr in enumerate(r["folds"])], "#264653"))

    w = 0.8 / len(series)
    for i, (lab, v, c) in enumerate(series):
        bb = a.bar(np.arange(5) + (i - (len(series) - 1) / 2) * w, v, width=w, color=c, label=lab)
        a.bar_label(bb, fmt="%.2f", fontsize=7.5)
    a.set_xticks(range(5), [f"fold{i}" for i in range(5)])
    a.set_ylabel("skill = 1 − RMSE/flat  (大きいほど良い)")
    a.set_title("fold 難易度で正規化した skill — fold2 で WARP だけ崩れるか", fontsize=11)
    a.axhline(0, color="k", lw=0.8)
    a.legend(fontsize=8)

    # (4) PF との脱相関 / blend
    a = ax[1, 1]
    keys = ["corr", "blend_best", "blend_delta"]
    lab = ["PF 誤差相関", "PF×WARP blend RMSE", "blend Δ vs PF単体"]
    old_v = [0.3778, 9.1293, -1.5956]      # exp207 実測
    new_v = [d["raw"].get(k, np.nan) for k in keys]
    w = 0.38
    for i, (nm, v, c) in enumerate([("旧 fold", old_v, "#e76f51"), ("★新 fold", new_v, "#2a9d8f")]):
        bb = a.bar(np.arange(3) + (i - 0.5) * w, v, width=w, color=c, label=nm)
        a.bar_label(bb, fmt="%.3f", fontsize=9)
    a.set_xticks(range(3), lab, fontsize=9)
    a.axhline(0, color="k", lw=0.8)
    a.set_title("PF(exp201)との関係 — 脱相関が保たれているか", fontsize=11)
    a.legend(fontsize=9)

    fig.suptitle("exp267 — WARP(exp207 raw)をチーム共有 typewell fold で再学習した 773 honest CV",
                 fontsize=14, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    p = HERE / f"exp267_refold_cv_{args.tag}.png"
    fig.savefig(p, dpi=140)
    print("saved", p)


if __name__ == "__main__":
    main()
