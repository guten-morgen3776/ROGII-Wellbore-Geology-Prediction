#!/usr/bin/env python3
"""exp268 の結果図。exp267(seed49) / exp207(旧fold) と並べて確定版を示す."""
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
E267 = HERE.parent / "exp267"

# exp207(旧 recovered_fold)実測
LEGACY = dict(raw=11.3089, ema=11.4567,
              best_raw=[9.3834, 10.8668, 10.5616, 13.3006, 12.3114],
              flat=[14.2705, 17.5858, 13.5826, 18.3906, 16.8140])
# exp267 seed_root=49(早期停止あり=csv / 100ep=csv100)
E49_ES = [9.4953, 10.5491, 19.3656, 9.9042, 10.7131]
E49_100 = {0: 9.4953, 1: 10.5491, 2: 18.7831}      # fold3/4 は csv100 が途中停止で未取得


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="s1049")
    args = ap.parse_args()
    d = json.load(open(HERE / f"res_{args.tag}.json"))
    info = {int(k): v for k, v in d["info"].items()}
    F = sorted(info)
    new = [info[f]["best_raw"] for f in F]
    flat = [info[f]["flat"] for f in F]
    tail = [info[f]["tail20_mean"] for f in F]
    sd = [info[f]["tail20_sd"] for f in F]

    fig, ax = plt.subplots(2, 2, figsize=(14, 9.5))

    # (1) pooled 比較
    a = ax[0, 0]
    names = ["exp207 raw\n旧 recovered_fold", "exp267 seed49\n早期停止あり(事故)",
             f"★exp268 seed1049\n100ep 早期停止なし"]
    vals = [LEGACY["raw"], 12.5014, d["raw"]["cv"]]
    cols = ["#8d99ae", "#e63946", "#2a9d8f"]
    b = a.bar(names, vals, color=cols)
    a.bar_label(b, fmt="%.4f", fontsize=12)
    a.set_ylim(min(vals) - 0.6, max(vals) + 0.6)
    a.set_ylabel("773 honest OOF pooled RMSE [ft]")
    a.set_title("WARP standalone — 事故を除けば旧 fold と同水準に戻る", fontsize=11)
    a.tick_params(axis="x", labelsize=8.5)

    # (2) fold 別: seed49 vs seed1049 vs flat
    a = ax[0, 1]
    x = np.arange(5); w = 0.26
    a.bar(x - w, E49_ES, width=w, color="#e63946", label="seed49(早期停止あり)")
    a.bar(x, new, width=w, color="#2a9d8f", label="★seed1049(100ep)")
    a.bar(x + w, flat, width=w, color="#dcdcdc", label="persistence 床")
    for i, v in enumerate(new):
        a.text(x[i], v + 0.2, f"{v:.2f}", ha="center", fontsize=8.5, color="#1d6f66")
    a.set_xticks(x, [f"fold{i}" for i in range(5)])
    a.set_ylabel("fold 内 pooled RMSE [ft]")
    a.set_title("fold 別 — fold2 の破綻が解消(19.37→14.96)", fontsize=11)
    a.legend(fontsize=8.5)

    # (3) best vs 終盤20ep平均(選択バイアスの可視化)
    a = ax[1, 0]
    a.bar(x - 0.2, new, width=0.4, color="#2a9d8f", label="best_raw(採用値)")
    a.bar(x + 0.2, tail, width=0.4, color="#a8dadc", yerr=sd, capsize=3,
          label="終盤20ep平均 ± sd")
    for i in range(5):
        a.text(x[i], max(new[i], tail[i]) + 0.35, f"−{tail[i]-new[i]:.2f}", ha="center", fontsize=8.5)
    a.set_xticks(x, [f"fold{i}" for i in range(5)])
    a.set_ylabel("RMSE [ft]")
    a.set_title(f"best-over-epochs の選択バイアス(平均 −{np.mean(np.array(tail)-np.array(new)):.2f}ft)",
                fontsize=11)
    a.legend(fontsize=8.5)

    # (4) PF との関係
    a = ax[1, 1]
    lab = ["PF 誤差相関", "PF×WARP blend RMSE", "blend Δ vs PF単体"]
    old_v = [0.3778, 9.1293, -1.5956]
    r = d["raw"]
    new_v = [r.get("corr", np.nan), r.get("blend_best", np.nan), r.get("blend_delta", np.nan)]
    for i, (nm, v, c) in enumerate([("旧 fold(exp207)", old_v, "#8d99ae"),
                                    ("★exp268 新 fold", new_v, "#2a9d8f")]):
        bb = a.bar(np.arange(3) + (i - 0.5) * 0.38, v, width=0.38, color=c, label=nm)
        a.bar_label(bb, fmt="%.3f", fontsize=9)
    a.set_xticks(range(3), lab, fontsize=9)
    a.axhline(0, color="k", lw=0.8)
    a.set_title("PF(exp201, fold非依存)との関係 — 脱相関は保たれたか", fontsize=11)
    a.legend(fontsize=8.5)

    fig.suptitle("exp268 — WARP を共有 typewell fold × 非崩壊 seed × 早期停止なし100ep で確定",
                 fontsize=14, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    p = HERE / f"exp268_warp_refold_{args.tag}.png"
    fig.savefig(p, dpi=140)
    print("saved", p)


if __name__ == "__main__":
    main()
