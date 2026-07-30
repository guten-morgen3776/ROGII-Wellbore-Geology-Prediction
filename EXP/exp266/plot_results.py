#!/usr/bin/env python3
"""exp266 の結果図。artifacts/<out>/results.json を読んで4パネル png を出す."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

import japanize_matplotlib  # noqa: F401  (py3.12 では壊れるので addfont で確実に効かせる)
_TTF = Path(japanize_matplotlib.__file__).parent / "fonts" / "ipaexg.ttf"
if _TTF.exists():
    font_manager.fontManager.addfont(str(_TTF))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(_TTF)).get_name()

HERE = Path(__file__).resolve().parent
REF = {"出荷5モデル推論\n(exp242)": 7.8770, "同レシピ再学習\n(exp244 K249)": 7.9231}
LABEL = {"well": "旧 GroupKFold\n(groups=well)", "csv": "★共有 typewell fold"}
COLOR = {"well": "#e76f51", "csv": "#2a9d8f"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="main")
    args = ap.parse_args()
    d = json.load(open(HERE / "artifacts" / args.out / "results.json"))
    arms = [a for a in ("well", "csv") if a in d]

    fig, ax = plt.subplots(2, 2, figsize=(13.5, 9))

    # (1) pooled CV
    a = ax[0, 0]
    names = list(REF) + [LABEL[k] for k in arms]
    vals = list(REF.values()) + [d[k]["pooled_rmse"] for k in arms]
    cols = ["#bbb", "#999"] + [COLOR[k] for k in arms]
    b = a.bar(names, vals, color=cols)
    a.bar_label(b, fmt="%.4f", fontsize=11)
    a.set_ylim(min(vals) - 0.35, max(vals) + 0.35)
    a.set_ylabel("773 honest OOF pooled RMSE [ft]")
    a.set_title("full249 の 773 CV — 参照(灰)は全て旧 fold 上の値", fontsize=11)
    a.tick_params(axis="x", labelsize=8.5)

    # (2) fold 別 RMSE
    a = ax[0, 1]
    w = 0.38
    for i, k in enumerate(arms):
        r = [f["rmse"] for f in d[k]["folds"]]
        x = np.arange(len(r)) + (i - (len(arms) - 1) / 2) * w
        bb = a.bar(x, r, width=w, color=COLOR[k], label=LABEL[k].replace("\n", " "))
        a.bar_label(bb, fmt="%.2f", fontsize=8)
    a.set_xticks(range(5), [f"fold{i}" for i in range(5)])
    a.set_ylabel("fold 内 pooled RMSE [ft]")
    a.set_title("fold 別 RMSE — 分割が違えば fold の中身も難易度も別物", fontsize=11)
    a.legend(fontsize=9)

    # (3) level / swing 分解
    a = ax[1, 0]
    w = 0.38
    for i, k in enumerate(arms):
        x = np.arange(2) + (i - (len(arms) - 1) / 2) * w
        bb = a.bar(x, [d[k]["level"], d[k]["swing"]], width=w, color=COLOR[k],
                   label=LABEL[k].replace("\n", " "))
        a.bar_label(bb, fmt="%.3f", fontsize=9)
    a.set_xticks(range(2), ["level(井別オフセット)", "swing(形状)"])
    a.set_ylabel("残差 RMSE [ft]")
    a.set_title("誤差分解 — 型井リークが消えると level が効く", fontsize=11)
    a.legend(fontsize=9)

    # (4) 型井リーク率
    a = ax[1, 1]
    b = a.bar([LABEL[k].replace("\n", " ") for k in arms],
              [d[k]["audit"]["leak_pct_mean"] for k in arms], color=[COLOR[k] for k in arms])
    a.bar_label(b, fmt="%.1f%%", fontsize=13)
    a.set_ylim(0, 115)
    a.set_ylabel("型井リーク率 [%]")
    a.set_title("valid 井のうち同 typewell_group が train 側にも居る割合", fontsize=11)

    fig.suptitle("exp266 — full249 LGBM をチーム共有 typewell fold で再学習した 773 honest CV",
                 fontsize=14, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    p = HERE / "exp266_refold_cv.png"
    fig.savefig(p, dpi=140)
    print("saved", p)


if __name__ == "__main__":
    main()
