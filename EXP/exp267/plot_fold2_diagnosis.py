#!/usr/bin/env python3
"""fold2 の「崩壊」が学習事故だったことを示す診断図.

本走(tag=csv, seed2049)は EMA val 基準の早期停止で ep52 打切り → bestRAW 19.3656。
100ep 完走の 3 seed は 14.39〜15.84 に収まる = 19.37 は分布外の事故。
"""
from __future__ import annotations

import json
import re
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
ART = HERE / "artifacts"
FLAT2 = 20.0752


def curve_from_log(path: Path, marker: str | None):
    """ログから fold2 の (ep, val_raw, val_ema) を拾う。marker 以降のブロックだけ読む。"""
    txt = path.read_text().split("\n")
    if marker:
        idx = [i for i, l in enumerate(txt) if marker in l]
        if not idx:
            return [], [], []
        txt = txt[idx[0]:]
        end = [i for i, l in enumerate(txt) if l.startswith("[EMA fold2]")]
        txt = txt[: (end[0] + 1 if end else len(txt))]
    ep, raw, ema = [], [], []
    for l in txt:
        m = re.search(r"fold2 ep(\d+) loss=\S+ val_ema=(\S+) val_raw=(\S+)", l)
        if m:
            ep.append(int(m.group(1))); ema.append(float(m.group(2))); raw.append(float(m.group(3)))
    return ep, raw, ema


def main():
    runs = [
        ("本走 seed2049(早期停止 ep52)", ART / "train_csv.log", None, "#e63946", "-"),
        ("seed3049 100ep", ART / "fold2_probe.log", "seed_root=1049", "#2a9d8f", "-"),
        ("seed5049 100ep", ART / "fold2_probe.log", "seed_root=3049", "#457b9d", "-"),
        ("seed6049 100ep", ART / "fold2_probe.log", "seed_root=4049", "#8e7dbe", "-"),
    ]
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))

    a = ax[0]
    for lab, p, mk, c, ls in runs:
        if not p.exists():
            continue
        ep, raw, _ = curve_from_log(p, mk)
        if ep:
            a.plot(ep, raw, ls, color=c, lw=1.4, label=f"{lab}  最良{min(raw):.2f}")
    a.axhline(FLAT2, color="k", ls=":", lw=1.2, label=f"persistence 床 {FLAT2:.2f}")
    a.axvline(52, color="#e63946", ls="--", lw=1.0, alpha=0.6)
    a.text(53, 24.5, "本走はここで停止", color="#e63946", fontsize=8.5)
    a.set_xlabel("epoch"); a.set_ylabel("fold2 val_raw RMSE [ft]")
    a.set_title("fold2 の val 曲線 — 本走だけ ep52 で打ち切られた", fontsize=11)
    a.legend(fontsize=8); a.set_ylim(12, 26)

    a = ax[1]
    names = ["seed2049\n(本走/ep52停止)", "seed3049", "seed5049", "seed6049"]
    vals = [19.3656, 14.9626, 15.8445, 14.3907]
    cols = ["#e63946", "#2a9d8f", "#2a9d8f", "#2a9d8f"]
    b = a.bar(names, vals, color=cols)
    a.bar_label(b, fmt="%.2f", fontsize=11)
    ok = vals[1:]
    a.axhline(np.mean(ok), color="#2a9d8f", ls="--", lw=1.2)
    a.fill_between([-0.5, 3.5], np.mean(ok) - np.std(ok, ddof=1), np.mean(ok) + np.std(ok, ddof=1),
                   color="#2a9d8f", alpha=0.15)
    a.text(3.45, np.mean(ok) + 0.1, f"100ep完走の平均 {np.mean(ok):.2f}±{np.std(ok, ddof=1):.2f}",
           ha="right", fontsize=8.5, color="#1d6f66")
    a.axhline(FLAT2, color="k", ls=":", lw=1.2)
    a.text(-0.45, FLAT2 + 0.15, f"persistence 床 {FLAT2:.2f}", fontsize=8.5)
    z = (19.3656 - np.mean(ok)) / np.std(ok, ddof=1)
    a.set_ylim(12, 21.5); a.set_ylabel("fold2 bestRAW [ft]")
    a.set_title(f"seed 分散 — 本走は平均から +{z:.1f} sd の外れ値", fontsize=11)
    a.tick_params(axis="x", labelsize=8)

    a = ax[2]
    lab = ["seed の寄与\n(ep52まででの比較)", "エポック数の寄与\n(ep52→ep63)"]
    # 本走 19.3656(ep33 best, ep52停止) vs probe seed3049 の ep<=52 best 16.7068 → seed
    # probe seed3049: ep<=52 で 16.7068 → 100ep 完走で 14.9626 → epochs
    v = [19.3656 - 16.7068, 16.7068 - 14.9626]
    b = a.bar(lab, v, color=["#f4a261", "#9c6644"])
    a.bar_label(b, fmt="%.2f ft", fontsize=12)
    a.set_ylabel("bestRAW の悪化寄与 [ft]")
    a.set_title(f"19.37 → 14.96 の内訳(計 {sum(v):.2f}ft)", fontsize=11)
    a.tick_params(axis="x", labelsize=9)

    fig.suptitle("exp267 fold2 — 「WARP の構造的崩壊」ではなく EMA基準の早期停止 × 悪い seed の複合事故",
                 fontsize=13.5, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = HERE / "exp267_fold2_diagnosis.png"
    fig.savefig(p, dpi=140)
    print("saved", p)


if __name__ == "__main__":
    main()
