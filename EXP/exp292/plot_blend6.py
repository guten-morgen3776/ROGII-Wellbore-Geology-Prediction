#!/usr/bin/env python3
"""exp292 STEP4 — 6アームブレンドのラダーを作図する."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401,E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

E = Path(__file__).resolve().parent
ART = E / "artifacts"
ORDER = ["V0", "A1", "A2", "B1", "B1m", "C1a", "C1", "C2"]
LABEL = {"V0": "V0\n4arm(base)", "A1": "A1\n+Ridge421", "A2": "A2\n+Ridge407",
         "B1": "B1\n+TabM(s42)", "B1m": "B1m\n+TabM(seed平均)",
         "C1a": "C1a\n+TabM(s42)+Ridge", "C1": "C1\n+TabM(平均)+Ridge",
         "C2": "C2\n+TabM(平均)+R407"}
ARMCOL = {"modelb": "#c53030", "warp": "#dd6b20", "hmm": "#d69e2e",
          "sdf": "#38a169", "tabm_s42": "#2b6cb0", "tabm_mean": "#2b6cb0",
          "ridge421": "#805ad5", "ridge407": "#805ad5"}


def main() -> int:
    d = json.loads((ART / "blend6.json").read_text())
    L, S, C = d["ladder"], d["standalone"], d["checks"]

    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))

    # 1) ラダー CV
    cvs = [L[k]["cv"] for k in ORDER]
    cols = ["#a0aec0" if k == "V0" else ("#2b6cb0" if "B" in k else
            ("#805ad5" if k.startswith("A") else "#38a169")) for k in ORDER]
    b = ax[0].bar(range(len(ORDER)), cvs, color=cols)
    for i, k in enumerate(ORDER):
        ax[0].text(i, cvs[i] + 0.004, f"{cvs[i]:.4f}\nΔ{L[k]['delta_base']:+.4f}",
                   ha="center", fontsize=8)
    ax[0].axhline(L["V0"]["cv"], color="k", lw=.9, ls="--", label=f"base {L['V0']['cv']:.4f}")
    ax[0].set_xticks(range(len(ORDER)))
    ax[0].set_xticklabels([LABEL[k] for k in ORDER], fontsize=8)
    ax[0].set_ylim(min(cvs) - 0.03, max(cvs) + 0.035)
    ax[0].set_ylabel("773井 honest CV (ft)")
    ax[0].set_title("ラダー — TabM が全て。Ridge は寄与ゼロ")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3, axis="y")

    # 2) 重み(積み上げ)
    bottom = np.zeros(len(ORDER))
    seen = set()
    for arm in ["modelb", "warp", "hmm", "sdf", "tabm_s42", "tabm_mean", "ridge421", "ridge407"]:
        v = np.array([L[k]["weights"].get(arm, 0.0) for k in ORDER])
        if v.sum() == 0:
            continue
        lab = arm if arm not in seen else None
        ax[1].bar(range(len(ORDER)), v, bottom=bottom, color=ARMCOL[arm], label=lab,
                  edgecolor="white", lw=.6)
        for i in range(len(ORDER)):
            if v[i] > 0.04:
                ax[1].text(i, bottom[i] + v[i] / 2, f"{v[i]:.2f}", ha="center",
                           va="center", fontsize=7, color="white")
        bottom += v
        seen.add(arm)
    ax[1].set_xticks(range(len(ORDER)))
    ax[1].set_xticklabels([LABEL[k] for k in ORDER], fontsize=8)
    ax[1].set_ylabel("凸重み(held-fold 平均)")
    ax[1].set_title("重み — TabM が .42、Ridge は .003 に潰れる")
    ax[1].legend(fontsize=7, ncol=2)
    ax[1].grid(alpha=.3, axis="y")

    # 3) 井単位 paired bootstrap
    keys = ["C1_vs_V0", "B1m_vs_V0", "A1_vs_V0", "C1_vs_B1m"]
    for i, k in enumerate(keys):
        bo = C[f"boot_{k}"]
        ax[2].plot([bo["delta_p05"], bo["delta_p95"]], [i, i], lw=3, color="#2b6cb0")
        ax[2].plot(bo["delta_p50"], i, "o", color="#c53030", zorder=3)
        ax[2].text(bo["delta_p95"] + 0.006, i, f"P(改善)={bo['p_improve']:.3f}", va="center", fontsize=8)
    ax[2].axvline(0, color="k", lw=1)
    ax[2].set_yticks(range(len(keys)))
    ax[2].set_yticklabels(keys, fontsize=9)
    ax[2].set_xlabel("Δ RMSE (ft, 負が改善)")
    ax[2].set_title("井単位 paired bootstrap 2000回(5-95%)")
    ax[2].grid(alpha=.3, axis="x")
    ax[2].set_xlim(-0.30, 0.10)

    fig.suptitle(f"exp292 STEP4 — 421列 TabM を第5アームに置く(standalone: TabM {S['tabm_s42']:.4f} / "
                 f"ModelB {S['modelb']:.4f} / Ridge {S['ridge421']:.4f})", fontsize=13)
    fig.tight_layout()
    out = E / "exp292_blend6.png"
    fig.savefig(out, dpi=130)
    print(f"[plot] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
