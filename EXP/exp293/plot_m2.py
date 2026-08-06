#!/usr/bin/env python3
"""exp293 — M2 アームのラダーと ρ_level を作図する."""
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
ORDER = ["V5", "M6", "M6a", "M5t", "M5b"]
LABEL = {"V5": "V5\n5arm(base)", "M6": "M6\n+M2 ★主処置", "M6a": "M6a\n+M2(ModelB411)",
         "M5t": "M5t\nTabM抜き+M2", "M5b": "M5b\nModelB抜き+M2"}
COL = {"modelb": "#c53030", "modelb411": "#c53030", "warp": "#dd6b20", "hmm": "#d69e2e",
       "sdf": "#38a169", "tabm": "#2b6cb0", "m2": "#805ad5"}


def main() -> int:
    d = json.loads((ART / "blend_m2.json").read_text())
    L, S, R, C = d["ladder"], d["standalone"], d["rho_level"], d["checks"]
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # 1) ラダー
    cvs = [L[k]["cv"] for k in ORDER]
    cols = ["#a0aec0" if k == "V5" else ("#805ad5" if k == "M6" else "#718096") for k in ORDER]
    ax[0].bar(range(len(ORDER)), cvs, color=cols)
    for i, k in enumerate(ORDER):
        ax[0].text(i, cvs[i] + 0.006, f"{cvs[i]:.4f}\nΔ{L[k]['delta_base']:+.4f}",
                   ha="center", fontsize=8)
    ax[0].axhline(L["V5"]["cv"], color="k", lw=.9, ls="--", label=f"base {L['V5']['cv']:.4f}")
    ax[0].set_xticks(range(len(ORDER)))
    ax[0].set_xticklabels([LABEL[k] for k in ORDER], fontsize=8)
    ax[0].set_ylim(min(cvs) - 0.05, max(cvs) + 0.05)
    ax[0].set_ylabel("773井 honest CV (ft)")
    ax[0].set_title("ラダー — M2 を線形アームに置くと −0.214")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3, axis="y")

    # 2) 重み(積み上げ)
    bottom = np.zeros(len(ORDER))
    seen = set()
    for arm in ["modelb", "modelb411", "warp", "hmm", "sdf", "tabm", "m2"]:
        v = np.array([L[k]["weights"].get(arm, 0.0) for k in ORDER])
        if v.sum() == 0:
            continue
        lab = ("modelb" if arm.startswith("modelb") else arm)
        ax[1].bar(range(len(ORDER)), v, bottom=bottom, color=COL[arm],
                  label=lab if lab not in seen else None, edgecolor="white", lw=.6)
        for i in range(len(ORDER)):
            if v[i] > 0.04:
                ax[1].text(i, bottom[i] + v[i] / 2, f"{v[i]:.2f}", ha="center", va="center",
                           fontsize=7, color="white")
        bottom += v
        seen.add(lab)
    ax[1].set_xticks(range(len(ORDER)))
    ax[1].set_xticklabels([LABEL[k] for k in ORDER], fontsize=8)
    ax[1].set_ylabel("凸重み(held-fold 平均)")
    ax[1].set_title("重み — M2 が .238 を取り TabM/ModelB から奪う")
    ax[1].legend(fontsize=7, ncol=2)
    ax[1].grid(alpha=.3, axis="y")

    # 3) ρ_level と standalone
    ks = ["hmm", "sdf", "modelb", "warp", "tabm"]
    rr = [R[k] for k in ks]
    b = ax[2].barh(range(len(ks)), rr, color=[COL[k] for k in ks])
    for i, k in enumerate(ks):
        ax[2].text(rr[i] + 0.01, i, f"{rr[i]:.3f}  (単体 {S[k]:.2f})", va="center", fontsize=8)
    ax[2].set_yticks(range(len(ks)))
    ax[2].set_yticklabels(ks)
    ax[2].set_xlim(0, 0.72)
    ax[2].set_xlabel("ρ_level(M2 vs そのアーム)")
    ax[2].set_title(f"M2 は既存アームと強く脱相関\n(事前予測 0.70-0.85 → 実測 0.17-0.49)")
    ax[2].grid(alpha=.3, axis="x")

    bo = C["boot_M6_vs_V5"]
    fig.suptitle(f"exp293 — M2 を最終層の線形アームに追加: CV {L['V5']['cv']:.4f} → "
                 f"{L['M6']['cv']:.4f}(Δ{L['M6']['delta_base']:+.4f}、井bootstrap P(改善)="
                 f"{bo['p_improve']:.3f})  ★M2 単体は {S['m2']:.4f}", fontsize=12)
    fig.tight_layout()
    out = E / "exp293_m2_arm.png"
    fig.savefig(out, dpi=130)
    print(f"[plot] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
