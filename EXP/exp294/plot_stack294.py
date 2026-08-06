#!/usr/bin/env python3
"""exp294 STEP7 — 作図.

① F-A ラダー(C / N2)と base・無情報アーム基準
② スタッカ単体 × ρ_level
③ ★重み fit 行での列バイアス(C / N=井剰余 / N2=geo)
④ level / swing 分解
"""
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
BASE = 6.3134
NULL_ARM = 6.3379          # nullctl294.json: 無情報な6本目を足したときの CV
ORDER = ["R_x0", "R_x1", "R_x3", "G_x0", "G_x2", "G_x3", "Gr_x0", "Gr_x3", "L_x3"]
FAM = {"R": "#2b6cb0", "G": "#38a169", "Gr": "#805ad5", "L": "#dd6b20"}


def fam(cid):
    return FAM["Gr" if cid.startswith("Gr") else cid.split("_")[0]]


def pick(L, cid, mode):
    for s in ("smean", "s42", "s0"):
        k = f"FA|{cid}|{mode}|{s}"
        if k in L:
            return k
    return None


def main() -> int:
    d = json.loads((ART / "blend294.json").read_text())
    d2 = json.loads((ART / "blend294_n2.json").read_text())
    diag = json.loads((ART / "infold_diag.json").read_text())
    L, L2, S = d["ladder"], d2["ladder"], d["stack_standalone"]

    fig, ax = plt.subplots(2, 2, figsize=(17.0, 10.5))

    # ---- ① ラダー
    a = ax[0, 0]
    x = np.arange(len(ORDER))
    cv_c = [L[pick(L, c, "C")]["cv"] if pick(L, c, "C") else np.nan for c in ORDER]
    cv_n2 = [L2[pick(L2, c, "N2")]["cv"] if pick(L2, c, "N2") else np.nan for c in ORDER]
    a.bar(x - 0.2, cv_c, 0.38, color=[fam(c) for c in ORDER], alpha=0.45, label="C(素朴 5fold OOF)")
    a.bar(x + 0.2, cv_n2, 0.38, color=[fam(c) for c in ORDER], label="N2(nested, 内側=geo fold)")
    a.axhline(BASE, ls="--", lw=1.2, color="#1a202c")
    a.axhline(NULL_ARM, ls="-.", lw=1.2, color="#718096")
    a.text(len(ORDER) - 0.4, BASE - 0.001, "base 6.3134", ha="right", va="top", fontsize=8)
    a.text(len(ORDER) - 0.4, NULL_ARM + 0.001, "無情報な6本目を足した基準 6.3379", ha="right",
           va="bottom", fontsize=8, color="#4a5568")
    for i, v in enumerate(cv_n2):
        if not np.isnan(v):
            a.text(i + 0.2, v + 0.0015, f"{v-BASE:+.4f}", ha="center", va="bottom", fontsize=7)
    a.set_xticks(x)
    a.set_xticklabels(ORDER, fontsize=9)
    a.set_ylim(6.295, 6.345)
    a.set_ylabel("773 honest CV (ft)")
    a.legend(fontsize=8, loc="upper left")
    a.set_title("① F-A(5アーム + スタッカ1本)— 採用閾値 Δ−0.03(=6.2834)は\n9構成すべて圏外。目盛は base ±0.03 に拡大してある")

    # ---- ② 単体 × ρ_level
    a = ax[0, 1]
    for c in ORDER:
        for s in ("smean", "s42", "s0"):
            key = f"{c}|N|{s}"
            if key in S:
                a.scatter(S[key]["rho_level_vs_base"], S[key]["standalone"], s=80, color=fam(c),
                          zorder=3)
                a.annotate(c, (S[key]["rho_level_vs_base"], S[key]["standalone"]),
                           textcoords="offset points", xytext=(7, 3), fontsize=8.5)
                break
    a.axhline(BASE, ls="--", lw=1.2, color="#1a202c")
    a.text(0.915, BASE - 0.005, "base 6.3134", fontsize=8, va="top")
    a.set_xlabel("ρ_level(スタッカ vs base ブレンド)")
    a.set_ylabel("スタッカ単体 RMSE (ft)")
    a.set_title("② 全スタッカが base より弱く(上)、しかも似ている(右)\n"
                "= 脱相関でも精度でも入る隙がない")

    # ---- ③ 重み fit 行での列バイアス
    a = ax[1, 0]
    ks = [c for c in ORDER if c in diag]
    x = np.arange(len(ks))
    for i, (lab, key, col) in enumerate([("C(素朴)", "bias_C", "#a0aec0"),
                                         ("N(内側=井剰余)", "bias_N", "#c53030"),
                                         ("N2(内側=geo fold)", "bias_N2", "#2b6cb0")]):
        a.bar(x + (i - 1) * 0.27, [diag[c][key] for c in ks], 0.26, color=col, label=lab)
    a.axhline(0, color="#1a202c", lw=1)
    a.set_xticks(x)
    a.set_xticklabels(ks, fontsize=8.5)
    a.set_ylabel("重み fit 行 RMSE − held fold RMSE (ft)")
    a.legend(fontsize=8)
    a.set_title("③ ★線形層が見るスタッカ列のバイアス(負=実力より良く見える)\n"
                "平均|bias| C=0.0014 / N=0.1257 / N2=0.0422")

    # ---- ④ level / swing
    a = ax[1, 1]
    items = [("base", d["ladder"]["V5_base"]), ("F-A best\n(L_x3)", L2[pick(L2, "L_x3", "N2")]),
             ("F-A\nGr_x3", L2[pick(L2, "Gr_x3", "N2")]), ("F-A\nG_x3", L2[pick(L2, "G_x3", "N2")]),
             ("F-B\n[base,L_x3]", d2["ladder"]["FB|L_x3|N2|s42"])]
    x = np.arange(len(items))
    lev = [v["level_mse"] for _, v in items]
    swi = [v["swing_mse"] for _, v in items]
    a.bar(x, lev, color="#c53030", label="level(井別オフセット)MSE")
    a.bar(x, swi, bottom=lev, color="#2b6cb0", label="swing MSE")
    for i, (nm, v) in enumerate(items):
        a.text(i, lev[i] + swi[i] + 0.12, f"{v['cv']:.4f}", ha="center", fontsize=8.5)
        a.text(i, lev[i] / 2, f"{lev[i]:.2f}", ha="center", va="center", fontsize=8, color="w")
    a.set_xticks(x)
    a.set_xticklabels([nm for nm, _ in items], fontsize=8.5)
    a.set_ylim(0, 44)
    a.set_ylabel("MSE (ft²)")
    a.legend(fontsize=8, loc="lower right")
    a.set_title("④ level / swing 分解 — 最良(MoE)の Δ は level 側\n(21.307→21.164)。swing は 18.5525→18.5534 で不動")

    fig.suptitle("exp294 — 最終段スタッキング(L2)を線形層に戻す(773 honest CV, geo_kmeans 5fold)",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    p = E / "exp294_stack.png"
    fig.savefig(p, dpi=130)
    print(f"[ok] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
