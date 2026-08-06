"""exp299 — 図。
① ラダー別 CV(無情報アーム基準つき)/ ② ρ_level / ③ アーム重み / ④ 井単位 bootstrap /
⑤ standalone の level-swing / ⑥ ★入場料は winsor 由来か / ⑦ 入場料 vs アーム本数 /
⑧ modelb441⊕cb441 を1アームに合成した場合(入場料を払わない道)。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    from matplotlib import font_manager as fm
    for _p in [str(Path.home() / "Library/Fonts/ipaexg.ttf"),
               "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"]:
        if Path(_p).exists():
            fm.fontManager.addfont(_p)
            plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
            break
plt.rcParams["axes.unicode_minus"] = False

E = Path(__file__).resolve().parent
ART = E / "artifacts"
BASE = 6.0263
MDE = 0.0132
RED, BLU, GRY, ORG = "#d1495b", "#2b8cbe", "#999999", "#c98a2b"


def main() -> int:
    R = json.loads((ART / "blend299.json").read_text())
    S = json.loads((ART / "supp299.json").read_text())
    rho = pd.read_csv(ART / "rho299.csv", index_col=0)
    B, V = R["blend"], R["verdict"]
    null_cv = V["null_arm_baseline"]

    fig = plt.figure(figsize=(17.5, 14.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1], hspace=0.62, wspace=0.32)

    # ── ① ラダー別 CV ──────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, :2])
    order = ["F6(base)", "F7(+cb441)★", "F6swap(cb→mb)", "F7null_gauss", "F7null_perm"]
    cv = [B[k]["cv"] for k in order]
    col = [GRY, RED, BLU, "#cccccc", "#cccccc"]
    for i, (v, c) in enumerate(zip(cv, col)):
        ax.bar(i, v, color=c, width=0.6)
        ax.text(i, v + 0.0018, f"{v:.4f}\n({v-BASE:+.4f})", ha="center", va="bottom", fontsize=9)
    ax.axhline(BASE, color="#444", ls="--", lw=1)
    ax.axhspan(BASE - MDE, BASE + MDE, color="#444", alpha=0.10, lw=0)
    ax.axhline(null_cv, color=ORG, ls=":", lw=1.6)
    ax.text(-0.42, null_cv - 0.0016, f"無情報アーム基準 {null_cv:.4f}",
            ha="left", va="top", fontsize=9, color=ORG)
    ax.text(-0.42, BASE - MDE - 0.0012, f"base ±MDE {MDE}", fontsize=8, color="#444", va="top")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, fontsize=9)
    ax.set_ylabel("773 honest CV (pooled RMSE, ft)")
    ax.set_ylim(min(cv + [BASE]) - 0.022, max(cv + [BASE]) + 0.016)
    ax.set_title("① ラダー別 773 CV — cb441 を足しても base と区別できない(+0.0022 < MDE)",
                 fontsize=11)

    # ── ② ρ_level ──────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    peers = list(rho.columns)
    vals = rho.loc["cb441", peers].astype(float).values
    y = np.arange(len(peers))
    ax.barh(y, vals, color=[RED if v > 0.90 else "#5aa5a5" for v in vals])
    for i, v in enumerate(vals):
        ax.text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=9)
    ax.axvline(0.93, color=ORG, ls=":", lw=1.5)
    ax.text(0.925, -0.75, "損益分岐 ρ≈0.93(§4-1)", fontsize=8, color=ORG, ha="right", va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(peers, fontsize=9)
    ax.set_xlim(0, 1.15)
    ax.set_ylim(-1.2, len(peers) - 0.4)
    ax.set_xlabel("ρ_level(井単位 level 残差の相関)")
    ax.set_title("② cb441 は modelb441 と ρ=0.971\n= 損益分岐を超えている", fontsize=11)

    # ── ③ アーム重み ───────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    names = B["F7(+cb441)★"]["arms"]
    w6 = [B["F6(base)"]["weights"].get(n, 0.0) for n in names]
    w7 = [B["F7(+cb441)★"]["weights"][n] for n in names]
    x = np.arange(len(names))
    ax.bar(x - 0.2, w6, 0.4, label="F6(base)", color=GRY)
    ax.bar(x + 0.2, w7, 0.4, label="F7(+cb441)", color=RED)
    for i, v in enumerate(w7):
        ax.text(i + 0.2, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("held-fold 平均 凸重み")
    ax.set_ylim(0, max(w6 + w7) * 1.22)
    ax.legend(fontsize=8)
    ax.set_title("③ cb441 の重みは 0.025 — 主に modelb441 から取る", fontsize=11)

    # ── ④ bootstrap ────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    keys = list(R["bootstrap"])
    for i, k in enumerate(keys):
        b = R["bootstrap"][k]
        ax.plot([b["delta_p05"], b["delta_p95"]], [i, i], color="#333", lw=2)
        ax.plot(b["delta_p50"], i, "o", color=RED, ms=7)
        ax.text(b["delta_p95"] + 0.003, i, f"P={b['p_improve']:.3f}", va="center", fontsize=8)
    ax.axvline(0, color="#888", ls="--", lw=1)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([k.replace(" vs ", "\n vs ") for k in keys], fontsize=7.5)
    ax.set_xlim(-0.08, 0.105)
    ax.set_xlabel("Δ RMSE(負なら上段の勝ち)")
    ax.set_title("④ 井単位 paired bootstrap (p05/p50/p95)", fontsize=11)

    # ── ⑤ standalone の level / swing ─────────────────────────────────
    ax = fig.add_subplot(gs[1, 2])
    St = R["standalone"]
    arms = [a for a in ["modelb441", "cb441", "tabm", "sdf", "m2", "warp", "hmm"] if a in St]
    lv = [St[a]["level_resid"] for a in arms]
    sw = [St[a]["swing_resid"] for a in arms]
    x = np.arange(len(arms))
    ax.bar(x, lv, 0.55, label="level(井offset)", color="#3b7dd8")
    ax.bar(x, sw, 0.55, bottom=lv, label="swing(井内shape)", color="#f2a65a")
    for i, a in enumerate(arms):
        ax.text(i, lv[i] + sw[i] + 0.25, f"{St[a]['rmse']:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(arms, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, max(np.array(lv) + np.array(sw)) * 1.16)
    ax.set_ylabel("残差 (ft) — 数字は RMSE")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("⑤ standalone の level / swing 分解", fontsize=11)

    # ── ⑥ ★入場料は winsor 由来か ─────────────────────────────────────
    ax = fig.add_subplot(gs[2, 0])
    W = S["S2_winsor"]
    labs = ["F6", "F7", "F7null"]
    xw = np.arange(3)
    for j, (tag, c, lab) in enumerate((("winsor", RED, "winsor あり(本番)"),
                                       ("no_winsor", BLU, "winsor なし(対照)"))):
        d = [W[tag][k] - W[tag]["F6"] for k in labs]
        ax.bar(xw + (j - 0.5) * 0.38, d, 0.38, color=c, label=lab)
        for i, v in enumerate(d):
            ax.text(xw[i] + (j - 0.5) * 0.38, v + (0.0012 if v >= 0 else -0.0035),
                    f"{v:+.4f}", ha="center", fontsize=7.5)
    ax.axhline(0, color="#444", lw=1)
    ax.set_xticks(xw)
    ax.set_xticklabels(["F6\n(基準)", "F7\n(+cb441)", "F7null\n(+無情報)"], fontsize=9)
    ax.set_ylabel("F6 からの Δ CV (ft)")
    ax.set_ylim(-0.006, 0.047)
    ax.legend(fontsize=8)
    ax.set_title("⑥ ★入場料 +0.0375 は winsor 由来 —\nwinsor を切ると無情報アームの罰は 0 になる",
                 fontsize=11)

    # ── ⑦ 入場料 vs アーム本数 ────────────────────────────────────────
    ax = fig.add_subplot(gs[2, 1])
    F = S["S3_fee_vs_narms"]
    ks = [k for k in F if int(k.split("->")[0]) >= 4]
    fee = [F[k]["fee"] for k in ks]
    ax.plot(range(len(ks)), fee, "o-", color=ORG, lw=2, ms=8)
    for i, v in enumerate(fee):
        ax.text(i, v + 0.0016, f"{v:+.4f}", ha="center", fontsize=9)
    ax.axhline(0.0245, color=GRY, ls="--", lw=1.2)
    ax.text(len(ks) - 1, 0.0245 - 0.0016, "exp294 の実測 +0.0245(5→6本)",
            ha="right", va="top", fontsize=8, color="#555")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([k + "本" for k in ks], fontsize=9)
    ax.set_ylabel("無情報アーム1本の入場料 (ft)")
    ax.set_ylim(0, max(fee) * 1.25)
    ax.set_title("⑦ 入場料はアーム本数とともに増える", fontsize=11)

    # ── ⑧ 1アームに合成する道 ────────────────────────────────────────
    ax = fig.add_subplot(gs[2, 2])
    M = S["S4_merge"]
    al = [M[k]["alpha_cb"] for k in M]
    mcv = [M[k]["cv"] for k in M]
    o = np.argsort(al)
    al, mcv = np.array(al)[o], np.array(mcv)[o]
    ax.plot(al, mcv, "o-", color=BLU, lw=2, ms=7, label="modelb441⊕cb441 を1アームに合成")
    ax.axhline(BASE, color="#444", ls="--", lw=1, label=f"F6 base {BASE:.4f}")
    ax.axhspan(BASE - MDE, BASE + MDE, color="#444", alpha=0.10, lw=0)
    ax.axhline(B["F7(+cb441)★"]["cv"], color=RED, ls=":", lw=1.5,
               label=f"F7(7本目として追加) {B['F7(+cb441)★']['cv']:.4f}")
    for a, v in zip(al, mcv):
        ax.text(a, v + 0.0012, f"{v:.4f}", ha="center", fontsize=7.5)
    ax.set_xlabel("合成比 α(cb441 の取り分)")
    ax.set_ylabel("773 honest CV (ft)")
    ax.set_ylim(BASE - 0.016, max(mcv) + 0.006)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("⑧ 入場料を払わない道も駄目 —\n合成しても base を下回らない", fontsize=11)

    fig.suptitle(
        "exp299 — ModelB441 と同一特徴の CatBoost を第7アームに足す"
        f"(土台 = exp295 F6×avg2b {BASE:.4f})\n"
        f"★結論: F7 = {V['F7_cv']:.4f}(base {V['delta_vs_base']:+.4f} = MDE 未満)。"
        f"ρ_level(cb441, modelb441) = {vals[list(peers).index('modelb441')]:.3f} が損益分岐 0.93 を超えており、"
        "同一特徴の学習器差では脱相関が足りない",
        fontsize=13, y=0.977)
    out = E / "exp299_summary.png"
    fig.savefig(out, dpi=118, bbox_inches="tight")
    print(f"[ok] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
