"""exp295 — 図。(1) n版平均の理論曲線 vs 実測 / (2) V5・F6 のブレンド Δ / (3) ρ_level 行列。"""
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
EXPECT = {"V5": 6.3134, "F6": 6.0744}


def main() -> int:
    R = json.loads((ART / "blend295.json").read_text())
    th = R["theory"]
    rho_df = pd.read_csv(ART / "rho.csv", index_col=0)

    fig = plt.figure(figsize=(17.5, 10.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.08], hspace=0.42, wspace=0.30)

    # ── (1) 理論曲線 vs 実測 ──────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    s, r12 = th["sigma_mean"], th["rho"]["v31-v351"]
    rr = np.linspace(0.60, 0.95, 200)
    curve3 = s * np.sqrt((3 + 2 * (r12 + 2 * rr)) / 9)
    lvl2 = s * np.sqrt((1 + r12) / 2)
    ax.plot(rr, curve3, color="#1971c2", lw=2, label="3版平均の理論値 σ√((3+2Σρ)/9)")
    ax.axhline(lvl2, color="#e03131", ls="--", lw=1.6,
               label=f"2版平均の実測 {th['actual_avg2']:.4f}")
    ax.axvline(th["breakeven_rho_new"], color="#868e96", ls=":", lw=1.4,
               label=f"損益分岐 ρ_new={th['breakeven_rho_new']:.3f}")
    ax.plot([th["rho_new_mean"]], [th["actual_avg3"]], "*", ms=18, color="#f08c00", zorder=5,
            label=f"実測 avg3 = {th['actual_avg3']:.4f}\n(ρ_new={th['rho_new_mean']:.3f})")
    ax.set_xlabel("ρ_new = mean( ρ(v3.7,v3.1), ρ(v3.7,v3.51) )")
    ax.set_ylabel("SDF アーム standalone 773 CV (ft)")
    ax.set_title("① 3版平均は理論どおりか\n(★ρ_new が分岐点より右なら 3版化は無意味)", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)

    # ── (2) SDF 候補の standalone ────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    st = R["standalone"]
    keys = ["v351単独", "v37単独", "avg2c(v31+v37)", "avg2b(v351+v37)", "avg2(現行base)", "avg3★"]
    keys = [k for k in keys if k in st]
    vals = [st[k] for k in keys]
    cols = ["#adb5bd"] * len(keys)
    for i, k in enumerate(keys):
        if k == "avg3★":
            cols[i] = "#f08c00"
        elif k == "avg2(現行base)":
            cols[i] = "#e03131"
    ax.bar(range(len(keys)), vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.4f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(keys)), keys, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(min(vals) - 0.25, max(vals) + 0.18)
    ax.set_ylabel("standalone 773 CV (ft)")
    ax.set_title("② SDF アーム単体", fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    # ── (3) ρ_level 行列 ─────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    peers = [c for c in rho_df.columns if c != "standalone"]
    idx = [k for k in keys if k in rho_df.index]
    M = rho_df.loc[idx, peers].values
    im = ax.imshow(M, vmin=0.2, vmax=0.8, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(len(peers)), peers, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(idx)), idx, fontsize=8.5)
    for i in range(len(idx)):
        for j in range(len(peers)):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7.5)
    ax.set_title("③ ρ_level(SDF 候補 × 既存アーム)\n低いほど blend 価値大", fontsize=11)
    plt.colorbar(im, ax=ax, fraction=0.046)

    # ── (4)(5) V5 / F6 ブレンド ──────────────────────────────────────────
    for gi, lad in enumerate(("V5", "F6")):
        ax = fig.add_subplot(gs[1, gi])
        B = R["blend"][lad]
        ks = [k for k in keys if k in B]
        cv = [B[k]["cv"] for k in ks]
        cols = ["#f08c00" if k == "avg3★" else ("#e03131" if k == "avg2(現行base)" else "#4c6ef5")
                for k in ks]
        ax.bar(range(len(ks)), cv, color=cols)
        base = EXPECT[lad]
        ax.axhline(base, color="#e03131", ls="--", lw=1.4, label=f"base(avg2) {base:.4f}")
        for i, k in enumerate(ks):
            bp = R["bootstrap"][lad].get(k)
            tag = f"{cv[i]:.4f}\nΔ{cv[i]-base:+.4f}"
            if bp:
                tag += f"\nP={bp['p_improve']:.2f}"
            ax.text(i, cv[i] + 0.004, tag, ha="center", fontsize=7.6)
        ax.set_xticks(range(len(ks)), ks, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylim(min(cv) - 0.045, max(cv) + 0.06)
        ax.set_ylabel("773 honest CV (ft)")
        ttl = ("④ exp292 V5(5アーム, public LB 5.789)" if lad == "V5"
               else "⑤ exp293 F6(6アーム, 過去最良 CV)")
        ax.set_title(f"{ttl}\nSDF アームだけ差し替え", fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    # ── (6) 重みの内訳 ───────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 2])
    lad = "V5"
    names = list(R["blend"][lad]["avg2(現行base)"]["weights"].keys())
    ks = [k for k in ("avg2(現行base)", "avg3★") if k in R["blend"][lad]]
    x = np.arange(len(names))
    for i, k in enumerate(ks):
        w = [R["blend"][lad][k]["weights"][n] for n in names]
        ax.bar(x + (i - 0.5) * 0.38, w, 0.38, label=k,
               color="#e03131" if i == 0 else "#f08c00")
        for xx, ww in zip(x + (i - 0.5) * 0.38, w):
            ax.text(xx, ww + 0.006, f"{ww:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, names, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("held-fold 平均の凸重み")
    ax.set_title("⑥ V5 の重み(base vs avg3)", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("exp295 — CNN-SDF に v3.7(3本目の draw)を足したときの 773 CV",
                 fontsize=14, fontweight="bold")
    fig.savefig(E / "exp295_summary.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {E/'exp295_summary.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
