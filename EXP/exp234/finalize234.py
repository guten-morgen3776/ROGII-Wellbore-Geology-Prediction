"""exp234 finalize: 最終候補(A / B / A+B)の est public LB・bootstrap・重みベクトルを一括で出す。

blend234.py の④で判明した最重要事実:
  - **full 再最適は anti-transfer**(OOS 7.6794 > safe 固定 7.5025) = [[exp222]]/[[exp226]] の教訓の再現
  - **制約付き α(1DOF)は転移する**(OOS 7.3421〜7.3755 = safe 固定より −0.13〜−0.16)
  - **CB 差し替え(重み据置)も当然転移する**(重みを一切触らないので)
→ 採用形は「制約付き α + 重み据置 CB」のみ。full 再最適は不採用。

  EXP/exp008/.venv/bin/python EXP/exp234/finalize234.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blend234 as B  # noqa: E402

CBS = {
    "exp218(現行)":      None,
    "m23add(★最良CB)":  os.path.join(HERE, "oof_cb__aug_top50_m23add.npz"),
    "m2add":            os.path.join(HERE, "oof_cb__aug_top50_m2add.npz"),
}
ALPHA_FINE = np.round(np.arange(0.0, 0.4001, 0.02), 2)


def main():
    C0 = B.setup(geo_key="m3_d", cb_path=None)
    base = {nm: B.sse_w(C0, B.w7(wd, 0.0)) for nm, wd in B.W226.items()}
    n = C0["n"]

    rows = []
    print(f"{'候補':46s} {'CV+proj':>8s} {'Δ226':>7s} {'est LB':>7s} {'boot Δ(raw)':>12s} {'P(改善)':>7s}")
    print("-" * 100)
    for cbname, cbpath in CBS.items():
        for gk in [None, "m3_d", "m2_d"]:
            C = B.setup(geo_key=gk or "m3_d", cb_path=cbpath)
            for nm, wd in B.W226.items():
                if gk is None:
                    a, w = 0.0, B.w7(wd, 0.0)
                    cp = B.cvproj(C, w)
                else:
                    best = (0.0, 1e9, None)
                    for aa in ALPHA_FINE:
                        ww = B.w7({k: (1 - aa) * v for k, v in wd.items()}, geo=aa)
                        c = B.cvproj(C, ww)
                        if c < best[1]:
                            best = (float(aa), c, ww)
                    a, cp, w = best
                lb = B.est_lb(C, w)
                m, lo, hi, p = B.boot_pair(base[nm], B.sse_w(C, w), n)
                tag = f"CB={cbname}" + (f" + geo({gk[:2]}) α={a:.2f}" if gk else "")
                label = f"{tag:34s} {nm:9s}"
                print(f"{label:46s} {cp:8.4f} {cp-B.CV226_PROJ[nm]:+7.4f} {lb:7.4f} "
                      f"{m:+7.4f}[{lo:+.3f},{hi:+.3f}] {p:7.3f}")
                rows.append(dict(cb=cbname, geo=gk or "-", variant=nm, alpha=a,
                                 cv_proj=cp, d_vs_exp226=cp - B.CV226_PROJ[nm], est_lb=lb,
                                 boot_delta=m, boot_lo=lo, boot_hi=hi, p_improve=p,
                                 **{f"w_{x}": w[B.IDX[x]] for x in B.ARM7}))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "exp234_final_candidates.csv"), index=False)
    print(f"\n[save] exp234_final_candidates.csv ({len(df)} rows)")

    print("\n=== 推奨(honest CV = private 期待 で選ぶ) ===")
    bestcv = df.sort_values("cv_proj").head(3)
    print(bestcv[["cb", "geo", "variant", "alpha", "cv_proj", "est_lb", "p_improve"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== 推奨(est public LB で選ぶ = public 狙い) ===")
    bestlb = df.sort_values("est_lb").head(3)
    print(bestlb[["cb", "geo", "variant", "alpha", "cv_proj", "est_lb", "p_improve"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    _plot(df)


def _plot(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa: F401
    except Exception:
        matplotlib.rcParams["font.family"] = "Hiragino Sans"
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(1, 2, figsize=(15.5, 6))
    mk = {"-": "o", "m3_d": "s", "m2_d": "^"}
    cl = {"exp218(現行)": "#999", "m23add(★最良CB)": "tab:red", "m2add": "tab:blue"}
    for _, r in df.iterrows():
        ax[0].scatter(r.cv_proj, r.est_lb, marker=mk[r.geo], color=cl[r.cb], s=70,
                      edgecolor="k", linewidth=0.4, alpha=0.85)
    b = df[(df.cb == "exp218(現行)") & (df.geo == "-")]
    for _, r in b.iterrows():
        ax[0].annotate(f"exp226 {r.variant}", (r.cv_proj, r.est_lb), fontsize=8,
                       xytext=(4, 4), textcoords="offset points")
    ax[0].axvline(7.4179, color="k", ls=":", lw=1)
    ax[0].axhline(6.897, color="k", ls=":", lw=1)
    ax[0].set_xlabel("honest CV +proj (ft) = private 期待  ←良い")
    ax[0].set_ylabel("推定 public LB (ft)  ←良い")
    ax[0].set_title("2軸: CV(private) を下げると public 推定は上がる\n"
                    "(丸=geo arm 無し / 四角=M3 arm / 三角=M2 arm、色=CB)")
    ax[0].grid(alpha=0.3)
    from matplotlib.lines import Line2D
    ax[0].legend(handles=[Line2D([0], [0], marker=m, color="w", markerfacecolor="#666",
                                 markersize=9, label=lab)
                          for m, lab in [("o", "geo arm なし(A のみ)"), ("s", "+M3 arm"), ("^", "+M2 arm")]]
                 + [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=9, label=k)
                    for k, c in cl.items()], fontsize=7, loc="lower left")

    piv = df[df.variant == "balanced"].copy()
    piv["label"] = piv.cb + " / geo=" + piv.geo
    piv = piv.sort_values("cv_proj", ascending=False)
    y = np.arange(len(piv))
    ax[1].barh(y - 0.2, piv.cv_proj, 0.4, color="tab:red", label="honest CV +proj (private 期待)")
    ax[1].barh(y + 0.2, piv.est_lb, 0.4, color="tab:blue", label="推定 public LB")
    ax[1].set_yticks(y); ax[1].set_yticklabels(piv.label, fontsize=8)
    ax[1].axvline(7.4179, color="tab:red", ls="--", lw=1)
    ax[1].axvline(6.897, color="tab:blue", ls="--", lw=1)
    ax[1].set_xlim(6.7, 7.55)
    ax[1].set_xlabel("RMSE (ft)")
    ax[1].set_title("balanced 系列(点線 = exp226 実測 CV 7.418 / LB 6.897)")
    ax[1].legend(fontsize=8)

    fig.suptitle("exp234 — exp233 幾何アームの組み込み: A(CB 特徴併用) vs B(独立アーム) vs A+B", fontsize=13)
    fig.tight_layout()
    p = os.path.join(HERE, "exp234_final.png")
    fig.savefig(p, dpi=120)
    print(f"[plot] {p}")


if __name__ == "__main__":
    main()
