"""
exp054 — ML で PF 信頼度を束ねる試みの可視化(3図)。
  fig1  予測力: 各予測器の AUC(pf_better)/Spearman(pred,gain) — HGB束ねで*予測*は改善
  fig2  realizable はしご: pooled RMSE — ML soft blend は一定global-wと同じ・oracleに遠い
  fig3  OOF予測 vs 実gain散布 — 弱く拡散した信号(ρ~0.2)=井別の振り分けを鋭くできない
使い方: EXP/exp008/.venv/bin/python EXP/exp054/figures.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))


def fig1_predictive():
    m = pd.read_csv(os.path.join(HERE, "metrics_ml.csv"))
    m = m[m["predictor"] != "静的単体 z_range_eval"]
    order = ["HGB FULL", "線形プローブ FULL", "seed_std単体HGB", "HGB STATIC(PF不要)"]
    m = m.set_index("predictor").reindex([o for o in order if o in m["predictor"].values or o in m.index]).dropna(how="all").reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(len(m))
    ax[0].bar(x, m["auc"], color="#3182bd", alpha=0.85)
    ax[0].axhline(0.5, color="k", ls=":", lw=0.8)
    ax[0].set_xticks(x); ax[0].set_xticklabels(m["predictor"], fontsize=8, rotation=15)
    ax[0].set_ylabel("AUC(pf_better)"); ax[0].set_ylim(0.45, 0.7)
    ax[0].set_title("PFが勝つ井の識別 AUC\nHGB束ね(FULL)が単体/線形を上回る=予測は改善")
    ax[1].bar(x, m["rho"], color="#756bb1", alpha=0.85)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xticks(x); ax[1].set_xticklabels(m["predictor"], fontsize=8, rotation=15)
    ax[1].set_ylabel("Spearman ρ(pred, gain)")
    ax[1].set_title("gain予測の順位相関\nHGB FULL ρ~0.20(弱いが最良)")
    fig.suptitle("fig1 予測力: ML(HGB)で leak-free特徴を束ねると *PF信頼度の予測* は確かに改善(AUC0.52→0.62)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig1_predictive.png"), dpi=110); plt.close(fig)
    print("fig1 ok")


def fig2_realizable():
    s = pd.read_csv(os.path.join(HERE, "metrics_softblend.csv")).set_index("policy")["rmse"]
    labels = ["fixed PF\n(w=1)", "最良global-w\n(一定0.79)", "ML FULL\nsoft(realizable)",
              "ML STATIC\nsoft(realizable)", "ORACLE\nhard gate", "ORACLE\nper-well soft"]
    keys = ["fixed_PF", "global_w", "ML_full_soft_realizable", "ML_static_soft_realizable",
            "oracle_hard", "oracle_soft"]
    vals = [s[k] for k in keys]
    colors = ["#999", "#fb9a3c", "#de2d26", "#de2d26", "#9ecae1", "#31a354"]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    b = ax.bar(range(len(vals)), vals, color=colors, alpha=0.9)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.05, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("pooled RMSE [ft] (低いほど良)"); ax.set_ylim(7.5, 11.5)
    ax.axhline(s["global_w"], color="#fb9a3c", ls="--", lw=1, alpha=0.7)
    ax.annotate("ML soft blend は一定global-wと同じ(Δ-0.007)\n=井別適応の上積みゼロ",
                xy=(2, s["ML_full_soft_realizable"]), xytext=(2.4, 9.6), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="#de2d26"))
    ax.annotate("oracleの余地(→8.50)は\n回収不能(=予測できない井)", xy=(5, s["oracle_soft"]),
                xytext=(3.6, 8.0), fontsize=9, color="#31a354",
                arrowprops=dict(arrowstyle="->", color="#31a354"))
    ax.set_title("fig2 realizable はしご: ML予測でpersistence寄せを*井別*調整しても、*一定*シュリンク(global-w)を超えない。\n"
                 "実利得=一定シュリンク分(11.01→10.52)のみ・しかもそれは exp024 で LB非転移(過学習)と判明済", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig2_realizable.png"), dpi=110); plt.close(fig)
    print("fig2 ok")


def fig3_scatter():
    o = pd.read_csv(os.path.join(HERE, "oof_predictions.csv"))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sc = ax.scatter(o["oof_full"], np.clip(o["gain"], -20, 30), s=12, alpha=0.5,
                    c=o["pf_better"], cmap="coolwarm_r")
    ax.axhline(0, color="k", lw=0.8); ax.axvline(0, color="k", lw=0.8)
    rho = np.corrcoef(np.argsort(np.argsort(o["oof_full"])), np.argsort(np.argsort(o["gain"])))[0, 1]
    ax.set_xlabel("OOF予測 gain (HGB FULL, leak-free)"); ax.set_ylabel("実 gain = rmse_pers - rmse_pf")
    ax.set_title(f"fig3 OOF予測 vs 実gain (ρ={rho:+.2f}, honest typewell-group)\n"
                 "弱く拡散=PFが負ける井(青=persistence勝ち)を鋭く名指せない\n"
                 "→ 井別の振り分け/ブレンド調整が一定シュリンクを超えられない理由")
    fig.colorbar(sc, ax=ax, label="PFが勝つ(1)/負ける(0)")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig3_pred_vs_gain.png"), dpi=110); plt.close(fig)
    print("fig3 ok")


def main():
    for fn in (fig1_predictive, fig2_realizable, fig3_scatter):
        try:
            fn()
        except Exception as e:
            print(f"{fn.__name__} FAILED: {e}")


if __name__ == "__main__":
    main()
