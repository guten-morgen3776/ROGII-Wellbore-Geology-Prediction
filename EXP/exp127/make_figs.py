"""exp127 figures: keep可行性 / select ボトルネック / Part A 予測可能性。"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import roc_auc_score

OUT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp127")


def loo_auc(df):
    y = df.y.values
    fc = [c for c in df.columns if c not in ("wid", "y")]
    X = df[fc].values
    oof = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
        m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof), oof


def main():
    ks = pd.read_csv(OUT / "keepsel.csv")
    pa = pd.read_csv(OUT / "part_a_feats.csv")
    auc, oof = loo_auc(pa)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))

    # (a) select bottleneck — pooled mean RMSE
    ax = axes[0, 0]
    sels = ["bestK_seed", "sel_ensemble_lw", "sel_argmax_ll", "sel_min_excursion",
            "sel_median_traj", "sel_smoothest"]
    labs = ["best-of-16\n(oracle上界)", "尤度加重\n(現行)", "最大尤度\nseed", "最小逸脱\nseed",
            "中央軌道", "最滑らか\nseed"]
    vals = [ks[c].mean() for c in sels]
    cols = ["#34a853"] + ["#1a73e8"] + ["#9aa0a6"] * 4
    ax.bar(range(len(sels)), vals, color=cols)
    ax.axhline(ks.bestK_seed.mean(), color="#34a853", ls=":", lw=1)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(sels))); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylabel("pooled mean RMSE [ft]")
    ax.set_title("(a) ★selectボトルネック: best-of-K(緑=保持の天井)は良いが、\n"
                 "leak-free 選択器は皆 現行尤度加重(青)並みで天井に届かない", fontsize=11)

    # (b) headroom scatter
    ax = axes[0, 1]
    for resc, c, lab in [(True, "#1a73e8", "rescuable"), (False, "#d93025", "GR-pref")]:
        s = ks[ks.rescuable == resc]
        ax.scatter(s.sel_ensemble_lw, s.bestK_seed, s=22, alpha=0.7, color=c, label=lab)
    mx = max(ks.sel_ensemble_lw.max(), ks.bestK_seed.max())
    ax.plot([0, mx], [0, mx], "k--", lw=1, alpha=0.6, label="y=x(headroom無)")
    ax.set_xlabel("現行 ensemble RMSE [ft]"); ax.set_ylabel("best-of-16 RMSE [ft]")
    ax.set_title("(b) 保持の余地(headroom): 多くの井で best-of-K≪ensemble\n"
                 "= 候補の中に良い経路は在る(保持できている)", fontsize=11)
    ax.legend(fontsize=9)

    # (c) keep: dominance + top-3
    ax = axes[1, 0]
    ax.hist(np.clip(ks.med_dominance, 1, 3), bins=30, color="#0b8043", alpha=0.8)
    ax.axvline(1.0, color="k", ls=":")
    ax.set_xlabel("med dominance = 最強局所モード尤度 / 真モード尤度 (1=真が局所最強)")
    ax.set_ylabel("井数")
    ax.set_title(f"(c) keep可行性: 真TVT近傍で真は局所GR最強モード(dominance≈1, 100%)\n"
                 f"→ 真パスを別仮説として残せば局所GRでは枝刈りされない", fontsize=11)

    # (d) Part A predictability
    ax = axes[1, 1]
    for resc, c, lab in [(True, "#1a73e8", "rescuable"), (False, "#d93025", "GR-pref")]:
        s = pa[pa.y == int(resc)]
        ax.hist(np.clip(s.sd_mean, 0, s.sd_mean.quantile(0.95) if len(s) else 1), bins=20,
                alpha=0.55, color=c, density=True, label=lab)
    ax.set_xlabel("leak-free特徴例: seed間予測spread 平均 [ft]")
    ax.set_ylabel("密度")
    ax.set_title(f"(d) Part A: rescuable vs GR-pref は leak-free特徴で重なる\n"
                 f"→ LOO-CV AUC={auc:.2f}(事前判定はほぼ不可)", fontsize=11)
    ax.legend(fontsize=9)

    fig.suptitle("FIG  exp127 — 救済可能性の事前判定(Part A)と 常時ビームの keep/select 検証(Part B)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "fig1_keep_select.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"fig done. Part A LOO-AUC={auc:.3f}")


if __name__ == "__main__":
    main()
