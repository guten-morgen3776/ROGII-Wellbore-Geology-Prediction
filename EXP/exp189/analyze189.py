"""
exp189 — 集計・図化: leak-free 井選択は oracle にどこまで迫れたか(答え: 0%)

入力: exp189_well.csv / exp189_arm_feats.csv / exp189_learned.csv
出力: fig_ladder.png, fig_diag.png, summary.txt
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def pooled(df, col):
    m = df[col].notna()
    return float(np.sqrt((df.loc[m, col] ** 2 * df.loc[m, "n_ev"]).sum()
                         / df.loc[m, "n_ev"].sum()))


def main():
    w = pd.read_csv(HERE / "exp189_well.csv")
    f = pd.read_csv(HERE / "exp189_arm_feats.csv")
    lr = pd.read_csv(HERE / "exp189_learned.csv")
    out = []

    def say(s=""):
        out.append(s); print(s, flush=True)

    base_p = pooled(w, "base")

    # ---- 代表手法のladder(family別代表のみ) ----
    ladder = [
        ("oracle: exp188 井greedy(参照)", None, 6.7529, "oracle"),
        ("oracle: 12候補内 単一井", "o12_single", None, "oracle"),
        ("base dist_k4(現行)", "base", None, "ref"),
        ("pool12(=K12固定)", "pool12", None, "ref"),
        ("hetero-nugget α=0.5(最良α)", "het_a0.5", None, "weight"),
        ("swap(top4最悪↔圏外最良knerr)", "swap_kn", None, "select"),
        ("学習top3(HGB OOF)", "L_top3", None, "learned"),
        ("top4 by backtest", "top4_bt_mean", None, "select"),
        ("top4 by knerr", "top4_kn_lat", None, "select"),
        ("学習top2(HGB OOF)", "L_top2", None, "learned"),
        ("random 4本(対照)", "rand4", None, "null"),
        ("学習softmax重み", "L_soft", None, "learned"),
        ("最近傍単独(rank0)", "arm_r0", None, "ref"),
        ("median(12arm)", "cmb_med_all", None, "weight"),
        ("学習argmin単一", "L_s1", None, "learned"),
        ("flat(persistence)", "flat", None, "ref"),
        ("greedy leak-free(knerr)", "greedy_kn", None, "select"),
        ("random 単一(対照)", "s1_rand", None, "null"),
        ("argmin knerr 単一", "s1_kn_lat", None, "select"),
        ("argmin backtest 単一", "s1_bt_mean", None, "select"),
    ]
    say("=== 代表 ladder(pooled 全773)===")
    rows = []
    for label, col, fixed, fam in ladder:
        if fixed is not None:
            v = fixed
        elif col in w.columns:
            v = pooled(w, col)
        elif col in lr.columns:
            v = pooled(lr, col)
        else:
            continue
        rows.append((label, v, fam))
        say(f"  {label:34s}: {v:7.4f} (Δbase {v-base_p:+.3f})")

    colors = {"oracle": "#d62728", "ref": "#888888", "select": "#1f77b4",
              "weight": "#2ca02c", "learned": "#9467bd", "null": "#e377c2"}
    fig, ax = plt.subplots(figsize=(9.5, 7))
    labs = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    cc = [colors[r[2]] for r in rows][::-1]
    ax.barh(labs, vals, color=cc)
    ax.axvline(base_p, color="k", ls="--", lw=1.2, label="base 10.641")
    ax.axvline(6.75, color="r", ls=":", lw=1.2, label="oracle井選択 6.75")
    for i, v in enumerate(vals):
        ax.text(v + 0.1, i, f"{v:.2f}", va="center", fontsize=8)
    ax.set_xlabel("pooled RMSE (ft, 全773井)")
    ax.set_title("exp189: leak-free 井選択/重み付け vs oracle\n"
                 "(青=選択 緑=重み付け 紫=学習型 桃=random対照 赤=oracle)")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(5.5, max(vals) + 1.2)
    plt.tight_layout()
    plt.savefig(HERE / "fig_ladder.png", dpi=140)
    plt.close()

    # ---- 診断 ----
    say("\n=== 選択関数の品質診断 ===")
    say(f"rho(kn_lat→真品質): mean={w.rho_kn_lat.mean():.3f} / median={w.rho_kn_lat.median():.3f}")
    say(f"rho(backtest): mean={w.rho_bt_mean.mean():.3f} / median={w.rho_bt_mean.median():.3f}")
    g = f.groupby("well")
    rho_rank = g.apply(lambda x: x["rank"].corr(x.arm_rmse, method="spearman"))
    say(f"rho(距離rank): mean={rho_rank.mean():.3f}  ← 距離order自体が最強の並べ替え")
    say(f"rho(学習HGB OOF): median={lr.rho_pred.median():.3f}")
    say(f"argmin一致率: kn_lat={w.hit_kn_lat.mean():.3f} / bt={w.hit_bt_mean.mean():.3f} / "
        f"学習={lr.hit_pred.mean():.3f} / random=0.083")
    say(f"regret(argmin knerr単一 − oracle単一): median={w.regret_kn_lat.median():.2f}ft "
        f"mean={w.regret_kn_lat.mean():.2f}ft")

    # bootstrap
    say("\n=== bootstrap(2000, well resample): Δ vs base ===")
    rng = np.random.default_rng(0)
    lr_i = lr.set_index("well"); w_i = w.set_index("well")
    for col, df_ in [("pool12", w), ("het_a0.5", w), ("swap_kn", w),
                     ("top4_bt_mean", w), ("L_top3", lr)]:
        ds = []
        dd = df_.reset_index(drop=True)
        for _ in range(2000):
            i = rng.integers(0, len(dd), len(dd))
            ds.append(pooled(dd.iloc[i], col) - pooled(dd.iloc[i], "base"))
        ds = np.array(ds)
        say(f"  {col:14s}: {pooled(df_, col)-pooled(df_,'base'):+.3f} "
            f"[{np.percentile(ds,2.5):+.3f}, {np.percentile(ds,97.5):+.3f}] "
            f"{'(有意に悪化)' if np.percentile(ds,2.5)>0 else ''}")

    # ---- fig_diag ----
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    ax = axes[0]
    ax.hist(w.rho_kn_lat.dropna(), bins=30, alpha=0.6, label=f"knerr(median {w.rho_kn_lat.median():.2f})")
    ax.hist(w.rho_bt_mean.dropna(), bins=30, alpha=0.6, label=f"backtest(median {w.rho_bt_mean.median():.2f})")
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("per-well Spearman ρ(スコア, 真のarm品質)")
    ax.set_ylabel("井数"); ax.legend(fontsize=8)
    ax.set_title("leak-freeスコアのランク力\n(+1=完全に正しい順, 0=無情報)")
    ax = axes[1]
    hits = [w.hit_kn_lat.mean(), w.hit_bt_mean.mean(), lr.hit_pred.mean(), 1 / 12]
    ax.bar(["knerr", "backtest", "学習HGB", "random"], hits,
           color=["#1f77b4", "#1f77b4", "#9467bd", "#e377c2"])
    for i, v in enumerate(hits):
        ax.text(i, v + 0.003, f"{v:.1%}", ha="center", fontsize=9)
    ax.set_ylabel("argmin一致率(=oracle単一を当てる率)")
    ax.set_title("最良井を当てられるか")
    ax = axes[2]
    ax.scatter(w.o12_single, w.s1_kn_lat, s=8, alpha=0.35, label="argmin knerr")
    lim = [0, np.percentile(w.s1_kn_lat, 99)]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("oracle 単一井 RMSE (ft)")
    ax.set_ylabel("knerr選択 単一井 RMSE (ft)")
    ax.set_title(f"選択regret(median {w.regret_kn_lat.median():.1f}ft)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(HERE / "fig_diag.png", dpi=140)
    plt.close()

    (HERE / "summary.txt").write_text("\n".join(out))
    print("\n[done] -> fig_ladder.png, fig_diag.png, summary.txt")


if __name__ == "__main__":
    main()
