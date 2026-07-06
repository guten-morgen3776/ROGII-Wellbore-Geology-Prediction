"""
exp188 — oracle 探索結果の集計・図化

入力: exp188_well.csv(per-well oracle 要約), exp188_records.parquet(全評価config)
出力: fig_ladder.png, fig_choices.png, fig_perwell.png, summary.txt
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
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


def pooled(df, col):
    m = df[col].notna()
    return float(np.sqrt((df.loc[m, col] ** 2 * df.loc[m, "n_ev"]).sum()
                         / df.loc[m, "n_ev"].sum()))


def main():
    dfr = pd.read_csv(HERE / "exp188_well.csv")
    rec = pd.read_parquet(HERE / "exp188_records.parquet")
    out = []

    def say(s=""):
        out.append(s); print(s, flush=True)

    dfr["jointFlat"] = np.minimum(dfr.jointF, dfr.flat)
    # 軸ごとに flat も選択肢に入れた版(=「選ばない」も許す oracle)
    for c in ["oK", "oG", "oPd4", "oPN", "oF4", "joint", "jointF"]:
        dfr[c + "_fl"] = np.minimum(dfr[c], dfr.flat)

    ladder = [
        ("flat(persistence)", "flat"),
        ("base dist_k4(現行UK)", "base"),
        ("A: K-prefix oracle(exp029 grid)", "oK029"),
        ("A: K-prefix oracle(K=1..30)", "oK"),
        ("B: 井 greedy 部分集合 oracle", "oG"),
        ("B: 最良単一井 oracle", "oG_single"),
        ("C: 使用部分 oracle(dist4)", "oPd4"),
        ("C: 使用部分 oracle(greedy set)", "oPgr"),
        ("C: per-neighbor 部分 oracle(d4)", "oPN"),
        ("D: 地層部分集合 oracle(dist4)", "oF4"),
        ("D: 最良単一地層(dist4)", "oF4_single"),
        ("D: 地層部分集合 oracle(greedy)", "oFG"),
        ("F: 地層別×別セット oracle", "mix"),
        ("Joint(全config×63 form)", "joint"),
        ("Joint+F", "jointF"),
        ("Joint+F+flat", "jointFlat"),
    ]
    base_p = pooled(dfr, "base")
    say("=== oracle ladder(全773 pooled RMSE)===")
    rows = []
    for label, col in ladder:
        p = pooled(dfr, col)
        rows.append((label, col, p, p - base_p))
        say(f"  {label:36s}: {p:7.4f}  (Δbase {p-base_p:+.3f})")

    # ---- fig1: ladder ----
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    labs = [r[0] for r in rows][::-1]
    vals = [r[2] for r in rows][::-1]
    cols = ["#888888" if l.startswith(("flat", "base")) else
            "#d62728" if l.startswith("Joint") or l.startswith("F:") else "#1f77b4"
            for l in labs]
    ax.barh(labs, vals, color=cols)
    ax.axvline(base_p, color="k", ls="--", lw=1, label=f"base 10.64")
    ax.axvline(pooled(dfr, "jointFlat"), color="r", ls=":", lw=1)
    for i, v in enumerate(vals):
        ax.text(v + 0.05, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("pooled RMSE (ft, 全773井)")
    ax.set_title("exp188: UK近傍選択 per-well oracle ladder\n"
                 "(A=K数 / B=井の自由選択 / C=坑道の使用部分 / D=地層選択 / F=地層別セット)")
    ax.set_xlim(min(vals) - 0.6, max(vals) + 0.7)
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(HERE / "fig_ladder.png", dpi=140)
    plt.close()

    # ---- 選択の中身 ----
    say("\n=== oracle は何を選んだか ===")
    say(f"[A] bestK 分布: {dfr.oK_bestK.value_counts().sort_index().to_dict()}")
    say(f"[B] greedy サイズ分布: {dfr.oG_size.value_counts().sort_index().to_dict()}")
    ranks = []
    for s in dfr.oG_ranks.dropna():
        s = str(s)
        if s and s != "nan":
            ranks += [int(x) for x in s.split("|") if x != ""]
    ranks = np.array(ranks)
    if len(ranks):
        say(f"[B] 選ばれた井の距離rank: median={np.median(ranks):.0f}, "
            f"top4内率={np.mean(ranks < 4):.2%}, top8内率={np.mean(ranks < 8):.2%}, "
            f"rank>=16(group枠)率={np.mean(ranks >= 16):.2%}")
    d4set = rec[rec.tag == "prefix_K4"][["well"]].assign(k=1)
    say(f"[C] 部分variant勝者(dist4): {dfr[dfr.oPd4 < dfr.base].oPd4_var.value_counts().to_dict()}")
    say(f"[C] 改善井数: parts(d4) {int((dfr.oPd4 < dfr.base - 1e-9).sum())}/773, "
        f"per-neighbor {int((dfr.oPN < dfr.base - 1e-9).sum())}/773")
    imp = dfr[dfr.oF4 < dfr.base - 1e-9]
    say(f"[D] form部分集合で改善した井: {len(imp)}/773")
    freq = {c: 0 for c in FORMS}
    for m in dfr.oF4_mask.dropna():
        for c in str(m).split("+"):
            if c in freq:
                freq[c] += 1
    say(f"[D] oF4_mask に含まれる form 頻度: {freq}")
    say(f"[D] 最良単一form: {dfr.oF4_singleform.value_counts().to_dict()}")
    say(f"[Joint] 勝者config種別: "
        f"{dfr.joint_tag.str.replace(r'_[^_]*$', '', regex=True).value_counts().head(12).to_dict()}")

    # ---- fig2: choices ----
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    ks = dfr.oK_bestK.value_counts().sort_index()
    ax.bar(ks.index.astype(str), ks.values, color="#1f77b4")
    ax.set_title("A: per-well 最良K の分布")
    ax.set_xlabel("K"); ax.set_ylabel("井数")
    ax = axes[0, 1]
    gs = dfr.oG_size.value_counts().sort_index()
    ax.bar(gs.index.astype(str), gs.values, color="#1f77b4")
    ax.set_title("B: greedy 選択本数の分布")
    ax.set_xlabel("本数"); ax.set_ylabel("井数")
    ax = axes[1, 0]
    if len(ranks):
        ax.hist(ranks, bins=np.arange(-0.5, 20.5, 1), color="#1f77b4")
        ax.axvline(3.5, color="r", ls="--", lw=1, label="rank4(=現行top4境界)")
        ax.legend(fontsize=8)
    ax.set_title("B: 選ばれた井の距離rank分布")
    ax.set_xlabel("距離rank(0=最近傍)"); ax.set_ylabel("回数")
    ax = axes[1, 1]
    vc = dfr[dfr.oPd4 < dfr.base - 1e-9].oPd4_var.value_counts()
    ax.bar(vc.index.astype(str), vc.values, color="#1f77b4")
    ax.set_title("C: 使用部分variant 勝者(dist4, 改善井のみ)")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.set_ylabel("井数")
    plt.suptitle("exp188: oracle が選んだ構成の分布", y=1.0)
    plt.tight_layout()
    plt.savefig(HERE / "fig_choices.png", dpi=140)
    plt.close()

    # ---- per-well 利得構造 ----
    say("\n=== per-well 利得構造 ===")
    dfr["sse_base"] = dfr.base ** 2 * dfr.n_ev
    dfr["sse_joint"] = dfr.jointF ** 2 * dfr.n_ev
    dfr["dsse"] = dfr.sse_base - dfr.sse_joint
    tot = dfr.dsse.sum()
    top = dfr.sort_values("dsse", ascending=False)
    for q in (0.05, 0.10, 0.25):
        k = int(np.ceil(len(dfr) * q))
        say(f"  SSE削減の集中度: top{int(q*100)}%井({k}井)が全削減の "

            f"{top.dsse.head(k).sum()/tot:.1%}")
    qb = pd.qcut(dfr.base, 10, labels=False)
    say("  base RMSE 十分位ごとの base→jointF pooled:")
    for dec in range(10):
        sub = dfr[qb == dec]
        say(f"    D{dec}: base={pooled(sub,'base'):7.3f} -> joint={pooled(sub,'jointF'):7.3f} "
            f"(Δ{pooled(sub,'jointF')-pooled(sub,'base'):+.3f}, n={len(sub)})")
    say(f"  jointF が base を >0.5ft 改善する井: {int((dfr.base-dfr.jointF>0.5).sum())}/773")
    say(f"  jointF が flat も下回れない井: {int((dfr.jointFlat>=dfr.flat-1e-9).sum())}/773 (flatが最良)")

    # ---- fig3: per-well ----
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    ax = axes[0]
    ax.scatter(dfr.base, dfr.jointF, s=8, alpha=0.4, c="#1f77b4")
    lim = [0, dfr.base.quantile(0.99) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("base dist_k4 RMSE (ft)"); ax.set_ylabel("Joint oracle RMSE (ft)")
    ax.set_title("per-well: base vs joint oracle")
    ax = axes[1]
    ax.plot(np.arange(1, len(dfr) + 1) / len(dfr) * 100,
            np.cumsum(top.dsse.values) / tot * 100, color="#d62728")
    ax.set_xlabel("井の割合(%) (SSE削減の大きい順)")
    ax.set_ylabel("SSE削減の累積寄与(%)")
    ax.set_title("oracle 利得の集中度")
    ax.grid(alpha=0.3)
    ax = axes[2]
    gains = pd.DataFrame({
        "A:K数": dfr.base - dfr.oK,
        "B:井選択": dfr.base - dfr.oG,
        "C:部分": dfr.base - dfr[["oPd4", "oPN"]].min(axis=1),
        "D:地層": dfr.base - dfr.oF4,
        "F:地層別set": dfr.base - dfr.mix,
        "Joint": dfr.base - dfr.jointF,
    })
    ax.boxplot([g.dropna() for _, g in gains.items()], labels=gains.columns,
               showfliers=False)
    ax.set_ylabel("per-well RMSE 改善 (ft)")
    ax.set_title("軸別 per-well oracle 利得")
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(HERE / "fig_perwell.png", dpi=140)
    plt.close()

    (HERE / "summary.txt").write_text("\n".join(out))
    print(f"\n[done] -> fig_ladder/fig_choices/fig_perwell.png, summary.txt")


if __name__ == "__main__":
    main()
