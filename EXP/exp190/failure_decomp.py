"""
exp190 Q1 — par3d 選択の失敗パターン分解。

ユーザ問: par 選択が base に負ける(+0.69)構造は、
  (A) めっちゃ平行なのに選ぶとズレる(高平行井を選んでも arm が悪い = 平行度の情報限界), か
  (B) そこそこ平行なのを無理やり選んでズレる(選択が中平行の遠い井を掴む), の**どちらが支配的か**。

既存データのみ(exp190_parallelism.csv=per(well,cand) の par3d/arm_rmse, exp190_selection.csv=well別RMSE)。
UK 再計算なし。leak-free(arm_rmse は評価ラベルとしてのみ使用)。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HI = 0.98   # 「めっちゃ平行」閾値
MID = 0.95  # これ未満を「そこそこ平行(を無理やり)」とみなす


def main():
    par = pd.read_csv(HERE / "exp190_parallelism.csv").dropna(subset=["par3d"])
    sel = pd.read_csv(HERE / "exp190_selection.csv")
    g = par.groupby("well")
    out = []

    def say(s=""):
        out.append(s); print(s, flush=True)

    # ---- (1) 高平行井は本当に良い arm か: par3d ビン別 arm 品質(well内正規化) ----
    par["arm_rank"] = g.arm_rmse.rank()            # 1=well内最良
    par["arm_norm"] = g.arm_rmse.transform(
        lambda x: (x - x.min()) / (x.max() - x.min() + 1e-9))
    bins = [0, 0.90, 0.95, 0.98, 0.99, 0.999, 1.0001]
    par["pbin"] = pd.cut(par.par3d, bins)
    say("=== (1) par3d ビン別 arm 品質(高平行なら arm_rank 小=良いはず) ===")
    say(f"{'par3d bin':>16s} {'n':>6s} {'arm_rank中央':>10s} {'arm_norm中央':>10s} "
        f"{'best率(rank1)':>10s}")
    for b, x in par.groupby("pbin"):
        best_rate = (x.arm_rank == 1).mean()
        say(f"{str(b):>16s} {len(x):>6d} {x.arm_rank.median():>10.1f} "
            f"{x.arm_norm.median():>10.2f} {best_rate:>10.1%}")
    # 「めっちゃ平行(>0.98)」の井の arm 品質分布 = A の核心
    hi = par[par.par3d > HI]
    say(f"\n高平行(par3d>{HI}) 井 {len(hi)}本: arm_norm 中央={hi.arm_norm.median():.2f}, "
        f"「悪いarm(norm>0.5)」率={ (hi.arm_norm>0.5).mean():.1%}, "
        f"best率={ (hi.arm_rank==1).mean():.1%}")
    say(f"  → 高平行でも arm_norm がばらつく/悪い率が高いなら A(平行でも外す)の証拠")

    # ---- (2) par argmin(最高平行井) の選択 regret と、その井の平行度水準 ----
    def wrow(x):
        if len(x) < 4:
            return None
        parpick = x.loc[x.par3d.idxmax()]
        distpick = x.loc[x.dist.idxmin()]
        oracle = x.arm_rmse.min()
        top4 = x.nlargest(4, "par3d")
        return pd.Series(dict(
            n_ev=x.n_ev.iloc[0],
            par_pick_arm=parpick.arm_rmse, par_pick_par=parpick.par3d,
            dist_pick_arm=distpick.arm_rmse, oracle=oracle,
            par_regret=parpick.arm_rmse - oracle,
            par_top4_minpar=top4.par3d.min(),      # top4 の一番平行度低い採用井
            par_top4_meanarm=top4.arm_rmse.mean(),
            par_beats_dist=parpick.arm_rmse < distpick.arm_rmse))
    W = g.apply(wrow).dropna()
    say("\n=== (2) 最高平行井 argmin の性質(全773) ===")
    say(f"最高平行井の平行度 par: 中央={W.par_pick_par.median():.3f}, "
        f">{HI}率={ (W.par_pick_par>HI).mean():.1%}")
    say(f"最高平行井が最近傍井に arm で勝つ率: {W.par_beats_dist.mean():.1%}")
    say(f"最高平行井の regret(vs oracle): 中央={W.par_regret.median():.2f}ft "
        f"平均={W.par_regret.mean():.2f}ft")
    # 高平行(>HI)を選べた井 vs 選べなかった井で regret 比較
    hiw = W[W.par_pick_par > HI]; low = W[W.par_pick_par <= MID]
    say(f"  最高平行井が >{HI}(めっちゃ平行)だった井 {len(hiw)}本: regret中央={hiw.par_regret.median():.2f}ft")
    say(f"  最高平行井が ≤{MID}(そこそこ止まり)だった井 {len(low)}本: regret中央={low.par_regret.median():.2f}ft")

    # ---- (3) UK レベル: par_top4 が base に負ける井を平行度構成で層別 ----
    W = W.reset_index()
    m = sel.merge(W[["well", "par_top4_minpar", "n_ev"]].rename(
        columns={"n_ev": "_n"}), on="well", how="inner")
    m["dsse"] = (m.par_top4 ** 2 - m.dist_top4 ** 2) * m.n_ev   # >0 = par が負け
    tot_excess = m.loc[m.dsse > 0, "dsse"].sum()
    # A群 = par_top4 の全採用井が高平行(minpar>HI): それでも負ける
    A = m[(m.dsse > 0) & (m.par_top4_minpar > HI)]
    # B群 = par_top4 に中平行(minpar<=MID)が混じる: 無理やり掴んだ
    B = m[(m.dsse > 0) & (m.par_top4_minpar <= MID)]
    Mid = m[(m.dsse > 0) & (m.par_top4_minpar > MID) & (m.par_top4_minpar <= HI)]
    say("\n=== (3) ★par_top4 が base に負ける超過SSEの分解(支配性) ===")
    say(f"負け井 {(m.dsse>0).sum()}/{len(m)}, 総超過SSE={tot_excess:.3e}")
    say(f"  A群(採用4井が全て高平行 minpar>{HI}=めっちゃ平行なのに負け): "
        f"{len(A)}井, 超過SSE寄与={A.dsse.sum()/tot_excess:.1%}")
    say(f"  中間群({MID}<minpar≤{HI}): {len(Mid)}井, 寄与={Mid.dsse.sum()/tot_excess:.1%}")
    say(f"  B群(採用に中平行 minpar≤{MID} 混入=そこそこを無理やり): "
        f"{len(B)}井, 超過SSE寄与={B.dsse.sum()/tot_excess:.1%}")
    dom = "A(高平行でも外す)" if A.dsse.sum() > B.dsse.sum() else "B(中平行を無理やり掴む)"
    say(f"  → 支配的: {dom}")

    (HERE / "failure_summary.txt").write_text("\n".join(out))

    # ---- 図 ----
    import matplotlib
    matplotlib.use("Agg")
    import japanize_matplotlib  # noqa: F401
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    bc = par.groupby("pbin")
    xs = [str(b).split(",")[0].strip("(") for b in bc.groups]
    ax.bar(range(len(xs)), [bc.get_group(b).arm_norm.median() for b in bc.groups],
           color="#2ca02c")
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs, rotation=45, fontsize=7)
    ax.axhline(0.5, color="r", ls="--", lw=1, label="中央値ライン")
    ax.set_xlabel("par3d(下限)"); ax.set_ylabel("arm_norm 中央値(0=well内最良)")
    ax.set_title("高平行井は本当に良いarmか\n(高平行でも0に張り付かない=平行でも外す)")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.scatter(W.par_pick_par, W.par_regret, s=8, alpha=0.35, c="#2ca02c")
    ax.axvline(HI, color="r", ls="--", lw=1, label=f"めっちゃ平行 {HI}")
    ax.set_xlabel("選んだ最高平行井の par3d")
    ax.set_ylabel("regret vs oracle (ft)")
    ax.set_title("平行度が高いほど regret 減るか\n(高平行でも regret 大なら A)")
    ax.legend(fontsize=8); ax.set_ylim(-0.5, np.percentile(W.par_regret, 97))
    ax = axes[2]
    contrib = [A.dsse.sum() / tot_excess, Mid.dsse.sum() / tot_excess,
               B.dsse.sum() / tot_excess]
    ax.bar(["A: 全高平行\nでも負け", f"中間\n({MID}-{HI})", "B: 中平行\n混入で負け"],
           contrib, color=["#d62728", "#ff7f0e", "#1f77b4"])
    for i, v in enumerate(contrib):
        ax.text(i, v + 0.01, f"{v:.0%}", ha="center", fontsize=10)
    ax.set_ylabel("par_top4 超過SSE 寄与")
    ax.set_title(f"失敗の支配パターン\n→ {dom}")
    plt.suptitle("exp190 Q1: 平行度選択の失敗は A(高平行でも外す) か B(中平行を無理やり) か", y=1.02)
    plt.tight_layout()
    plt.savefig(HERE / "fig_failure_decomp.png", dpi=140, bbox_inches="tight")
    plt.close()
    print("\n[saved] fig_failure_decomp.png, failure_summary.txt")


if __name__ == "__main__":
    main()
