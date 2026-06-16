"""
exp068 / Part1 — 地層ラベルと GR の関係の grounding(ドメイン知識の実測 + 鍵となる構造的事実)。

ドメイン知識(gr_geology_domain_knowledge.md)を実データで確認し、地層ラベルが評価ゾーンの
WHICH/WHEN 説明にどれだけ使えるかの『前提』を図示する。

鍵となる発見:
  ・地層別 GR は概ねドメイン知識通り(Buda 低 / Eagle Ford 高)だが重なりが大きい。
  ・★評価ゾーンは geosteer により 93% が単一地層(EGFDL=目標貯留層)に収まる → 地層ラベルは評価ゾーンで
    ほぼ一定 = 条件付けの余地が小さい。
  ・大移動(WHEN)は地層境界の近くではない(評価ゾーン内ドリフトであって境界イベントでない)。
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_common as G
import loader

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    wells = loader.load_cached()
    FORMS = G.FORMS

    # 地層別 GR / 評価ゾーン地層構成 / 境界距離
    gr_by = {f: [] for f in FORMS}
    eval_lab_frac = {f: 0 for f in FORMS}; eval_total = 0
    ndistinct = []; near_big = []; near_all = []
    W = 64
    for w in wells:
        lab = G.formation_label(w); gr = w["gr"]; ev = w["eval_mask"]; n = len(w["md"])
        ok = np.isfinite(gr)
        for fi, f in enumerate(FORMS):
            m = ok & (lab == fi)
            if m.sum():
                gr_by[f].append(gr[m])
        el = lab[ev]
        ndistinct.append(len(np.unique(el)))
        for fi, f in enumerate(FORMS):
            eval_lab_frac[f] += int((el == fi).sum())
        eval_total += len(el)
        # boundary distance for big moves
        if n > W:
            dt = np.full(n, np.nan); dt[W:] = np.abs(w["tvt"][W:] - w["tvt"][:-W])
            bnd = np.where(np.diff(lab) != 0)[0]
            d2b = np.full(n, 1e9)
            if len(bnd):
                idxall = np.arange(n)
                d2b = np.min(np.abs(idxall[:, None] - bnd[None, :]), axis=1)
            m = ev & np.isfinite(dt)
            if m.sum() > 50:
                thr = np.nanquantile(dt[m], 0.90)
                near_big.append(d2b[m & (dt >= thr)]); near_all.append(d2b[m])
    ndistinct = np.array(ndistinct)
    near_big = np.concatenate(near_big); near_all = np.concatenate(near_all)

    fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))
    # (a) GR per formation (violin)
    data = [np.concatenate(gr_by[f]) if gr_by[f] else np.array([np.nan]) for f in FORMS]
    data = [d[np.isfinite(d)] for d in data]
    parts = ax[0].violinplot([d[np.random.RandomState(0).choice(len(d), min(20000, len(d)), replace=False)]
                              for d in data], showmedians=True)
    ax[0].set_xticks(range(1, len(FORMS) + 1)); ax[0].set_xticklabels(FORMS, fontsize=9)
    ax[0].set_ylabel("GR [API]"); ax[0].set_ylim(0, 200)
    ax[0].set_title("(a) 地層別 GR 分布(ドメイン知識の確認)\nBuda低/Eagle Ford高 だが重なり大", fontsize=11)
    ax[0].grid(alpha=0.3, axis="y")

    # (b) eval-zone formation composition + single-formation fraction
    fr = [eval_lab_frac[f] / eval_total for f in FORMS]
    ax[1].bar(range(len(FORMS)), [100 * x for x in fr], color="#1f77b4")
    for i, x in enumerate(fr):
        if x > 0.01:
            ax[1].text(i, 100 * x + 1, f"{100*x:.0f}%", ha="center", fontsize=9)
    ax[1].set_xticks(range(len(FORMS))); ax[1].set_xticklabels(FORMS, fontsize=9)
    ax[1].set_ylabel("評価ゾーン点の地層構成 [%]")
    sf = float(np.mean(ndistinct == 1))
    ax[1].set_title(f"(b) ★評価ゾーンは EGFDL に集中\n93%の井は eval が単一地層({sf*100:.0f}%)=条件付けの余地小", fontsize=11)
    ax[1].grid(alpha=0.3, axis="y")

    # (c) big-move distance-to-boundary
    bins = np.linspace(0, 4000, 41)
    ax[2].hist(np.clip(near_all, 0, 4000), bins=bins, density=True, alpha=0.5, color="#9ecae1", label="全評価点")
    ax[2].hist(np.clip(near_big, 0, 4000), bins=bins, density=True, alpha=0.6, color="#d62728", label="大移動(上位10%)")
    ax[2].set_xlabel("最寄りの地層境界までの距離 [ft]"); ax[2].set_ylabel("密度")
    ax[2].set_title(f"(c) 大移動は境界の近くではない\n大移動の境界距離 中央{np.median(near_big):.0f}ft(<200ft={np.mean(near_big<200)*100:.0f}%)", fontsize=11)
    ax[2].legend(fontsize=9); ax[2].grid(alpha=0.3)
    fig.suptitle("Part1: 地層ラベルと GR の grounding — 評価ゾーンは geosteer で単一地層(EGFDL)に収まり、移動は境界イベントでない",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(HERE, "fig_geo1_grounding.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[geo1] single-formation eval frac={sf:.2f}  big-move <200ft={np.mean(near_big<200):.3f} -> {p}")

    pd.DataFrame(dict(formation=FORMS,
                      gr_median=[np.median(d) if len(d) else np.nan for d in data],
                      eval_frac=fr)).to_csv(os.path.join(HERE, "metrics_grounding.csv"), index=False)
    print("done part1")


if __name__ == "__main__":
    main()
