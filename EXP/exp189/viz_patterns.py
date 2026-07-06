"""
exp189 補足 — 個別坑道で「現行exp117(dist4)より良くなる近傍選択」を可視化。

依頼(ユーザ): いくつかの坑道で、現行 exp117 の選択(距離4近傍)より良くなる近傍選択パターンを
個別に可視化。具体的には 3 レベル: oracle(最良) / そこそこ良くなる / ちょっと良くなる。

各対象井で候補選択(prefix K / greedy prefix / 単一候補井)を UK 評価し、
delta = base_rmse - rmse でソート → 3 レベル(最大 / ~50% / ~15% 改善)を抽出。
地図に候補井 trajectory(灰) + 選択井(色, 距離rank番号) + ターゲット(黒/評価ゾーン赤/PS星)を描画。

leak-free ではない(真値で選択したパターンの図示=構造の説明用)。数値は exp188/189 と整合。
"""
from __future__ import annotations
import sys, glob, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import uklib as U  # noqa: E402

N_SHOW = 16          # 描画する候補井数(最近傍)
K_GRID = [1, 2, 3, 5, 6, 8, 10, 12, 16]

# 対象井(exp188 well.csv より選定): 選択パターン(単一/複数・近/遠)と改善量が多様になるよう選定。
# バッチごとに1枚の図を出力(fig_patterns[N].png)。
BATCHES = {
    "fig_patterns.png": [
        ("91db7070", "大改善・複数本(遠い井)"),   # base25.5→6.19, greedy5本 rank9|15|8|10|14
        ("d543916f", "大改善・単一遠井"),          # base23.6→4.44, 単一 rank9
        ("1a518997", "中改善・近+遠混合"),          # base8.19→3.74, greedy4本 rank0|9|15|12
        ("47222616", "中改善・複数本"),              # base9.94→5.49, greedy2本 rank3|11
    ],
    "fig_patterns2.png": [
        ("8382f4b6", "大改善・複数本(全て遠井)"),   # base22.4→4.61, greedy3本 rank10|13|12
        ("a8ed028a", "大改善・単一遠井(rank14)"),   # base22.7→5.80, 単一 rank14
        ("9a95e33f", "大改善・複数本"),              # base24.8→9.87, greedy2本 rank3|11
    ],
    "fig_patterns3.png": [
        ("bb682ebd", "大改善・複数本(遠井)"),       # base18.0→4.20, greedy2本 rank11|9
        ("09ec2ca9", "中改善・複数本(近遠混合)"),   # base9.98→5.45, greedy4本 rank13|1|11|14
        ("0a57a29c", "中改善・単一遠井(rank11)"),   # base7.52→3.27, 単一 rank11
    ],
    "fig_patterns4.png": [
        ("11d0f5ac", "中改善・複数本(近め rank1,5)"),  # base7.17→2.91, greedy2本 rank1|5
        ("14ad5efb", "中改善・単一井(rank7)"),        # base7.56→3.80, 単一 rank7
        ("044af7d1", "小改善・単一遠井(rank8)"),      # base8.06→5.10, 単一 rank8
    ],
}


def build():
    files = sorted(glob.glob(str(U.INPUT / "train" / "*__horizontal_well.csv")))
    ref, cloud, blocks = U.build_reference(files)
    vgm = U.load_variograms()
    groups = U.load_groups()
    ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    fmap = {os.path.basename(f).split("__")[0]: f for f in files}
    return ref, cloud, blocks, vgm, fmap


def eval_well(w, ref, cloud, blocks, vgm, fmap):
    df = pd.read_csv(fmap[w]).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values
    TVTin = df.TVT_input.values; true_ev = df.TVT.values[ev]
    aidx = int(np.where(kn)[0][-1]); anchor = float(TVTin[aidx])
    dw = np.exp(-np.hypot(Xe - Xe[aidx], Ye - Ye[aidx]) / U.BLEND_L)
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    names = oth.index.values
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(d)
    cand = list(names[order[:N_SHOW]])
    rank = {names[order[i]]: i for i in range(len(order))}

    def ev_sel(nms):
        sel = U.wells_to_sel(nms, blocks)
        if len(sel) < U.MIN_NB_PTS:
            return None
        fp = U.forms_predict_base(sel, Xe, Ye, Ze, cloud, vgm)
        if fp is None:
            return None
        _, Bs = fp
        final, _, _ = U.anchored_final(Bs, aidx, anchor, kn, TVTin, dw)
        return U.rmse(final[ev], true_ev)

    base_sel = list(names[order[:4]])
    base_r = ev_sel(base_sel)

    # 候補選択セット
    opts = []
    for K in K_GRID:
        if K == 4:
            continue
        opts.append((f"距離近傍 K={K}", list(names[order[:K]])))
    # greedy prefix(真値greedyを再構築: 候補から1本ずつ最良追加, ≤6本)
    cur = []
    pool = cand[:]
    for _ in range(6):
        best = None
        for nm in pool:
            if nm in cur:
                continue
            r = ev_sel(cur + [nm])
            if r is None:
                continue
            if best is None or r < best[1]:
                best = (nm, r)
        if best is None or (cur and best[1] >= prev_r):  # noqa: F821
            break
        cur.append(best[0]); prev_r = best[1]
        opts.append((f"greedy {len(cur)}本", cur[:]))
    # 単一候補井(上位8)
    for nm in cand[:8]:
        opts.append((f"単一井(rank{rank[nm]})", [nm]))

    scored = []
    for label, nms in opts:
        r = ev_sel(nms)
        if r is None:
            continue
        scored.append(dict(label=label, wells=nms, rmse=r, delta=base_r - r))
    scored = pd.DataFrame(scored)
    pos = scored[scored.delta > 0.05].sort_values("delta", ascending=False)
    if len(pos) == 0:
        return None
    dmax = pos.delta.iloc[0]
    used = {tuple(sorted(pos.iloc[0].wells))}

    def pick(frac):
        tgt = frac * dmax
        for j in (pos.delta - tgt).abs().sort_values().index:
            key = tuple(sorted(pos.loc[j].wells))
            if key not in used:
                used.add(key)
                return pos.loc[j]
        return pos.iloc[-1]

    levels = {
        "oracle(最良)": pos.iloc[0],
        "そこそこ良くなる": pick(0.5),
        "ちょっと良くなる": pick(0.15),
    }
    return dict(df=df, kn=kn, ev=ev, aidx=aidx, cand=cand, rank=rank,
                base_sel=base_sel, base_r=base_r, levels=levels)


def draw(ref, cloud, blocks, results, outname):
    nrow = len(results)
    fig, axes = plt.subplots(nrow, 3, figsize=(15, 4.6 * nrow))
    if nrow == 1:
        axes = axes[None, :]
    for i, (w, desc, R) in enumerate(results):
        df = R["df"]; kn = R["kn"]; ev = R["ev"]; aidx = R["aidx"]
        cand = R["cand"]; rank = R["rank"]
        # 共通軸範囲(全候補 + ターゲット)
        xs = [df.X.values]; ys = [df.Y.values]
        for nm in cand:
            s, e = blocks[nm]
            xs.append(cloud["X"][s:e]); ys.append(cloud["Y"][s:e])
        allx = np.concatenate(xs); ally = np.concatenate(ys)
        pad = 0.06
        xlim = (allx.min() - pad * np.ptp(allx), allx.max() + pad * np.ptp(allx))
        ylim = (ally.min() - pad * np.ptp(ally), ally.max() + pad * np.ptp(ally))
        for c, (lvl, sc) in enumerate(R["levels"].items()):
            ax = axes[i, c]
            # 候補井(灰)
            for nm in cand:
                s, e = blocks[nm]
                ax.plot(cloud["X"][s:e], cloud["Y"][s:e], color="0.82", lw=0.7, zorder=1)
            # base(dist4) 選択を薄い枠で参考表示
            for nm in R["base_sel"]:
                ax.scatter(ref.at[nm, "mx"], ref.at[nm, "my"], s=170,
                           facecolors="none", edgecolors="#999999", lw=1.2,
                           linestyle="--", zorder=3)
            # 選択井(色)
            cmap = plt.cm.tab10
            for k, nm in enumerate(sc["wells"]):
                s, e = blocks[nm]
                col = cmap(k % 10)
                ax.plot(cloud["X"][s:e], cloud["Y"][s:e], color=col, lw=1.8, zorder=4)
                mx, my = ref.at[nm, "mx"], ref.at[nm, "my"]
                ax.scatter(mx, my, s=90, color=col, edgecolors="k", lw=0.6, zorder=5)
                ax.annotate(f"r{rank[nm]}", (mx, my), fontsize=8, fontweight="bold",
                            xytext=(4, 4), textcoords="offset points", zorder=6)
            # ターゲット井
            ax.plot(df.X.values[kn], df.Y.values[kn], color="k", lw=1.4, zorder=7,
                    label="既知(pre-PS)")
            ax.plot(df.X.values[ev], df.Y.values[ev], color="#d62728", lw=2.2, zorder=7,
                    label="評価ゾーン")
            ax.scatter(df.X.values[aidx], df.Y.values[aidx], marker="*", s=240,
                       color="gold", edgecolors="k", lw=0.8, zorder=8, label="PS点")
            ax.set_xlim(xlim); ax.set_ylim(ylim)
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(labelsize=7)
            ax.set_title(f"{lvl}\n{sc['label']}  RMSE={sc['rmse']:.2f} "
                         f"(Δ{-sc['delta']:.2f} vs base)", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{w}\n{desc}\nbase(dist4)={R['base_r']:.2f}",
                              fontsize=9)
    handles = [
        Line2D([0], [0], color="k", lw=1.4, label="ターゲット既知(pre-PS)"),
        Line2D([0], [0], color="#d62728", lw=2.2, label="ターゲット評価ゾーン"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="gold",
               markeredgecolor="k", markersize=15, label="PS点"),
        Line2D([0], [0], color="0.82", lw=1.2, label="候補井(最近傍16)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
               markeredgecolor="#999999", markersize=11, linestyle="--",
               label="現行 dist4 選択"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=plt.cm.tab10(0),
               markeredgecolor="k", markersize=10, label="採用井(rN=距離rank)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=9,
               bbox_to_anchor=(0.5, 1.005))
    plt.suptitle("exp189補足: 個別坑道の近傍選択パターン(現行dist4 → 3段階の改善)", y=1.015,
                 fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    out = HERE / outname
    plt.savefig(out, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"[saved] {out}")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="単一バッチのみ(例 fig_patterns2.png)")
    args = ap.parse_args()
    ref, cloud, blocks, vgm, fmap = build()
    for outname, targets in BATCHES.items():
        if args.only and outname != args.only:
            continue
        results = []
        for w, desc in targets:
            R = eval_well(w, ref, cloud, blocks, vgm, fmap)
            if R is None:
                print(f"[skip] {w}: 改善選択なし")
                continue
            print(f"[{w}] {desc}: base={R['base_r']:.2f}")
            for lvl, sc in R["levels"].items():
                print(f"    {lvl:16s}: {sc['label']:18s} RMSE={sc['rmse']:.2f} "
                      f"(Δ{-sc['delta']:.2f}) 井={[R['rank'][n] for n in sc['wells']]}")
            results.append((w, desc, R))
        if results:
            draw(ref, cloud, blocks, results, outname)


if __name__ == "__main__":
    main()
