#!/usr/bin/env python3
"""exp277 STEP5 — 井ごとの予測の違いを実際に見る。10井を regime 代表として選んで描く。

なぜ「ランダム10井」でないか: exp277 の分析で 4アームの優劣は井の性質(難易度・断層・アーム不一致)で
入れ替わると分かっている。ランダムだと 773井中 SSE の半分を占めるテール井がほぼ引けず、
「どのアームも似たような線」という誤った印象になる。そこで **regime を張る 10井** を決定論的に選ぶ。

選定ルール(すべて well_table.csv から、tie は wid 昇順で決定論的):
  1-4. 各アームが「最良かつ2位に最も差をつけた」井  … アーム4本の得意領域を1本ずつ
  5.   難易度 Q1(易) の中で最もアームが割れる井      … 易しくても割れるか
  6.   難易度 Q5(難) の中で最もアームが割れる井      … 難井で何が起きているか
  7.   評価ゾーン内の断層 throw が最大の井          … [[data-tvt-contains-fault-steps]]
  8.   exp265 ブレンドの SSE が最大の井             … 全アーム同時破綻の典型
  9.   全アームが揃って良い井(最大 RMSE が最小)      … 上手くいく時の姿
  10.  中央値井(exp265 ブレンド RMSE が中央)         … 「普通の井」の基準

描くもの(縦 = drift = TVT − TVT_input[PS]。persistence は定義上 y=0 の水平線):
  正解(黒太) / 4アーム / exp265 ブレンド(紫) / persistence(灰破線)。
  下段に GR(hz 実測 と typewell を drift 軸に載せたもの)を副パネルで併記。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
from correlate import load_arms, rmse  # noqa: E402

ART = HERE / "artifacts"
TRAIN = REPO / "input" / "train"
ARMS = ["full249", "hmm", "warp", "sdf"]
LBL = {"full249": "full249", "hmm": "HMM", "warp": "WARP", "sdf": "CNN-SDF"}
CLR = {"full249": "#2a78d6", "hmm": "#eb6834", "warp": "#1baf7a", "sdf": "#eda100"}
BLEND_C = "#4a3aa7"
INK, INK2, MUT = "#0b0b0b", "#52514e", "#8a8a85"
EXP265_W = {"full249": 0.40, "warp": 0.05, "hmm": 0.15, "sdf": 0.40}

try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    from matplotlib import font_manager as fm
    for p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"]:
        if Path(p).exists():
            fm.fontManager.addfont(p)
            plt.rcParams["font.family"] = fm.FontProperties(fname=p).get_name()
            break
plt.rcParams.update({"axes.unicode_minus": False, "figure.dpi": 130,
                     "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8a85", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "text.color": "#0b0b0b", "font.size": 9})


def pick_wells(tab: pd.DataFrame) -> list[tuple[str, str]]:
    """(wid, なぜ選ばれたか) を10件。全て決定論的。"""
    t = tab.sort_values("wid").reset_index(drop=True)
    R = t[[f"{a}_rmse" for a in ARMS]].to_numpy()
    srt = np.sort(R, 1)
    margin = srt[:, 1] - srt[:, 0]                    # 2位との差(その井での「勝ちっぷり」)
    q = pd.qcut(t["or_persist_rmse"], 5, labels=False)
    picks: list[tuple[str, str]] = []

    for a in ARMS:
        m = (t["best_arm"] == a).to_numpy()
        i = np.where(m)[0][np.argmax(margin[m])]
        picks.append((t.wid[i], f"{LBL[a]} の独壇場(2位に {margin[i]:.1f}ft 差)"))
    for lab, k in [("易しい井(Q1)", 0), ("難しい井(Q5)", 4)]:
        m = (q == k).to_numpy()
        i = np.where(m)[0][np.argmax(t["spread_rmse"].to_numpy()[m])]
        picks.append((t.wid[i], f"{lab}でアームが最も割れる"))
    i = int(np.argmax(t["or_fault_throw_max"]))
    picks.append((t.wid[i], f"断層 throw 最大({t.or_fault_throw_max[i]:.0f}ft)"))
    i = int(np.argmax(t["blend_sse"]))
    picks.append((t.wid[i], "exp265 ブレンドが最も壊れる井"))
    i = int(np.argmin(R.max(1)))
    picks.append((t.wid[i], f"全アームが揃って良い(最悪でも {R.max(1)[i]:.1f}ft)"))
    br = t["blend_rmse"].to_numpy()
    i = int(np.argsort(br)[len(br) // 2])
    picks.append((t.wid[i], f"中央値の「普通の井」(ブレンド {br[i]:.1f}ft)"))

    seen, out = set(), []
    for w, why in picks:
        if w not in seen:
            seen.add(w); out.append((w, why))
    return out


def main():
    tab = pd.read_csv(ART / "well_table.csv")
    well, target, _ = load_arms()
    pred = {a: np.load(REPO / "EXP/exp276/artifacts/anchors" / f"{a}_oof.npy").astype(np.float64)
            for a in ARMS}
    blend = sum(EXP265_W[a] * pred[a] for a in ARMS)
    assert abs(rmse(blend, target) - 6.8087) < 2e-3, "exp265 ブレンド再現に失敗"

    cnt = tab["n_eval"].to_numpy(np.int64)
    codes = np.repeat(np.arange(len(tab)), cnt)
    eb = blend - target
    tab["blend_sse"] = np.bincount(codes, weights=eb ** 2, minlength=len(tab))
    tab["blend_rmse"] = np.sqrt(tab["blend_sse"] / cnt)

    picks = pick_wells(tab)
    print(f"選ばれた {len(picks)} 井:")
    for w, why in picks:
        print(f"  {w}  … {why}")

    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    idx = {w: i for i, w in enumerate(tab["wid"])}

    fig = plt.figure(figsize=(15.5, 18.0))
    gs = fig.add_gridspec(5, 2, hspace=0.42, wspace=0.17, top=0.955, bottom=0.03,
                          left=0.05, right=0.99)
    rows = []
    for k, (wid, why) in enumerate(picks):
        i = idx[wid]
        s, n = start[i], cnt[i]
        sl = slice(s, s + n)
        assert (well[sl] == wid).all()
        y = target[sl]

        h = pd.read_csv(TRAIN / f"{wid}__horizontal_well.csv")
        ev = h["TVT_input"].isna().to_numpy()
        md = h["MD"].to_numpy()[ev]
        assert len(md) == n
        x = md - md[0]                     # PS からの距離 (ft)

        inner = gs[k // 2, k % 2].subgridspec(2, 1, height_ratios=[3.1, 1], hspace=0.06)
        a = fig.add_subplot(inner[0])
        ag = fig.add_subplot(inner[1], sharex=a)

        rr = {arm: rmse(pred[arm][sl], y) for arm in ARMS}
        rb = rmse(blend[sl], y)
        rp = rmse(np.zeros(n), y)
        best = min(rr, key=rr.get)

        # ★凡例が井別 RMSE の表を兼ねる(色=同一性・数値=成績)。loc="best" でデータを避ける
        hs = [a.axhline(0, color=MUT, lw=1.4, ls="--", zorder=1,
                        label=f"persistence      {rp:5.1f}"),
              a.plot(x, y, color=INK, lw=2.6, zorder=6, label="正解 TVT")[0]]
        for arm in ARMS:
            lab = f"{LBL[arm]:<8s} {rr[arm]:5.1f}" + ("  ★最良" if arm == best else "")
            hs.append(a.plot(x, pred[arm][sl], color=CLR[arm], lw=1.5, alpha=0.95,
                             zorder=4, label=lab)[0])
        hs.append(a.plot(x, blend[sl], color=BLEND_C, lw=2.0, ls=(0, (5, 2)), zorder=5,
                         label=f"exp265ブレンド {rb:5.1f}")[0])
        lo, hi = a.get_ylim()
        a.set_ylim(lo, hi + (hi - lo) * 0.10)          # 凡例の置き場を作る
        a.legend(handles=[hs[1]] + hs[2:] + [hs[0]], frameon=True, framealpha=0.92,
                 edgecolor=MUT, facecolor="#fcfcfb", fontsize=7.0, ncol=2,
                 loc="best", handlelength=1.5, columnspacing=1.0, labelspacing=0.25,
                 borderpad=0.35)
        a.set_title(f"{wid}  —  {why}", loc="left", fontsize=9.8, color=INK,
                    fontweight="bold", pad=6)
        a.set_ylabel("drift = TVT − TVT(PS)  (ft)", fontsize=8.5)
        a.tick_params(labelbottom=False)

        gr = h["GR"].to_numpy()[ev]
        ag.plot(x, gr, color=MUT, lw=0.7)
        ag.set_ylabel("hz GR", fontsize=8)
        ag.set_xlabel("PS からの距離 (ft)", fontsize=8.5)
        ag.text(0.995, 0.93, f"GR 欠損 {np.isnan(gr).mean()*100:.0f}%",
                transform=ag.transAxes, ha="right", va="top", fontsize=7, color=INK2)

        rows.append(dict(wid=wid, why=why, n_eval=int(n), persist=rp, blend=rb,
                         **{a: rr[a] for a in ARMS}, best=LBL[best],
                         drift_final=float(y[-1]),
                         fault_throw=float(tab.or_fault_throw_max[i])))

    fig.suptitle("exp277 図4  10井で見る4アームの予測の違い(773井 honest OOF / geo_kmeans fold / drift 空間)\n"
                 "y=0 の灰破線が persistence(横引き)。黒が正解。regime 代表として決定論的に選出。",
                 fontsize=12.5, fontweight="bold", x=0.006, ha="left", y=0.995)
    fig.savefig(HERE / "exp277_fig4_wells.png", bbox_inches="tight")
    plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(ART / "picked_wells.csv", index=False)
    print(f"\n{df.to_string(index=False)}")
    print(f"\nsaved exp277_fig4_wells.png / artifacts/picked_wells.csv")


if __name__ == "__main__":
    main()
