"""
exp037 - band sweep + figures.
Reads cheat_cv_results.csv and diagnose_results.csv, adds a band sweep for the
narrow GR-level matcher, and emits PNG figures (japanize for JP labels).
"""
import glob, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from pathlib import Path
from multiprocessing import Pool

import cheat_cv as C  # reuse prep / lookup

INPUT = Path("input/train")


def band_one(args):
    wid, band = args
    hw, tw = C.load(wid)
    ev = hw["TVT_input"].isna().values
    n = int(ev.sum())
    if n == 0:
        return None
    true_ev = hw["TVT"].values.astype(float)[ev]
    P = C.prep(hw, tw)
    a = P["anchor"]
    c0 = C._level_grid(P, a - band, a + band)
    pred = np.full(n, c0)
    d = pred - true_ev
    return (float(np.dot(d, d)), n)


def band_sweep(wids, bands):
    out = {}
    with Pool(8) as p:
        for b in bands:
            res = [r for r in p.map(band_one, [(w, b) for w in wids]) if r]
            sse = sum(x[0] for x in res); nn = sum(x[1] for x in res)
            out[b] = math.sqrt(sse / nn)
            print(f"  band={b:5.0f}ft  pooled={out[b]:.4f}")
    return out


def main():
    res = pd.read_csv("EXP/exp037/cheat_cv_results.csv")
    dia = pd.read_csv("EXP/exp037/diagnose_results.csv")
    files = sorted(glob.glob(str(INPUT / "*__horizontal_well.csv")))
    wids = [f.split("/")[-1].split("__")[0] for f in files]

    print("=== band sweep (narrow GR-level matcher) ===")
    bands = [2, 5, 10, 20, 40, 80, 160]
    sweep = band_sweep(wids, bands)

    PERS = 15.9099
    # ---------- Fig 1: pooled RMSE bars ----------
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = ["oracle_flat\n(完璧な水平レベル\n=天井)", "flat persistence\n(何もしない)",
              "gr_level_narrow\n(チート:GR一致)", "gr_affine\n(チートStep2\nスケール変換)",
              "zfollow\n(−Z追従)"]
    keys = ["oracle_flat", "flat", "gr_level_narrow", "gr_affine", "zfollow"]
    vals = [math.sqrt(res[f"sse_{k}"].sum() / res["n"].sum()) for k in keys]
    colors = ["#2ca02c", "#7f7f7f", "#d62728", "#d62728", "#d62728"]
    bars = ax.bar(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.2f}", ha="center", fontweight="bold")
    # reference lines for known methods (from memory/prior exps)
    for y, name, c in [(12.0, "offset-UK ~12.0", "#1f77b4"),
                       (11.08, "PF ~11.08", "#ff7f0e"),
                       (9.5, "stack ~9.5 (現行最良)", "#9467bd")]:
        ax.axhline(y, ls="--", lw=1.2, color=c)
        ax.text(-0.45, y + 0.4, name, color=c, fontsize=9, ha="left")
    ax.set_ylabel("プールド RMSE (ft) — 低いほど良い")
    ax.set_title("exp037: 「チート」GR一致法 vs 既存手法（full 773 leak-free）\n"
                 "チートは全形態で persistence(15.91)より悪い＝改善どころか悪化", fontsize=12)
    ax.set_ylim(0, 62)
    plt.tight_layout(); plt.savefig("EXP/exp037/fig1_pooled_rmse.png", dpi=130); plt.close()

    # ---------- Fig 2: r_true histogram (GR IS informative) ----------
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(dia["r_true"], bins=40, color="#2ca02c", alpha=0.8, edgecolor="white")
    ax.axvline(dia["r_true"].median(), color="black", ls="--",
               label=f"中央値 r={dia['r_true'].median():.2f}")
    ax.set_xlabel("r_true = corr(水平GR, 真のTVTでのtypewell GR)  ※評価ゾーン")
    ax.set_ylabel("井数")
    ax.set_title("前提は正しい：typewell GRは真の位置で水平GRをよく説明する(中央値0.71)\n"
                 "→ GRは情報を持つ。だが『逆問題』が解けない(次図)", fontsize=12)
    ax.legend()
    plt.tight_layout(); plt.savefig("EXP/exp037/fig2_rtrue_hist.png", dpi=130); plt.close()

    # ---------- Fig 3: coin toss — gr_move vs drift ----------
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(res["drift"], res["gr_move"], s=10, alpha=0.4, color="#d62728")
    lim = 60
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=1, label="理想(=真の必要移動)")
    ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
    c = np.corrcoef(res["gr_move"], res["drift"])[0, 1]
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("真に必要なレベル移動  drift = (真の平均TVT − persistenceアンカー) ft")
    ax.set_ylabel("GR一致が選んだ移動  (GRレベル − アンカー) ft")
    ax.set_title(f"逆問題はコイントス: GRが選ぶ移動と真の必要移動は無相関 (r={c:.2f})\n"
                 "前図でforward r=0.71なのに逆向きは情報ゼロ＝エイリアシング", fontsize=12)
    ax.legend()
    plt.tight_layout(); plt.savefig("EXP/exp037/fig3_cointoss.png", dpi=130); plt.close()

    # ---------- Fig 4: band sweep ----------
    fig, ax = plt.subplots(figsize=(9, 5))
    bs = list(sweep.keys()); vs = [sweep[b] for b in bs]
    ax.plot(bs, vs, "o-", color="#d62728", label="gr_level_narrow")
    ax.axhline(PERS, ls="--", color="#7f7f7f", label=f"flat persistence {PERS:.2f}")
    ax.set_xscale("log")
    for b, v in zip(bs, vs):
        ax.annotate(f"{v:.1f}", (b, v), textcoords="offset points", xytext=(0, 8), fontsize=8)
    ax.set_xlabel("探索バンド幅 (±ft) — 『狭い範囲』制約の強さ")
    ax.set_ylabel("プールド RMSE (ft)")
    ax.set_title("バンドをどれだけ狭めても persistence を超えない\n"
                 "(band→0 で persistence に漸近＝チートは上からしか近づけない)", fontsize=12)
    ax.legend()
    plt.tight_layout(); plt.savefig("EXP/exp037/fig4_band_sweep.png", dpi=130); plt.close()

    # ---------- Fig 5: aliasing illustration on one representative well ----------
    # pick a well with median-ish r_true and decent drift
    cand = dia[(dia["r_true"].between(0.6, 0.8))].copy()
    cand = cand.merge(res[["wid", "drift", "anchor"]], on="wid", suffixes=("", "_r"))
    cand["absd"] = cand["drift"].abs()
    wid = cand.sort_values("absd", ascending=False).iloc[3]["wid"]
    hw, tw = C.load(wid)
    P = C.prep(hw, tw)
    ev = hw["TVT_input"].isna().values
    true_ev = hw["TVT"].values[ev]
    m = ev & P["valid"]
    target = np.median(P["gr_in_tw"][m])
    tw_T, tw_G = P["tw_T"], P["tw_G"]
    a = P["anchor"]
    fig, ax = plt.subplots(figsize=(7, 8))
    band = (tw_T >= a - 60) & (tw_T <= a + 60)
    ax.plot(tw_G[band], tw_T[band], color="#1f77b4", label="typewell GR(TVT)")
    ax.axvline(target, color="#d62728", ls="--", label=f"観測 水平GR中央値={target:.0f}")
    ax.axhline(a, color="#7f7f7f", ls=":", label=f"persistenceアンカー={a:.0f}")
    ax.axhline(true_ev.mean(), color="#2ca02c", lw=2, label=f"真の平均TVT={true_ev.mean():.0f}")
    # crossings
    cross = np.where(np.abs(tw_G[band] - target) < 5)[0]
    ax.scatter(tw_G[band][cross], tw_T[band][cross], color="orange", s=30, zorder=5,
               label=f"GR一致候補({len(cross)}箇所)")
    ax.invert_yaxis()
    ax.set_xlabel("GR (API)"); ax.set_ylabel("TVT (ft)")
    ax.set_title(f"エイリアシングの実例 (well {wid})\n"
                 "同じGR値を持つTVTが多数→『どの層か』を一意に決められない", fontsize=11)
    ax.legend(fontsize=8, loc="best")
    plt.tight_layout(); plt.savefig("EXP/exp037/fig5_aliasing.png", dpi=130); plt.close()

    print("\nsaved fig1..fig5 to EXP/exp037/")
    # write band sweep to csv
    pd.DataFrame({"band": list(sweep.keys()), "pooled_rmse": list(sweep.values())}).to_csv(
        "EXP/exp037/band_sweep.csv", index=False)


if __name__ == "__main__":
    main()
