"""
exp125 追補2 — 粒子分布の集中度を「集中/拡散の二分」でなく細分化(10分位)し、
各帯ごとに「予測が当たる確率」を複数の誤差閾値で求める(773井 honest, 全step pool)。

集中度 = 事後信念のTVT重み付きstd `post_std`(=fig2の青い雲の幅)。単一seed/400粒子(fig条件)。
PF実行結果は EXP/exp125/_stepdata.npz にキャッシュ(再ビン化は即時)。
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP" / "exp125"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa: E402
import pf_instrument as P  # noqa: E402

OUT = ROOT / "EXP" / "exp125"
CACHE = OUT / "_stepdata.npz"
STRIDE = 5
NBIN = 10
THRS = [1, 2, 3, 5, 10]   # 「当たり」とみなす誤差閾値 [ft]


def gather():
    if CACHE.exists():
        d = np.load(CACHE)
        return d["std"], d["neff"], d["ae"]
    wells = pf.list_train_wells()
    S_, N_, A_ = [], [], []
    for k, wid in enumerate(wells):
        hw, tw = pf.load_well(wid)
        if "TVT" not in hw.columns:
            continue
        S = P.setup(hw, tw)
        if S is None:
            continue
        r = P.run(S, n_particles=400, seed=0, gr_on=True)
        idx = np.arange(0, r["n"], STRIDE)
        S_.append(r["post_std"][idx]); N_.append(r["neff"][idx])
        A_.append(np.abs(r["pred"] - r["tvt_true"])[idx])
        if (k + 1) % 100 == 0:
            print(f"...{k+1}/{len(wells)}", file=sys.stderr)
    std = np.concatenate(S_); neff = np.concatenate(N_); ae = np.concatenate(A_)
    np.savez(CACHE, std=std, neff=neff, ae=ae)
    return std, neff, ae


def main():
    std, neff, ae = gather()
    n = len(std)
    print(f"pooled steps = {n:,}")
    base = {t: float((ae <= t).mean()) for t in THRS}
    print("全体 P(|err|<=t):", {t: round(base[t], 3) for t in THRS})

    # ---- 10分位(等個数)ビン ----
    edges = np.quantile(std, np.linspace(0, 1, NBIN + 1))
    edges[-1] += 1e-9
    bi = np.clip(np.digitize(std, edges) - 1, 0, NBIN - 1)
    rows = []
    for b in range(NBIN):
        m = bi == b
        row = dict(bin=b + 1, std_lo=edges[b], std_hi=edges[b + 1],
                   std_med=float(np.median(std[m])), n=int(m.sum()))
        for t in THRS:
            row[f"P<= {t}"] = float((ae[m] <= t).mean())
        row["P>10(大外し)"] = float((ae[m] > 10).mean())
        row["P>20(発散)"] = float((ae[m] > 20).mean())
        row["med"] = float(np.median(ae[m])); row["p90"] = float(np.percentile(ae[m], 90))
        row["p95"] = float(np.percentile(ae[m], 95))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "calib_fine.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\n=== 集中度10分位ごとの 当たる確率(等個数ビン, bin1=最集中 / bin10=最拡散) ===")
    show = df[["bin", "std_lo", "std_hi", "n", "P<= 1", "P<= 3", "P<= 5", "P<= 10",
               "P>10(大外し)", "P>20(発散)", "med", "p90", "p95"]].copy()
    for c in show.columns:
        if c not in ("bin", "n"):
            show[c] = show[c].round(3)
    print(show.to_string(index=False))

    # ================= FIGURE =================
    x = df.std_med.values
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # (a) 閾値別 当たる確率 vs 集中度
    ax = axes[0]
    cmap = plt.cm.viridis(np.linspace(0.1, 0.9, len(THRS)))
    for t, c in zip(THRS, cmap):
        ax.plot(x, df[f"P<= {t}"].values, "o-", color=c, label=f"|誤差|<= {t}ft")
        ax.axhline(base[t], color=c, ls=":", lw=0.8, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("粒子分布の幅 post_std [ft]  (←集中  拡散→, 対数; 点線=各閾値の全体平均)")
    ax.set_ylabel("当たる確率 P(|誤差| <= 閾値)")
    ax.set_ylim(0, 1)
    ax.set_title("(a) 当たる確率。≤1ft(最暗)は最集中で最大だが、≤3/5/10ftは\n"
                 "中程度の集中(bin2-4)が最高=逆U字。最集中は『当たれば1ft/外せば大外し』", fontsize=11)
    ax.legend(fontsize=9, loc="upper right"); ax.grid(alpha=0.3)

    # (b) 大外し率 vs 集中度
    ax = axes[1]
    ax.plot(x, df["P>10(大外し)"].values, "s-", color="#f9ab00", label="P(|誤差|>10ft) 大外し")
    ax.plot(x, df["P>20(発散)"].values, "^-", color="#d93025", label="P(|誤差|>20ft) 発散級")
    ax.set_xscale("log")
    ax.set_xlabel("粒子分布の幅 post_std [ft]  (←集中  拡散→, 対数)")
    ax.set_ylabel("大外しの確率")
    ax.set_title("(b) 大外し率。拡散側で急増するが、★最集中ビンでも >10ft が一定数残る\n"
                 "(=自信過剰の発散=単調でないU字の正体)", fontsize=11)
    ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=0.3)

    fig.suptitle(f"FIG7  集中度を10分位に細分化した「当たる/外す確率」 — 773井 honest, {n:,}step pool(単一seed/400粒子)",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "fig7_calibration_fine.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("\nfig7 saved")


if __name__ == "__main__":
    main()
