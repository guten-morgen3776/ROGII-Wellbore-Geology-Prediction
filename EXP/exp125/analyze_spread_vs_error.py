"""
exp125 追補 — 「粒子分布の集中度」と「TVT予測誤差」の関係を 773 井 honest で実測。

ユーザ問い: 分布がほぼ一ヶ所に集中していれば TVT予測は大体合っている、という傾向はあるか?
そしてそれは「広がっている→予測が悪い」より強い(=非対称)か?

集中度の指標 = 事後信念のTVT重み付きstd `post_std`(=fig2の青い雲の幅, リサンプル前)。
誤差 = |pred - true|(単一seed・400粒子, fig と同条件)。
全 eval step を pool(計算軽量化のため step を間引き)。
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
STRIDE = 5  # step 間引き


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ra = pd.Series(a).rank().values; rb = pd.Series(b).rank().values
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    wells = pf.list_train_wells()
    std_all, neff_all, ae_all, widx_all = [], [], [], []
    wrows = []
    for k, wid in enumerate(wells):
        hw, tw = pf.load_well(wid)
        if "TVT" not in hw.columns:
            continue
        S = P.setup(hw, tw)
        if S is None:
            continue
        r = P.run(S, n_particles=400, seed=0, gr_on=True)
        t = r["tvt_true"]
        ae = np.abs(r["pred"] - t)
        ps = r["post_std"]; ne = r["neff"]
        idx = np.arange(0, r["n"], STRIDE)
        std_all.append(ps[idx]); neff_all.append(ne[idx]); ae_all.append(ae[idx])
        widx_all.append(np.full(len(idx), k))
        wrows.append(dict(wid=wid, n=r["n"], rmse=float(np.sqrt(np.mean((r["pred"] - t) ** 2))),
                          mean_std=float(ps.mean()), med_std=float(np.median(ps)),
                          mean_ae=float(ae.mean())))
        if (k + 1) % 100 == 0:
            print(f"...{k+1}/{len(wells)}", file=sys.stderr)

    std = np.concatenate(std_all); neff = np.concatenate(neff_all)
    ae = np.concatenate(ae_all); wi = np.concatenate(widx_all)
    wdf = pd.DataFrame(wrows)
    print(f"\npooled steps = {len(std):,}  wells = {len(wdf)}")

    # ---- 相関 ----
    rho_std = spearman(std, ae)
    rho_neff = spearman(neff, ae)
    print(f"Spearman corr(post_std, |err|) = {rho_std:+.3f}   (広いほど誤差大なら正)")
    print(f"Spearman corr(neff,     |err|) = {rho_neff:+.3f}   (実効粒子多いほど誤差小なら負)")

    # ---- 非対称性: concentrated vs spread ----
    q25, q75 = np.percentile(std, [25, 75])
    conc = std <= q25       # 集中(下位25%幅)
    spread = std >= q75     # 拡散(上位25%幅)
    for ACC in (3.0, 5.0):
        accurate = ae <= ACC
        p_acc = accurate.mean()
        p_acc_conc = accurate[conc].mean()
        p_acc_spread = accurate[spread].mean()
        p_inacc_conc = 1 - p_acc_conc
        p_inacc_spread = 1 - p_acc_spread
        print(f"\n== accurate := |err|<={ACC:.0f}ft  (base rate P(acc)={p_acc:.3f}) ==")
        print(f"  P(accurate | 集中)   = {p_acc_conc:.3f}   lift {p_acc_conc/p_acc:+.2f}x  ← 集中⇒正確")
        print(f"  P(inaccurate | 拡散) = {p_inacc_spread:.3f}   lift {p_inacc_spread/(1-p_acc):+.2f}x  ← 拡散⇒不正確")
        print(f"  (confidently-wrong) P(|err|>{ACC:.0f} | 集中) = {p_inacc_conc:.3f}")
        print(f"  (benign-spread)     P(|err|<={ACC:.0f} | 拡散) = {p_acc_spread:.3f}")

    # ---- 集中度ビンごとの誤差分位 ----
    nb = 12
    edges = np.percentile(std, np.linspace(0, 100, nb + 1))
    edges[-1] += 1e-6
    bi = np.clip(np.digitize(std, edges) - 1, 0, nb - 1)
    rows = []
    for b in range(nb):
        m = bi == b
        if m.sum() < 50:
            continue
        rows.append(dict(bin=b, std_med=np.median(std[m]),
                         ae_p50=np.percentile(ae[m], 50), ae_p90=np.percentile(ae[m], 90),
                         ae_p95=np.percentile(ae[m], 95), ae_mean=ae[m].mean(), n=int(m.sum())))
    bdf = pd.DataFrame(rows)
    bdf.to_csv(OUT / "spread_vs_error_bins.csv", index=False)
    wdf.to_csv(OUT / "spread_vs_error_well.csv", index=False)

    # ================= FIGURE =================
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10))

    # (a) ビンごとの誤差分位 vs 集中度
    ax = axes[0, 0]
    ax.plot(bdf.std_med, bdf.ae_p50, "o-", color="#1a73e8", label="誤差 中央値 (p50)")
    ax.plot(bdf.std_med, bdf.ae_p90, "s-", color="#f9ab00", label="誤差 p90")
    ax.plot(bdf.std_med, bdf.ae_p95, "^-", color="#d93025", label="誤差 p95")
    ax.set_xscale("log")
    ax.set_xlabel("粒子分布の幅 post_std [ft] (←集中  拡散→, 対数)")
    ax.set_ylabel("|予測誤差| [ft]")
    ax.set_title("(a) 中央値(青)は集中側ほど小さい。だが p90/p95 のテールは\n最も集中した側でも大きい(U字)=自信過剰の誤りが残る", fontsize=11)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    # (b) 条件付き誤差CDF: 集中 vs 拡散
    ax = axes[0, 1]
    xs = np.linspace(0, 25, 300)
    for mask, c, lab in [(conc, "#1a73e8", f"集中(幅<={q25:.1f}ft, 下位25%)"),
                         (spread, "#d93025", f"拡散(幅>={q75:.1f}ft, 上位25%)")]:
        cdf = (ae[mask][None, :] <= xs[:, None]).mean(1)
        ax.plot(xs, cdf, color=c, lw=2, label=lab)
    ax.axvline(3, color="#888", ls=":", lw=1); ax.axvline(5, color="#888", ls="--", lw=1)
    ax.set_xlabel("|予測誤差| [ft]"); ax.set_ylabel("累積割合 P(|err| <= x)")
    ax.set_title("(b) 誤差の累積分布。集中(青)は誤差が小さい側に密集、\n拡散(赤)はテールが長い", fontsize=11)
    ax.legend(fontsize=9, loc="lower right"); ax.grid(alpha=0.3)

    # (c) 非対称性バー
    ax = axes[1, 0]
    ACC = 3.0
    accurate = ae <= ACC
    p_acc = accurate.mean()
    vals = [accurate[conc].mean(), (1 - accurate[spread].mean()),
            1 - accurate[conc].mean(), accurate[spread].mean()]
    labs = ["P(正確|集中)\n=集中⇒正確", "P(不正確|拡散)\n=拡散⇒不正確",
            "P(不正確|集中)\n=自信過剰の誤り", "P(正確|拡散)\n=広くても当たる"]
    cols = ["#1a73e8", "#d93025", "#5f6368", "#34a853"]
    ax.bar(range(4), vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=10)
    ax.axhline(p_acc, color="k", ls=":", lw=1, label=f"全体 P(正確)={p_acc:.2f}")
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel(f"確率 (正確 := |err|<={ACC:.0f}ft)"); ax.set_ylim(0, 1.05)
    ax.set_title("(c) 非対称性は仮説と逆: 「拡散⇒不正確」(赤0.77)>「集中⇒正確」(青0.55)。\n集中でも45%は誤り(灰=自信過剰)、拡散でも23%は当たる(緑)", fontsize=11)
    ax.legend(fontsize=9)

    # (d) 井レベル: 平均幅 vs 井RMSE
    ax = axes[1, 1]
    ax.scatter(wdf.med_std, wdf.rmse, s=14, alpha=0.5, color="#1a73e8", edgecolor="none")
    rho_w = spearman(wdf.med_std, wdf.rmse)
    ax.set_xscale("log")
    ax.set_xlabel("井の典型的な分布幅 median(post_std) [ft]")
    ax.set_ylabel("井の TVT RMSE [ft]")
    ax.set_title(f"(d) 井レベルでも幅が広い井ほど RMSE大 (Spearman {rho_w:+.2f})。\n"
                 f"左下=集中して当たる井 / 右上=拡散して外す井", fontsize=11)
    ax.grid(alpha=0.3)

    fig.suptitle(f"FIG6  粒子分布の集中度 vs TVT予測誤差 — 773井 honest, 全{len(std):,}step pool "
                 f"(単一seed/400粒子)\n"
                 f"Spearman corr(幅, |誤差|)={rho_std:+.2f}(幅広いほど誤差大の弱い傾向)。"
                 f"非対称はユーザ仮説と逆: 「拡散⇒不正確」(0.77)>「集中⇒正確」(0.55)",
                 fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "fig6_spread_vs_error.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("\nfig6 saved")


if __name__ == "__main__":
    main()
