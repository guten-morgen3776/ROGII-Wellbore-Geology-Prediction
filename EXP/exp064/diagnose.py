"""
exp064 Step 4 — 診断: ビームは exp063 の「wanderLO 静止井での自壊」を止めたか？

入力:
  - ビーム per-well CSV（run_cv が出力: well, fold, rmse, rmse_pers, n_eval）  ← 引数 or 既定
  - out_gate_a.csv（現行 viterbi の per-well, 同一キャッシュSDF）
  - EXP/exp031/well_hardness.csv（PF rmse_pf + wander×instability quad + seed_std）

出力:
  - コンソール: 全体 pooled（beam/viterbi/pers/PF）+ 2x2 象限表 + 自壊率
  - out/diagnose.png（4図, japanize）

使い方: EXP/exp008/.venv/bin/python diagnose.py [beam_per_well.csv]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
EXP = REPO / "EXP/exp064"
OUT = EXP / "out"
QUADS = ["wanderLO_stable", "wanderLO_unstable", "wanderHI_stable", "wanderHI_unstable"]
# exp063 RESULTS14 の CNN(hard viterbi, fp16) 参照値
CNN63 = {"wanderLO_stable": 8.72, "wanderLO_unstable": 9.05, "wanderHI_stable": 18.89, "wanderHI_unstable": 19.31}


def pooled(rmse, n):
    rmse = np.asarray(rmse, float); n = np.asarray(n, float)
    m = np.isfinite(rmse) & (n > 0)
    return float(np.sqrt(np.sum((rmse[m] ** 2) * n[m]) / np.sum(n[m])))


def main():
    beam_csv = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "beam_best_per_well.csv"
    b = pd.read_csv(beam_csv)[["well", "fold", "rmse", "rmse_pers", "n_eval"]].rename(columns={"rmse": "rmse_beam"})
    v = pd.read_csv(EXP / "out_gate_a.csv")[["well", "rmse"]].rename(columns={"rmse": "rmse_vit"})
    h = pd.read_csv(REPO / "EXP/exp031/well_hardness.csv").rename(columns={"wid": "well"})
    w = b.merge(v, on="well", how="left").merge(
        h[["well", "rmse_pf", "quad", "seed_std_mean", "n"]].rename(columns={"n": "n_pf"}), on="well", how="left")

    print(f"[diag] beam_csv = {beam_csv.name}   wells={len(w)}")
    print(f"[diag] OVERALL pooled:  beam={pooled(w.rmse_beam, w.n_eval):.4f}  "
          f"viterbi={pooled(w.rmse_vit, w.n_eval):.4f}  pers={pooled(w.rmse_pers, w.n_eval):.4f}  "
          f"PF={pooled(w.rmse_pf, w.n_pf):.4f}")

    print(f"\n[diag] 2x2 QUADRANT pooled (wander × PF-instability):")
    print(f"  {'quadrant':<20}{'n':>4}{'beam':>8}{'viterbi':>8}{'pers':>7}{'PF':>7}{'CNN63':>7}{'自壊%':>7}{'beam-pers':>10}")
    rows = []
    for q in QUADS:
        d = w[w["quad"] == q]
        if not len(d):
            continue
        pb = pooled(d.rmse_beam, d.n_eval); pv = pooled(d.rmse_vit, d.n_eval)
        pp = pooled(d.rmse_pers, d.n_eval); pf = pooled(d.rmse_pf, d.n_pf)
        catp = 100 * (d.rmse_beam > d.rmse_pers + 1).mean()
        gain = pp - pb   # >0 = beam が persistence に勝つ
        print(f"  {q:<20}{len(d):>4}{pb:>8.2f}{pv:>8.2f}{pp:>7.2f}{pf:>7.2f}{CNN63[q]:>7.2f}{catp:>6.0f}%{gain:>+10.2f}")
        rows.append((q, len(d), pb, pv, pp, pf, catp, gain))

    # 自壊（wanderLO で pers より悪い）の改善: beam vs viterbi
    lo = w[w["quad"].str.startswith("wanderLO")]
    print(f"\n[diag] wanderLO(真静止) {len(lo)}井での自壊解消:")
    print(f"   viterbi 自壊率={100*(lo.rmse_vit>lo.rmse_pers+1).mean():.0f}%  beam 自壊率={100*(lo.rmse_beam>lo.rmse_pers+1).mean():.0f}%")
    print(f"   pooled  viterbi={pooled(lo.rmse_vit,lo.n_eval):.2f}  beam={pooled(lo.rmse_beam,lo.n_eval):.2f}  pers={pooled(lo.rmse_pers,lo.n_eval):.2f}")
    print(f"[diag] persistence 勝率: beam={100*(w.rmse_beam<w.rmse_pers).mean():.1f}%  viterbi={100*(w.rmse_vit<w.rmse_pers).mean():.1f}%")
    print(f"[diag] beam が viterbi に勝つ井: {100*(w.rmse_beam<w.rmse_vit).mean():.1f}%")

    # ---- 図 ----
    qcol = {"wanderLO_stable": "#1f77b4", "wanderLO_unstable": "#17becf",
            "wanderHI_stable": "#ff7f0e", "wanderHI_unstable": "#d62728"}
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))

    # (a) 象限バー
    rdf = pd.DataFrame(rows, columns=["quad", "n", "beam", "vit", "pers", "pf", "catp", "gain"])
    x = np.arange(len(rdf)); bw = 0.2
    ax[0, 0].bar(x - 1.5 * bw, rdf.beam, bw, label="beam", color="#2ca02c")
    ax[0, 0].bar(x - 0.5 * bw, rdf.vit, bw, label="viterbi", color="#9467bd")
    ax[0, 0].bar(x + 0.5 * bw, rdf.pers, bw, label="persistence", color="#7f7f7f")
    ax[0, 0].bar(x + 1.5 * bw, rdf.pf, bw, label="PF", color="#e377c2")
    ax[0, 0].set_xticks(x); ax[0, 0].set_xticklabels(rdf["quad"], rotation=20, ha="right", fontsize=8)
    ax[0, 0].set_ylabel("pooled RMSE [ft]"); ax[0, 0].set_title("象限別 pooled RMSE（自壊は wanderLO で beam<viterbi が目標）")
    ax[0, 0].legend()

    # (b) beam vs persistence
    for q in QUADS:
        d = w[w["quad"] == q]
        ax[0, 1].scatter(d.rmse_pers, d.rmse_beam, s=8, alpha=0.4, color=qcol[q], label=q)
    lim = [0, float(np.nanmax([w.rmse_beam.max(), w.rmse_pers.max()])) + 2]
    ax[0, 1].plot(lim, lim, "k-", lw=1)
    ax[0, 1].fill_between(lim, lim, [lim[1]] * 2, color="red", alpha=0.05)
    ax[0, 1].set_xlim(lim); ax[0, 1].set_ylim(lim)
    ax[0, 1].set_xlabel("persistence RMSE"); ax[0, 1].set_ylabel("beam RMSE")
    ax[0, 1].set_title("beam vs persistence（赤帯=自壊）"); ax[0, 1].legend(fontsize=7)

    # (c) beam vs viterbi（beam が viterbi の壊滅を直すか）
    ax[1, 0].scatter(w.rmse_vit, w.rmse_beam, s=8, alpha=0.4, color="#9467bd")
    lim2 = [0, float(np.nanmax([w.rmse_beam.max(), w.rmse_vit.max()])) + 2]
    ax[1, 0].plot(lim2, lim2, "k-", lw=1)
    ax[1, 0].set_xlim(lim2); ax[1, 0].set_ylim(lim2)
    ax[1, 0].set_xlabel("viterbi RMSE"); ax[1, 0].set_ylabel("beam RMSE")
    ax[1, 0].set_title("beam vs viterbi（線より下=beam改善）")

    # (d) gain（beam-pers）分布 by quad
    for q in QUADS:
        d = w[w["quad"] == q]
        ax[1, 1].hist(np.clip(d.rmse_pers - d.rmse_beam, -15, 15), bins=40, alpha=0.5, color=qcol[q], label=q)
    ax[1, 1].axvline(0, color="k", lw=1)
    ax[1, 1].set_xlabel("gain = pers − beam [ft]  (>0=beam勝ち)"); ax[1, 1].set_ylabel("井数")
    ax[1, 1].set_title("persistence 比 gain 分布"); ax[1, 1].legend(fontsize=7)

    fig.suptitle(f"exp064 beam デコーダ 診断  ({beam_csv.name})", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "diagnose.png", dpi=110)
    print(f"\n[diag] saved {OUT/'diagnose.png'}")


if __name__ == "__main__":
    main()
