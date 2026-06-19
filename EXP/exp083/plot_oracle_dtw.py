"""
exp083 — 「正しい値域(真level)を与えた時の DTW推論結果」可視化
==============================================================
真level δ_true=(eval真TVT平均−last_known) を band中心に与え、形状DTW(DDTW)でwarpした推論を
井ごとに描画。精度スペクトル(良い/中位/悪い)で出力。

出力:
  fig_oracle_traj.png   : 9井 3x3, eval位置に沿った TVT(真/persistence/oracle-DTW)
  fig_oracle_overlay.png: 代表6井, GR重ね合わせ(型井GR(TVT)曲線 + 水平GRを予測TVT/真TVTに配置)
実行: EXP/exp042/.venv/bin/python EXP/exp083/plot_oracle_dtw.py
"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_level_dtw as R

H_H = R.H_H
OUT = Path(__file__).resolve().parent
SIGMA, BWARP, SLOPE = R.SIGMA, R.BWARP, R.SLOPE


def oracle_one(case):
    """真level+形状DTWの推論を1井ぶん返す(描画用の中間量込み)。"""
    ctx = R.B.load_ctx(case, R.INPUT / "train")
    if ctx is None:
        return None
    pr = R.prep(ctx, SIGMA)
    if pr is None:
        return None
    dt_z, dh_z, tvt, nf, tvalid = pr
    last = ctx["last_known"]; cols = ctx["eval_col"]; etrue = ctx["eval_true"]
    dtrue = float(np.nanmean(etrue) - last)
    pf, _ = R.dp_band(dt_z, dh_z, tvt, tvalid, last + dtrue, BWARP, SLOPE)
    if pf is None:
        return None
    ins = (cols >= 0) & (cols < nf)
    pred = np.full(len(cols), last, float); pred[ins] = pf[cols[ins]]
    ok = ~np.isnan(etrue)
    rmse = float(np.sqrt(np.mean((pred[ok] - etrue[ok]) ** 2)))
    persr = float(np.sqrt(np.mean((last - etrue[ok]) ** 2)))
    # 列ごと真TVT(overlay用)
    true_col = np.full(nf, np.nan)
    for c in range(nf):
        sel = ins & (cols == c)
        if sel.any():
            true_col[c] = np.nanmean(etrue[sel])
    return dict(case=case, last=last, dtrue=dtrue, etrue=etrue, pred=pred, ok=ok,
                rmse=rmse, persr=persr, n=int(ok.sum()),
                pf=pf, nf=nf, true_col=true_col,
                t_gr=ctx["t_gr"], t_tvt=ctx["t_tvt"], t_mask=ctx["t_mask"].astype(bool),
                h_gr_cols=ctx["h_gr"][H_H:H_H + nf])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa
    except Exception:
        pass

    cases = sorted(R.GEO.keys()) if hasattr(R, "GEO") else \
        sorted(p.name.split("__")[0] for p in (R.INPUT / "train").glob("*__horizontal_well.csv"))
    # まず全井 oracle RMSE を計算して代表選抜(eval点>=200の井に限定)
    with Pool(9) as pool:
        allr = [r for r in pool.map(oracle_one, cases) if r and r["n"] >= 200]
    allr.sort(key=lambda r: r["rmse"])
    n = len(allr)
    print(f"oracle計算 {n}井  RMSE: best{allr[0]['rmse']:.1f} / median{allr[n//2]['rmse']:.1f} / worst{allr[-1]['rmse']:.1f}")
    # 良い3/中位3/悪い3
    pick = [allr[0], allr[1], allr[2],
            allr[n // 2 - 1], allr[n // 2], allr[n // 2 + 1],
            allr[-3], allr[-2], allr[-1]]
    tags = ["良", "良", "良", "中", "中", "中", "難", "難", "難"]

    # ===== Fig1: TVT軌道 3x3 =====
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    for k, (r, tg) in enumerate(zip(pick, tags)):
        ax = axes[k // 3][k % 3]
        x = np.arange(len(r["etrue"]))
        ax.plot(x, r["etrue"], color="green", lw=1.2, label="真TVT")
        ax.plot(x, r["pred"], color="red", lw=1.0, label="oracle-DTW(真level+warp)")
        ax.axhline(r["last"], color="gray", ls="--", lw=0.9, label="persistence")
        ax.set_title(f"[{tg}] {r['case']}  DTW RMSE={r['rmse']:.1f} / pers={r['persr']:.1f}", fontsize=9)
        ax.set_xlabel("eval点 index (MD順)", fontsize=8)
        ax.set_ylabel("TVT (ft)", fontsize=8)
        ax.tick_params(labelsize=7)
        if k == 0:
            ax.legend(fontsize=8, loc="best")
    fig.suptitle("exp083 正しい値域(真level)を与えた時の DTW推論 — 真TVT(緑) vs oracle-DTW(赤) vs persistence(灰)\n"
                 "良(左)→中→難(右)。真levelを与えればwarpが構造を追うが、難井ではwander未追従(=warpの限界)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "fig_oracle_traj.png", dpi=120)
    print(f"-> {OUT/'fig_oracle_traj.png'}")

    # ===== Fig2: GR重ね合わせ(代表6井: 良2/中2/難2) =====
    pick2 = [allr[0], allr[1], allr[n // 2], allr[n // 2 + 1], allr[-2], allr[-1]]
    tags2 = ["良", "良", "中", "中", "難", "難"]
    fig2, axes2 = plt.subplots(2, 3, figsize=(15, 9))
    for k, (r, tg) in enumerate(zip(pick2, tags2)):
        ax = axes2[k // 3][k % 3]
        tv = r["t_tvt"]; tg_gr = r["t_gr"]; tm = r["t_mask"]
        # 型井GR(TVT)曲線(バンド近傍に絞る)
        lo, hi = r["last"] + r["dtrue"] - 40, r["last"] + r["dtrue"] + 40
        sel = tm & (tv >= lo) & (tv <= hi)
        ax.plot(tg_gr[sel], tv[sel], color="steelblue", lw=1.3, label="型井 GR(TVT)")
        # 水平列GRを 予測TVT(赤) / 真TVT(緑) に配置
        pf = r["pf"]; hc = r["h_gr_cols"]; truec = r["true_col"]
        ax.scatter(hc, pf, s=10, color="red", alpha=0.6, label="水平GR@予測TVT(DTW)")
        m2 = np.isfinite(truec)
        ax.scatter(hc[m2], truec[m2], s=10, color="green", alpha=0.5, marker="x", label="水平GR@真TVT")
        ax.invert_yaxis()
        ax.set_title(f"[{tg}] {r['case']}  RMSE={r['rmse']:.1f}", fontsize=9)
        ax.set_xlabel("GR (API)", fontsize=8); ax.set_ylabel("TVT (ft)", fontsize=8)
        ax.tick_params(labelsize=7)
        if k == 0:
            ax.legend(fontsize=7, loc="best")
    fig2.suptitle("exp083 GR重ね合わせ(真level時) — 型井GR曲線(青)に、水平GRを 予測TVT(赤●)/真TVT(緑×) で配置\n"
                  "赤が青曲線に乗る=DTWがGR形状を整合。赤と緑が一致=予測TVTが真TVTに近い",
                  fontsize=11)
    fig2.tight_layout(rect=[0, 0, 1, 0.95])
    fig2.savefig(OUT / "fig_oracle_overlay.png", dpi=120)
    print(f"-> {OUT/'fig_oracle_overlay.png'}")


if __name__ == "__main__":
    main()
