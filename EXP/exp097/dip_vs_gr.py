"""
exp097 dip誤差 vs GR補正力の分離計測。

各ステップの予測誤差変化は厳密分解できる(pos空間, Z相殺):
   ΔE_i = motion_i + pull_i ,  motion_i=(rate_i - dip_true_i)*ΔMD ,  pull_i=GRによる移動
 - dip_true_i = (pos_true[i]-pos_true[i-1])/ΔMD  (pos=TVT+Z の真の傾き)
 - rate_i     = PFのdip推定(粒子平均)
 - dip_err_i  = rate_i - dip_true_i  (運動モデルのdipズレ)
 - gsens_i    = |g'(pred)|/gs        (GR感度: 位置1ft誤差→GR何σ. 大=GRが誤差を感じ取れる=補正可能)
 - restoring_i= -sign(E_{i-1})*pull_i (>0: GRが誤差を縮めた)

切り分け: 失敗(発散/過剰移動)はdip誤差が大きいからか、GRが補正できない(gsens低/pull不発)からか。
  - 大dip誤差ステップで「直る/直らない」を分ける要因 = gsens か?
  - per-well: 失敗井 vs 良好井で、dip誤差の大きさ と GR補正力 のどちらが違うか。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp097/dip_vs_gr.py
"""
from __future__ import annotations
import sys, glob
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy import stats

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP/exp097")); sys.path.insert(0, str(ROOT / "viz/PF_viz"))
import pf_core as pf  # noqa
from micro import setup  # noqa
MOM, VN, PN, RP, RR, RESAMP = pf.MOM, pf.VN, pf.PN, pf.RP, pf.RR, pf.RESAMP


def traced(S, seed, N=400):
    tw_tvt, tw_gr, gs = S["tw_tvt"], S["tw_gr"], S["gs"]
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    true = S["tvt_true"]; n = len(md_v)
    pos_true = true + z_v
    rng = np.random.default_rng(seed)
    pos = (S["last_tvt"] + S["last_Z"]) + 2.0 * rng.standard_normal(N)
    rate = S["ir"] + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N
    motion = np.empty(n); pull = np.empty(n); dip_err = np.empty(n); gsens = np.empty(n)
    E = np.empty(n); prev = S["last_MD"]
    pos_true_prev = S["last_tvt"] + S["last_Z"]
    pred_prev = S["last_tvt"]
    for i in range(n):
        dms = max(md_v[i] - prev, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dms + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos = tvt_p + z_v[i]
        prop = float(np.dot(w, tvt_p))
        rate_m = float(np.dot(w, rate))
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)
        w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        if 1.0 / (w ** 2).sum() < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
        pred = float(np.dot(w, pos - z_v[i]))
        dip_true = (pos_true[i] - pos_true_prev) / dms
        dip_err[i] = rate_m - dip_true
        motion[i] = dip_err[i] * dms
        pull[i] = pred - prop
        gp = (np.interp(pred + 1.0, tw_tvt, tw_gr) - np.interp(pred - 1.0, tw_tvt, tw_gr)) / 2.0
        gsens[i] = abs(gp) / gs
        E[i] = pred - true[i]
        pos_true_prev = pos_true[i]; pred_prev = pred; prev = md_v[i]
    return dict(motion=motion, pull=pull, dip_err=dip_err, gsens=gsens, E=E,
                rmse=float(np.sqrt(np.mean(E ** 2))))


def process(args):
    wid, mode = args
    try:
        S = setup(wid)
    except Exception:
        return None
    true = S["tvt_true"]; n = len(true)
    if mode == "diverge":
        best = None
        for s in range(6):
            r = traced(S, s)
            if best is None or r["rmse"] > best["rmse"]:
                best = r
        r = best
    else:
        r = traced(S, 0)
    E = r["E"]; Eprev = np.concatenate([[0.0], E[:-1]])
    dE = E - Eprev
    restoring = -np.sign(Eprev) * r["pull"]
    agg = dict(wid=wid, mode=mode, rmse=r["rmse"],
               sum_abs_motion=float(np.sum(np.abs(r["motion"]))),
               sum_motion=float(np.sum(r["motion"])),
               sum_pull=float(np.sum(r["pull"])),
               sum_restoring=float(np.sum(restoring)),
               mean_abs_diperr=float(np.mean(np.abs(r["dip_err"]))),
               med_gsens=float(np.median(r["gsens"])),
               final_absE=float(abs(E[-1])),
               decomp_resid=float(abs(E[-1]) - abs(np.sum(r["motion"]) + np.sum(r["pull"]))))
    # 高motionステップの corrected/uncorrected 別 gsens
    am = np.abs(r["motion"]); thr = np.quantile(am, 0.8)
    hi = am > thr
    corr = hi & (np.abs(E) < np.abs(Eprev))     # |E|縮小=直った
    unc = hi & (np.abs(E) >= np.abs(Eprev))
    agg["gsens_corr_hi"] = float(np.median(r["gsens"][corr])) if corr.sum() > 5 else np.nan
    agg["gsens_unc_hi"] = float(np.median(r["gsens"][unc])) if unc.sum() > 5 else np.nan
    # pooled step用に間引き
    step = dict(motion=r["motion"], pull=r["pull"], gsens=r["gsens"],
                E=E, Eprev=Eprev, dE=dE, restoring=restoring,
                absmot=am, corrected=(np.abs(E) < np.abs(Eprev)).astype(int))
    return agg, step


def main():
    m = pd.read_csv(ROOT / "EXP/exp096/well_metrics.csv")
    ez = pd.read_csv(ROOT / "EXP/exp097/easy_overmove.csv")
    diverge = m[m.frac_seed_div > 0.3].nlargest(50, "pf_rmse").wid.tolist()
    good = m[(m.frac_seed_div == 0) & (m.pf_rmse < 5)].sample(50, random_state=1).wid.tolist()
    easy_over = ez[(ez.grp == "easy") & (ez.overmove > 1.8)].nlargest(40, "rmse_base").wid.tolist()
    args = [(w, "diverge") for w in diverge] + [(w, "good") for w in good] + [(w, "easy_over") for w in easy_over]
    print(f"tracing {len(args)} wells ...")
    with Pool(8) as p:
        res = [x for x in p.map(process, args) if x is not None]
    A = pd.DataFrame([a for a, _ in res])
    A.to_csv(ROOT / "EXP/exp097/dip_vs_gr_well.csv", index=False)

    # 分解の妥当性
    print(f"\n分解 ΔE=motion+pull の整合(|final E|-|Σmotion+Σpull|) median残差 = {A.decomp_resid.abs().median():.2f}ft (≈0なら妥当)")

    # GR補正効率
    A["corr_eff"] = (A.sum_restoring / A.sum_abs_motion).clip(-1, 1)
    print("\n=== group別(中央値) ===")
    print(f"{'group':10s} {'rmse':>6} {'|dip_err|':>9} {'gsens':>7} {'Σ|motion|':>10} {'corr_eff':>9} {'gsens_corr/unc(高motion時)':>22}")
    for g in ["good", "easy_over", "diverge"]:
        s = A[A["mode"] == g]
        print(f"{g:10s} {s.rmse.median():>6.1f} {s.mean_abs_diperr.median():>9.4f} {s.med_gsens.median():>7.3f} "
              f"{s.sum_abs_motion.median():>10.0f} {s.corr_eff.median():>9.2f} "
              f"{s.gsens_corr_hi.median():>10.3f}/{s.gsens_unc_hi.median():<10.3f}")

    # どちらが失敗を説明? (全well: rmse vs dip誤差 と GR補正力)
    print("\n=== rmse を説明: dip誤差 vs GR補正力 (Spearman, 全well) ===")
    for c in ["mean_abs_diperr", "sum_abs_motion", "med_gsens", "corr_eff"]:
        print(f"  ρ(rmse, {c:16s}) = {stats.spearmanr(A[c], A.rmse).statistic:+.3f}")
    # 偏相関: dip誤差を制御してGR補正力 / 逆
    def partial(a, b, ctrl):
        ra = A[a] - np.polyval(np.polyfit(A[ctrl], A[a], 1), A[ctrl])
        rb = A[b] - np.polyval(np.polyfit(A[ctrl], A[b], 1), A[ctrl])
        return stats.spearmanr(ra, rb).statistic
    print(f"  partial ρ(rmse, corr_eff | sum_abs_motion) = {partial('rmse','corr_eff','sum_abs_motion'):+.3f}")
    print(f"  partial ρ(rmse, sum_abs_motion | corr_eff) = {partial('rmse','sum_abs_motion','corr_eff'):+.3f}")
    print(f"  partial ρ(rmse, med_gsens | sum_abs_motion) = {partial('rmse','med_gsens','sum_abs_motion'):+.3f}")

    # pooled step: 高motionで corrected vs not の gsens
    MOT = np.concatenate([s["absmot"] for _, s in res])
    GS = np.concatenate([s["gsens"] for _, s in res])
    COR = np.concatenate([s["corrected"] for _, s in res])
    thr = np.quantile(MOT, 0.8)
    hi = MOT > thr
    print(f"\n=== pooled step: 高motion(上位20%, |motion|>{thr:.3f}) で 直った vs 直らない の gsens ===")
    print(f"  corrected   steps: n={int((hi&(COR==1)).sum())}, median gsens={np.median(GS[hi&(COR==1)]):.3f}")
    print(f"  uncorrected steps: n={int((hi&(COR==0)).sum())}, median gsens={np.median(GS[hi&(COR==0)]):.3f}")
    print(f"  → 直ったステップのgsensが高ければ『GR感度が補正可否を分ける』")

    # ============ 図 ============
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.0))
    # (1) per-well: x=dip drift, y=corr_eff, color=rmse
    ax = axs[0]
    sc = ax.scatter(A.sum_abs_motion, A.corr_eff, c=np.log10(A.rmse.clip(lower=1)), cmap="viridis", s=28)
    plt.colorbar(sc, ax=ax, label="log10 rmse")
    ax.set_xlabel("Σ|motion| = dip誤差ドリフトの累積"); ax.set_ylabel("GR補正効率 corr_eff")
    ax.set_title("① 失敗(明色)は corr_eff 低(=GR補正不発)側に集中?", fontweight="bold"); ax.grid(alpha=0.25)
    # (2) group別 gsens(中央値)
    ax = axs[1]
    grps = ["good", "easy_over", "diverge"]
    gv = [A[A["mode"] == g].med_gsens.median() for g in grps]
    dv = [A[A["mode"] == g].mean_abs_diperr.median() for g in grps]
    x = np.arange(3); wbar = 0.35
    ax.bar(x - wbar/2, gv, wbar, color="#ff8c1a", label="GR感度 gsens(中央)")
    ax2 = ax.twinx(); ax2.bar(x + wbar/2, dv, wbar, color="#1f77b4", label="|dip誤差|(中央)")
    ax.set_xticks(x); ax.set_xticklabels(["良好", "過剰移動", "発散"])
    ax.set_ylabel("gsens [σ/ft]", color="#ff8c1a"); ax2.set_ylabel("|dip_err| [TVT/MD]", color="#1f77b4")
    ax.set_title("② 失敗井は gsens低・dip誤差は?", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)
    # (3) pooled 高motion: corrected vs not の gsens 分布
    ax = axs[2]
    ax.hist(GS[hi & (COR == 1)], bins=40, range=(0, 1.5), alpha=0.6, color="#4caf50", density=True, label=f"直った(med {np.median(GS[hi&(COR==1)]):.2f})")
    ax.hist(GS[hi & (COR == 0)], bins=40, range=(0, 1.5), alpha=0.6, color="#c0504d", density=True, label=f"直らない(med {np.median(GS[hi&(COR==0)]):.2f})")
    ax.set_xlabel("GR感度 gsens [σ/ft]"); ax.set_ylabel("密度")
    ax.set_title("③ 大dip誤差ステップ: 直る方がgsens高い?", fontweight="bold"); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(ROOT / "EXP/exp097/fig8_dip_vs_gr.png", dpi=140); plt.close(fig)
    print("\nsaved dip_vs_gr_well.csv, fig8_dip_vs_gr.png")


if __name__ == "__main__":
    main()
