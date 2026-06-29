"""
exp150 step2 — 断層(exp122)× PF発散onset(exp126)の統合分析。

問い(ユーザ): 「PFは逐次予測なので断層に弱い可能性がある。断層位置の分析と PFがどこでズレ始めるかの
分析を統合せよ。」

統合の4つの問い:
  Q1 (井レベル相関) 断層保有井は PF big-miss/発散に偏るか? PF RMSE は throw と相関するか?
  Q2 (位置一致=核心) 発散 onset(PFがズレ始めるMD)は 評価ゾーン断層のMDと一致するか?
      帰無モデル(評価ゾーン内ランダム位置)と比較し、PFが「逐次ゆえ断層で外す」機序を位置で検定。
  Q3 (イベントスタディ) 断層交差を起点に PF gap / mindist を整列平均。throwで層別。断層でgapが跳ねるか。
  Q4 (帰属) 発散の何%が断層で説明できるか / 断層の何%が発散を起こすか / 回復可能性([[exp126]])。

入力: pf_well_summary.csv, pf_traces.parquet (compute.py 産物), exp122/faults/faults.csv,
      exp122/faults/well_fault_counts.csv
出力: stats.json + fig1..fig5 png(日本語ラベル, japanize)
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RNG = np.random.default_rng(12345)


def load():
    summ = pd.read_csv(HERE / "pf_well_summary.csv")
    tr = pd.read_parquet(HERE / "pf_traces.parquet")
    fa = pd.read_csv(ROOT / "EXP" / "exp122" / "faults" / "faults.csv")
    wc = pd.read_csv(ROOT / "EXP" / "exp122" / "faults" / "well_fault_counts.csv")
    return summ, tr, fa, wc


# ----------------------------------------------------------------- Q1 井レベル
def q1_well_level(summ, fa, wc, S):
    wc = wc.rename(columns={"well": "wid"})
    m = summ.merge(wc[["wid", "n_faults", "n_faults_eval", "max_throw"]], on="wid", how="left")
    m[["n_faults", "n_faults_eval", "max_throw"]] = m[["n_faults", "n_faults_eval", "max_throw"]].fillna(0)
    # 評価ゾーン断層の max|throw|(井別)
    fe = fa[fa["in_eval"]].copy()
    fe["athrow"] = fe["throw"].abs()
    mt = fe.groupby("well")["athrow"].max().rename("max_throw_eval")
    m = m.merge(mt, left_on="wid", right_index=True, how="left")
    m["max_throw_eval"] = m["max_throw_eval"].fillna(0.0)
    m["has_eval_fault"] = m["n_faults_eval"] > 0
    m["has_fault"] = m["n_faults"] > 0

    big = m["is_bigmiss"]
    def rate(mask, col):
        return float(m.loc[mask, col].mean())
    S["q1"] = dict(
        n_wells=int(len(m)), n_bigmiss=int(big.sum()),
        base_has_fault=rate(slice(None), "has_fault"),
        base_has_eval_fault=rate(slice(None), "has_eval_fault"),
        bigmiss_has_fault=rate(big, "has_fault"),
        bigmiss_has_eval_fault=rate(big, "has_eval_fault"),
        nonbig_has_eval_fault=rate(~big, "has_eval_fault"),
    )
    # 2x2: big-miss × has_eval_fault, Fisher
    ct = pd.crosstab(big, m["has_eval_fault"]).reindex(index=[True, False], columns=[True, False]).fillna(0)
    tab = np.array([[ct.loc[True, True], ct.loc[True, False]],
                    [ct.loc[False, True], ct.loc[False, False]]])
    odd, p = stats.fisher_exact(tab)
    S["q1"]["fisher_oddsratio"] = round(float(odd), 3)
    S["q1"]["fisher_p"] = float(p)
    # RMSE vs throw 相関(全井, leak-free: faultはground-truth TVT由来だが特徴でなく診断)
    for col in ["max_throw_eval", "n_faults_eval"]:
        rho, pr = stats.spearmanr(m[col], m["pf_rmse"])
        S["q1"][f"spearman_pfrmse_{col}"] = dict(rho=round(float(rho), 3), p=float(pr))
    # eval-fault有無での PF RMSE
    S["q1"]["pfrmse_median_evalfault"] = round(float(m.loc[m.has_eval_fault, "pf_rmse"].median()), 3)
    S["q1"]["pfrmse_median_noevalfault"] = round(float(m.loc[~m.has_eval_fault, "pf_rmse"].median()), 3)

    # ---- figure ----
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    # (a) 断層保有率 bigmiss vs not
    cats = ["全井", "big-miss", "非big-miss"]
    hf = [rate(slice(None), "has_eval_fault"), rate(big, "has_eval_fault"), rate(~big, "has_eval_fault")]
    bars = ax[0].bar(cats, np.array(hf) * 100, color=["gray", "crimson", "steelblue"], edgecolor="k")
    for b, v in zip(bars, hf):
        ax[0].text(b.get_x() + b.get_width() / 2, v * 100, f"{v*100:.0f}%", ha="center", va="bottom")
    ax[0].set_ylabel("評価ゾーン断層を持つ井の割合 (%)")
    ax[0].set_title(f"Q1a 断層保有率\nFisher OR={S['q1']['fisher_oddsratio']} p={p:.2g}")
    # (b) PF RMSE by eval-fault 有無
    d0 = m.loc[~m.has_eval_fault, "pf_rmse"]; d1 = m.loc[m.has_eval_fault, "pf_rmse"]
    ax[1].boxplot([d0, d1], tick_labels=[f"無\n(n={len(d0)})", f"有\n(n={len(d1)})"], showfliers=False)
    ax[1].set_ylabel("PF 井別 RMSE (ft)")
    ax[1].set_title(f"Q1b 評価ゾーン断層と PF RMSE\n中央 {d0.median():.1f} → {d1.median():.1f} ft")
    # (c) scatter pf_rmse vs max eval throw
    sub = m[m.max_throw_eval > 0]
    ax[2].scatter(sub["max_throw_eval"], sub["pf_rmse"], s=14, alpha=0.6, color="darkorange", edgecolor="k", lw=0.3)
    ax[2].set_xlabel("評価ゾーン断層の max|throw| (ft)")
    ax[2].set_ylabel("PF 井別 RMSE (ft)")
    rho = S["q1"]["spearman_pfrmse_max_throw_eval"]["rho"]
    ax[2].set_title(f"Q1c throw と PF RMSE\nSpearman ρ={rho} (断層保有{len(sub)}井)")
    fig.suptitle("Q1 井レベル: 断層は PF 発散をどれだけ説明するか", fontweight="bold")
    fig.tight_layout(); fig.savefig(HERE / "fig1_well_level.png", dpi=130); plt.close(fig)
    return m


# ------------------------------------------------ Q2 位置一致(核心)+ 帰無モデル
def q2_coincidence(summ, fa, S, n_null=4000):
    fe = fa[fa["in_eval"]].copy()
    fe["athrow"] = fe["throw"].abs()
    big = summ[summ["is_bigmiss"]].copy()
    # big-miss かつ 評価ゾーン断層を持つ井
    rows = []
    for _, w in big.iterrows():
        ff = fe[fe["well"] == w["wid"]]
        if len(ff) == 0:
            continue
        fmd = ff["md"].to_numpy()
        athrow = ff["athrow"].to_numpy()
        onset = w["onset_md"]
        # 最近傍評価断層への符号付き距離(fault_md - onset_md)。正=断層は onset の下流(後)。
        di = fmd - onset
        j = int(np.argmin(np.abs(di)))
        rows.append(dict(wid=w["wid"], onset_md=onset, ev_lo=w["ev_md_lo"], ev_hi=w["ev_md_hi"],
                         nearest_fault_md=float(fmd[j]), signed=float(di[j]),
                         absdist=float(abs(di[j])), throw=float(athrow[j]),
                         n_eval_faults=len(ff)))
    co = pd.DataFrame(rows)

    # 帰無モデル: onset をランダムに置いて最近傍断層距離を測る(観測より近ければ「一致は本物」)
    obs_absdist = co["absdist"].to_numpy()
    windows = [20, 50, 100, 200]
    obs_frac = {W: float((obs_absdist <= W).mean()) for W in windows}
    obs_median = float(np.median(obs_absdist))

    # 各井の (lo, hi, fault MD配列) を事前に配列化(iterrows をホットループから排除)
    los = co["ev_lo"].to_numpy(); his = co["ev_hi"].to_numpy()
    fmd_list = [fe.loc[fe.well == w, "md"].to_numpy() for w in co["wid"]]
    # 全 big-miss の onset_frac 経験分布(frac-matched 帰無に使う)
    onset_frac_pool = ((big["onset_md"] - big["ev_md_lo"]) /
                       (big["ev_md_hi"] - big["ev_md_lo"]).clip(lower=1.0)).to_numpy()

    def run_null(sample_onset):
        nf = {W: [] for W in windows}; nm = []
        for _ in range(n_null):
            ds = np.empty(len(co))
            for i in range(len(co)):
                o = sample_onset(i)
                ds[i] = np.min(np.abs(fmd_list[i] - o))
            for W in windows:
                nf[W].append((ds <= W).mean())
            nm.append(np.median(ds))
        return {W: np.array(nf[W]) for W in windows}, np.array(nm)

    # 帰無A: 評価ゾーン上で一様
    nfA, nmA = run_null(lambda i: RNG.uniform(los[i], his[i]))
    # 帰無B: onset_frac を経験分布から(onsetが前方に偏る性質を保持した上でランダム配置)
    nfB, nmB = run_null(lambda i: los[i] + RNG.choice(onset_frac_pool) * (his[i] - los[i]))

    q2 = dict(n_bigmiss_with_eval_fault=int(len(co)),
              obs_median_absdist=round(obs_median, 1),
              nullA_uniform_median_absdist=round(float(nmA.mean()), 1),
              p_median_uniform=float((nmA <= obs_median).mean()),
              nullB_fracmatched_median_absdist=round(float(nmB.mean()), 1),
              p_median_fracmatched=float((nmB <= obs_median).mean()),
              signed_median=round(float(co["signed"].median()), 1),
              frac_fault_after_onset=round(float((co["signed"] >= 0).mean()), 3))
    for W in windows:
        q2[f"obs_frac_within_{W}"] = round(obs_frac[W], 3)
        q2[f"nullA_frac_within_{W}"] = round(float(nfA[W].mean()), 3)
        q2[f"p_within_{W}_uniform"] = float((nfA[W] >= obs_frac[W]).mean())
        q2[f"p_within_{W}_fracmatched"] = float((nfB[W] >= obs_frac[W]).mean())
    S["q2"] = q2
    null_frac = nfA; null_median = nmA  # 図は一様帰無を主に描く
    co.to_csv(HERE / "onset_vs_fault.csv", index=False)

    # ---- figure ----
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    # (a) 符号付き距離 fault_md - onset_md のヒスト(0付近=一致, 正=断層が onset 直後)。±300ftにズーム。
    lim = 300
    sig = co["signed"].to_numpy()
    n_beyond = int((np.abs(sig) > lim).sum())
    ax[0].hist(sig[np.abs(sig) <= lim], bins=np.arange(-lim, lim + 1, 25),
               color="crimson", edgecolor="k", alpha=0.85)
    ax[0].axvspan(-50, 50, color="green", alpha=0.12, label="±50ft(一致帯)")
    ax[0].axvline(0, color="k", lw=1.2)
    ax[0].set_xlabel("最近傍 評価断層MD − onset MD (ft)\n(0=一致 / 正=断層が onset の直後=逐次で外す機序)")
    ax[0].set_ylabel("井数")
    ax[0].legend(fontsize=8)
    ax[0].set_title(f"Q2a onset と断層の位置関係(±{lim}ft, 範囲外{n_beyond}井は非表示)\n"
                    f"±50ft内 {q2['obs_frac_within_50']*100:.0f}% (帰無{q2['nullA_frac_within_50']*100:.0f}%, "
                    f"p={q2['p_within_50_uniform']:.3f})")
    # (b) 窓内割合 観測 vs 帰無
    x = np.arange(len(windows)); ww = 0.38
    obs_v = [obs_frac[W] * 100 for W in windows]
    nul_v = [np.mean(null_frac[W]) * 100 for W in windows]
    ax[1].bar(x - ww/2, obs_v, ww, label="観測 onset", color="crimson", edgecolor="k")
    ax[1].bar(x + ww/2, nul_v, ww, label="帰無(一様onset)", color="0.7", edgecolor="k")
    for xi, (o, p_) in enumerate(zip(obs_v, [q2[f"p_within_{W}_uniform"] for W in windows])):
        ax[1].text(xi - ww/2, o, f"p={p_:.2g}", ha="center", va="bottom", fontsize=8)
    ax[1].set_xticks(x); ax[1].set_xticklabels([f"±{W}ft" for W in windows])
    ax[1].set_ylabel("onset が断層の窓内にある割合 (%)")
    ax[1].set_title("Q2b 断層近傍に発散onsetが集まるか(観測 vs 帰無)")
    ax[1].legend()
    fig.suptitle(f"Q2 位置一致: big-miss かつ評価断層保有 {len(co)}井 — PF発散onsetは断層に乗るか",
                 fontweight="bold")
    fig.tight_layout(); fig.savefig(HERE / "fig2_coincidence.png", dpi=130); plt.close(fig)
    return co


# ------------------------------------------------ Q3 イベントスタディ
def q3_event_study(summ, tr, fa, S, half=300, step=5):
    grid = np.arange(-half, half + 1, step)
    traces = {w: g for w, g in tr.groupby("wid")}
    ran_wids = set(summ["wid"])
    fe = fa[fa["in_eval"] & fa["well"].isin(ran_wids)].copy()
    fe["athrow"] = fe["throw"].abs()

    def window_gap(wid, center, col="gap"):
        g = traces.get(wid)
        if g is None:
            return None
        md = g["md"].to_numpy(); val = g[col].to_numpy()
        x = center + grid
        out = np.full(len(grid), np.nan)
        inb = (x >= md[0]) & (x <= md[-1])
        out[inb] = np.interp(x[inb], md, val)
        return out

    # 断層イベント窓(gap と mindist)
    classes = [("2-3ft", 2, 3), ("3-5ft", 3, 5), (">=5ft", 5, 1e9)]
    gap_by_cls = {}; mind_by_cls = {}
    jump_rows = []
    all_gap = []
    for name, lo, hi in classes:
        sub = fe[(fe["athrow"] >= lo) & (fe["athrow"] < hi)]
        gs = []; ms = []
        for _, r in sub.iterrows():
            wg = window_gap(r["well"], r["md"], "gap")
            wm = window_gap(r["well"], r["md"], "mindist")
            if wg is not None:
                gs.append(wg); ms.append(wm); all_gap.append(wg)
                pre = np.nanmean(wg[(grid >= -150) & (grid < 0)])
                post = np.nanmean(wg[(grid > 0) & (grid <= 150)])
                jump_rows.append(dict(well=r["well"], md=r["md"], throw=r["athrow"],
                                      cls=name, pre=pre, post=post, jump=post - pre))
        gap_by_cls[name] = (np.nanmean(np.array(gs), axis=0) if gs else None, len(gs))
        mind_by_cls[name] = (np.nanmean(np.array(ms), axis=0) if ms else None)

    # 対照: 断層から≥half離れた評価ゾーンのランダム点
    ctrl = []
    for wid in fe["well"].unique():
        g = traces.get(wid)
        if g is None:
            continue
        md = g["md"].to_numpy()
        fmds = fe.loc[fe.well == wid, "md"].to_numpy()
        cand = md[(md > md[0] + half) & (md < md[-1] - half)]
        cand = cand[np.array([np.min(np.abs(c - fmds)) > half for c in cand])] if len(fmds) else cand
        if len(cand):
            for c in RNG.choice(cand, size=min(3, len(cand)), replace=False):
                wg = window_gap(wid, c, "gap")
                if wg is not None:
                    ctrl.append(wg)
    ctrl_mean = np.nanmean(np.array(ctrl), axis=0) if ctrl else None

    jr = pd.DataFrame(jump_rows)
    rho, pr = stats.spearmanr(jr["throw"], jr["jump"]) if len(jr) > 3 else (np.nan, np.nan)
    # in-bigmiss vs throw の連続相関(検証指摘: 連続のthrow勾配は有意でない)
    rho_ib, pr_ib = stats.spearmanr(jr["throw"], (jr["jump"] > 0).astype(int))
    # mindist の pre/post(>=5ft): 「真が雲を離れる」は典型でなく ~1/3 の裾効果(検証指摘)
    big5 = fe[fe["athrow"] >= 5]
    mpre, mpost = [], []
    for _, r in big5.iterrows():
        wm = window_gap(r["well"], r["md"], "mindist")
        if wm is None:
            continue
        a = np.nanmean(wm[(grid >= -150) & (grid < 0)])
        b = np.nanmean(wm[(grid > 0) & (grid <= 150)])
        if np.isfinite(a) and np.isfinite(b):
            mpre.append(a); mpost.append(b)
    mpre, mpost = np.array(mpre), np.array(mpost)
    S["q3"] = dict(
        n_eval_faults_used=int(len(jr)),
        jump_median_ft=round(float(jr["jump"].median()), 2),
        jump_pre_median=round(float(jr["pre"].median()), 2),
        jump_post_median=round(float(jr["post"].median()), 2),
        spearman_throw_jump=dict(rho=round(float(rho), 3), p=float(pr)),
        spearman_throw_diverges=dict(rho=round(float(rho_ib), 3), p=float(pr_ib)),
        jump_median_by_class={name: round(float(jr.loc[jr.cls == name, "jump"].median()), 2)
                              for name, _, _ in classes},
        ctrl_mean_gap=round(float(np.nanmean(ctrl_mean)), 2) if ctrl_mean is not None else None,
        mindist_ge5_pre_mean=round(float(mpre.mean()), 2) if len(mpre) else None,
        mindist_ge5_post_mean=round(float(mpost.mean()), 2) if len(mpost) else None,
        mindist_ge5_pre_median=round(float(np.median(mpre)), 2) if len(mpre) else None,
        mindist_ge5_post_median=round(float(np.median(mpost)), 2) if len(mpost) else None,
        mindist_ge5_frac_post_gt3=round(float((mpost > 3).mean()), 3) if len(mpost) else None,
        by_class={name: dict(n=gap_by_cls[name][1]) for name, _, _ in classes},
    )
    jr.to_csv(HERE / "fault_gap_jump.csv", index=False)

    # ---- figure ----
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    colors = {"2-3ft": "gold", "3-5ft": "darkorange", ">=5ft": "crimson"}
    for name, _, _ in classes:
        mean, ncnt = gap_by_cls[name]
        if mean is not None:
            ax[0].plot(grid, mean, color=colors[name], lw=2, label=f"{name} (n={ncnt})")
    if ctrl_mean is not None:
        ax[0].plot(grid, ctrl_mean, color="gray", lw=1.8, ls="--", label=f"対照(断層なし点 n={len(ctrl)})")
    ax[0].axvline(0, color="k", lw=1, ls=":")
    ax[0].set_xlabel("断層交差からの相対MD (ft)"); ax[0].set_ylabel("PF gap = |予測−真| 平均 (ft)")
    ax[0].set_title("Q3a 断層を起点に整列した PF誤差\n(逐次PFが断層throwを追えず gap が段差)")
    ax[0].legend(fontsize=8)
    # (b) mindist 整列(真が雲を離れるか)
    for name, _, _ in classes:
        mm = mind_by_cls[name]
        if mm is not None:
            ax[1].plot(grid, mm, color=colors[name], lw=2, label=name)
    ax[1].axvline(0, color="k", lw=1, ls=":"); ax[1].axhline(3, color="g", lw=1, ls="--", label="NEAR=3ft")
    ax[1].set_xlabel("断層交差からの相対MD (ft)"); ax[1].set_ylabel("mindist 平均 (真に最も近い粒子, ft)")
    f3 = S["q3"].get("mindist_ge5_frac_post_gt3")
    ax[1].set_title(f"Q3b 断層で真は粒子雲を離れるか(>=5ft)\n平均 {S['q3'].get('mindist_ge5_pre_mean')}→"
                    f"{S['q3'].get('mindist_ge5_post_mean')} だが中央は低位({S['q3'].get('mindist_ge5_pre_median')}→"
                    f"{S['q3'].get('mindist_ge5_post_median')})=離脱は~{f3*100:.0f}%の裾効果")
    ax[1].legend(fontsize=8)
    # (c) throw vs gap jump
    ax[2].scatter(jr["throw"], jr["jump"], s=18, alpha=0.6, color="purple", edgecolor="k", lw=0.3)
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set_xlabel("断層 |throw| (ft)"); ax[2].set_ylabel("gap段差 = post150 − pre150 (ft)")
    ax[2].set_title(f"Q3c throwが大きいほど外すか\nSpearman ρ={S['q3']['spearman_throw_jump']['rho']} "
                    f"p={pr:.2g} (n={len(jr)})")
    fig.suptitle("Q3 イベントスタディ: 断層交差で PF誤差は跳ねるか", fontweight="bold")
    fig.tight_layout(); fig.savefig(HERE / "fig3_event_study.png", dpi=130); plt.close(fig)
    return jr


# ------------------------------------------------ Q4 帰属
def q4_attribution(summ, co, fa, jr, S):
    big = summ[summ["is_bigmiss"]]
    nbig = len(big)
    fe = fa[fa["in_eval"]].copy(); fe["athrow"] = fe["throw"].abs()
    # 発散の帰属: onset が評価断層の窓内か(±WINで段階的に)
    attr = {}
    for W in [50, 100, 200]:
        n_expl = int((co["absdist"] <= W).sum())
        attr[f"bigmiss_fault_explained_within_{W}"] = n_expl
        attr[f"frac_bigmiss_fault_explained_within_{W}"] = round(n_expl / nbig, 3)
    attr["n_bigmiss"] = nbig
    attr["n_bigmiss_no_eval_fault"] = int(nbig - len(co))
    attr["frac_bigmiss_no_eval_fault"] = round((nbig - len(co)) / nbig, 3)

    # 断層側: 評価断層のうち発散onsetを伴う/gap段差を起こす割合(throw別)
    big_wids = set(big["wid"])
    fe["in_bigmiss_well"] = fe["well"].isin(big_wids)
    # 各評価断層に対し、その井のonsetが±100ftにあるか
    onset_by_wid = dict(zip(big["wid"], big["onset_md"]))
    def near_onset(r):
        o = onset_by_wid.get(r["well"])
        return (o is not None) and (abs(r["md"] - o) <= 100)
    fe["near_onset"] = fe.apply(near_onset, axis=1)
    by_throw = {}
    for name, lo, hi in [("2-3ft", 2, 3), ("3-5ft", 3, 5), (">=5ft", 5, 1e9)]:
        sub = fe[(fe["athrow"] >= lo) & (fe["athrow"] < hi)]
        by_throw[name] = dict(n=int(len(sub)),
                              frac_in_bigmiss_well=round(float(sub["in_bigmiss_well"].mean()), 3),
                              frac_near_onset=round(float(sub["near_onset"].mean()), 3))
    attr["fault_to_divergence_by_throw"] = by_throw
    # gap段差の中央(throw別)
    if len(jr):
        attr["jump_median_by_class"] = {c: round(float(jr.loc[jr.cls == c, "jump"].median()), 2)
                                        for c in jr["cls"].unique()}
    S["q4"] = attr

    # ---- figure ----
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    # (a) big-miss の帰属(円グラフ風 stacked bar)
    nf_within100 = attr["bigmiss_fault_explained_within_100"]
    has_fault_far = len(co) - nf_within100
    no_fault = nbig - len(co)
    parts = [nf_within100, has_fault_far, no_fault]
    labels = [f"断層で説明\n(onset±100ft内)\n{nf_within100}井",
              f"評価断層は有るが\nonsetと離れる\n{has_fault_far}井",
              f"評価断層なし\n{no_fault}井"]
    ax[0].bar([0], [parts[0]], color="crimson", edgecolor="k", label=labels[0])
    ax[0].bar([0], [parts[1]], bottom=[parts[0]], color="orange", edgecolor="k", label=labels[1])
    ax[0].bar([0], [parts[2]], bottom=[parts[0]+parts[1]], color="steelblue", edgecolor="k", label=labels[2])
    ax[0].set_xticks([]); ax[0].set_ylabel("big-miss(発散)井数")
    ax[0].set_title(f"Q4a 発散{nbig}井の帰属\n断層説明 {nf_within100}井={nf_within100/nbig*100:.0f}% / "
                    f"断層なし {no_fault}井={no_fault/nbig*100:.0f}%")
    ax[0].legend(loc="upper right", fontsize=8)
    # (b) 断層→発散(throw別 in-bigmiss / near-onset)
    names = list(by_throw.keys())
    x = np.arange(len(names)); ww = 0.38
    ax[1].bar(x - ww/2, [by_throw[n]["frac_in_bigmiss_well"]*100 for n in names], ww,
              color="orange", edgecolor="k", label="発散井の中にある")
    ax[1].bar(x + ww/2, [by_throw[n]["frac_near_onset"]*100 for n in names], ww,
              color="crimson", edgecolor="k", label="onset±100ftにある")
    for xi, n in enumerate(names):
        ax[1].text(xi, 2, f"n={by_throw[n]['n']}", ha="center", fontsize=8)
    ax[1].set_xticks(x); ax[1].set_xticklabels(names)
    ax[1].set_ylabel("評価断層のうち該当する割合 (%)")
    ax[1].set_title("Q4b 評価断層は発散を起こすか(throw別)")
    ax[1].legend(fontsize=8)
    fig.suptitle("Q4 帰属: 断層と PF発散の双方向の説明力", fontweight="bold")
    fig.tight_layout(); fig.savefig(HERE / "fig4_attribution.png", dpi=130); plt.close(fig)


# ------------------------------------------------ fig5 代表例
def fig5_examples(summ, tr, fa, co):
    # onset が大throw評価断層に最も近い井を3つ
    ex = co.sort_values(["throw"], ascending=False)
    ex = ex[ex["absdist"] <= 150].head(3)
    if len(ex) == 0:
        ex = co.sort_values("absdist").head(3)
    sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
    import pf_core as pf
    traces = {w: g for w, g in tr.groupby("wid")}
    fe = fa[fa["in_eval"]].copy()
    n = len(ex)
    fig, axes = plt.subplots(n, 1, figsize=(12, 3.2 * n), squeeze=False)
    for ax, (_, r) in zip(axes[:, 0], ex.iterrows()):
        wid = r["wid"]
        g = traces[wid]
        hw, _ = pf.load_well(wid)
        evm = hw["TVT_input"].isna().values
        md_t = hw["MD"].values[evm]; tvt_t = hw["TVT"].values[evm]
        ax2 = ax.twinx()
        ax.plot(g["md"], g["gap"], color="crimson", lw=1.2, label="PF gap=|予測−真|")
        ax2.plot(md_t, tvt_t, color="navy", lw=1.0, alpha=0.7, label="真 TVT")
        ax.axvline(r["onset_md"], color="green", lw=1.5, ls="--", label="発散 onset")
        for fmd, th in zip(fe.loc[fe.well == wid, "md"], fe.loc[fe.well == wid, "throw"]):
            ax.axvline(fmd, color="purple", lw=1.5, ls=":")
            ax.text(fmd, ax.get_ylim()[1]*0.9, f"断層 throw={th:+.1f}", color="purple", fontsize=8, rotation=90, va="top")
        ax.set_ylabel("PF gap (ft)", color="crimson"); ax2.set_ylabel("真 TVT (ft)", color="navy")
        ax.set_xlabel("MD (ft)")
        ax.set_title(f"{wid}  onset MD={r['onset_md']:.0f} / 最近傍断層 throw={r['throw']:.1f}ft "
                     f"距離={r['signed']:+.0f}ft  (PF RMSE={summ.loc[summ.wid==wid,'pf_rmse'].iloc[0]:.1f})")
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    fig.suptitle("Q5 代表例: 発散onsetと断層交差・真TVT段差の対応", fontweight="bold")
    fig.tight_layout(); fig.savefig(HERE / "fig5_examples.png", dpi=130); plt.close(fig)


def main():
    summ, tr, fa, wc = load()
    S = {}
    m = q1_well_level(summ, fa, wc, S)
    co = q2_coincidence(summ, fa, S)
    jr = q3_event_study(summ, tr, fa, S)
    q4_attribution(summ, co, fa, jr, S)
    fig5_examples(summ, tr, fa, co)
    with open(HERE / "stats.json", "w") as fh:
        json.dump(S, fh, ensure_ascii=False, indent=2)
    print(json.dumps(S, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
