"""
exp151 step2 — 無断層 PF発散(196井)の機序を onset局所診断で切り分け、内訳・トリガー・可約性を出す。

確立した枠組み(step1/1b):
  ・許容条件(普遍・背景定数): GRはTVTを局在化できない(posterior≈一様, p_near≈3%)。発散井≒非発散井で同一
    → 発散の判別子でない。これがあるから motion が漂流『できる』(GRの手綱が無い)。
  ・では何が特定井を発散させるか(トリガー)= motion漂流/seed不安定(frac_seed_div等)。GR欠損は無関係。
  ・onsetでの真の姿: 真TVTは型井GRに合う(z_true小)・GR的にほぼ最良(ltrue/max高)だが非局在(p_near≈0)
    = map失敗でも誤誘導でもなく『過少決定(under-determination)』。motionが空白を埋めて一方向に漂流。

本script: 196井を機序ラベルに分類(R参照劣化 / M誤誘導 / U過少決定+motion漂流[GR欠損/GR平坦])、内訳・
可約/不可約・トリガーのleak-free判別力・可約性の証拠(PF vs persistence)を集計し図示。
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

# 機序しきい値(step1分布から: z_true med0.27/p90 0.49, ltrue/max med0.95/p10 0.86, gr_nan med0.27)
Z_MAP = 0.6        # 真TVTでGRが型井に合わない(>p93)=参照劣化
LT_LOW = 0.85      # 真がGR的に最良でない(<p10)=誤誘導の必要条件
FOLLOW = 0.5       # PFがGR最良(誤)方向へ動いた
DBEST = 100.0      # GR最良が真から遠い
GR_ABSENT = 0.4    # GR欠損が多い(motion盲目)


def classify_row(r):
    if r["z_true_on"] > Z_MAP:
        return "R_map参照劣化"
    if (r["ltrue_max_on"] < LT_LOW) and (r["pred_follow_gr_on"] > FOLLOW) and (r["dist_best_on"] > DBEST):
        return "M_GR誤誘導"
    # 残り = 過少決定+motion漂流。GR欠損か平坦かでサブ分け
    if r["gr_nan_on"] > GR_ABSENT:
        return "U_欠損→motion盲目"
    return "U_平坦→motion漂流"


def main():
    diag = pd.read_csv(HERE / "onset_diag.csv")
    base = pd.read_csv(HERE / "baseline_diag.csv")
    merged = pd.read_csv(ROOT / "EXP" / "exp097" / "merged.csv")
    nf = diag[~diag["is_fault"]].copy()
    nf = nf.merge(merged[["wid", "pf_rmse", "persist_rmse", "pf_minus_pers", "frac_seed_div",
                          "pos_range_eval", "pos_extrap_rmse", "dip_mismatch", "gr_match_oracle",
                          "frac_argmax_far", "gr_nan_frac_ev", "dominance"]], on="wid", how="left")
    nf["mech"] = nf.apply(classify_row, axis=1)
    nf.to_csv(HERE / "mechanism_labels.csv", index=False)

    order = ["U_平坦→motion漂流", "U_欠損→motion盲目", "M_GR誤誘導", "R_map参照劣化"]
    counts = {m: int((nf.mech == m).sum()) for m in order}
    N = len(nf)
    S = dict(n_nonfault_bigmiss=N, mech_counts=counts,
             mech_frac={m: round(counts[m] / N, 3) for m in order})
    # 過少決定(U)= 圧倒的, 可約/不可約
    n_under = counts["U_平坦→motion漂流"] + counts["U_欠損→motion盲目"]
    S["under_determination_frac"] = round(n_under / N, 3)

    # 許容条件の普遍性(背景定数): baseline bigmiss vs 非bigmiss
    b = base[base.is_bigmiss]; nb = base[~base.is_bigmiss]
    S["permissive_universal"] = dict(
        p_near_bigmiss=round(float(b.p_near.median()), 4), p_near_nonbig=round(float(nb.p_near.median()), 4),
        sdpost_rel_bigmiss=round(float(b.sd_post_rel.median()), 4), sdpost_rel_nonbig=round(float(nb.sd_post_rel.median()), 4),
        z_true_bigmiss=round(float(b.z_true.median()), 4), z_true_nonbig=round(float(nb.z_true.median()), 4))

    # onset診断プロファイル
    S["onset_profile_median"] = {c: round(float(nf[c].median()), 3) for c in
                                 ["z_true_on", "ltrue_max_on", "p_near_on", "sd_post_rel_on",
                                  "dist_best_on", "gr_nan_on", "pred_follow_gr_on"]}

    # トリガー: 何が発散を判別するか(全649無断層井で Spearman→bigmiss)
    mm = merged.copy()
    fa = pd.read_csv(ROOT / "EXP" / "exp122" / "faults" / "faults.csv")
    ef = set(fa[fa.in_eval].well)
    mm = mm[~mm.wid.isin(ef)].copy()
    mm["bm"] = mm.wid.isin(set(diag.wid)).astype(int)
    trig_cols = ["frac_seed_div", "frac_argmax_far", "gr_match_oracle", "pos_range_eval",
                 "pos_extrap_rmse", "dip_mismatch", "dominance", "gr_nan_frac_ev"]
    trig = {}
    for c in trig_cols:
        rho, p = stats.spearmanr(mm[c], mm["bm"])
        trig[c] = dict(rho=round(float(rho), 3), p=float(p))
    S["divergence_triggers_spearman"] = trig

    # 可約性の証拠: 196でPF vs persistence(両方悪い=単純横引きでは直らない=gate/shrink要)
    S["reducibility"] = dict(
        pf_rmse_med=round(float(nf.pf_rmse.median()), 2),
        persist_rmse_med=round(float(nf.persist_rmse.median()), 2),
        pf_minus_pers_med=round(float(nf.pf_minus_pers.median()), 2),
        frac_pf_worse_than_pers=round(float((nf.pf_minus_pers > 0).mean()), 3),
        frac_pf_worse_by_5ft=round(float((nf.pf_minus_pers > 5).mean()), 3))

    # --- 検証反映①: z_true は『幅』は普遍だが真でのfit は発散井で僅かに悪い(MWU) ---
    mw = stats.mannwhitneyu(base.loc[base.is_bigmiss, "z_true"], base.loc[~base.is_bigmiss, "z_true"])
    S["permissive_universal"]["z_true_mwu_p"] = float(mw.pvalue)
    S["permissive_universal"]["note"] = ("p_near/sd_post_rel(局在の幅)は発散≒非発散で普遍。"
                                          "z_true(真でのGR fit)のみ発散井で僅かに悪い(MWU有意)が0.276床に対し微小。")
    # --- 検証反映②: frac_seed_div は循環(PF発散の代理)。leak-free に限った判別力ランキング ---
    leakfree = {c: trig[c] for c in trig if c != "frac_seed_div"}
    S["divergence_triggers_note"] = ("frac_seed_div(rho0.28)は最強だが循環(seed RMSE散布=PF発散の代理)。"
                                     "leak-freeに限るとGR-map劣化(frac_argmax_far0.19/gr_match_oracle0.18)が"
                                     "motion/prior(pos_range0.14)を僅かに上回る。GR欠損は無関係(-0.03)。全て弱い(max0.19)。")
    S["leakfree_trigger_top"] = sorted(leakfree.items(), key=lambda kv: -kv[1]["rho"])[0]
    # --- 検証反映③: motion確認 (一方向momentum・GR-noise追従でない) ---
    tr = pd.read_parquet(HERE / "onset_traces.parquet")
    tnf = tr[tr.wid.isin(set(nf.wid))]
    lag1, decouple, oneside = [], [], []
    for wid, g in tnf.groupby("wid"):
        g = g.sort_values("rel_md")
        post = g[(g.rel_md >= 0) & (g.rel_md <= 300)]
        if len(post) < 8:
            continue
        dpr = np.diff(post.pred_rel.to_numpy())
        if len(dpr) > 3 and dpr.std() > 1e-6:
            lag1.append(np.corrcoef(dpr[:-1], dpr[1:])[0, 1])
            ddb = np.diff(post.dist_best.to_numpy())
            if ddb.std() > 1e-6:
                decouple.append(np.corrcoef(dpr, ddb)[0, 1])
        pr = post.pred_rel.to_numpy()
        s0 = np.sign(pr[len(pr)//4] - pr[0]) or 1.0
        oneside.append(float(np.mean(np.sign(np.diff(pr)) == s0)))
    S["motion_confirmation"] = dict(
        dpred_lag1_autocorr_med=round(float(np.nanmedian(lag1)), 3),
        corr_dpred_vs_dGRbest_med=round(float(np.nanmedian(decouple)), 3),
        drift_one_sided_frac_med=round(float(np.nanmedian(oneside)), 3),
        note="d(pred_rel)のlag1自己相関高=滑らかなmomentum ramp。d(pred_rel)とd(GR-best)は無相関=GR-noise追従でない。")

    json.dump(S, open(HERE / "stats.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(S, ensure_ascii=False, indent=2))

    # ============ 図 ============
    # fig1: 許容条件(普遍) + onsetプロファイル
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(3); w = 0.38
    bvals = [b.p_near.median(), b.sd_post_rel.median(), b.z_true.median()]
    nbvals = [nb.p_near.median(), nb.sd_post_rel.median(), nb.z_true.median()]
    ax[0].bar(x - w/2, bvals, w, label="発散(big-miss)井", color="crimson", edgecolor="k")
    ax[0].bar(x + w/2, nbvals, w, label="非発散井", color="steelblue", edgecolor="k")
    ax[0].axhline(0.289, color="gray", ls="--", lw=1, label="一様分布のsd_post_rel(=0.29)")
    ax[0].set_xticks(x); ax[0].set_xticklabels(["p_near\n(真±10ft)", "sd_post_rel\n(/型井幅)", "z_true\n(真でのGR残差)"])
    ax[0].set_ylabel("中央値"); ax[0].legend(fontsize=8)
    ax[0].set_title("Q1a 許容条件=GR非局在は『普遍』(発散≒非発散)\nposterior≈一様→GRはTVTを絞れない=背景定数")
    prof = S["onset_profile_median"]
    labs = ["z_true\n(小=真は\nmapに合う)", "ltrue/max\n(高=真は\nGR最良)", "p_near\n(≈0=非局在)",
            "sd_post_rel\n(≈一様)", "gr_nan\n(欠損率)"]
    vals = [prof["z_true_on"], prof["ltrue_max_on"], prof["p_near_on"], prof["sd_post_rel_on"], prof["gr_nan_on"]]
    cols = ["green", "green", "crimson", "crimson", "gray"]
    bars = ax[1].bar(range(5), vals, color=cols, edgecolor="k")
    for bb, v in zip(bars, vals):
        ax[1].text(bb.get_x()+bb.get_width()/2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax[1].set_xticks(range(5)); ax[1].set_xticklabels(labs, fontsize=8)
    ax[1].set_title("Q1b onsetでの真の姿(196井中央)\n真はmapに合いGR最良だが非局在=過少決定(誤誘導/map失敗でない)")
    fig.suptitle("Q1 許容条件: GRが弱すぎて motion を抑えられない(発散の前提)", fontweight="bold")
    fig.tight_layout(); fig.savefig(HERE / "fig1_permissive.png", dpi=130); plt.close(fig)

    # fig2: 機序の内訳 + 可約/不可約
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    cvals = [counts[m] for m in order]
    colors = ["crimson", "orange", "purple", "gray"]
    bars = ax[0].bar(range(len(order)), cvals, color=colors, edgecolor="k")
    for bb, v in zip(bars, cvals):
        ax[0].text(bb.get_x()+bb.get_width()/2, v, f"{v}\n{v/N*100:.0f}%", ha="center", va="bottom", fontsize=9)
    ax[0].set_xticks(range(len(order)))
    ax[0].set_xticklabels(["U:平坦GR\n→motion漂流", "U:GR欠損\n→motion盲目", "M:GR誤誘導", "R:map参照劣化"], fontsize=8)
    ax[0].set_ylabel("無断層 big-miss 井数")
    ax[0].set_title(f"Q2a 機序の内訳(無断層発散{N}井)\n過少決定+motion漂流={n_under}井={n_under/N*100:.0f}%が支配")
    # reducible/irreducible donut-ish
    red = n_under; irred = counts["M_GR誤誘導"] + counts["R_map参照劣化"]
    ax[1].bar([0], [red], color="seagreen", edgecolor="k",
              label=f"motion側(over-extrapolation): {red}井={red/N*100:.0f}%\ngated shrink/blendで抑制可"
                    f"・但しleak-free予測難でheadroom限定([[exp135]])")
    ax[1].bar([0], [irred], bottom=[red], color="firebrick", edgecolor="k",
              label=f"GR情報壁(不可約): {irred}井={irred/N*100:.0f}%\nGRはTVTを絞れない([[exp073/074/090]])")
    ax[1].set_xticks([]); ax[1].set_ylabel("井数")
    ax[1].set_title("Q2b 機序の所在: motion側 vs GR情報壁\n"
                    "GR弱さは不可約・漂流はmotion事前で抑制可だが『persistが勝つ』意味でない(PFは52%でpersist超)")
    ax[1].legend(loc="lower center", fontsize=7.5)
    fig.suptitle("Q2 機序の切り分け: 無断層発散の正体は『過少決定 × 無アンカー motion』", fontweight="bold")
    fig.tight_layout(); fig.savefig(HERE / "fig2_mechanism.png", dpi=130); plt.close(fig)

    # fig3: 漂流の署名 + PF vs persistence
    tr = pd.read_parquet(HERE / "onset_traces.parquet")
    t = tr[tr.wid.isin(set(nf.wid))]
    grid = np.arange(-300, 301, 20)
    gap_curve, pr_curve = [], []
    for g0 in grid:
        w = t[(t.rel_md >= g0) & (t.rel_md < g0 + 20)]
        gap_curve.append(w.gap.median()); pr_curve.append(w.pred_rel.median())
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot(grid, gap_curve, color="crimson", lw=2, label="PF gap=|予測−真|")
    ax[0].plot(grid, pr_curve, color="navy", lw=2, label="pred−真(符号付き=漂流方向)")
    ax[0].axvline(0, color="k", ls=":", lw=1); ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xlabel("onsetからの相対MD (ft)"); ax[0].set_ylabel("ft (中央)")
    ax[0].set_title("Q3a 発散の署名=一方向への持続的 motion漂流\n(段差でなく徐々に・符号一定=momentum)")
    ax[0].legend(fontsize=8)
    rd = S["reducibility"]
    ax[1].scatter(nf.persist_rmse, nf.pf_rmse, s=16, alpha=0.6, color="purple", edgecolor="k", lw=0.3)
    lim = max(nf.persist_rmse.max(), nf.pf_rmse.max())
    ax[1].plot([0, lim], [0, lim], "k--", lw=1, label="PF=persistence")
    ax[1].set_xlabel("persistence RMSE (ft)"); ax[1].set_ylabel("PF RMSE (ft)")
    ax[1].set_title(f"Q3b 両者とも外す(真が動く×GR絞れず)\nPF中央{rd['pf_rmse_med']} vs persist{rd['persist_rmse_med']}・"
                    f"PFが+5ft負け={rd['frac_pf_worse_by_5ft']*100:.0f}%(=暴走tail)")
    ax[1].legend(fontsize=8)
    fig.suptitle("Q3 なぜ『大きく』外すか: 無アンカーmomentumが一方向に漂流→恒常offset", fontweight="bold")
    fig.tight_layout(); fig.savefig(HERE / "fig3_drift.png", dpi=130); plt.close(fig)

    # fig4: トリガー判別力(GRでなくmotion/seed)
    fig, ax = plt.subplots(figsize=(9, 5))
    names = ["frac_seed_div", "frac_argmax_far", "gr_match_oracle", "pos_range_eval",
             "pos_extrap_rmse", "dip_mismatch", "dominance", "gr_nan_frac_ev"]
    rhos = [trig[c]["rho"] for c in names]
    cols = ["seagreen" if c in ("frac_seed_div", "pos_range_eval", "pos_extrap_rmse", "dip_mismatch")
            else ("firebrick" if c in ("gr_match_oracle", "frac_argmax_far") else "gray") for c in names]
    ax.barh(range(len(names)), rhos, color=cols, edgecolor="k")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.invert_yaxis(); ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Spearman ρ(指標 → big-miss)  緑=motion/事前幅 / 赤=GRマップ / 灰=飽和")
    ax.annotate("循環(PF発散の代理)", xy=(rhos[0], 0), xytext=(rhos[0]-0.02, 0.6),
                fontsize=8, color="white", ha="right", va="center")
    ax.set_title("Q4 何が『どの井が発散するか』を決めるか(649無断層井)\n"
                 "seed_div最強だが循環→leak-freeではGR-map劣化が僅差首位\nGR欠損は無関係(−0.03)・全て弱い(max0.19)")
    fig.tight_layout(); fig.savefig(HERE / "fig4_triggers.png", dpi=130); plt.close(fig)
    print("[exp151 classify] figures written")


if __name__ == "__main__":
    main()
