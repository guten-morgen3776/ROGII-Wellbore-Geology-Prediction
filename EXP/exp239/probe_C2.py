"""
exp239 C2 — outconv スケール混合重み + スケール別寄与分解 (問い Q6)

目的:
  予測増分 inc_fuse がどのスケール(side1=最細 .. side6=最粗)に支配されるか、
  重みレベル(outconv 1x1 conv の W)と全 773 井の寄与分解で説明する。
  - idea3(side枝 ens NO-GO=fuse が汲み尽くし)の機序を W の形(近一様・正・和≈1)で説明。
  - under-warp(exp228: 予測が persistence へ縮む)の機序をスケール別「レベル修正力」で説明。

出力:
  figs/C2_*.png  (a)5fold×6scale W, (b)寄与シェア+周波数特性, (c)代表井 side 増分/積分重ね描き
  res_C2.json    fold別 W・各種寄与シェア・周波数特性・under-warp 指標
"""
import os, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import probe_lib as PL

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)
EPS = 1e-9

SCALE_LBL = ["side1\n(最細)", "side2", "side3", "side4", "side5", "side6\n(最粗)"]
SCALE_SH  = ["s1", "s2", "s3", "s4", "s5", "s6"]


def autocorr1(x):
    x = x - x.mean()
    v = np.dot(x, x)
    if v < EPS:
        return np.nan
    return float(np.dot(x[:-1], x[1:]) / v)


def main():
    t0 = time.time()
    dev = PL.get_device()
    wells = PL.load_wells()
    assets = PL.load_fold_assets(wells, device=dev)
    print(f"[C2] wells={len(wells)} device={dev} setup={time.time()-t0:.1f}s")

    # ---- Phase 1: fold別 outconv W / bias (モデル定数) ----
    fold_W = np.zeros((5, 6)); fold_b = np.zeros(5)
    for f in range(5):
        m = assets[f]["model"]
        fold_W[f] = m.unet.outconv.weight.detach().cpu().numpy().reshape(-1)
        fold_b[f] = float(m.unet.outconv.bias.detach().cpu().numpy().reshape(-1)[0])
    print("[C2] fold W:\n", np.round(fold_W, 4), "\n sum/fold", np.round(fold_W.sum(1), 4))

    # ---- Phase 2: 全井ループ ----
    # 増分レベル寄与 (LMG-like: Cov(c_i,inc_fuse)/Var(inc_fuse), 和=1)
    lmg = np.zeros((len(wells), 6))            # per-well increment variance share
    diagvar = np.zeros((len(wells), 6))        # Var(c_i)/Var(inc_fuse)
    l1inc = np.zeros((len(wells), 6))          # sum|c_i| share  (per well)
    # レベル(cumsum)寄与: 最終ワープへの累積寄与
    cum_share = np.zeros((len(wells), 6))      # |cum_i| share of final warp
    cum_signed = np.zeros((len(wells), 6))     # cum_i (signed, ft)
    # delta 軌道(=予測 TVT 曲線)分散寄与: Cov(cumsum(c_i),delta)/Var(delta)
    traj = np.zeros((len(wells), 6))
    traj_bias = np.zeros(len(wells))           # bias ramp の delta 分散寄与
    # 周波数特性
    rough = np.zeros((len(wells), 6))          # std(diff(side_i))/std(side_i)
    ac1 = np.zeros((len(wells), 6))            # lag1 autocorr(side_i)
    side_std = np.zeros((len(wells), 6))       # std(side_i) 増分振幅
    dsc_std = np.zeros((len(wells), 6))        # std(cumsum(c_i)) 累積軌道振幅
    # under-warp 指標
    pred_amp = np.zeros(len(wells))            # std(pred delta)
    true_amp = np.zeros(len(wells))            # std(target delta)
    shrink = np.zeros(len(wells))              # pred_amp/true_amp
    delta_end = np.zeros(len(wells))           # |delta[-1]| 最終レベル修正
    canc = np.zeros(len(wells))               # |delta[-1]|/sum|inc_fuse|  (増分の相殺度)
    # 冗長性(idea3): side 間相関, side vs inc_fuse 相関
    pair_corr_sum = np.zeros((6, 6)); side_fuse_corr = np.zeros((len(wells), 6))
    n_eval = np.zeros(len(wells))
    sse = 0.0; ntot = 0

    for k, w in enumerate(wells):
        a = assets[w["fold"]]
        d = PL.outconv_scale_decomp(a["model"], w["features"], w["tw_tokens"], a["norm"], dev)
        W, b, sides, inc_fuse = d["W"], d["bias"], d["sides"], d["inc_fuse"]  # sides (6,L)
        L = sides.shape[1]; n_eval[k] = L
        c = W[:, None] * sides                       # (6,L) 各スケール増分寄与
        delta = np.cumsum(inc_fuse)                  # 予測 delta(=TVT-last)
        pred = delta + w["last_tvt"]
        tdelta = w["target_tvt"] - w["last_tvt"]
        sse += float(np.sum((pred - w["target_tvt"]) ** 2)); ntot += L

        vfuse = np.var(inc_fuse)
        if vfuse > EPS:
            for i in range(6):
                lmg[k, i] = np.cov(c[i], inc_fuse)[0, 1] / vfuse
                diagvar[k, i] = np.var(c[i]) / vfuse
        s1 = np.sum(np.abs(c), axis=1); tot1 = s1.sum() + EPS
        l1inc[k] = s1 / tot1

        cum_i = c.sum(axis=1)                        # (6,) 各スケール累積寄与(=W_i*Σside_i)
        cum_signed[k] = cum_i
        cum_share[k] = np.abs(cum_i) / (np.abs(cum_i).sum() + EPS)

        vdelta = np.var(delta)
        dsc = np.cumsum(c, axis=1)                   # (6,L) 各スケール累積軌道
        if vdelta > EPS:
            for i in range(6):
                traj[k, i] = np.cov(dsc[i], delta)[0, 1] / vdelta
            ramp = b * np.arange(1, L + 1)
            traj_bias[k] = np.cov(ramp, delta)[0, 1] / vdelta
        for i in range(6):
            rough[k, i] = np.std(np.diff(sides[i])) / (np.std(sides[i]) + EPS)
            ac1[k, i] = autocorr1(sides[i])
            side_std[k, i] = np.std(sides[i])
            dsc_std[k, i] = np.std(dsc[i])
            sf = np.corrcoef(sides[i], inc_fuse)[0, 1] if np.std(sides[i]) > EPS else np.nan
            side_fuse_corr[k, i] = sf
        # pairwise side corr
        cc = np.corrcoef(sides)
        pair_corr_sum += np.nan_to_num(cc)

        pred_amp[k] = np.std(delta); true_amp[k] = np.std(tdelta)
        shrink[k] = pred_amp[k] / (true_amp[k] + EPS)
        delta_end[k] = abs(delta[-1])
        canc[k] = abs(delta[-1]) / (np.sum(np.abs(inc_fuse)) + EPS)

    honest_cv = float(np.sqrt(sse / ntot))
    print(f"[C2] honest CV recon = {honest_cv:.4f} (期待 11.3089)  loop={time.time()-t0:.1f}s")

    pair_corr = pair_corr_sum / len(wells)

    # ---- 集計(井=等重み平均, nanmean) ----
    def m(a): return np.nanmean(a, axis=0)
    agg = dict(
        lmg_mean=m(lmg).tolist(),
        diagvar_mean=m(diagvar).tolist(),
        l1inc_mean=m(l1inc).tolist(),
        cum_share_mean=m(cum_share).tolist(),
        cum_signed_mean=m(cum_signed).tolist(),
        traj_mean=m(traj).tolist(),
        traj_bias_mean=float(np.nanmean(traj_bias)),
        rough_mean=m(rough).tolist(),
        ac1_mean=m(ac1).tolist(),
        side_std_mean=m(side_std).tolist(),
        dsc_std_mean=m(dsc_std).tolist(),
        side_fuse_corr_mean=m(side_fuse_corr).tolist(),
    )
    # off-diagonal covariance share (increment)
    offdiag = 1.0 - float(np.sum(m(diagvar)))
    print("[C2] increment LMG share (Cov/Var, 和=1):", np.round(agg["lmg_mean"], 3))
    print("[C2] increment |c| L1 share:            ", np.round(agg["l1inc_mean"], 3))
    print("[C2] final-warp |cum| share:            ", np.round(agg["cum_share_mean"], 3))
    print("[C2] delta-trajectory Cov share:        ", np.round(agg["traj_mean"], 3),
          "bias-ramp", round(agg["traj_bias_mean"], 3))
    print("[C2] roughness std(diff)/std:           ", np.round(agg["rough_mean"], 3))
    print("[C2] lag1 autocorr:                     ", np.round(agg["ac1_mean"], 3))
    print("[C2] under-warp shrink pred/true amp median:", round(float(np.median(shrink)), 3),
          "mean", round(float(np.mean(shrink)), 3))
    print("[C2] cancellation |dend|/sum|inc| median:   ", round(float(np.median(canc)), 3))
    print("[C2] mean pairwise side corr (offdiag):", round(float((pair_corr.sum()-6)/30), 3))

    # ============ 図 ============
    plt = PL.setup_jp_font()
    import matplotlib.pyplot as _plt  # noqa

    # (a) 5 fold × 6 scale W ヒートマップ + グループバー
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    im = ax[0].imshow(fold_W, aspect="auto", cmap="viridis")
    ax[0].set_xticks(range(6)); ax[0].set_xticklabels(SCALE_SH)
    ax[0].set_yticks(range(5)); ax[0].set_yticklabels([f"fold{f}" for f in range(5)])
    ax[0].set_title("outconv 融合重み W (fold × scale)\nside1=最細 .. side6=最粗")
    ax[0].set_xlabel("スケール"); ax[0].set_ylabel("fold")
    for f in range(5):
        for i in range(6):
            ax[0].text(i, f, f"{fold_W[f,i]:.2f}", ha="center", va="center",
                       color="w" if fold_W[f, i] < 0.22 else "k", fontsize=8)
    plt.colorbar(im, ax=ax[0], fraction=0.046)
    xb = np.arange(6)
    for f in range(5):
        ax[1].plot(xb, fold_W[f], marker="o", label=f"fold{f}", alpha=0.8)
    ax[1].plot(xb, fold_W.mean(0), color="k", lw=2.5, marker="s", label="平均")
    ax[1].axhline(1/6, ls="--", color="gray", label="一様 1/6")
    ax[1].set_xticks(xb); ax[1].set_xticklabels(SCALE_SH)
    ax[1].set_title(f"W は近一様・全て正・和≈{fold_W.sum(1).mean():.3f}\n"
                    "→ fuse≈6スケールの加重平均 (idea3: side枝ens冗長)")
    ax[1].set_xlabel("スケール"); ax[1].set_ylabel("重み"); ax[1].legend(fontsize=8, ncol=2)
    ax[1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIGS, "C2_a_weights.png")); plt.close()

    # (b) スケール別寄与シェア(3種) + 周波数特性
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    xb = np.arange(6); w = 0.27
    ax[0].bar(xb - w, agg["lmg_mean"], w, label="増分分散シェア Cov(c_i,inc)/Var(inc)")
    ax[0].bar(xb, agg["l1inc_mean"], w, label="増分 |c_i| L1 シェア")
    ax[0].bar(xb + w, agg["traj_mean"], w, label="delta軌道分散シェア Cov(∫c_i,delta)/Var(delta)")
    ax[0].axhline(1/6, ls="--", color="gray", alpha=0.7)
    ax[0].set_xticks(xb); ax[0].set_xticklabels(SCALE_SH)
    ax[0].set_title(f"スケール別寄与シェア(全773井平均)\n増分off-diag共分散={offdiag:.2f} / bias-ramp軌道={agg['traj_bias_mean']:.2f}")
    ax[0].set_xlabel("スケール(細→粗)"); ax[0].set_ylabel("シェア"); ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3, axis="y")

    ax2 = ax[1]; ax2b = ax2.twinx()
    ax2.bar(xb - 0.2, agg["rough_mean"], 0.4, color="tab:red", alpha=0.7,
            label="roughness std(diff)/std (高=細/局所)")
    ax2b.plot(xb, agg["ac1_mean"], color="tab:blue", marker="o", lw=2,
              label="lag1 自己相関 (高=滑/粗)")
    ax2.set_xticks(xb); ax2.set_xticklabels(SCALE_SH)
    ax2.set_ylabel("roughness", color="tab:red"); ax2b.set_ylabel("lag1 autocorr", color="tab:blue")
    ax2.set_title("side_i 空間周波数特性\n細スケール=高周波局所wiggle / 粗スケール=低周波レベル")
    ax2.set_xlabel("スケール(細→粗)")
    l1, la1 = ax2.get_legend_handles_labels(); l2, la2 = ax2b.get_legend_handles_labels()
    ax2.legend(l1 + l2, la1 + la2, fontsize=8, loc="upper center")
    ax2.grid(alpha=0.3, axis="y")
    plt.tight_layout(); plt.savefig(os.path.join(FIGS, "C2_b_shares.png")); plt.close()

    # (c) 代表井: side 増分 & 累積軌道 重ね描き
    # 大ワープ井を選ぶ(under-warp 可視化): true_amp 大 の井
    rep_idx = int(np.argsort(-true_amp)[3])   # 上位ワープ井(極端外れ回避で4番目)
    wc = wells[rep_idx]; ac = assets[wc["fold"]]
    dc = PL.outconv_scale_decomp(ac["model"], wc["features"], wc["tw_tokens"], ac["norm"], dev)
    Wc, bc, sidesc = dc["W"], dc["bias"], dc["sides"]
    cc = Wc[:, None] * sidesc
    dscc = np.cumsum(cc, axis=1)
    deltac = np.cumsum(dc["inc_fuse"]); tdeltac = wc["target_tvt"] - wc["last_tvt"]
    md = wc["features"][:, PL.CH_NAMES.index("md_since")]
    fig, ax = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    cmap = plt.cm.plasma(np.linspace(0, 0.9, 6))
    for i in range(6):
        ax[0].plot(md, cc[i], color=cmap[i], lw=1.0, alpha=0.85, label=f"{SCALE_SH[i]} (W={Wc[i]:.2f})")
    ax[0].plot(md, dc["inc_fuse"], color="k", lw=1.6, label="inc_fuse (融合増分)")
    ax[0].set_ylabel("per-step 増分寄与 W_i·side_i [ft/step]")
    ax[0].set_title(f"代表井 {wc['wid']} (fold{wc['fold']}, n={len(md)}): スケール別増分寄与\n"
                    "細スケール=局所wiggle / 粗スケール=ほぼ一定(≈レベル)")
    ax[0].legend(fontsize=8, ncol=4); ax[0].grid(alpha=0.3); ax[0].axhline(0, color="gray", lw=0.6)
    for i in range(6):
        ax[1].plot(md, dscc[i], color=cmap[i], lw=1.2, alpha=0.85, label=f"{SCALE_SH[i]} 累積")
    ax[1].plot(md, deltac, color="k", lw=2.0, label="予測 delta (=cumsum inc_fuse)")
    ax[1].plot(md, tdeltac, color="tab:green", lw=2.0, ls="--", label="真 delta (target-last)")
    ax[1].set_ylabel("累積 delta 寄与 [ft]"); ax[1].set_xlabel("md_since [ft]")
    ax[1].set_title(f"累積軌道: 予測振幅std={np.std(deltac):.1f}ft vs 真std={np.std(tdeltac):.1f}ft "
                    f"→ shrink={np.std(deltac)/(np.std(tdeltac)+EPS):.2f} (under-warp)")
    ax[1].legend(fontsize=8, ncol=4); ax[1].grid(alpha=0.3); ax[1].axhline(0, color="gray", lw=0.6)
    plt.tight_layout(); plt.savefig(os.path.join(FIGS, "C2_c_repwell.png")); plt.close()

    # (d) 冗長性 & under-warp scatter (補助図)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    im = ax[0].imshow(pair_corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax[0].set_xticks(range(6)); ax[0].set_xticklabels(SCALE_SH)
    ax[0].set_yticks(range(6)); ax[0].set_yticklabels(SCALE_SH)
    ax[0].set_title(f"side 増分 間の平均相関\n(高相関=冗長→fuse汲み尽くし idea3)")
    for i in range(6):
        for j in range(6):
            ax[0].text(j, i, f"{pair_corr[i,j]:.2f}", ha="center", va="center", fontsize=7,
                       color="w" if abs(pair_corr[i, j]) > 0.5 else "k")
    plt.colorbar(im, ax=ax[0], fraction=0.046)
    ax[1].scatter(true_amp, pred_amp, s=8, alpha=0.4)
    mx = np.nanpercentile(true_amp, 99)
    ax[1].plot([0, mx], [0, mx], "k--", label="y=x (無縮み)")
    ax[1].plot([0, mx], [0, 0.27*mx], "r--", label="0.27x (exp228 warp_amt傾き)")
    ax[1].set_xlim(0, mx); ax[1].set_ylim(0, mx)
    ax[1].set_xlabel("真 delta 振幅 std(target-last) [ft]")
    ax[1].set_ylabel("予測 delta 振幅 std(pred-last) [ft]")
    ax[1].set_title(f"under-warp: 予測振幅は真を下回る\nshrink中央={np.median(shrink):.2f}")
    ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIGS, "C2_d_redundancy_underwarp.png")); plt.close()

    # ---- JSON ----
    res = dict(
        honest_cv_recon=honest_cv,
        fold_W=fold_W.tolist(), fold_bias=fold_b.tolist(),
        W_mean=fold_W.mean(0).tolist(), W_sum_per_fold=fold_W.sum(1).tolist(),
        increment_offdiag_cov_share=offdiag,
        scale_labels=SCALE_SH,
        agg=agg,
        pair_corr=pair_corr.tolist(),
        underwarp=dict(
            shrink_median=float(np.median(shrink)), shrink_mean=float(np.mean(shrink)),
            shrink_q25=float(np.nanpercentile(shrink, 25)),
            shrink_q75=float(np.nanpercentile(shrink, 75)),
            cancellation_median=float(np.median(canc)),
            delta_end_median=float(np.median(delta_end)),
            pred_amp_median=float(np.median(pred_amp)),
            true_amp_median=float(np.median(true_amp)),
        ),
        rep_well=dict(wid=wc["wid"], fold=int(wc["fold"]), n=int(len(md)),
                      pred_std=float(np.std(deltac)), true_std=float(np.std(tdeltac))),
        n_wells=len(wells),
    )
    with open(os.path.join(HERE, "res_C2.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"[C2] saved res_C2.json + 4 figs  total={time.time()-t0:.1f}s")
    return res


if __name__ == "__main__":
    main()
