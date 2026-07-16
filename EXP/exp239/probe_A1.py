"""
exp239 A1 — Shift/不変性プローブ (Q1)
展開済み raw-WARP ネットが「絶対レベル(z_rel/md_since/tw_tvt_rel の DC 値)」を使うか、
「局所差分のみ(shift 不変)」かを因果的に判定する。

方法: RAW 特徴の対象チャネルに一様定数 Δ を全位置加算 → forward_delta が内部で再正規化 →
予測 delta(=cumsum(inc), last_tvt 加算前, TVT ft) の変化を測る。
  resp(Δ) = mean_s(delta_pert - delta_base)   [ft(TVT)]
  slope   = (resp(+Δ) - resp(-Δ)) / (2Δ)       [ft(TVT)/ft(channel raw)]
  maxabs  = max_s |delta_pert - delta_base|     [ft(TVT)] (平均で消える局所成分の検出)

対象(level shift, ft 単位): 7:z_rel 11:md_since 13:dxy, tw col1:tw_tvt_rel  → Δ=±10
対照: 0:hgr (GR DC, 無情報→~0 期待, Δ=±10)  /  8:dzdmd (局所勾配=使う→応答期待, Δ=±0.02)

判定: level-shift チャネルの slope 中央値が ~0(|median|<0.05 かつ大半の井で小)
      → DC 不変 = 絶対レベル未使用 → exp229案1(z_rel/md_since/tw_tvt_rel 再アンカー)は wash。
"""
import os, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import probe_lib as PL

HERE = os.path.dirname(os.path.abspath(__file__))
FIGD = os.path.join(HERE, "figs")
os.makedirs(FIGD, exist_ok=True)

DELTA_LEVEL = 10.0      # ft, level-shift channels
DELTA_DZDMD = 0.02      # dzdmd(std~0.041)用 in-distribution 摂動

# (channel_index, name, space, delta)   space in {"feat","tw"}
TARGETS = [
    (7,  "z_rel",       "feat", DELTA_LEVEL),
    (11, "md_since",    "feat", DELTA_LEVEL),
    (13, "dxy",         "feat", DELTA_LEVEL),
    (1,  "tw_tvt_rel",  "tw",   DELTA_LEVEL),
]
CONTROLS = [
    (0,  "hgr",   "feat", DELTA_LEVEL),
    (8,  "dzdmd", "feat", DELTA_DZDMD),
]
ALLCH = TARGETS + CONTROLS
LEVEL_NAMES = ["z_rel", "md_since", "dxy", "tw_tvt_rel", "hgr"]  # ft-unit, Δ=10 comparable
DECISION_NAMES = ["z_rel", "md_since", "tw_tvt_rel"]             # exp229案1 の対象3ch


def perturb(feat_raw, tw_raw, ci, space, d):
    f = feat_raw.copy(); t = tw_raw.copy()
    if space == "feat":
        f[:, ci] += d
    else:
        t[:, ci] += d
    return f, t


def main():
    dev = PL.get_device()
    wells = PL.load_wells()
    assets = PL.load_fold_assets(wells, device=dev)

    # --- sanity: honest OOF baseline (期待 11.3089) ---
    t0 = time.time()
    _, cv = PL.honest_oof(wells, assets, dev)
    flat = PL.flat_cv(wells)
    print(f"[A1] honest OOF CV={cv:.4f} (期待 11.3089) | flat={flat:.4f} | {time.time()-t0:.1f}s")

    # --- per-well slope / maxabs for each channel ---
    per_well = {name: dict(slope=[], maxabs=[], resp_p=[], resp_m=[], wid=[], fold=[])
                for (_, name, _, _) in ALLCH}
    t0 = time.time()
    for wi, w in enumerate(wells):
        a = assets[w["fold"]]; model, norm = a["model"], a["norm"]
        fr, tr = w["features"], w["tw_tokens"]
        db, _ = PL.forward_delta(model, fr, tr, norm, dev)
        for (ci, name, space, d) in ALLCH:
            fp, tp = perturb(fr, tr, ci, space, +d)
            dp, _ = PL.forward_delta(model, fp, tp, norm, dev)
            fm, tm = perturb(fr, tr, ci, space, -d)
            dm, _ = PL.forward_delta(model, fm, tm, norm, dev)
            rp = float(np.mean(dp - db)); rm = float(np.mean(dm - db))
            slope = (rp - rm) / (2.0 * d)
            maxabs = float(max(np.max(np.abs(dp - db)), np.max(np.abs(dm - db))))
            per_well[name]["slope"].append(slope)
            per_well[name]["maxabs"].append(maxabs)
            per_well[name]["resp_p"].append(rp)
            per_well[name]["resp_m"].append(rm)
            per_well[name]["wid"].append(w["wid"])
            per_well[name]["fold"].append(int(w["fold"]))
        if (wi + 1) % 100 == 0:
            print(f"  well {wi+1}/{len(wells)} {time.time()-t0:.0f}s")
    print(f"[A1] perturbation sweep done {time.time()-t0:.0f}s")

    # --- aggregate ---
    def stats(name):
        s = np.asarray(per_well[name]["slope"]); m = np.asarray(per_well[name]["maxabs"])
        rp = np.asarray(per_well[name]["resp_p"]); rm = np.asarray(per_well[name]["resp_m"])
        return dict(
            n=int(s.size),
            slope_median=float(np.median(s)), slope_mean=float(np.mean(s)),
            slope_q25=float(np.percentile(s, 25)), slope_q75=float(np.percentile(s, 75)),
            slope_p05=float(np.percentile(s, 5)), slope_p95=float(np.percentile(s, 95)),
            slope_absmedian=float(np.median(np.abs(s))),
            frac_abs_gt_005=float(np.mean(np.abs(s) > 0.05)),
            frac_abs_gt_02=float(np.mean(np.abs(s) > 0.2)),
            resp_p10_median=float(np.median(rp)), resp_m10_median=float(np.median(rm)),
            maxabs_median=float(np.median(m)), maxabs_p95=float(np.percentile(m, 95)),
        )
    agg = {name: stats(name) for (_, name, _, _) in ALLCH}
    for (ci, name, sp, d) in ALLCH:
        st = agg[name]
        print(f"  {name:11s} Δ={d:<5g} slope med={st['slope_median']:+.4f} "
              f"IQR[{st['slope_q25']:+.4f},{st['slope_q75']:+.4f}] |med|={st['slope_absmedian']:.4f} "
              f"frac|s|>.05={st['frac_abs_gt_005']:.3f} maxabs med={st['maxabs_median']:.3f}")

    # --- decision ---
    def verdict(name):
        st = agg[name]
        dc_invariant = (abs(st["slope_median"]) < 0.05) and (st["frac_abs_gt_005"] < 0.25)
        return dict(name=name, dc_invariant=bool(dc_invariant),
                    slope_median=st["slope_median"], frac_abs_gt_005=st["frac_abs_gt_005"])
    verdicts = {n: verdict(n) for n in DECISION_NAMES}
    all_inv = all(verdicts[n]["dc_invariant"] for n in DECISION_NAMES)
    plan1_pred = "wash" if all_inv else "GO(上積み余地)"
    print(f"[A1] exp229案1 予測 = {plan1_pred}  (z_rel/md_since/tw_tvt_rel DC不変={all_inv})")

    # ================= FIGURES =================
    plt = PL.setup_jp_font()

    # representative wells: L の 10/30/50/70/90 パーセンタイル + 最大 under-warp っぽい井
    Ls = np.array([w["features"].shape[0] for w in wells])
    order = np.argsort(Ls)
    reps = [order[int(p/100*(len(order)-1))] for p in (10, 30, 50, 70, 90)]
    rep_wids = [wells[i]["wid"] for i in reps]

    # ---- fig (a): boxplot of slope per channel (level-shift channels, ft-unit) ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    data = [np.asarray(per_well[n]["slope"]) for n in LEVEL_NAMES]
    bp = ax.boxplot(data, labels=LEVEL_NAMES, showfliers=False, patch_artist=True,
                    medianprops=dict(color="black", lw=2))
    for patch, n in zip(bp["boxes"], LEVEL_NAMES):
        patch.set_facecolor("#ff9999" if n in DECISION_NAMES else "#99c2ff")
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.axhline(0.05, color="red", ls=":", lw=1); ax.axhline(-0.05, color="red", ls=":", lw=1)
    ax.axhline(-1.0, color="green", ls=":", lw=1)
    ax.set_ylabel("slope  [ft(TVT) / ft(channel raw)]")
    ax.set_title("(a) チャネル別 レベル伝達 slope 分布 (773井, Δ=±10ft)\n"
                 "赤=exp229案1対象  緑線 -1=完全DC使用  赤点線 ±0.05=不変閾値")
    ax.set_ylim(-0.3, 0.3)
    ax.grid(True, axis="y", alpha=0.3)
    # dzdmd control annotation (別単位)
    dz = agg["dzdmd"]
    ax.text(0.02, 0.02,
            f"[対照] dzdmd(Δ=±{DELTA_DZDMD}): slope中央={dz['slope_median']:+.1f} "
            f"maxabs中央={dz['maxabs_median']:.2f}ft → 局所勾配は強応答=法の妥当性OK",
            transform=ax.transAxes, fontsize=8, va="bottom",
            bbox=dict(boxstyle="round", fc="#eaffea", ec="gray"))

    # ---- fig (a-right): maxabs (mean-cancel 局所成分) ----
    ax = axes[1]
    data2 = [np.asarray(per_well[n]["maxabs"]) for n in LEVEL_NAMES]
    bp2 = ax.boxplot(data2, labels=LEVEL_NAMES, showfliers=False, patch_artist=True,
                     medianprops=dict(color="black", lw=2))
    for patch, n in zip(bp2["boxes"], LEVEL_NAMES):
        patch.set_facecolor("#ff9999" if n in DECISION_NAMES else "#99c2ff")
    ax.set_ylabel("max_s |delta_pert - delta_base|  [ft(TVT)]")
    ax.set_title("(a2) DC摂動による最大局所TVT変化 (773井)\n"
                 "平均で消えるが局所で効く成分の検出")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGD, "A1_slope_boxplot.png"), bbox_inches="tight")
    plt.close(fig)

    # ---- fig (b): resp vs Δ sweep on representative wells ----
    sweep_L = np.linspace(-40, 40, 17)
    sweep_dz = np.linspace(-0.06, 0.06, 13)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    swept = {}
    for k, (ci, name, space, d) in enumerate(TARGETS + [CONTROLS[0]]):  # 4 targets + hgr
        ax = axes.flat[k]
        for ri, i in enumerate(reps):
            w = wells[i]; a = assets[w["fold"]]
            db, _ = PL.forward_delta(a["model"], w["features"], w["tw_tokens"], a["norm"], dev)
            ys = []
            for dd in sweep_L:
                fp, tp = perturb(w["features"], w["tw_tokens"], ci, space, dd)
                dp, _ = PL.forward_delta(a["model"], fp, tp, a["norm"], dev)
                ys.append(float(np.mean(dp - db)))
            ax.plot(sweep_L, ys, marker=".", label=f"{w['wid'][:6]} (L={Ls[i]})")
            swept.setdefault(name, {})[w["wid"]] = ys
        ax.axhline(0, color="gray", ls="--", lw=1)
        ax.set_xlabel(f"Δ 加算 [{name} raw ft]"); ax.set_ylabel("mean_s(delta_pert-delta_base) [ft TVT]")
        tag = "案1対象" if name in DECISION_NAMES else "対照" if name == "hgr" else ""
        ax.set_title(f"({'b' if k==0 else 'b'+str(k)}) {name} {tag}")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=6)
    # dzdmd sweep (別単位) 最後のパネル
    ax = axes.flat[5]
    for i in reps:
        w = wells[i]; a = assets[w["fold"]]
        db, _ = PL.forward_delta(a["model"], w["features"], w["tw_tokens"], a["norm"], dev)
        ys = []
        for dd in sweep_dz:
            fp, tp = perturb(w["features"], w["tw_tokens"], 8, "feat", dd)
            dp, _ = PL.forward_delta(a["model"], fp, tp, a["norm"], dev)
            ys.append(float(np.mean(dp - db)))
        ax.plot(sweep_dz, ys, marker=".", label=f"{w['wid'][:6]}")
        swept.setdefault("dzdmd", {})[w["wid"]] = ys
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set_xlabel("Δ 加算 [dzdmd raw, 勾配]"); ax.set_ylabel("mean_s Δdelta [ft TVT]")
    ax.set_title("(b5) dzdmd 対照 (局所勾配=強応答)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=6)
    fig.suptitle("(b) レベル伝達スイープ: mean-response vs Δ (代表5井)  "
                 "水平≈DC不変 / 傾き≈DC使用", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(FIGD, "A1_sweep_response.png"), bbox_inches="tight")
    plt.close(fig)

    # ---- fig (c): predicted TVT curve overlay under z_rel + Δ (代表2井) ----
    zdeltas = [-40, -20, 0, 20, 40]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    cwells = [reps[2], reps[4]]  # median & p90 length
    for ax, i in zip(axes, cwells):
        w = wells[i]; a = assets[w["fold"]]
        xs = np.arange(w["features"].shape[0])
        for dd in zdeltas:
            fp, tp = perturb(w["features"], w["tw_tokens"], 7, "feat", dd)
            dp, _ = PL.forward_delta(a["model"], fp, tp, a["norm"], dev)
            ax.plot(xs, dp + w["last_tvt"], lw=1.2, label=f"z_rel+{dd:+d}")
        ax.plot(xs, w["target_tvt"], color="black", lw=1.5, ls="--", label="target TVT")
        ax.set_xlabel("eval step (=MD index)"); ax.set_ylabel("予測 TVT [ft]")
        ax.set_title(f"(c) z_rel DC 摂動での予測TVTカーブ  {w['wid'][:8]} (L={Ls[i]}, fold{w['fold']})")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=7)
    fig.suptitle("(c) z_rel を一様シフトしても予測TVTカーブが重なる=DC不変(案1 wash)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(FIGD, "A1_tvt_curve_overlay.png"), bbox_inches="tight")
    plt.close(fig)

    # ================= SAVE JSON =================
    out = dict(
        baseline=dict(honest_oof_cv=cv, flat_cv=flat, n_wells=len(wells)),
        config=dict(delta_level=DELTA_LEVEL, delta_dzdmd=DELTA_DZDMD,
                    targets=[(n, sp, d) for (_, n, sp, d) in TARGETS],
                    controls=[(n, sp, d) for (_, n, sp, d) in CONTROLS]),
        agg=agg,
        verdicts=verdicts,
        plan1_prediction=plan1_pred,
        rep_wids=rep_wids,
        sweep_delta_level=sweep_L.tolist(),
        sweep_delta_dzdmd=sweep_dz.tolist(),
        sweep_response=swept,
    )
    with open(os.path.join(HERE, "res_A1.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("[A1] saved res_A1.json + 3 figs")
    return out


if __name__ == "__main__":
    main()
