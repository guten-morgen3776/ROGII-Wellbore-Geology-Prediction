"""
敵対検証 V1: A1(shift 不変性)の独立再実装。

A1 の主張(検証対象):
  展開済み raw-WARP は TVT レベルを「局所 Z 勾配 dzdmd の積分」で再構成しており、
  z_rel / md_since / tw_tvt_rel の絶対 DC 値はほぼ使わない。
    - md_since・dxy・tw_tvt_rel は(ほぼ)完全に shift 不変
    - z_rel だけ弱い(+0.09 ft/ft ≒ 全伝達の ~9%)かつ幾何(TVT=EGFDL-Z+C -> -1)と逆符号
  含意: exp229案1(z_rel/md_since/tw_tvt_rel を crop アンカー基準に一様 DC 再相対化)は WASH。

独立方法(probe_A1.py は読まず・使わずゼロから):
  各井の RAW 特徴の対象チャネルに一様 +Δ を加算 -> forward_delta で予測 delta 再計算。
  resp(s) = delta_pert(s) - delta_base(s)。
  slope_w = mean_s(resp) / Δ  (ft-応答 / ft-摂動)。 maxabs_w = max_s|resp| (Δ での実 ft 応答)。
  773 井フルで集約: slope_median, IQR, frac(|slope_w|>0.05), maxabs_median。

  摂動:
    level DC 系: z_rel(col7) / md_since(col11) / tw_tvt_rel(tw col1) / dxy(col13) / hgr(col0)  -> Δ=+10
    幾何 局所勾配 対照: dzdmd(col8) -> Δ=+0.02  (積分でレベルを運ぶはず=大きく応答するはず)
  さらに z_rel と dzdmd は Δ/2 でも測り linearity(=本物の DC ノブか雑音か)を確認。
"""
import os, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import probe_lib as PL

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figs")
os.makedirs(FIGDIR, exist_ok=True)

DEV = PL.get_device()

# (name, kind, index, delta)  kind: 'feat' or 'tw'
PERTS = [
    ("z_rel",      "feat", 7,  10.0),
    ("md_since",   "feat", 11, 10.0),
    ("tw_tvt_rel", "tw",   1,  10.0),
    ("dxy",        "feat", 13, 10.0),   # 対照(inert 予想)
    ("hgr",        "feat", 0,  10.0),   # GR 対照(非単調)
    ("dzdmd",      "feat", 8,  0.02),   # 幾何局所勾配 対照(応答すべき)
]
LINCHECK = [("z_rel", "feat", 7, 5.0), ("dzdmd", "feat", 8, 0.01)]  # 半分Δで linearity


def perturbed_delta(model, w, norm, kind, idx, delta):
    feat = w["features"].astype(np.float64).copy()
    tw = w["tw_tokens"].astype(np.float64).copy()
    if kind == "feat":
        feat[:, idx] += delta
    else:
        tw[:, idx] += delta
    d, _ = PL.forward_delta(model, feat, tw, norm, DEV)
    return d


def main():
    t0 = time.time()
    wells = PL.load_wells()
    assets = PL.load_fold_assets(wells, device=DEV)

    # baseline 検算(bit 一致確認)
    preds, cv = PL.honest_oof(wells, assets, DEV)
    flat = PL.flat_cv(wells)
    bit_exact = abs(cv - 11.3089) < 1e-3 and abs(flat - 15.9099) < 1e-3
    print(f"[base] honest OOF CV={cv:.4f} (期待11.3089) flat={flat:.4f} (期待15.9099) bit_exact={bit_exact}")

    # 各井の base delta を1回だけ計算
    base = {}
    for w in wells:
        a = assets[w["fold"]]
        d, _ = PL.forward_delta(a["model"], w["features"], w["tw_tokens"], a["norm"], DEV)
        base[w["wid"]] = d

    results = {}
    perwell = {}  # name -> list of slope_w (for figs)
    for name, kind, idx, delta in PERTS:
        slopes, maxabs = [], []
        for w in wells:
            a = assets[w["fold"]]
            dp = perturbed_delta(a["model"], w, a["norm"], kind, idx, delta)
            resp = dp - base[w["wid"]]
            slopes.append(resp.mean() / delta)
            maxabs.append(np.abs(resp).max())
        slopes = np.array(slopes); maxabs = np.array(maxabs)
        q25, q50, q75 = np.percentile(slopes, [25, 50, 75])
        results[name] = dict(
            delta=delta,
            slope_median=float(q50),
            slope_IQR=[float(q25), float(q75)],
            slope_mean=float(slopes.mean()),
            frac_abs_gt_005=float(np.mean(np.abs(slopes) > 0.05)),
            frac_pos=float(np.mean(slopes > 0)),
            maxabs_median_ft=float(np.median(maxabs)),
            maxabs_p90_ft=float(np.percentile(maxabs, 90)),
        )
        perwell[name] = slopes
        print(f"[{name:11s}] Δ={delta:<6g} slope_med={q50:+.4f} IQR=[{q25:+.4f},{q75:+.4f}] "
              f"frac|s|>.05={results[name]['frac_abs_gt_005']:.3f} "
              f"maxabs_med={results[name]['maxabs_median_ft']:.3f}ft frac_pos={results[name]['frac_pos']:.2f}")

    # linearity check: slope が Δ で安定なら本物の線形 DC ノブ
    lincheck = {}
    for name, kind, idx, delta in LINCHECK:
        slopes = []
        for w in wells:
            a = assets[w["fold"]]
            dp = perturbed_delta(a["model"], w, a["norm"], kind, idx, delta)
            resp = dp - base[w["wid"]]
            slopes.append(resp.mean() / delta)
        slopes = np.array(slopes)
        lincheck[name] = dict(delta=delta, slope_median=float(np.median(slopes)))
        print(f"[lincheck {name:9s}] Δ={delta:<6g} slope_med={np.median(slopes):+.4f} "
              f"(full-Δ={results[name]['slope_median']:+.4f})")

    # ---- 判定 ----
    inv = {n: results[n]["frac_abs_gt_005"] for n in ["md_since", "dxy", "tw_tvt_rel"]}
    zr = results["z_rel"]; dz = results["dzdmd"]
    verdict = dict(
        md_since_invariant=inv["md_since"] < 0.02,
        dxy_invariant=inv["dxy"] < 0.02,
        tw_tvt_rel_nearly_invariant=inv["tw_tvt_rel"] < 0.15,
        zrel_weak_positive=(0.03 < zr["slope_median"] < 0.20) and zr["frac_pos"] > 0.6,
        zrel_frac_significant=zr["frac_abs_gt_005"],
        dzdmd_strong_negative=dz["slope_median"] < -50 and dz["frac_pos"] < 0.05,
        # z_rel 伝達比: dzdmd がレベルを運ぶ 1ft相当を作るのに必要な等価. ここでは
        # 「z_rel の DC ノブは幾何恒等式 -1 に対し +0.09 ≒ 9%」の妥当性
        zrel_transmission_frac=abs(zr["slope_median"]) / 1.0,  # vs geometric -1
    )
    print("\n[verdict]", json.dumps(verdict, indent=2))

    out = dict(
        meta=dict(n_wells=len(wells), device=str(DEV),
                  baseline_honest_oof_cv=float(cv), baseline_flat_cv=float(flat),
                  baseline_bit_exact=bool(bit_exact), elapsed_s=round(time.time() - t0, 1)),
        results=results, lincheck=lincheck, verdict=verdict,
    )
    with open(os.path.join(HERE, "res_verify_A1.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote res_verify_A1.json")

    # ---- 図 ----
    make_figs(wells, assets, base, results, perwell)
    return out


def make_figs(wells, assets, base, results, perwell):
    plt = PL.setup_jp_font()
    import numpy as np

    # fig1: slope 棒(level DC 系)+ maxabs 棒
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    lvl = ["z_rel", "md_since", "tw_tvt_rel", "dxy", "hgr"]
    med = [results[n]["slope_median"] for n in lvl]
    lo = [results[n]["slope_median"] - results[n]["slope_IQR"][0] for n in lvl]
    hi = [results[n]["slope_IQR"][1] - results[n]["slope_median"] for n in lvl]
    colors = ["#d62728" if n == "z_rel" else "#1f77b4" for n in lvl]
    ax[0].bar(lvl, med, yerr=[lo, hi], color=colors, capsize=4)
    ax[0].axhline(0.05, ls="--", c="gray", lw=1); ax[0].axhline(-0.05, ls="--", c="gray", lw=1)
    ax[0].axhline(-1.0, ls=":", c="green", lw=1.2, label="幾何恒等式 TVT=EGFDL-Z+C -> -1")
    ax[0].set_ylabel("slope = mean_s(Δdelta)/Δ  [ft/ft]")
    ax[0].set_title("レベルDC系チャネルの一様+Δ shift 感度 (773井中央値, IQR)\n赤=z_rel。±0.05 は有意閾")
    ax[0].legend(fontsize=8); ax[0].tick_params(axis="x", rotation=20)

    allch = lvl + ["dzdmd"]
    mx = [results[n]["maxabs_median_ft"] for n in allch]
    ax[1].bar(allch, mx, color=["#d62728" if n == "z_rel" else ("#2ca02c" if n == "dzdmd" else "#1f77b4") for n in allch])
    ax[1].set_ylabel("max_s |Δdelta|  [ft]  (実 ft 応答 @ 各Δ)")
    ax[1].set_yscale("log")
    ax[1].set_title("摂動あたり実ft応答(中央値, 対数軸)\ndzdmd(緑,Δ0.02)が幾何を運ぶ; level DCは~0")
    ax[1].tick_params(axis="x", rotation=20)
    for i, n in enumerate(allch):
        ax[1].text(i, mx[i] * 1.15, f"{mx[i]:.2g}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "verify_A1_slopes.png"), bbox_inches="tight")
    plt.close(fig)

    # fig2: per-well slope 分布(box) level 系
    fig, axb = plt.subplots(figsize=(8, 4.6))
    names = ["z_rel", "md_since", "tw_tvt_rel", "dxy"]
    data = [perwell[n] for n in names]
    bp = axb.boxplot(data, labels=names, showfliers=True, patch_artist=True, whis=[5, 95])
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor("#d62728" if n == "z_rel" else "#aec7e8")
    axb.axhline(0.05, ls="--", c="gray", lw=1); axb.axhline(-0.05, ls="--", c="gray", lw=1)
    axb.axhline(0, ls="-", c="k", lw=0.6)
    axb.set_ylabel("per-well slope [ft/ft]")
    axb.set_title("井別 shift 感度分布(箱=IQR, ひげ=5-95%)\nz_rel のみ 0.05 帯を超える井が多数=唯一の live channel")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "verify_A1_perwell_box.png"), bbox_inches="tight")
    plt.close(fig)

    # fig3(A1 fig c 相当): 代表井の予測TVTカーブ base vs z_rel±Δ / md_since±Δ
    zs = perwell["z_rel"]
    tgt = np.median(zs)
    rep_i = int(np.argmin(np.abs(zs - tgt)))
    w = wells[rep_i]; a = assets[w["fold"]]
    lt = w["last_tvt"]
    db, _ = PL.forward_delta(a["model"], w["features"], w["tw_tokens"], a["norm"], DEV)
    curves = {}
    for sgn, lab in [(+10.0, "z_rel +10"), (-10.0, "z_rel -10")]:
        f2 = w["features"].astype(np.float64).copy(); f2[:, 7] += sgn
        d2, _ = PL.forward_delta(a["model"], f2, w["tw_tokens"], a["norm"], DEV)
        curves[lab] = d2 + lt
    for sgn, lab in [(+10.0, "md_since +10"), (-10.0, "md_since -10")]:
        f2 = w["features"].astype(np.float64).copy(); f2[:, 11] += sgn
        d2, _ = PL.forward_delta(a["model"], f2, w["tw_tokens"], a["norm"], DEV)
        curves[lab] = d2 + lt
    fig, axc = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    x = np.arange(len(db))
    axc[0].plot(x, db + lt, "k-", lw=1.6, label="base 予測TVT")
    axc[0].plot(x, curves["z_rel +10"], "r-", lw=1, label="z_rel +10")
    axc[0].plot(x, curves["z_rel -10"], "b-", lw=1, label="z_rel -10")
    axc[0].set_title(f"代表井 wid={w['wid']} (z_rel slope={zs[rep_i]:+.3f}): z_rel±10 は\n"
                     "カーブを平行に上下(=弱 level ノブ)")
    axc[0].set_xlabel("eval step"); axc[0].set_ylabel("予測 TVT [ft]"); axc[0].legend(fontsize=8); axc[0].invert_yaxis()
    axc[1].plot(x, db + lt, "k-", lw=1.6, label="base 予測TVT")
    axc[1].plot(x, curves["md_since +10"], "r-", lw=1, label="md_since +10")
    axc[1].plot(x, curves["md_since -10"], "b-", lw=1, label="md_since -10")
    axc[1].set_title("同井: md_since±10 は重なり(=完全 shift 不変)")
    axc[1].set_xlabel("eval step"); axc[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "verify_A1_repwell_curves.png"), bbox_inches="tight")
    plt.close(fig)
    print("wrote 3 figs to figs/")


if __name__ == "__main__":
    main()
