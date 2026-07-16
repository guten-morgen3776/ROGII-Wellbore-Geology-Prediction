"""
exp239 B2 — typewell cross-attention 重みの可視化(系列登録の実在検証) → Q3
目的: 型井ルーラーへの cross-attn が「GR/レベル一致位置」に attend するか(=系列登録が実在するか)。
      diffuse(ほぼ一様)なら ruler ほぼ未使用を定量化(exp214: ruler 寄与 -0.26 と整合するか)。

各水平位置 s について:
  attend_tvt[s] = Σ_t attn[s,t]·tw_tvt_rel[t]  … attend 先の型井 TVT レベル(ft, last_tvt 相対)
  attend_gr[s]  = Σ_t attn[s,t]·tw_gr[t]        … attend 先の型井 GR
  entropy[s]    = -Σ_t p log p                   … 実効 attend token 数 = exp(entropy)
判定:
  corr(attend_tvt, delta) 大 → ルーラーを位置(レベル)参照に使用
  corr(attend_gr,  hgr)   大 → GR 一致 attend(系列登録)
  effective_tokens ≈ 192  → 一様(未使用)
773 井フルで集計。代表 5 井は heatmap を描く。
"""
import os, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import probe_lib as PL

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)

REPS = {  # 代表井: key=wid, val=ラベル
    "2c0c4a4e": "当たり(rmse1.42)",
    "a959858c": "大外し(rmse52.5)",
    "ed6436d6": "平坦(rmse12.7)",
    "ccedb12b": "断層(rmse6.88)",
    "efe96181": "WARP>PF(rmse7.99)",
}
LOGMAX = np.log(192.0)  # 一様分布のエントロピー(実効192トークン)


def safe_corr(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def analyze_well(model, w, norm, dev):
    """1 井の cross-attn 登録メトリクスを返す。attn(L,192), delta(L,) 等も同梱。"""
    attn = PL.cross_attn_weights(model, w["features"], w["tw_tokens"], norm, dev)  # (L,192)
    delta, _ = PL.forward_delta(model, w["features"], w["tw_tokens"], norm, dev)   # (L,)  TVT_rel 予測
    tw_gr = w["tw_tokens"][:, 0].astype(np.float64)      # (192,)
    tw_tvt = w["tw_tokens"][:, 1].astype(np.float64)     # (192,)  = tgrid - last_tvt
    hgr = w["features"][:, 0].astype(np.float64)         # (L,)   水平 GR

    # 行和=1 を確認・正規化(数値保険)
    rowsum = attn.sum(1, keepdims=True)
    p = attn / np.clip(rowsum, 1e-12, None)

    attend_tvt = p @ tw_tvt          # (L,) attend 先レベル
    attend_gr = p @ tw_gr            # (L,) attend 先 GR
    ent = -(p * np.log(np.clip(p, 1e-12, None))).sum(1)   # (L,) エントロピー
    eff = np.exp(ent)                # (L,) 実効トークン数
    pmax = p.max(1)                  # (L,) 最大 attention 重み

    return dict(
        wid=w["wid"], fold=int(w["fold"]), n_eval=int(w["n_eval"]),
        attn=attn, p=p, delta=delta, tw_gr=tw_gr, tw_tvt=tw_tvt, hgr=hgr,
        attend_tvt=attend_tvt, attend_gr=attend_gr, ent=ent, eff=eff, pmax=pmax,
        corr_tvt_delta=safe_corr(attend_tvt, delta),
        corr_gr_hgr=safe_corr(attend_gr, hgr),
        mean_ent=float(ent.mean()), mean_eff=float(eff.mean()),
        eff_frac=float(eff.mean() / 192.0),
        mean_pmax=float(pmax.mean()),
        mean_attend_tvt=float(attend_tvt.mean()),   # attend 先レベルの中心(0 に近い=水平帯を見る)
        std_attend_tvt=float(attend_tvt.std()),
        std_delta=float(delta.std()),
        # attend 先レベルが予測レベルからどれだけ離れるか(0 なら完全一致 registration)
        mean_abs_attend_minus_delta=float(np.mean(np.abs(attend_tvt - delta))),
        # attention 質量が予測レベル ±20ft 窓に何割入るか
        mass_near_delta=float(np.mean([
            p[s, np.abs(tw_tvt - delta[s]) <= 20.0].sum() for s in range(len(delta))
        ])),
        # 参照: 全型井 TVT 範囲(この帯にどれだけ広いか)
        tw_tvt_span=float(tw_tvt.max() - tw_tvt.min()),
    )


def make_heatmap(reps_data, wells_by_id, assets, dev):
    plt = PL.setup_jp_font()
    import matplotlib.pyplot as _plt  # noqa
    n = len(reps_data)
    fig, axes = plt.subplots(n, 1, figsize=(13, 3.0 * n))
    if n == 1:
        axes = [axes]
    for ax, (wid, r) in zip(axes, reps_data.items()):
        p = r["p"]                 # (L,192)
        tw_tvt = r["tw_tvt"]       # (192,)  型井レベル軸
        delta = r["delta"]         # (L,)   予測レベル
        L = p.shape[0]
        # token 軸は tw_tvt_rel(単調)。extent は [x0,x1,y0,y1]
        y0, y1 = tw_tvt[0], tw_tvt[-1]
        im = ax.imshow(p.T, aspect="auto", origin="lower",
                       extent=[0, L, y0, y1], cmap="magma",
                       vmax=np.percentile(p, 99.5))
        # 予測レベル(delta)を重ね描き → attention が追えば registration
        ax.plot(np.arange(L), delta, color="cyan", lw=1.3, label="予測 TVT_rel (delta)")
        # attend 先レベルの重心
        ax.plot(np.arange(L), r["attend_tvt"], color="lime", lw=1.0, ls="--",
                label="attend 先レベル重心")
        ax.axhline(0.0, color="white", lw=0.6, ls=":", alpha=0.7)
        ax.set_ylabel("型井 TVT_rel (ft)")
        ax.set_title(f"{wid} [{REPS[wid]}] fold{r['fold']} | "
                     f"corr(attend_tvt,delta)={r['corr_tvt_delta']:.2f} "
                     f"corr(attend_gr,hgr)={r['corr_gr_hgr']:.2f} "
                     f"実効tok={r['mean_eff']:.0f}/192 mass±20ft={r['mass_near_delta']:.2f}",
                     fontsize=9)
        # 予測レベル帯(±60ft)にズームして registration を見やすく
        lo = min(delta.min(), r["attend_tvt"].min()) - 30
        hi = max(delta.max(), 0) + 30
        ax.set_ylim(max(y0, lo), min(y1, hi) if hi < y1 else y1)
        ax.legend(loc="upper right", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="attn weight")
    axes[-1].set_xlabel("水平位置 s (eval zone step)")
    fig.suptitle("B2: typewell cross-attention ヒートマップ(縦=型井TVT_rel, 横=MD step)\n"
                 "予測レベル帯にズーム。cyan=予測 delta / lime=attend重心",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(FIGS, "B2_attn_heatmaps.png")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def make_gr_align_fig(reps_data):
    """代表井の attend_gr vs hgr と attend_tvt vs delta の時系列重ね描き。"""
    plt = PL.setup_jp_font()
    n = len(reps_data)
    fig, axes = plt.subplots(n, 2, figsize=(14, 2.4 * n))
    for i, (wid, r) in enumerate(reps_data.items()):
        L = len(r["delta"])
        x = np.arange(L)
        axg = axes[i, 0]
        axg.plot(x, r["hgr"], color="k", lw=0.6, alpha=0.7, label="水平 GR (hgr)")
        axg.plot(x, r["attend_gr"], color="crimson", lw=0.9, label="attend 先 GR")
        axg.set_title(f"{wid} GR: corr={r['corr_gr_hgr']:.2f}", fontsize=8)
        axg.set_ylabel("GR (API)")
        if i == 0:
            axg.legend(fontsize=7, loc="upper right")
        axl = axes[i, 1]
        axl.plot(x, r["delta"], color="navy", lw=0.9, label="予測 TVT_rel (delta)")
        axl.plot(x, r["attend_tvt"], color="green", lw=0.9, ls="--", label="attend 先レベル")
        axl.set_title(f"{wid} LEVEL: corr={r['corr_tvt_delta']:.2f} "
                      f"|attend-delta|={r['mean_abs_attend_minus_delta']:.0f}ft", fontsize=8)
        axl.set_ylabel("TVT_rel (ft)")
        if i == 0:
            axl.legend(fontsize=7, loc="upper right")
    axes[-1, 0].set_xlabel("水平位置 s")
    axes[-1, 1].set_xlabel("水平位置 s")
    fig.suptitle("B2: attend 先 GR/レベル vs 水平 GR/予測レベル(系列登録の直接検証)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(FIGS, "B2_gr_level_alignment.png")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def make_dist_fig(rows):
    plt = PL.setup_jp_font()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    ct = np.array([r["corr_tvt_delta"] for r in rows], float)
    cg = np.array([r["corr_gr_hgr"] for r in rows], float)
    eff = np.array([r["mean_eff"] for r in rows], float)
    mass = np.array([r["mass_near_delta"] for r in rows], float)
    rmse = np.array([r["rmse"] for r in rows], float)
    bias = np.array([r["bias"] for r in rows], float)
    pmax = np.array([r["mean_pmax"] for r in rows], float)

    ax = axes[0, 0]
    ax.hist(ct[~np.isnan(ct)], bins=40, color="steelblue", edgecolor="k", alpha=0.8)
    ax.axvline(np.nanmedian(ct), color="r", ls="--", label=f"median={np.nanmedian(ct):.2f}")
    ax.set_title("corr(attend_tvt, 予測delta)\n(レベル登録の強さ)"); ax.set_xlabel("相関"); ax.legend()

    ax = axes[0, 1]
    ax.hist(cg[~np.isnan(cg)], bins=40, color="indianred", edgecolor="k", alpha=0.8)
    ax.axvline(np.nanmedian(cg), color="b", ls="--", label=f"median={np.nanmedian(cg):.2f}")
    ax.set_title("corr(attend_gr, 水平hgr)\n(GR 一致 attend の強さ)"); ax.set_xlabel("相関"); ax.legend()

    ax = axes[0, 2]
    ax.hist(eff, bins=40, color="seagreen", edgecolor="k", alpha=0.8)
    ax.axvline(np.median(eff), color="r", ls="--", label=f"median={np.median(eff):.0f}/192")
    ax.axvline(192, color="k", ls=":", label="一様=192(未使用)")
    ax.set_title("実効 attend トークン数 exp(entropy)\n(192 に近い=diffuse=未使用)")
    ax.set_xlabel("実効トークン数"); ax.legend()

    ax = axes[1, 0]
    ax.hist(mass, bins=40, color="darkorange", edgecolor="k", alpha=0.8)
    ax.axvline(np.median(mass), color="b", ls="--", label=f"median={np.median(mass):.3f}")
    unif = 40.0 / np.array([r["tw_tvt_span"] for r in rows])  # 一様なら ±20ft 窓=40/span
    ax.axvline(np.median(unif), color="gray", ls=":", label=f"一様期待≈{np.median(unif):.3f}")
    ax.set_title("予測レベル±20ft 窓内の attention 質量\n(登録なら高い/一様なら低い)")
    ax.set_xlabel("質量割合"); ax.legend()

    ax = axes[1, 1]
    sc = ax.scatter(ct, np.abs(bias), c=eff, cmap="viridis", s=10, alpha=0.7)
    ax.set_xlabel("corr(attend_tvt, delta)"); ax.set_ylabel("|bias| (ft)")
    ax.set_title("登録相関 vs 井別 |bias|\n(色=実効トークン数)")
    fig.colorbar(sc, ax=ax, label="実効tok")

    ax = axes[1, 2]
    ax.scatter(cg, rmse, s=10, alpha=0.6, color="purple")
    ax.set_xlabel("corr(attend_gr, hgr)"); ax.set_ylabel("井別 rmse (ft)")
    ax.set_ylim(0, min(60, np.nanpercentile(rmse, 99)))
    ax.set_title("GR 一致 attend vs 井別 rmse")

    fig.suptitle("B2: 773 井フル cross-attention 登録メトリクス分布", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(FIGS, "B2_distributions.png")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    import pandas as pd
    dev = PL.get_device()
    print(f"[B2] device={dev}")
    wells = PL.load_wells()
    assets = PL.load_fold_assets(wells, device=dev)
    wells_by_id = {w["wid"]: w for w in wells}

    # 井別 rmse/bias を wells.csv から
    wdf = pd.read_csv(os.path.join(HERE, "..", "exp228", "wells.csv"))
    rmse_map = dict(zip(wdf["wid"], wdf["rmse"]))
    bias_map = dict(zip(wdf["wid"], wdf["bias"]))
    uw_map = dict(zip(wdf["wid"], wdf["underwarp"]))

    rows = []
    reps_data = {}
    for i, w in enumerate(wells):
        a = assets[w["fold"]]
        r = analyze_well(a["model"], w, a["norm"], dev)
        r["rmse"] = float(rmse_map.get(w["wid"], np.nan))
        r["bias"] = float(bias_map.get(w["wid"], np.nan))
        r["underwarp"] = float(uw_map.get(w["wid"], np.nan))
        if w["wid"] in REPS:
            reps_data[w["wid"]] = r
        # heavy arrays は集計 rows から除く
        rows.append({k: v for k, v in r.items()
                     if not isinstance(v, np.ndarray)})
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(wells)} done")

    # rep を REPS の順に
    reps_data = {k: reps_data[k] for k in REPS if k in reps_data}

    # ---- 集計 ----
    def arr(key):
        return np.array([r[key] for r in rows], float)
    ct = arr("corr_tvt_delta"); cg = arr("corr_gr_hgr")
    eff = arr("mean_eff"); mass = arr("mass_near_delta")
    span = arr("tw_tvt_span")
    unif_mass = 40.0 / span  # 一様分布での ±20ft 窓質量の期待

    summary = dict(
        n_wells=len(rows),
        honest_oof_expected=11.3089,
        corr_tvt_delta=dict(mean=float(np.nanmean(ct)), median=float(np.nanmedian(ct)),
                            std=float(np.nanstd(ct)),
                            p10=float(np.nanpercentile(ct, 10)),
                            p90=float(np.nanpercentile(ct, 90)),
                            frac_abs_gt_0p3=float(np.mean(np.abs(ct[~np.isnan(ct)]) > 0.3))),
        corr_gr_hgr=dict(mean=float(np.nanmean(cg)), median=float(np.nanmedian(cg)),
                         std=float(np.nanstd(cg)),
                         p10=float(np.nanpercentile(cg, 10)),
                         p90=float(np.nanpercentile(cg, 90)),
                         frac_abs_gt_0p3=float(np.mean(np.abs(cg[~np.isnan(cg)]) > 0.3))),
        mean_eff_tokens=dict(mean=float(eff.mean()), median=float(np.median(eff)),
                             min=float(eff.min()), max=float(eff.max()),
                             frac_over_150=float(np.mean(eff > 150)),
                             frac_under_50=float(np.mean(eff < 50))),
        eff_frac_of_192=float(eff.mean() / 192.0),
        mass_near_delta=dict(mean=float(mass.mean()), median=float(np.median(mass))),
        uniform_mass_expected=dict(mean=float(unif_mass.mean()), median=float(np.median(unif_mass))),
        mass_over_uniform_ratio=float(np.median(mass) / np.median(unif_mass)),
        mean_attend_tvt_center=float(np.mean([r["mean_attend_tvt"] for r in rows])),
        mean_abs_attend_minus_delta=float(np.mean([r["mean_abs_attend_minus_delta"] for r in rows])),
    )

    # good vs bad well 比較(rmse で 3 群)
    rmse_all = arr("rmse")
    good = rmse_all < np.nanpercentile(rmse_all, 25)
    bad = rmse_all > np.nanpercentile(rmse_all, 75)
    summary["good_vs_bad"] = dict(
        good_corr_gr_hgr=float(np.nanmean(cg[good])),
        bad_corr_gr_hgr=float(np.nanmean(cg[bad])),
        good_corr_tvt_delta=float(np.nanmean(ct[good])),
        bad_corr_tvt_delta=float(np.nanmean(ct[bad])),
        good_mean_eff=float(np.nanmean(eff[good])),
        bad_mean_eff=float(np.nanmean(eff[bad])),
    )

    # rep 井の要約(スカラのみ)
    summary["reps"] = {}
    for wid, r in reps_data.items():
        summary["reps"][wid] = dict(
            label=REPS[wid], fold=r["fold"], rmse=r["rmse"], bias=r["bias"],
            corr_tvt_delta=r["corr_tvt_delta"], corr_gr_hgr=r["corr_gr_hgr"],
            mean_eff=r["mean_eff"], mean_pmax=r["mean_pmax"],
            mass_near_delta=r["mass_near_delta"],
            mean_attend_tvt=r["mean_attend_tvt"],
            mean_abs_attend_minus_delta=r["mean_abs_attend_minus_delta"],
            tw_tvt_span=r["tw_tvt_span"],
        )

    # ---- 図 ----
    f1 = make_heatmap(reps_data, wells_by_id, assets, dev)
    f2 = make_gr_align_fig(reps_data)
    f3 = make_dist_fig(rows)
    summary["figs"] = [f1, f2, f3]

    with open(os.path.join(HERE, "res_B2.json"), "w") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    print("\n===== B2 SUMMARY =====")
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("reps",)}, indent=2, ensure_ascii=False))
    print("\n-- reps --")
    for wid, s in summary["reps"].items():
        print(f"{wid} {s['label']}: corr(tvt,delta)={s['corr_tvt_delta']:.3f} "
              f"corr(gr,hgr)={s['corr_gr_hgr']:.3f} eff={s['mean_eff']:.0f}/192 "
              f"mass±20={s['mass_near_delta']:.3f} attend_center={s['mean_attend_tvt']:.0f}ft")
    print("\nfigs:", f1, f2, f3)


if __name__ == "__main__":
    main()
