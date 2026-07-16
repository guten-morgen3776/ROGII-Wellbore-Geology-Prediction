"""
exp239 A2 — 推論時 occlusion / channel ablation(展開済み WARP の実依存)。

exp214 は「再学習ablation」で幾何・GRの必要性を示した。A2 は別物:
「全 ch で学習した展開済みモデルがテスト時に実際に何に依存するか」を occlusion で測る。

手順:
 1. baseline honest OOF = 11.3089 を再取得・検算。
 2. 各井を正規化 → 対象チャネルを 0(=正規化平均)に置換 → forward_norm_feat 再予測
    → 773井 honest pooled RMSE。15ch すべてで ΔRMSE=(occluded - 11.3089)。
 3. グループ occlusion: GR全7ch=0 / 幾何全8ch=0 / typewell ruler無効化(tw_norm 全0)。
 4. exp214 の再学習ablation(GR-only 15.64, geom-only 14.15, both 11.31)と比較。
 5. 図(a)15ch ΔRMSE 横棒 (b)グループ棒 (c)上位chの井別ΔSSE分布。

CPU固定。出力: figs/A2_*.png, res_A2.json。
"""
import os, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import torch

import probe_lib as PL

torch.set_num_threads(4)
HERE = Path(__file__).resolve().parent
FIGS = HERE / "figs"; FIGS.mkdir(exist_ok=True)

BASE_EXPECT = 11.3089
FLAT_EXPECT = 15.9099


def pooled_from_sse(sse_arr, n_arr):
    return float(np.sqrt(np.sum(sse_arr) / np.sum(n_arr)))


def main():
    dev = PL.get_device()
    wells = PL.load_wells()
    assets = PL.load_fold_assets(wells, device=dev)

    # ---- 1. baseline 検算 ----
    t0 = time.time()
    base_preds, base_cv = PL.honest_oof(wells, assets, dev)
    flat_cv = PL.flat_cv(wells)
    print(f"[A2] baseline honest OOF CV={base_cv:.4f} (期待 {BASE_EXPECT}) | flat={flat_cv:.4f} "
          f"(期待 {FLAT_EXPECT}) | {time.time()-t0:.1f}s")
    assert abs(base_cv - BASE_EXPECT) < 1e-3, f"baseline 不一致 {base_cv}"
    assert abs(flat_cv - FLAT_EXPECT) < 1e-3, f"flat 不一致 {flat_cv}"

    # ---- 井ごとに正規化済み特徴を precompute(fold norm 使用)----
    W = len(wells)
    n_arr = np.array([w["n_eval"] for w in wells], dtype=np.float64)
    prep = []  # (feat_norm(L,C), tw_norm(T,2), target, last_tvt, model)
    for w in wells:
        a = assets[w["fold"]]
        norm = a["norm"]
        fn = ((w["features"] - norm["fmean"]) / norm["fstd"]).astype(np.float32)
        tn = ((w["tw_tokens"] - norm["tmean"]) / norm["tstd"]).astype(np.float32)
        prep.append((fn, tn, w["target_tvt"], float(w["last_tvt"]), a["model"]))

    # baseline per-well SSE via forward_norm_feat(honest_oof と bit 一致するはず)
    base_sse = np.zeros(W)
    t0 = time.time()
    for i, (fn, tn, tgt, last, model) in enumerate(prep):
        delta = PL.forward_norm_feat(model, fn, tn, dev)
        pred = delta + last
        base_sse[i] = float(np.sum((tgt - pred) ** 2))
    base_cv2 = pooled_from_sse(base_sse, n_arr)
    print(f"[A2] baseline via forward_norm_feat CV={base_cv2:.4f} "
          f"(honest_oof と一致: {abs(base_cv2-base_cv)<1e-6}) | {time.time()-t0:.1f}s")

    C = len(PL.CH_NAMES)  # 15

    def occlude_run(mut_feat=None, zero_tw=False):
        """mut_feat(fn)->fn' で特徴を変異(None=そのまま), zero_tw=True で tw_norm を全0。
        戻り: (cv, per_well_sse[W])"""
        sse = np.zeros(W)
        for i, (fn, tn, tgt, last, model) in enumerate(prep):
            fx = mut_feat(fn) if mut_feat is not None else fn
            tx = np.zeros_like(tn) if zero_tw else tn
            delta = PL.forward_norm_feat(model, fx, tx, dev)
            pred = delta + last
            sse[i] = float(np.sum((tgt - pred) ** 2))
        return pooled_from_sse(sse, n_arr), sse

    # ---- 2. 個別 ch occlusion ----
    ch_cv = np.zeros(C)
    ch_sse = np.zeros((C, W))
    for c in range(C):
        def mut(fn, c=c):
            fx = fn.copy(); fx[:, c] = 0.0; return fx
        t0 = time.time()
        cv_c, sse_c = occlude_run(mut_feat=mut)
        ch_cv[c] = cv_c; ch_sse[c] = sse_c
        print(f"[A2] occ ch{c:2d} {PL.CH_NAMES[c]:9s} CV={cv_c:.4f} "
              f"ΔRMSE={cv_c-base_cv:+.4f} | {time.time()-t0:.1f}s")

    ch_delta = ch_cv - base_cv

    # ---- 3. グループ occlusion ----
    def mut_gr(fn):
        fx = fn.copy(); fx[:, PL.GR_CH] = 0.0; return fx

    def mut_geo(fn):
        fx = fn.copy(); fx[:, PL.GEO_CH] = 0.0; return fx

    grp = {}
    for name, kw in [("GR_all7", dict(mut_feat=mut_gr)),
                     ("GEOM_all8", dict(mut_feat=mut_geo)),
                     ("RULER_tw", dict(zero_tw=True))]:
        t0 = time.time()
        cv_g, sse_g = occlude_run(**kw)
        grp[name] = dict(cv=cv_g, delta=cv_g - base_cv, sse=sse_g)
        print(f"[A2] group {name:12s} CV={cv_g:.4f} ΔRMSE={cv_g-base_cv:+.4f} | {time.time()-t0:.1f}s")

    # 追加: GR+幾何 両方 occlude(typewell だけ残す)= どこまで崩れるか参照
    def mut_both(fn):
        fx = fn.copy(); fx[:, :] = 0.0; return fx
    t0 = time.time()
    cv_allfeat, sse_allfeat = occlude_run(mut_feat=mut_both)
    grp["ALLFEAT_zero"] = dict(cv=cv_allfeat, delta=cv_allfeat - base_cv, sse=sse_allfeat)
    print(f"[A2] group ALLFEAT_zero CV={cv_allfeat:.4f} ΔRMSE={cv_allfeat-base_cv:+.4f} | {time.time()-t0:.1f}s")

    # ---- 図(a) 15ch ΔRMSE 横棒(降順, GR/幾何 色分け)----
    plt = PL.setup_jp_font()
    order = np.argsort(ch_delta)[::-1]
    colors = ["#d62728" if c in PL.GR_CH else "#1f77b4" for c in order]
    fig, ax = plt.subplots(figsize=(9, 6))
    yy = np.arange(C)
    ax.barh(yy, ch_delta[order], color=colors)
    ax.set_yticks(yy); ax.set_yticklabels([PL.CH_NAMES[c] for c in order])
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8)
    for j, c in enumerate(order):
        v = ch_delta[c]
        ax.text(v + (0.02 if v >= 0 else -0.02), j, f"{v:+.3f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.set_xlabel("ΔRMSE = occluded − baseline(11.3089)  [ft]  (大=依存強)")
    ax.set_title("A2 推論時 occlusion: 各chを平均置換した時のCV悪化(降順)\n赤=GR系7ch, 青=幾何系8ch")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#d62728", label="GR系"), Patch(color="#1f77b4", label="幾何系")],
              loc="lower right")
    fig.tight_layout(); fig.savefig(FIGS / "A2_channel_delta.png"); plt.close(fig)

    # ---- 図(b) グループ棒 ----
    fig, ax = plt.subplots(figsize=(8, 5))
    gnames = ["GR_all7", "GEOM_all8", "RULER_tw", "ALLFEAT_zero"]
    glabels = ["GR全7ch=0", "幾何全8ch=0", "typewell ruler無効\n(tw全0)", "全特徴=0\n(twのみ残)"]
    gvals = [grp[g]["delta"] for g in gnames]
    gcol = ["#d62728", "#1f77b4", "#2ca02c", "#7f7f7f"]
    bars = ax.bar(range(len(gnames)), gvals, color=gcol)
    ax.set_xticks(range(len(gnames))); ax.set_xticklabels(glabels, fontsize=9)
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(flat_cv - base_cv, color="orange", ls="--", lw=1.2,
               label=f"flat持続性の悪化幅 (+{flat_cv-base_cv:.2f})")
    for b, v in zip(bars, gvals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.05, f"{v:+.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("ΔRMSE = occluded − baseline  [ft]")
    ax.set_title("A2 グループ occlusion(推論時)\nベースライン=11.3089, flat=15.9099")
    ax.legend()
    fig.tight_layout(); fig.savefig(FIGS / "A2_group_delta.png"); plt.close(fig)

    # ---- 図(c) 上位chの井別ΔSSE分布 ----
    # 井別 ΔSSE を RMSE 寄与に正規化しないで raw SSE で。上位4 ch。
    top4 = order[:4]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    # 左: 上位4chの井別ΔRMSE寄与ヒスト(√ベースで見やすく符号付き)
    ax = axes[0]
    for c in top4:
        dsse = ch_sse[c] - base_sse                        # 井別 ΔSSE
        # 井別 RMSE 相当のΔ: sqrt(occ/n) - sqrt(base/n)
        drmse_w = np.sqrt(ch_sse[c] / n_arr) - np.sqrt(base_sse / n_arr)
        ax.hist(drmse_w, bins=60, histtype="step", lw=1.6,
                label=f"{PL.CH_NAMES[c]} (ΣΔSSE寄与 ΔRMSE={ch_delta[c]:+.3f})")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("井別 ΔRMSE = √(occ_sse/n) − √(base_sse/n)  [ft]")
    ax.set_ylabel("井数")
    ax.set_yscale("log")
    ax.set_title("上位4ch: 井別 occlusion 影響の分布(log井数)")
    ax.legend(fontsize=8)
    # 右: 支配ch(z_rel想定)の per-well ΔSSE を n_eval 順に散布(尾の集中を見る)
    ax = axes[1]
    cdom = int(order[0])
    dsse_dom = ch_sse[cdom] - base_sse
    frac = np.cumsum(np.sort(dsse_dom)[::-1]) / np.sum(np.abs(dsse_dom))
    ax.plot(np.arange(1, W + 1), frac, color="#d62728", lw=1.8)
    # 上位何井でΔSSEの何%か
    for k in [10, 50, 100]:
        ax.axvline(k, color="gray", ls=":", lw=0.8)
        ax.text(k, 0.05, f"n={k}\n{frac[k-1]*100:.0f}%", fontsize=8, ha="center")
    ax.set_xlabel("井数(ΔSSE降順)")
    ax.set_ylabel("累積 ΔSSE 割合")
    ax.set_title(f"支配ch '{PL.CH_NAMES[cdom]}' の occlusion 影響: 井別ΔSSE集中(Lorenz)")
    ax.set_xscale("log")
    fig.tight_layout(); fig.savefig(FIGS / "A2_perwell_dist.png"); plt.close(fig)

    # ---- JSON 保存 ----
    out = dict(
        baseline_cv=base_cv,
        baseline_cv_via_forward=base_cv2,
        flat_cv=flat_cv,
        expect_baseline=BASE_EXPECT, expect_flat=FLAT_EXPECT,
        n_wells=W, total_n_eval=int(np.sum(n_arr)),
        channel_names=PL.CH_NAMES,
        gr_ch=PL.GR_CH, geo_ch=PL.GEO_CH,
        channel_occlusion={PL.CH_NAMES[c]: dict(cv=float(ch_cv[c]), delta_rmse=float(ch_delta[c]))
                           for c in range(C)},
        channel_delta_sorted=[(PL.CH_NAMES[int(c)], float(ch_delta[int(c)])) for c in order],
        group_occlusion={g: dict(cv=float(grp[g]["cv"]), delta_rmse=float(grp[g]["delta"]))
                         for g in grp},
        exp214_retrain_ablation=dict(gr_only=15.64, geom_only=14.15, both=11.31,
                                     note="再学習ablation(exp214)。A2は展開済みモデルのテスト時依存で別物"),
        dominant_channel=PL.CH_NAMES[int(order[0])],
        dominant_top10_dsse_frac=float(np.cumsum(np.sort(ch_sse[int(order[0])]-base_sse)[::-1])[9]
                                       / np.sum(np.abs(ch_sse[int(order[0])]-base_sse))),
    )
    json.dump(out, open(HERE / "res_A2.json", "w"), indent=2, ensure_ascii=False)
    print("[A2] wrote res_A2.json + 3 figs")

    # ---- コンソール要約 ----
    print("\n=== A2 要約 ===")
    print(f"baseline={base_cv:.4f}")
    print("ch ΔRMSE 降順:")
    for c in order:
        tag = "GR" if c in PL.GR_CH else "GEOM"
        print(f"  {PL.CH_NAMES[c]:9s}[{tag}] {ch_delta[c]:+.4f}")
    print("group:")
    for g in grp:
        print(f"  {g:14s} ΔRMSE={grp[g]['delta']:+.4f} (CV={grp[g]['cv']:.4f})")
    return out


if __name__ == "__main__":
    main()
