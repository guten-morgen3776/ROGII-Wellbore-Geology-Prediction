"""
V3 敵対検証: A2(occlusion)の健全性 + 集計健全性クロスチェック。

独立実装方針(A2 の probe_A2.py コードを流用しない):
- baseline は PL.honest_oof(predict_well 経路)で再取得 → 11.3089 / flat 15.9099 をゲート。
- occlusion は A2 の forward_norm_feat(正規化空間で ch=0)とは別経路の
  PL.forward_delta(RAW 経路)を使う。RAW 空間で対象チャネルを norm["fmean"] に置換
  (= 正規化後 0 と代数的に等価)し、内部で正規化 → forward。パイプライン全体を独立に再実行。
- typewell ruler occ は tw_raw を各トークン tmean に置換(= 正規化後 0)。
- 上位 ch(dzdmd, gr_d1, dydmd, z_rel)+ 群(GR全7 / 幾何全8 / ruler / 全特徴0)を独立算出し
  A2 の値と ΔRMSE 一致を照合。
- 解釈チェック: テスト時 occ ΔRMSE と exp214 再学習ablation(gr_only15.64/geom_only14.15/both11.31)
  の整合。「テスト時依存 ≠ 訓練時必要性」で A2 の主張が過大/過小でないか判定。

CPU 固定。出力: figs/verifyA2_*.png, res_verify_A2.json。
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

# A2 が主張する値(res_A2.json / タスク key_numbers から転記, 照合対象)
A2_CH = {"dzdmd": 34.56177577564073, "gr_d1": 13.030716175786452,
         "dydmd": 9.833008674149642, "z_rel": 5.3692348183364835}
A2_GRP = {"GR_all7": 8.776903990687138, "GEOM_all8": 5.557785671082417,
          "RULER_tw": 0.7070728686390897, "ALLFEAT_zero": 5.996381740552671}
A2_GRP_CV = {"GR_all7": 20.08578447869135, "GEOM_all8": 16.86666615908663,
             "RULER_tw": 12.015953356643303, "ALLFEAT_zero": 17.305262228556884}
EXP214 = {"gr_only": 15.64, "geom_only": 14.15, "both": 11.31}


def pooled_from_sse(sse, n):
    return float(np.sqrt(np.sum(sse) / np.sum(n)))


def main():
    dev = PL.get_device()
    wells = PL.load_wells()
    assets = PL.load_fold_assets(wells, device=dev)
    W = len(wells)
    n_arr = np.array([w["n_eval"] for w in wells], dtype=np.float64)

    # ---- ゲート1: baseline & flat(predict_well 経路)----
    t0 = time.time()
    base_preds, base_cv = PL.honest_oof(wells, assets, dev)
    flat_cv = PL.flat_cv(wells)
    print(f"[V] gate baseline(honest_oof)={base_cv:.6f} (期待{BASE_EXPECT}) "
          f"flat={flat_cv:.6f} (期待{FLAT_EXPECT}) {time.time()-t0:.1f}s")
    gate_base = abs(base_cv - BASE_EXPECT) < 1e-3
    gate_flat = abs(flat_cv - FLAT_EXPECT) < 1e-3

    # ---- 独立 forward_delta 経路で baseline & per-well SSE(A2 とは別ルート)----
    def run_occlude(occ_ch=None, occ_tw=False):
        """occ_ch: 潰す ch の list(RAW を fmean に). occ_tw: tw を tmean に.
        戻り: (cv, per_well_sse[W])."""
        sse = np.zeros(W)
        for i, w in enumerate(wells):
            a = assets[w["fold"]]; norm = a["norm"]; model = a["model"]
            feat = w["features"].astype(np.float64).copy()
            if occ_ch:
                for c in occ_ch:
                    feat[:, c] = norm["fmean"][c]          # RAW を train 平均に(正規化後0と等価)
            if occ_tw:
                tw = np.broadcast_to(norm["tmean"].astype(np.float64),
                                     w["tw_tokens"].shape).copy()
            else:
                tw = w["tw_tokens"].astype(np.float64)
            delta, _ = PL.forward_delta(model, feat, tw, norm, dev)
            pred = delta + float(w["last_tvt"])
            sse[i] = float(np.sum((w["target_tvt"] - pred) ** 2))
        return pooled_from_sse(sse, n_arr), sse

    t0 = time.time()
    base_cv_fd, base_sse = run_occlude()
    print(f"[V] baseline via forward_delta(独立経路)={base_cv_fd:.6f} "
          f"|Δ vs honest_oof|={abs(base_cv_fd-base_cv):.2e} {time.time()-t0:.1f}s")
    gate_forward = abs(base_cv_fd - base_cv) < 1e-4

    # ---- 単 ch occlusion(A2 上位4 を独立再計算)----
    single = {}
    for name in ["dzdmd", "gr_d1", "dydmd", "z_rel"]:
        c = PL.CH_NAMES.index(name)
        t0 = time.time()
        cv_c, _ = run_occlude(occ_ch=[c])
        d = cv_c - base_cv_fd
        single[name] = dict(cv=cv_c, delta=d, a2_delta=A2_CH[name],
                            match=abs(d - A2_CH[name]) < 5e-3)
        print(f"[V] occ {name:7s} CV={cv_c:.4f} Δ={d:+.4f} (A2 {A2_CH[name]:+.4f}) "
              f"match={single[name]['match']} {time.time()-t0:.1f}s")

    # ---- 群 occlusion(独立再計算)----
    group = {}
    specs = {"GR_all7": dict(occ_ch=list(PL.GR_CH)),
             "GEOM_all8": dict(occ_ch=list(PL.GEO_CH)),
             "RULER_tw": dict(occ_tw=True),
             "ALLFEAT_zero": dict(occ_ch=list(range(15)))}
    for name, kw in specs.items():
        t0 = time.time()
        cv_g, sse_g = run_occlude(**kw)
        d = cv_g - base_cv_fd
        group[name] = dict(cv=cv_g, delta=d, a2_delta=A2_GRP[name], a2_cv=A2_GRP_CV[name],
                           match=abs(d - A2_GRP[name]) < 5e-3, sse=sse_g.tolist())
        print(f"[V] group {name:13s} CV={cv_g:.4f} Δ={d:+.4f} (A2 {A2_GRP[name]:+.4f}) "
              f"match={group[name]['match']} {time.time()-t0:.1f}s")

    # ---- 解釈チェック: テスト時 occ vs 再学習 ablation ----
    # 再学習: geom_only(14.15) < gr_only(15.64) → 幾何単体の方が強い信号
    # テスト時: GR除去(20.09) > 幾何除去(16.87) → GR除去の方が悪化大
    # かつ 単ch dzdmd除去(45.87)・GR全除去(20.09) は全特徴0(17.31)より悪い箇所あり
    interp = dict(
        retrain_geom_better_than_gr=EXP214["geom_only"] < EXP214["gr_only"],
        occ_gr_removal_worse_than_geom_removal=group["GR_all7"]["cv"] > group["GEOM_all8"]["cv"],
        occ_gr_group_worse_than_allfeat=group["GR_all7"]["cv"] > group["ALLFEAT_zero"]["cv"],
        occ_dzdmd_single_worse_than_allfeat=single["dzdmd"]["cv"] > group["ALLFEAT_zero"]["cv"],
        occ_both_groups_worse_than_flat=(group["GR_all7"]["cv"] > flat_cv and
                                         group["GEOM_all8"]["cv"] > flat_cv),
        occ_gr_worse_than_retrain_geom_only=group["GR_all7"]["cv"] > EXP214["geom_only"],
        occ_geom_worse_than_retrain_gr_only=group["GEOM_all8"]["cv"] > EXP214["gr_only"],
        ruler_near_nonlever=group["RULER_tw"]["delta"] < 1.0,
    )

    # ---- 図(a) 上位ch + 群 の独立Δ vs A2Δ 照合棒 ----
    plt = PL.setup_jp_font()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ax = axes[0]
    labels = list(single.keys())
    mine = [single[k]["delta"] for k in labels]
    a2v = [A2_CH[k] for k in labels]
    x = np.arange(len(labels)); wbar = 0.38
    ax.bar(x - wbar/2, mine, wbar, color="#1f77b4", label="本検証(forward_delta独立)")
    ax.bar(x + wbar/2, a2v, wbar, color="#d62728", alpha=0.6, label="A2主張")
    for xi, (m, a) in enumerate(zip(mine, a2v)):
        ax.text(xi - wbar/2, m, f"{m:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("ΔRMSE = occluded − baseline [ft]")
    ax.set_title("単ch occlusion 独立再現(上位4)\n本検証 vs A2主張")
    ax.legend()
    ax = axes[1]
    glabels = list(group.keys())
    gmine = [group[k]["delta"] for k in glabels]
    ga2 = [A2_GRP[k] for k in glabels]
    x = np.arange(len(glabels))
    ax.bar(x - wbar/2, gmine, wbar, color="#1f77b4", label="本検証")
    ax.bar(x + wbar/2, ga2, wbar, color="#d62728", alpha=0.6, label="A2主張")
    ax.axhline(flat_cv - base_cv_fd, color="orange", ls="--",
               label=f"flat悪化幅 +{flat_cv-base_cv_fd:.2f}")
    for xi, (m, a) in enumerate(zip(gmine, ga2)):
        ax.text(xi - wbar/2, m, f"{m:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(glabels, fontsize=8)
    ax.set_ylabel("ΔRMSE [ft]")
    ax.set_title("群 occlusion 独立再現\n本検証 vs A2主張")
    ax.legend()
    fig.tight_layout(); fig.savefig(FIGS / "verifyA2_reproduce.png"); plt.close(fig)

    # ---- 図(b) 解釈: テスト時occ CV vs 再学習ablation CV(off-manifold膨張の可視化)----
    fig, ax = plt.subplots(figsize=(9, 6))
    cats = ["baseline\n(both)", "再学習\ngeom_only", "再学習\ngr_only", "flat持続性",
            "occ 全特徴0", "occ 幾何除去", "occ GR除去", "occ dzdmd\n単ch除去"]
    vals = [base_cv_fd, EXP214["geom_only"], EXP214["gr_only"], flat_cv,
            group["ALLFEAT_zero"]["cv"], group["GEOM_all8"]["cv"],
            group["GR_all7"]["cv"], single["dzdmd"]["cv"]]
    cols = ["#2ca02c", "#1f77b4", "#d62728", "#ff7f0e",
            "#7f7f7f", "#1f77b4", "#d62728", "#9467bd"]
    bars = ax.bar(range(len(cats)), vals, color=cols)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.3, f"{v:.2f}", ha="center", fontsize=9)
    ax.axhline(flat_cv, color="orange", ls=":", lw=1)
    ax.axhline(base_cv_fd, color="green", ls=":", lw=1)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("pooled RMSE [ft]")
    ax.set_title("解釈チェック: 再学習ablation vs テスト時occlusion\n"
                 "テスト時occは off-manifold で過大 — 単ch/群除去が全特徴0や再学習単独より悪化")
    fig.tight_layout(); fig.savefig(FIGS / "verifyA2_interpretation.png"); plt.close(fig)

    # ---- verdict 判定ロジック ----
    all_single_match = all(single[k]["match"] for k in single)
    all_group_match = all(group[k]["match"] for k in group)
    gates_ok = gate_base and gate_flat and gate_forward
    numbers_confirmed = all_single_match and all_group_match

    out = dict(
        gates=dict(baseline=base_cv, baseline_ok=gate_base,
                   flat=flat_cv, flat_ok=gate_flat,
                   baseline_forward_delta=base_cv_fd, forward_delta_ok=gate_forward),
        single_ch=single, group=group,
        exp214_retrain=EXP214,
        interpretation=interp,
        all_single_match=all_single_match, all_group_match=all_group_match,
        gates_ok=gates_ok, numbers_confirmed=numbers_confirmed,
    )
    # sse は JSON 肥大回避のため群だけ要約に落とす
    for k in out["group"]:
        out["group"][k].pop("sse", None)
    json.dump(out, open(HERE / "res_verify_A2.json", "w"), indent=2, ensure_ascii=False)

    print("\n=== VERIFY A2 SUMMARY ===")
    print(f"gates: base={gate_base} flat={gate_flat} forward_delta={gate_forward}")
    print(f"single-ch match(±5e-3): {all_single_match} | group match: {all_group_match}")
    print("interpretation flags:")
    for k, v in interp.items():
        print(f"  {k} = {v}")
    return out


if __name__ == "__main__":
    main()
