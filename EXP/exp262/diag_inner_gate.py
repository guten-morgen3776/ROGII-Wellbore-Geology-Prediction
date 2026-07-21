"""exp262 / H2 診断: 内側の採用ゲート・KEEP・selector が sg_prop 劣化の原因か。

候補プールを1度だけ生成し、それを使い回して
  (3) KEEP=24 vs 60 の sg_prop を同一プール上で A/B
  (5) 候補プールの oracle（真値に最も近い経路）を測り、
      「候補生成の問題」か「選択の問題」かを切り分ける
を行う。

出力: artifacts/diag/inner_gate.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def rmse(a, b) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", default="full249",
                    choices=["exp249", "warp", "hmm", "full249"])
    ap.add_argument("--wells", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--keeps", default="8,16,24,40,60")
    ap.add_argument("--out", default=str(EXP / "artifacts/diag/inner_gate.json"))
    args = ap.parse_args()

    os.environ["ROGII_SGPATH_CAND_WORKERS"] = str(args.workers)
    os.environ.setdefault("ROGII_SURFACE_PRIOR_EXCLUDE_SELF", "1")

    import build_sidecars as bs

    log(f"ROGII_SGPATH_CAND_WORKERS={os.environ['ROGII_SGPATH_CAND_WORKERS']} "
        f"ROGII_SURFACE_PRIOR_EXCLUDE_SELF={os.environ['ROGII_SURFACE_PRIOR_EXCLUDE_SELF']}")

    A = bs.load_arms()
    order, n, target = A["order"], A["n"], A["target"]
    anchor_full = bs.resolve_anchor(args.anchor, A)

    per = rmse(np.zeros_like(target), target)
    log(f"[gate] persistence = {per:.8f} (期待 15.9099)")
    assert abs(per - 15.9099) < 1e-3
    log(f"[gate] anchor '{args.anchor}' 773井 = {rmse(anchor_full, target):.4f}")

    nw = min(args.wells, len(order))
    wells = [str(w) for w in order[:nw]]
    n_sub = n[:nw]
    row_end = int(np.sum(n_sub))
    anchor = anchor_full[:row_end].astype(np.float64)
    y = target[:row_end].astype(np.float64)
    log(f"対象 {nw} 井 / {row_end} 行")

    frame = bs.build_frame_from_table(bs.XY_PARQUET, wells)
    frame = bs.align_frame(frame, wells, n_sub)
    BASE_COL = "exp262_anchor_d"
    frame[BASE_COL] = anchor.astype(np.float32)
    bs.ensure_pseudo_root(wells)

    sys.path.insert(0, str(bs.ASSET_ROOT))
    import sg_path_online_lib as sg  # noqa: E402
    bs._install_simpleimputer_shim(sg)

    base_drift = frame[BASE_COL].to_numpy(np.float32)
    log(f"[gate] anchor 部分集合 RMSE = {rmse(anchor, y):.4f}")

    # ---------------- 候補プール(1回だけ) ----------------
    t0 = time.time()
    candidates, well_index, arrays = sg.build_candidate_pool(
        frame, bs.PSEUDO_ROOT, base_drift)
    log(f"candidate_pool: {time.time()-t0:.1f}s  rows={len(candidates)}")

    clusters, clustered = sg.build_cluster_table(candidates)
    clusters = sg.score_clusters_with_selector(clusters, bs.ASSET_ROOT)
    scored = clustered.merge(clusters[["well_index", "cluster_id", "tab_score"]],
                             on=["well_index", "cluster_id"], how="left")
    scored["tab_score"] = pd.to_numeric(scored["tab_score"], errors="coerce").fillna(
        float(clusters["tab_score"].median()))
    scored["member_score"] = -sg._mean_cost(scored, sg.PREFIX_COST_COLS, fallback=0.5)
    scored["vp_score"] = (scored["tab_score"].to_numpy(np.float64)
                          + 0.05 * scored["member_score"].to_numpy(np.float64))

    slices = sg._well_slices(frame["well"].astype(str).to_numpy())
    meta_by_wi = well_index.set_index("well_index", drop=False)

    keeps = [int(k) for k in args.keeps.split(",")]
    props = {k: base_drift.astype(np.float64).copy() for k in keeps}
    props_nogate = {k: base_drift.astype(np.float64).copy() for k in keeps}
    gate_rows = []
    oracle_rows = []

    # 型井シーケンスをキャッシュ
    seq_cache: dict[str, object] = {}

    for wi, group in scored.groupby("well_index", sort=True):
        if int(wi) not in meta_by_wi.index:
            continue
        meta = meta_by_wi.loc[int(wi)]
        wid = str(meta["well_id"])
        if wid not in slices:
            continue
        start, end = slices[wid]
        nrow = int(end - start)
        yw = y[start:end]
        bw = base_drift[start:end].astype(np.float64)

        if wid not in seq_cache:
            try:
                tw = pd.read_csv(bs.PSEUDO_ROOT / "test" / f"{wid}__typewell.csv")
                seq_cache[wid] = sg.make_typewell_sequence(tw)
            except Exception:
                seq_cache[wid] = None
        seq = seq_cache[wid]

        srt = group.sort_values(["vp_score", "score_rank", "candidate_idx"],
                                ascending=[False, True, True])

        # ---- oracle: プール全体の各候補経路を真値で評価 ----
        all_paths = np.asarray(
            [sg._path_for_row(r, arrays["path_drift"], nrow) for _, r in srt.iterrows()],
            dtype=np.float64)
        cand_rmse = np.sqrt(np.mean((all_paths - yw[None, :]) ** 2, axis=1))
        # ramp を通した後の候補 RMSE (sg_prop と同じ土俵)
        ramped_paths = np.asarray(
            [sg.apply_ramped_move(bw, p, alpha=0.64, clip=12.0) for p in all_paths],
            dtype=np.float64)
        cand_rmse_ramped = np.sqrt(np.mean((ramped_paths - yw[None, :]) ** 2, axis=1))
        rank_of_best = int(np.argmin(cand_rmse))          # 0 = vp_score 1位が最良
        rank_of_best_r = int(np.argmin(cand_rmse_ramped))

        # ---- selector の順位品質 ----
        # vp_score 降順の順位 (0..n-1) と候補 RMSE の Spearman。
        # 正 = 良い候補を上位に置けている / 0 = 無情報 / 負 = 逆向き。
        m = len(cand_rmse)
        rk_vp = np.arange(m, dtype=np.float64)
        rk_err = pd.Series(cand_rmse).rank().to_numpy(np.float64)
        spear = float(np.corrcoef(rk_vp, rk_err)[0, 1]) if m > 2 else np.nan
        # selector を使わず「プールからランダムに1本」の期待 RMSE (pooled 用に二乗平均)
        rand_rmse = float(np.sqrt(np.mean(cand_rmse ** 2)))
        rand_rmse_r = float(np.sqrt(np.mean(cand_rmse_ramped ** 2)))
        # anchor 家族の候補がどこに順位づけられたか
        fam = srt["family"].astype(str).to_numpy() if "family" in srt.columns else np.array([""] * m)
        anchor_ranks = np.where(fam == "anchor")[0]
        anchor_rank = int(anchor_ranks[0]) if len(anchor_ranks) else -1

        oracle_rows.append({
            "spearman_vp_vs_err": spear,
            "rand_pool_raw": rand_rmse,
            "rand_pool_ramped": rand_rmse_r,
            "anchor_family_rank": anchor_rank,
            "well": wid,
            "n_rows": nrow,
            "n_pool": int(len(srt)),
            "anchor_rmse": rmse(bw, yw),
            "oracle_pool_raw": float(cand_rmse.min()),
            "oracle_pool_ramped": float(cand_rmse_ramped.min()),
            "oracle_top24_raw": float(cand_rmse[:24].min()),
            "oracle_top24_ramped": float(cand_rmse_ramped[:24].min()),
            "worst_pool_raw": float(cand_rmse.max()),
            "median_pool_raw": float(np.median(cand_rmse)),
            "vp_top1_raw": float(cand_rmse[0]),
            "vp_top1_ramped": float(cand_rmse_ramped[0]),
            "rank_of_best_raw": rank_of_best,
            "rank_of_best_ramped": rank_of_best_r,
            "best_in_top24": bool(rank_of_best < 24),
        })

        # ---- KEEP 掃引 ----
        for K in keeps:
            keep = srt.head(K)
            if len(keep) < 2:
                continue
            paths = all_paths[:len(keep)]
            scores = pd.to_numeric(keep["vp_score"], errors="coerce").fillna(-1e9).to_numpy(np.float64)
            post = sg.segmented_posterior_path(
                paths, scores, seq, float(meta["last_known"]),
                segment_len=64, score_weight=0.15, geology_beta=0.4,
                transition_sigma=2.0, jump_sigma=18.0, temperature=1.0)
            ramped = sg.apply_ramped_move(bw, post, alpha=0.64, clip=12.0)
            move = float(np.mean(np.abs(ramped - bw)))
            top_scores = np.sort(scores)[::-1][: min(8, len(scores))]
            weights = sg._softmax(top_scores, 1.0)
            entropy = sg._entropy_norm(weights)
            applied = bool(entropy <= 1.01 and move <= 30.0)
            props_nogate[K][start:end] = ramped
            if applied:
                props[K][start:end] = ramped
            gate_rows.append({
                "well": wid, "keep": K, "n_pool": int(len(srt)),
                "move_mae": move, "entropy": float(entropy),
                "top_prob": float(weights[0]) if len(weights) else 1.0,
                "applied": applied,
                "gate_fail_entropy": bool(entropy > 1.01),
                "gate_fail_move": bool(move > 30.0),
                "ramped_rmse": rmse(ramped, yw),
            })

    gdf = pd.DataFrame(gate_rows)
    odf = pd.DataFrame(oracle_rows)

    # ---------------- 集約の重みづけ掃引 ----------------
    # segmented_posterior_path は emit = score_weight * robust_z(scores) - geology_beta*cost
    # を temperature で割る。selector を効かせる/殺すとどうなるかを同一プールで測る。
    sweep_cfgs = [
        # (score_weight, geology_beta, temperature, alpha, label)
        (0.15, 0.4, 1.0, 0.64, "現行"),
        (0.00, 0.4, 1.0, 0.64, "selector無効(score_weight=0)"),
        (0.50, 0.4, 1.0, 0.64, "score_weight=0.50"),
        (1.50, 0.4, 1.0, 0.64, "score_weight=1.50"),
        (5.00, 0.4, 1.0, 0.64, "score_weight=5.00"),
        (0.15, 0.4, 0.20, 0.64, "temperature=0.20(鋭く)"),
        (0.15, 0.4, 0.05, 0.64, "temperature=0.05(ほぼargmax)"),
        (0.15, 0.0, 1.0, 0.64, "geology_beta=0"),
        (0.15, 0.4, 1.0, 0.30, "alpha=0.30(控えめ)"),
        (0.15, 0.4, 1.0, 1.00, "alpha=1.00(全振り)"),
    ]
    sweep_out = []
    for sw, gb, tp, alpha, label in sweep_cfgs:
        pred = base_drift.astype(np.float64).copy()
        for wi, group in scored.groupby("well_index", sort=True):
            if int(wi) not in meta_by_wi.index:
                continue
            meta = meta_by_wi.loc[int(wi)]
            wid = str(meta["well_id"])
            if wid not in slices:
                continue
            start, end = slices[wid]
            nrow = int(end - start)
            bw = base_drift[start:end].astype(np.float64)
            srt = group.sort_values(["vp_score", "score_rank", "candidate_idx"],
                                    ascending=[False, True, True]).head(24)
            if len(srt) < 2:
                continue
            paths = np.asarray(
                [sg._path_for_row(r, arrays["path_drift"], nrow) for _, r in srt.iterrows()],
                dtype=np.float64)
            scores = pd.to_numeric(srt["vp_score"], errors="coerce").fillna(-1e9).to_numpy(np.float64)
            post = sg.segmented_posterior_path(
                paths, scores, seq_cache.get(wid), float(meta["last_known"]),
                segment_len=64, score_weight=sw, geology_beta=gb,
                transition_sigma=2.0, jump_sigma=18.0, temperature=tp)
            pred[start:end] = sg.apply_ramped_move(bw, post, alpha=alpha, clip=12.0)
        r = rmse(pred[:row_end], y)
        sweep_out.append({"label": label, "score_weight": sw, "geology_beta": gb,
                          "temperature": tp, "alpha": alpha, "sg_prop_rmse": r})
        log(f"  sweep {label:34s} -> {r:.4f}")

    # ---------------- 集計 ----------------
    keep_summary = {}
    for K in keeps:
        sub = gdf[gdf["keep"] == K]
        keep_summary[str(K)] = {
            "sg_prop_rmse": rmse(props[K][:row_end], y),
            "sg_prop_rmse_no_inner_gate": rmse(props_nogate[K][:row_end], y),
            "applied_frac": float(sub["applied"].mean()),
            "n_applied": int(sub["applied"].sum()),
            "n_wells": int(len(sub)),
            "move_mae_mean": float(sub["move_mae"].mean()),
            "move_mae_max": float(sub["move_mae"].max()),
            "entropy_mean": float(sub["entropy"].mean()),
            "entropy_max": float(sub["entropy"].max()),
            "n_fail_entropy": int(sub["gate_fail_entropy"].sum()),
            "n_fail_move": int(sub["gate_fail_move"].sum()),
        }

    # oracle 集計は pooled RMSE で（井ごと最良を採用した場合の pooled）
    def pooled_from_per_well(col: str) -> float:
        sse = float(np.sum(odf[col].to_numpy() ** 2 * odf["n_rows"].to_numpy()))
        return float(np.sqrt(sse / odf["n_rows"].sum()))

    oracle_summary = {
        "anchor_pooled": pooled_from_per_well("anchor_rmse"),
        "oracle_pool_raw_pooled": pooled_from_per_well("oracle_pool_raw"),
        "oracle_pool_ramped_pooled": pooled_from_per_well("oracle_pool_ramped"),
        "oracle_top24_raw_pooled": pooled_from_per_well("oracle_top24_raw"),
        "oracle_top24_ramped_pooled": pooled_from_per_well("oracle_top24_ramped"),
        "median_pool_raw_pooled": pooled_from_per_well("median_pool_raw"),
        "worst_pool_raw_pooled": pooled_from_per_well("worst_pool_raw"),
        "vp_top1_raw_pooled": pooled_from_per_well("vp_top1_raw"),
        "vp_top1_ramped_pooled": pooled_from_per_well("vp_top1_ramped"),
        "rand_pool_raw_pooled": pooled_from_per_well("rand_pool_raw"),
        "rand_pool_ramped_pooled": pooled_from_per_well("rand_pool_ramped"),
        "spearman_vp_vs_err_mean": float(odf["spearman_vp_vs_err"].mean()),
        "spearman_vp_vs_err_median": float(odf["spearman_vp_vs_err"].median()),
        "spearman_positive_frac": float((odf["spearman_vp_vs_err"] > 0).mean()),
        "anchor_family_rank_median": float(odf["anchor_family_rank"].median()),
        "anchor_family_rank_mean": float(odf["anchor_family_rank"].mean()),
        "best_in_top24_frac": float(odf["best_in_top24"].mean()),
        "rank_of_best_raw_median": float(odf["rank_of_best_raw"].median()),
        "rank_of_best_raw_mean": float(odf["rank_of_best_raw"].mean()),
        "n_pool_mean": float(odf["n_pool"].mean()),
    }

    result = {
        "anchor": args.anchor,
        "n_wells": nw,
        "n_rows": row_end,
        "env": {
            "ROGII_SURFACE_PRIOR_EXCLUDE_SELF": os.environ.get("ROGII_SURFACE_PRIOR_EXCLUDE_SELF"),
            "ROGII_SGPATH_CAND_WORKERS": os.environ.get("ROGII_SGPATH_CAND_WORKERS"),
        },
        "code_facts": {
            "VP_DIVERSE_TOPK": 60,
            "keep_hardcoded_in_generate_sg_proposal": 24,
            "inner_gate": "entropy <= 1.01 and move <= 30.0",
        },
        "keep_sweep": keep_summary,
        "oracle": oracle_summary,
        "aggregation_sweep": sweep_out,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    gdf.to_csv(out.parent / f"{out.stem}_per_well.csv", index=False)
    odf.to_csv(out.parent / f"{out.stem}_oracle_per_well.csv", index=False)

    print("=" * 78)
    print(f"anchor={args.anchor}  wells={nw}  rows={row_end}  "
          f"anchor RMSE={rmse(anchor, y):.4f}")
    print("-- KEEP sweep (同一候補プール) --")
    print(f"{'KEEP':>5} {'sg_prop':>9} {'no_gate':>9} {'applied':>9} "
          f"{'move_mae':>9} {'ent_mean':>9} {'ent_max':>8}")
    for K in keeps:
        s = keep_summary[str(K)]
        print(f"{K:>5} {s['sg_prop_rmse']:>9.4f} {s['sg_prop_rmse_no_inner_gate']:>9.4f} "
              f"{s['n_applied']:>4}/{s['n_wells']:<4} {s['move_mae_mean']:>9.4f} "
              f"{s['entropy_mean']:>9.4f} {s['entropy_max']:>8.4f}")
    print("-- oracle (候補プールの品質) --")
    for k, v in oracle_summary.items():
        print(f"  {k:32s} {v:.4f}")
    print("=" * 78)
    log(f"保存: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
