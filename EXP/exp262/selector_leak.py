#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp262 leak audit / 疑い A: selector(全井学習) のリーク寄与を定量する。

yiyu の 3つの selector 資産
  - sg_selector_models/et.joblib            (ExtraTrees, cluster レベル)
  - sg_selector_lgb/lgb_selector.txt        (LGB, cluster レベル)  -> tab_score
  - member_selector_online_common_lgb.txt   (LGB, candidate レベル) -> member_tab_score
は train 全井で学習された固定資産である。我々の 5-fold CV でこれを使うと、
valid 井の情報が selector 重みに入っている＝リークになりうる。

本スクリプトは selector を「切る/ランダムにする」ことで、selector が sg_prop /
memb_path_* に与える寄与を実測する。寄与 = リークの上限（寄与のうちリーク由来は
一部でしかないので、これは上限であって推定値ではない）。

使い方:
  python3 selector_leak.py --wells 60 --mode sgmember
出力: artifacts/leak_audit/selector_leak.json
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

import build_sidecars as bs  # noqa: E402

OUT_DIR = bs.ART / "leak_audit"


def run_one(mode: str, seed: int, wells, n_sub, anchor, y, frame_base, sg, mp, base_col):
    """selector 改変モードで sg/member pass を1回走らせて RMSE 辞書を返す。"""
    frame = frame_base.copy()

    orig_sg_score = sg.score_clusters_with_selector
    orig_mb_score = mp.score_member_candidates if mp is not None else None

    rng = np.random.default_rng(seed)

    def patched_sg(clusters, asset_root):
        if mode == "normal":
            return orig_sg_score(clusters, asset_root)
        out = clusters.copy()
        if mode in ("sg_off", "both_off"):
            out["tab_score"] = 0.0
        elif mode in ("sg_rand", "both_rand"):
            # 実データの tab_score と同じスケールの乱数（順位だけ壊す）
            ref = orig_sg_score(clusters, asset_root)["tab_score"].to_numpy(np.float64)
            out["tab_score"] = rng.permutation(ref)
        elif mode.startswith("memb_"):
            return orig_sg_score(clusters, asset_root)
        else:
            raise ValueError(mode)
        return out

    # 井を一意に特定できる「指紋」列 (絶対深度スケール)。memorization の唯一の経路。
    FP_COLS = ["score", "prefix_w16_tvt_start_gap", "prefix_w16_f_start_gap",
               "prefix_w32_tvt_start_gap", "prefix_w32_f_start_gap",
               "prefix_w64_tvt_start_gap", "prefix_w64_f_start_gap",
               "prefix_known_to_cand_relpos_gap", "prefix_cand_head_boundary_min"]

    def patched_mb(scored, asset_root):
        if mode in ("normal", "sg_off", "sg_rand"):
            return orig_mb_score(scored, asset_root)
        if mode == "memb_fpblank":
            # 指紋列を全井プール中央値で潰す → selector は井を識別できない。
            # 効果が残るなら memorization ではなく汎化する prior である証拠。
            s2 = scored.copy()
            for c in FP_COLS:
                if c in s2.columns:
                    s2[c] = float(pd.to_numeric(s2[c], errors="coerce").median())
            res = orig_mb_score(s2, asset_root)
            out = scored.copy()
            out["member_lgb_oof"] = res["member_lgb_oof"].to_numpy()
            out["member_tab_score"] = res["member_tab_score"].to_numpy()
            return out
        out = scored.copy()
        if mode in ("memb_off", "both_off"):
            out["member_lgb_oof"] = 0.0
            out["member_tab_score"] = 0.0
        elif mode == "both_rand":
            ref = orig_mb_score(scored, asset_root)["member_tab_score"].to_numpy(np.float64)
            out["member_lgb_oof"] = rng.permutation(ref)
            out["member_tab_score"] = out["member_lgb_oof"]
        return out

    sg.score_clusters_with_selector = patched_sg
    if mp is not None:
        mp.score_member_candidates = patched_mb
        # member lib は from-import しているので、そちらも差し替える
        if hasattr(mp, "score_clusters_with_selector"):
            mp.score_clusters_with_selector = patched_sg

    t0 = time.time()
    try:
        if mp is None:
            sg_side = sg.build_sg_path_features(frame, bs.PSEUDO_ROOT, bs.ASSET_ROOT,
                                                base_source=base_col)
            member_side = None
        else:
            sg_side, member_side = mp.build_sg_and_member_path_features(
                frame, bs.PSEUDO_ROOT, bs.ASSET_ROOT, base_source=base_col)
    finally:
        sg.score_clusters_with_selector = orig_sg_score
        if mp is not None:
            mp.score_member_candidates = orig_mb_score
            if hasattr(mp, "score_clusters_with_selector"):
                mp.score_clusters_with_selector = orig_sg_score

    res = {"mode": mode, "seed": seed, "elapsed_s": time.time() - t0}
    base_back = sg_side["sg_base_d"].to_numpy(np.float64)
    res["sg_base_max_abs_dev_from_anchor"] = float(np.max(np.abs(base_back - anchor)))
    prop = sg_side["sg_prop_d"].to_numpy(np.float64)
    res["sg_prop_rmse"] = bs.rmse(prop, y)
    res["sg_prop_vs_anchor_max_abs"] = float(np.max(np.abs(prop - anchor)))
    res["sg_prop_moved_rows_frac"] = float(np.mean(np.abs(prop - anchor) > 1e-9))
    if member_side is not None:
        for c in member_side.columns:
            if c.startswith("memb_path_mtw") and c.endswith("_d"):
                res[f"{c}_rmse"] = bs.rmse(member_side[c].to_numpy(np.float64), y)
    mtw4 = (member_side["memb_path_mtw4_d"].to_numpy(np.float64)
            if member_side is not None and "memb_path_mtw4_d" in member_side else prop)
    return res, prop, mtw4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", type=int, default=60)
    ap.add_argument("--anchor", default="exp249")
    ap.add_argument("--mode", default="sgmember", choices=["sg", "sgmember"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="*", default=[11, 22, 33])
    ap.add_argument("--out", default=str(OUT_DIR / "selector_leak.json"))
    ap.add_argument("--plan", nargs="*", default=None,
                    help="実行する mode[:seed] を明示 (既定 None = 全 10 run)")
    args = ap.parse_args()

    os.environ["ROGII_SGPATH_CAND_WORKERS"] = str(args.workers)
    os.environ.setdefault("ROGII_SURFACE_PRIOR_EXCLUDE_SELF", "1")  # honest

    A = bs.load_arms()
    order, n, target = A["order"], A["n"], A["target"]
    anchor_full = bs.resolve_anchor(args.anchor, A)
    per = bs.rmse(np.zeros_like(target), target)
    assert abs(per - 15.9099) < 1e-3, f"harness broken: persistence={per}"
    bs.log(f"[gate] persistence={per:.5f}  anchor773={bs.rmse(anchor_full, target):.4f}")

    nw = min(args.wells, len(order))
    wells = [str(w) for w in order[:nw]]
    n_sub = n[:nw]
    row_end = int(np.sum(n_sub))
    anchor = anchor_full[:row_end]
    y = target[:row_end]
    bs.log(f"対象 {nw}井 / {row_end}行  anchor={args.anchor} "
           f"部分集合anchor RMSE={bs.rmse(anchor, y):.4f}")

    frame = bs.build_frame_from_table(bs.XY_PARQUET, wells)
    frame = bs.align_frame(frame, wells, n_sub)
    BASE_COL = "exp262_anchor_d"
    frame[BASE_COL] = anchor.astype(np.float32)

    bs.ensure_pseudo_root(wells)

    sys.path.insert(0, str(bs.ASSET_ROOT))
    import sg_path_online_lib as sg  # noqa: E402
    bs._install_simpleimputer_shim(sg)
    mp = None
    if args.mode == "sgmember":
        import member_path_online_lib as mp  # noqa: E402

    runs = []
    props = {}
    plan = [("normal", 0), ("sg_off", 0), ("memb_off", 0), ("both_off", 0)]
    plan += [("sg_rand", s) for s in args.seeds]
    plan += [("both_rand", s) for s in args.seeds]
    if args.mode == "sg":
        plan = [p for p in plan if p[0] in ("normal", "sg_off", "sg_rand")]
    if args.plan:
        plan = [(m, s) for (m, s) in
                [tuple(x.split(":")) if ":" in x else (x, "0") for x in args.plan]]
        plan = [(m, int(s)) for m, s in plan]

    for mode, seed in plan:
        bs.log(f"=== run mode={mode} seed={seed} ===")
        r, prop, mtw4 = run_one(mode, seed, wells, n_sub, anchor, y, frame, sg, mp, BASE_COL)
        r["anchor_rmse"] = bs.rmse(anchor, y)
        runs.append(r)
        props[f"sgprop__{mode}_{seed}"] = prop
        props[f"mtw4__{mode}_{seed}"] = mtw4
        bs.log(f"  -> sg_prop={r['sg_prop_rmse']:.4f} "
               + " ".join(f"{k.replace('memb_path_','').replace('_d_rmse','')}={v:.4f}"
                          for k, v in r.items() if k.startswith("memb_path_")))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref = next(r for r in runs if r["mode"] == "normal")
    summary = {
        "config": vars(args),
        "n_wells": nw, "n_rows": row_end,
        "anchor_rmse": ref["anchor_rmse"],
        "runs": runs,
        "deltas_vs_normal": [
            {"mode": r["mode"], "seed": r["seed"],
             **{k: r[k] - ref[k] for k in r if k.endswith("_rmse")}}
            for r in runs if r["mode"] != "normal"
        ],
    }
    Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    np.savez_compressed(Path(args.out).with_suffix(".props.npz"),
                        y=y, anchor=anchor, **props)
    bs.log(f"書き出し: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
