#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp262 H1診断: surface prior の leakage/設定差が sg_prop 劣化の原因か。

3条件を同一井集合(先頭N井)・同一アンカーで比較する:
  A) excl_self  : pseudo-root=6列(FORMATION_COLS 無し) + EXCLUDE_SELF=1  ← 現行既定
  B) incl_self  : pseudo-root=6列                      + EXCLUDE_SELF=0  ← yiyu 既定
  C) true_tops  : pseudo-root=全列(FORMATION_COLS 有り) ← prior 経路を通らず真の層トップ

各条件で anchor RMSE / sg_prop RMSE と候補ファミリ内訳を出す。
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
EXP = REPO / "EXP" / "exp262"
ART = EXP / "artifacts"
DIAG = ART / "diag"
INPUT_TRAIN = REPO / "input" / "train"

sys.path.insert(0, str(EXP))
import build_sidecars as bs  # noqa: E402

ASSET_ROOT = bs.ASSET_ROOT
sys.path.insert(0, str(ASSET_ROOT))


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def build_fullcol_pseudo_root(wells, root: Path) -> Path:
    """FORMATION_COLS を落とさない pseudo-root。test/ に train の全列をそのまま書く。"""
    test_dir = root / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    link = root / "train"
    if not (link.is_symlink() or link.exists()):
        link.symlink_to(INPUT_TRAIN)
    made = 0
    for wid in wells:
        hw_out = test_dir / f"{wid}__horizontal_well.csv"
        tw_out = test_dir / f"{wid}__typewell.csv"
        if hw_out.exists() and tw_out.exists():
            continue
        shutil.copyfile(INPUT_TRAIN / f"{wid}__horizontal_well.csv", hw_out)
        shutil.copyfile(INPUT_TRAIN / f"{wid}__typewell.csv", tw_out)
        made += 1
    log(f"fullcol pseudo-root: {len(wells)} 井 (新規 {made}) at {root}")
    return root


def run_condition(name: str, root: Path, exclude_self: str, frame: pd.DataFrame,
                  anchor: np.ndarray, y: np.ndarray, base_col: str) -> dict:
    """sg lib を1条件ぶん走らせる。prior キャッシュは条件ごとにクリアする。"""
    # exclude_self は _surface_tops_for_hw が呼ばれるたびに env から読む。
    # prior 本体は exclude に依存せず(除外は query 時)、キャッシュキーは data_root
    # なので、reload は不要かつ有害(モデル再ロード)。
    os.environ["ROGII_SURFACE_PRIOR_EXCLUDE_SELF"] = exclude_self
    import sg_path_online_lib as sg
    if not getattr(sg, "_exp262_shim", False):
        bs._install_simpleimputer_shim(sg)
        sg._exp262_shim = True

    t0 = time.time()
    sg_side = sg.build_sg_path_features(frame.copy(), root, ASSET_ROOT, base_source=base_col)
    el = time.time() - t0

    base_back = sg_side["sg_base_d"].to_numpy(np.float64)
    md = float(np.max(np.abs(base_back - anchor)))
    assert md < 1e-2, f"{name}: sg_base_d がアンカーと不一致 ({md})"
    prop = sg_side["sg_prop_d"].to_numpy(np.float64)
    r_a, r_p = bs.rmse(anchor, y), bs.rmse(prop, y)
    log(f"[{name}] anchor={r_a:.4f} sg_prop={r_p:.4f} (Δ={r_p - r_a:+.4f})  {el:.1f}s")
    return dict(name=name, exclude_self=exclude_self, root=str(root),
                anchor_rmse=r_a, sg_prop_rmse=r_p, delta=r_p - r_a,
                elapsed_s=el, n_rows=int(len(prop)))


def count_families(wells, root: Path, exclude_self: str,
                   frame: pd.DataFrame, anchor: np.ndarray, ref_tops: dict | None) -> dict:
    """候補生成を直接叩いてファミリ内訳を数える。

    candidate_records_for_well(wid, grp, data_root=...) は grp に `_row_idx`(hw の
    行 index)と `tvt`(絶対 TVT アンカー)を要求する。frame の id 末尾が行 index、
    last_tvt + anchor drift が絶対 TVT。
    """
    os.environ["ROGII_SURFACE_PRIOR_EXCLUDE_SELF"] = exclude_self
    import live_v2_candidate_generator as lv

    f = frame.copy()
    f["_row_idx"] = f["id"].astype(str).str.rsplit("_", n=1).str[-1].astype(int)
    f["tvt"] = f["last_tvt"].to_numpy(np.float64) + np.asarray(anchor, np.float64)

    tot = Counter()
    per_well: dict[str, dict] = {}
    tops_stats = []
    for wid in wells:
        grp = f.loc[f["well"] == wid]
        hw = pd.read_csv(root / "test" / f"{wid}__horizontal_well.csv")
        tops = lv._surface_tops_for_hw(root, hw, wid=str(wid))
        st = dict(well=wid, tops_is_none=tops is None,
                  from_hw=bool(all(c in hw.columns for c in lv.FORMATION_COLS)))
        if tops is not None:
            arr = tops.to_numpy(np.float64)
            st["finite_frac"] = float(np.isfinite(arr).mean())
            st["col_mean"] = {c: float(np.nanmean(tops[c].to_numpy(np.float64)))
                              for c in tops.columns}
            if ref_tops is not None and wid in ref_tops:
                r = ref_tops[wid]
                m = np.isfinite(arr) & np.isfinite(r)
                st["mae_vs_true"] = float(np.mean(np.abs(arr[m] - r[m]))) if m.any() else None
        tops_stats.append(st)

        rec, _paths = lv.candidate_records_for_well(str(wid), grp, data_root=root)
        c = Counter(rec["family"].astype(str).tolist()) if "family" in rec.columns else Counter()
        per_well[wid] = dict(c)
        tot.update(c)
    return dict(total=dict(tot), n_wells=len(wells), per_well=per_well, tops=tops_stats)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", type=int, default=32)
    ap.add_argument("--anchor", default="full249")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--family-wells", type=int, default=8)
    args = ap.parse_args()

    DIAG.mkdir(parents=True, exist_ok=True)
    os.environ["ROGII_SGPATH_CAND_WORKERS"] = str(args.workers)

    A = bs.load_arms()
    order, n, target = A["order"], A["n"], A["target"]
    anchor_full = bs.resolve_anchor(args.anchor, A)
    per = bs.rmse(np.zeros_like(target), target)
    assert abs(per - 15.9099) < 1e-3, f"persistence={per}"
    log(f"[gate] persistence={per:.4f}  anchor773({args.anchor})={bs.rmse(anchor_full, target):.4f}")

    nw = min(args.wells, len(order))
    wells = [str(w) for w in order[:nw]]
    n_sub = n[:nw]
    row_end = int(np.sum(n_sub))
    anchor = anchor_full[:row_end]
    y = target[:row_end]

    frame = bs.build_frame_from_table(bs.XY_PARQUET, wells)
    frame = bs.align_frame(frame, wells, n_sub)
    BASE = "exp262_anchor_d"
    frame[BASE] = anchor.astype(np.float32)

    root6 = bs.ensure_pseudo_root(wells)
    rootF = build_fullcol_pseudo_root(wells, ART / "pseudo_root_fullcols")

    results = []
    results.append(run_condition("A_excl_self", root6, "1", frame, anchor, y, BASE))
    results.append(run_condition("B_incl_self", root6, "0", frame, anchor, y, BASE))
    results.append(run_condition("C_true_tops", rootF, "1", frame, anchor, y, BASE))

    fw = wells[: args.family_wells]
    # 真の層トップ(train の生列)を参照値として持つ = prior 推定の MAE を測る
    ref_tops = {}
    import live_v2_candidate_generator as lv
    for wid in fw:
        hw = pd.read_csv(INPUT_TRAIN / f"{wid}__horizontal_well.csv")
        if all(c in hw.columns for c in lv.FORMATION_COLS):
            ref_tops[wid] = hw[list(lv.FORMATION_COLS)].to_numpy(np.float64)
    ffr = frame.loc[frame["well"].isin(set(fw))].reset_index(drop=True)
    fan = anchor[: len(ffr)]
    fams = {
        "A_excl_self": count_families(fw, root6, "1", ffr, fan, ref_tops),
        "B_incl_self": count_families(fw, root6, "0", ffr, fan, ref_tops),
        "C_true_tops": count_families(fw, rootF, "1", ffr, fan, ref_tops),
    }

    out = dict(
        generated=time.strftime("%Y-%m-%d %H:%M:%S"),
        anchor=args.anchor, n_wells=nw, n_rows=row_end,
        wells=wells, conditions=results, families=fams,
    )
    p = DIAG / "surface_prior.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    log(f"保存: {p}")
    print("=" * 72)
    for r in results:
        print(f"  {r['name']:14s} anchor={r['anchor_rmse']:.4f}  "
              f"sg_prop={r['sg_prop_rmse']:.4f}  Δ={r['delta']:+.4f}")
    print("=" * 72)
    for k, v in fams.items():
        print(f"  {k}: {v['total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
