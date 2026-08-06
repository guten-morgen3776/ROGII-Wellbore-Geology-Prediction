#!/usr/bin/env python3
"""exp289 — UPF の structural cloud が「リーク」なのかを実測で切り分ける.

yiyu の PF は formation surface の点群(structural cloud)から局所平面を当てて
motion prior を作る。cloud の材料 [ANCC..BUDA] は train CSV にしか無い列で、
かつ TVT = EGFDL - Z + C(exp116)なので「target 面そのもの」に見える。

そこで本スクリプトは cloud の引き方を **原実装どおりに再現**した上で、
3つの donor 集合で「cloud から読み出せる TVT ドリフト」を測る:

  self_only : 自井だけ除外            = deploy / cached 相当
  fold_out  : 自井の fold 全体を除外  = strict 相当
  with_self : 自井も含める(参考)      = もし self 除外が無ければどうなるか

原実装 (pf_torch_motion_prior_exact.py):
  SUBW=60 点/井 を linspace で抽出して cloud を作る (_init_struct_cloud)
  KQ=60 近傍で最小二乗平面を当てる。★その際 cloud_well != self_well で自井を除外
  (_struct_local_plane_s: `ji = ji0[(cloud_well[ji0] != self_well) & ...][:KQ]`)

出力: artifacts/struct_cloud_audit.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

E = Path(__file__).resolve().parent
REPO = E.parent.parent
TRAIN = REPO / "input" / "train"
FOLD_CSV = REPO / "wody_wody" / "geo_kmeans_5fold.csv"
ART = E / "artifacts"

SUBW = 60          # pf_torch_motion_prior_exact.py:603
KQ = 60            # pf_torch_motion_prior_exact.py:604
N_QUERY = 256      # _struct_surface_path の n_q
FORMS = ("ANCC", "EGFDL")   # 原実装の既定は ANCC / EGFDL は TVT 恒等式の相手


def load_wells() -> tuple[dict, dict]:
    fold = pd.read_csv(FOLD_CSV, dtype={"well_id": str})
    fold_of = dict(zip(fold.well_id.astype(str), fold.fold.astype(int)))
    wells = {}
    for wid in sorted(fold_of):
        p = TRAIN / f"{wid}__horizontal_well.csv"
        df = pd.read_csv(p, usecols=["X", "Y", "Z", "TVT", "TVT_input", *FORMS])
        ti = df.TVT_input.to_numpy(float)
        miss = np.flatnonzero(~np.isfinite(ti))
        if not len(miss) or int(miss[0]) <= 0:
            continue
        wells[wid] = {
            "ps": int(miss[0]),
            "x": df.X.to_numpy(np.float64),
            "y": df.Y.to_numpy(np.float64),
            "z": df.Z.to_numpy(np.float64),
            "tvt": df.TVT.to_numpy(np.float64),
            **{f: df[f].interpolate(limit_direction="both").to_numpy(np.float64) for f in FORMS},
        }
    return wells, fold_of


def build_cloud(wells: dict, form: str) -> dict:
    """_init_struct_cloud と同じ: 井ごとに SUBW 点を linspace 抽出."""
    xy, s, wid = [], [], []
    for w_id, w in wells.items():
        n = len(w["x"])
        take = np.linspace(0, n - 1, min(SUBW, n)).astype(int)
        block = np.column_stack([w["x"][take], w["y"][take], w[form][take]])
        ok = np.isfinite(block).all(axis=1)
        if not ok.any():
            continue
        xy.append(block[ok, :2])
        s.append(block[ok, 2])
        wid.extend([w_id] * int(ok.sum()))
    XY = np.vstack(xy)
    return {"xy": XY, "s": np.concatenate(s), "well": np.asarray(wid), "tree": cKDTree(XY)}


def plane_lookup(cloud: dict, q_xy: np.ndarray, drop: np.ndarray, k: int) -> np.ndarray:
    """_struct_local_plane_s と同じ手順(近傍 KQ 点に最小二乗平面)。drop=除外する点の bool."""
    k = min(k, len(cloud["s"]))
    _, j = cloud["tree"].query(q_xy, k=k, workers=-1)
    if j.ndim == 1:
        j = j[:, None]
    out = np.full(len(q_xy), np.nan)
    cs, cxy = cloud["s"], cloud["xy"]
    for i, ji0 in enumerate(j):
        ji = ji0[~drop[ji0] & np.isfinite(cs[ji0])][:KQ]
        if len(ji) < 3:
            continue
        mat = np.column_stack([cxy[ji, 0], cxy[ji, 1], np.ones(len(ji))])
        coef, *_ = np.linalg.lstsq(mat, cs[ji], rcond=None)
        out[i] = coef[0] * q_xy[i, 0] + coef[1] * q_xy[i, 1] + coef[2]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", type=int, default=200, help="評価する井の数(cloud は常に773井)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    wells, fold_of = load_wells()
    print(f"[load] wells={len(wells)}  folds={sorted(set(fold_of.values()))}", flush=True)

    rng = np.random.default_rng(a.seed)
    ids = sorted(wells)
    pick = [ids[i] for i in rng.choice(len(ids), size=min(a.wells, len(ids)), replace=False)]

    result: dict = {"config": {"SUBW": SUBW, "KQ": KQ, "N_QUERY": N_QUERY,
                               "n_wells_eval": len(pick), "n_wells_cloud": len(wells)}}

    for form in FORMS:
        cloud = build_cloud(wells, form)
        cw = cloud["well"]
        fold_arr = np.asarray([fold_of[w] for w in cw])
        print(f"[cloud:{form}] points={len(cloud['s'])}", flush=True)

        acc = {r: {"se": 0.0, "n": 0} for r in ("with_self", "self_only", "fold_out")}
        se_persist, n_persist = 0.0, 0
        donor_wells_top, nearest_is_foldmate, nearest_is_self = [], 0, 0

        for w_id in pick:
            w = wells[w_id]
            ps, n = w["ps"], len(w["x"])
            if n - ps < 8:
                continue
            hid = np.linspace(ps, n - 1, min(N_QUERY, n - ps)).astype(int)
            idx = np.unique(np.concatenate([[ps - 1], hid]))
            q_xy = np.column_stack([w["x"][idx], w["y"][idx]])
            drift_true = w["tvt"][idx] - w["tvt"][ps - 1]
            dz = w["z"][idx] - w["z"][ps - 1]
            ev = idx > ps - 1

            is_self = cw == w_id
            is_fold = fold_arr == fold_of[w_id]

            # 近傍の素性(自井除外後に上位 KQ を占める井の数 / 最近傍が fold 仲間か)
            _, j0 = cloud["tree"].query(q_xy[:1], k=min(KQ + SUBW + 5, len(cloud["s"])), workers=1)
            j0 = np.atleast_2d(j0)[0]
            nearest_is_self += int(is_self[j0[0]])
            j_ns = j0[~is_self[j0]][:KQ]
            donor_wells_top.append(int(len(set(cw[j_ns]))))
            nearest_is_foldmate += int(is_fold[j_ns[0]])

            for regime, drop in (("with_self", np.zeros(len(cw), bool)),
                                 ("self_only", is_self),
                                 ("fold_out", is_fold)):
                s_hat = plane_lookup(cloud, q_xy, drop, k=KQ + SUBW + 5 + int(drop.sum() > 0) * 400)
                if not np.isfinite(s_hat).all():
                    continue
                drift_hat = (s_hat - s_hat[0]) - dz
                acc[regime]["se"] += float(((drift_hat[ev] - drift_true[ev]) ** 2).sum())
                acc[regime]["n"] += int(ev.sum())
            se_persist += float((drift_true[ev] ** 2).sum())
            n_persist += int(ev.sum())

        result[form] = {
            "cloud_points": int(len(cloud["s"])),
            "rmse_drift": {r: (float(np.sqrt(v["se"] / v["n"])) if v["n"] else None)
                           for r, v in acc.items()},
            "rmse_persistence": float(np.sqrt(se_persist / n_persist)) if n_persist else None,
            "donor_wells_in_top_KQ_median": float(np.median(donor_wells_top)),
            "nearest_point_is_self_frac": nearest_is_self / max(len(pick), 1),
            "nearest_donor_is_foldmate_frac": nearest_is_foldmate / max(len(pick), 1),
        }
        print(json.dumps(result[form], indent=2, ensure_ascii=False), flush=True)

    ART.mkdir(parents=True, exist_ok=True)
    (ART / "struct_cloud_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"[write] {ART/'struct_cloud_audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
