#!/usr/bin/env python3
"""exp285 deploy 事前検証 — confidence 4列の **deploy レシピ**を決める。

学習時: その井を train に含まない fold **1本** の (v3.1 fold f, v3.51 fold f) から作った。
deploy: test 井は全 fold にとって未知なので honest fold が存在しない。候補は2つ:

  (a) map-avg   … 10モデル(2版×5fold)の sdf/seg を平均してから列統計を取る
                  → 平均でピークが鈍るので seg_peak は系統的に**低く**、ent は**高く**出るはず。
                    ver_gap も版内平均で不一致が縮み**小さく**出るはず。
  (b) per-fold  … fold f ごとに (v31 f, v351 f) で列統計を作り、5個のスカラーを平均
                  → 「単一モデルの confidence」の不偏推定。学習時の分布に近いはず。

★特徴は train と deploy で**同じ分布**でなければ効かない。どちらが学習値に近いかを実測して決める。
比較対象 = artifacts/sdf_map_features.parquet(= 学習で実際に使った honest OOF 値)。

使い方: python3 check_conf_deploy_recipe.py --wells 60
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parents[1]
E284 = REPO / "EXP" / "exp284"
os.environ.setdefault("ROGII_COMP_DIR", str(REPO / "input"))
os.environ.setdefault("ROGII_SPLIT_CSV", str(REPO / "wody_wody" / "geo_kmeans_5fold.csv"))
sys.path.insert(0, str(E284 / "port"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from config.cnn_sdf_config import Config  # noqa: E402
from src.dataset import WellboreSDFDataset  # noqa: E402
from src.model import GeoSteerNet  # noqa: E402
from src.train import map_h_to_original  # noqa: E402

sys.path.insert(0, str(EXP_DIR))
from build_sdf_map_features import column_features, to_original  # noqa: E402

WEIGHTS = {"v31": REPO / "wody_wody" / "kaggle_infer_v3.1" / "weights",
           "v351": REPO / "wody_wody" / "kaggle_infer_v3.51" / "weights"}
CONF = ["conf_seg_peak", "conf_seg_ent", "conf_ver_gap", "conf_seg_npeak"]
# 学習側 parquet の対応列(build_unc_sidecar.py の CONF と同じ対応)
TRAIN_SRC = {"conf_seg_peak": "sdfmap_seg_peak", "conf_seg_ent": "sdfmap_seg_ent",
             "conf_seg_npeak": "sdfmap_seg_npeak"}   # conf_ver_gap は ft 単位で別 parquet


def conf_from_maps(sdf31, seg31, sdf351, seg351, o_len, h_ps, h_s, eval_mask, t_seg_tvt):
    """1組のマップ対から confidence 4列(原サンプル・評価ゾーン)を作る。"""
    fa = column_features(0.5 * (sdf31 + sdf351), 0.5 * (seg31 + seg351))
    f31, f351 = column_features(sdf31, seg31), column_features(sdf351, seg351)
    # ver_gap は ft 単位(学習側 exp284_disagree.parquet と同じ定義)
    gap_ft = np.abs(t_seg_tvt[f31["t_star"].astype(int)] - t_seg_tvt[f351["t_star"].astype(int)])
    cols_H = {"conf_seg_peak": fa["seg_peak"], "conf_seg_ent": fa["seg_ent"],
              "conf_ver_gap": gap_ft.astype(np.float32), "conf_seg_npeak": fa["seg_npeak"]}
    return {c: to_original(v, o_len, h_ps, h_s)[eval_mask].astype(np.float32)
            for c, v in cols_H.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", type=int, default=60)
    args = ap.parse_args()
    device = Config.DEVICE
    torch.manual_seed(Config.SEED)

    fold_of = json.loads((E284 / "artifacts" / "folds.json").read_text())["fold_of"]
    train_dir = Path(Config.TRAIN_DIR)
    all_wells = sorted(train_dir.glob(f"*{Config.HORIZONTAL_SUFFIX}"))
    wells = all_wells[: args.wells]

    models = {}
    for ver, wdir in WEIGHTS.items():
        models[ver] = {}
        for f in range(5):
            m = GeoSteerNet().to(device)
            m.output_type = ["inference"]
            m.load_state_dict(torch.load(wdir / f"fold_{f}_best.pth", map_location=device,
                                         weights_only=True), strict=True)
            m.eval()
            models[ver][f] = m
    print(f"device={device}  wells={len(wells)}")

    rows_a, rows_b, rows_tr, keep_rows = [], [], [], []
    # 学習側の実値(honest OOF)
    mp = pd.read_parquet(EXP_DIR / "artifacts" / "sdf_map_features.parquet")
    dis = pd.read_parquet(EXP_DIR / "artifacts" / "exp284_disagree.parquet")
    xy = pd.read_parquet(REPO / "EXP/exp242/artifacts/full/Xy.parquet", columns=["well"])
    wcol = xy["well"].to_numpy(str)

    t0 = time.time()
    offset = 0
    for wf in all_wells:
        wid = wf.name.split("__")[0]
        n = int((wcol == wid).sum())
        if wf in wells:
            df = pd.read_csv(wf, usecols=["TVT_input"])
            o_len = len(df)
            eval_mask = df["TVT_input"].isna().values
            sample = WellboreSDFDataset(well_files=[wf], is_train=False)[0]
            batch = {k: (v.unsqueeze(0).to(device) if torch.is_tensor(v) else v)
                     for k, v in sample.items()}
            h_ps, h_s = int(sample["h_ps"]), int(sample["h_s"])
            t_seg_tvt = sample["t_seg_tvt"].numpy()

            raw = {}
            for ver in ("v31", "v351"):
                for f in range(5):
                    with torch.no_grad():
                        out = models[ver][f](batch)
                    raw[(ver, f)] = (out["sdf"][0, 0].float().cpu().numpy(),
                                     out["seg"][0, 0].float().cpu().numpy())
            # (a) 10モデル平均マップ
            s31 = np.mean([raw[("v31", f)][0] for f in range(5)], axis=0)
            g31 = np.mean([raw[("v31", f)][1] for f in range(5)], axis=0)
            s351 = np.mean([raw[("v351", f)][0] for f in range(5)], axis=0)
            g351 = np.mean([raw[("v351", f)][1] for f in range(5)], axis=0)
            rows_a.append(pd.DataFrame(conf_from_maps(s31, g31, s351, g351, o_len, h_ps, h_s,
                                                      eval_mask, t_seg_tvt)))
            # (b) fold ごとに作って平均
            per = [conf_from_maps(*raw[("v31", f)], *raw[("v351", f)], o_len, h_ps, h_s,
                                  eval_mask, t_seg_tvt) for f in range(5)]
            rows_b.append(pd.DataFrame({c: np.mean([p[c] for p in per], axis=0) for c in CONF}))
            # 学習で使った honest 値(その井の fold のみ)
            sl = slice(offset, offset + n)
            rows_tr.append(pd.DataFrame({
                "conf_seg_peak": mp["sdfmap_seg_peak"].values[sl],
                "conf_seg_ent": mp["sdfmap_seg_ent"].values[sl],
                "conf_ver_gap": dis["sdf_abs_ver_gap"].values[sl],
                "conf_seg_npeak": mp["sdfmap_seg_npeak"].values[sl]}))
            keep_rows.append(n)
        offset += n
    A, B, T = (pd.concat(x, ignore_index=True) for x in (rows_a, rows_b, rows_tr))
    print(f"rows={len(A):,}  ({time.time()-t0:.0f}s)\n")

    print("=== 学習(honest OOF) vs deploy 候補 ===")
    print(f"{'列':16s} {'学習 mean/sd':>20s} {'(a)map-avg':>20s} {'(b)per-fold':>20s}"
          f" {'corr a':>7s} {'corr b':>7s}")
    res = {}
    for c in CONF:
        t, a, b = T[c].to_numpy(np.float64), A[c].to_numpy(np.float64), B[c].to_numpy(np.float64)
        ra = float(np.corrcoef(t, a)[0, 1]); rb = float(np.corrcoef(t, b)[0, 1])
        print(f"{c:16s} {t.mean():9.4f}/{t.std():8.4f} {a.mean():9.4f}/{a.std():8.4f}"
              f" {b.mean():9.4f}/{b.std():8.4f} {ra:7.3f} {rb:7.3f}")
        res[c] = {"train": [t.mean(), t.std()], "a_mapavg": [a.mean(), a.std()],
                  "b_perfold": [b.mean(), b.std()], "corr_a": ra, "corr_b": rb,
                  "mean_shift_a_sd": (a.mean() - t.mean()) / t.std(),
                  "mean_shift_b_sd": (b.mean() - t.mean()) / t.std()}
    print(f"\n{'列':16s} {'(a) 平均シフト(学習sd単位)':>28s} {'(b) 平均シフト':>18s}")
    for c in CONF:
        print(f"{c:16s} {res[c]['mean_shift_a_sd']:+27.3f} {res[c]['mean_shift_b_sd']:+17.3f}")
    win = sum(abs(res[c]["mean_shift_b_sd"]) < abs(res[c]["mean_shift_a_sd"]) for c in CONF)
    print(f"\n★(b) per-fold が学習分布に近い列: {win}/4  → 推奨レシピ = "
          f"{'(b) per-fold 平均' if win >= 3 else '(a) map-avg'}")
    (EXP_DIR / "artifacts" / "conf_deploy_recipe.json").write_text(
        json.dumps({"n_wells": len(wells), "n_rows": int(len(A)), "per_col": res,
                    "recommend": "per_fold" if win >= 3 else "map_avg"},
                   indent=2, ensure_ascii=False, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
