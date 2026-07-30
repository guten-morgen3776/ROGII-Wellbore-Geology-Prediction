#!/usr/bin/env python3
"""exp285 deploy 検証その2 — 前スクリプトの「分布ズレ」は交絡か本物かを切り分ける。

check_conf_deploy_recipe.py で deploy 候補 (a)(b) がどちらも学習値より
conf_ver_gap を小さく出した。仮説:

  ★**学習井では 5 fold 中 4 本が「その井を train で見ている」**。見た井では 2版の予測が
    よく揃うので |v3.1 − v3.51| が小さい。よって「全 fold を使う」deploy レシピを
    **学習井で試すと**不一致が過小に出る = 交絡。
    test 井では全 fold が未知なので、この交絡は起きない。

検証: 井ごとに fold 別 conf を出し、**honest fold(その井を見ていない 1本)** と
      **leaky fold(見ている 4本)** で分布を比べる。
  - honest >> leaky なら仮説は正しく、deploy レシピ (b) per-fold 平均は test では
    学習分布(=honest)を再現する → **U1 は deploy 可能**。
  - 差が無ければ分布ズレは本物 → U1 の confidence は deploy で別物になる → 要再設計。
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

sys.path.insert(0, str(EXP_DIR))
from build_sdf_map_features import column_features, to_original  # noqa: E402

WEIGHTS = {"v31": REPO / "wody_wody" / "kaggle_infer_v3.1" / "weights",
           "v351": REPO / "wody_wody" / "kaggle_infer_v3.51" / "weights"}
CONF = ["conf_seg_peak", "conf_seg_ent", "conf_ver_gap", "conf_seg_npeak"]


def conf_pair(r31, r351, o_len, h_ps, h_s, eval_mask, t_seg_tvt):
    fa = column_features(0.5 * (r31[0] + r351[0]), 0.5 * (r31[1] + r351[1]))
    f31, f351 = column_features(*r31), column_features(*r351)
    gap = np.abs(t_seg_tvt[f31["t_star"].astype(int)] - t_seg_tvt[f351["t_star"].astype(int)])
    H = {"conf_seg_peak": fa["seg_peak"], "conf_seg_ent": fa["seg_ent"],
         "conf_ver_gap": gap.astype(np.float32), "conf_seg_npeak": fa["seg_npeak"]}
    return {c: to_original(v, o_len, h_ps, h_s)[eval_mask].astype(np.float32) for c, v in H.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", type=int, default=60)
    args = ap.parse_args()
    device = Config.DEVICE
    torch.manual_seed(Config.SEED)
    fold_of = json.loads((E284 / "artifacts" / "folds.json").read_text())["fold_of"]
    wells = sorted(Path(Config.TRAIN_DIR).glob(f"*{Config.HORIZONTAL_SUFFIX}"))[: args.wells]

    models = {}
    for ver, wdir in WEIGHTS.items():
        models[ver] = {}
        for f in range(5):
            m = GeoSteerNet().to(device); m.output_type = ["inference"]
            m.load_state_dict(torch.load(wdir / f"fold_{f}_best.pth", map_location=device,
                                         weights_only=True), strict=True)
            m.eval(); models[ver][f] = m
    print(f"device={device} wells={len(wells)}")

    hon = {c: [] for c in CONF}
    lky = {c: [] for c in CONF}
    per_fold_mean = {c: [] for c in CONF}
    t0 = time.time()
    for wf in wells:
        wid = wf.name.split("__")[0]
        own = fold_of[wid]
        df = pd.read_csv(wf, usecols=["TVT_input"])
        o_len = len(df); eval_mask = df["TVT_input"].isna().values
        sample = WellboreSDFDataset(well_files=[wf], is_train=False)[0]
        batch = {k: (v.unsqueeze(0).to(device) if torch.is_tensor(v) else v)
                 for k, v in sample.items()}
        h_ps, h_s = int(sample["h_ps"]), int(sample["h_s"])
        tvt = sample["t_seg_tvt"].numpy()
        raw = {}
        for ver in ("v31", "v351"):
            for f in range(5):
                with torch.no_grad():
                    o = models[ver][f](batch)
                raw[(ver, f)] = (o["sdf"][0, 0].float().cpu().numpy(),
                                 o["seg"][0, 0].float().cpu().numpy())
        per = {f: conf_pair(raw[("v31", f)], raw[("v351", f)], o_len, h_ps, h_s, eval_mask, tvt)
               for f in range(5)}
        for c in CONF:
            hon[c].append(per[own][c])
            for f in range(5):
                if f != own:
                    lky[c].append(per[f][c])
            per_fold_mean[c].append(np.mean([per[f][c] for f in range(5)], axis=0))
    print(f"({time.time()-t0:.0f}s)\n")

    print("=== fold の honest / leaky 別 confidence 分布 ===")
    print(f"{'列':16s} {'honest(1本=学習値)':>22s} {'leaky(4本=その井を見た)':>24s} {'比 mean':>9s}")
    out = {}
    for c in CONF:
        h = np.concatenate(hon[c]).astype(np.float64)
        l = np.concatenate(lky[c]).astype(np.float64)
        out[c] = {"honest": [h.mean(), h.std()], "leaky": [l.mean(), l.std()],
                  "ratio_mean": l.mean() / h.mean()}
        print(f"{c:16s} {h.mean():10.4f}/{h.std():9.4f} {l.mean():11.4f}/{l.std():10.4f}"
              f" {l.mean()/h.mean():9.3f}")

    print("\n=== deploy レシピ(b) per-fold 平均 を学習井で回した値 vs honest ===")
    print("  ★学習井では 4/5 が leaky なので過小に出るのが期待。test 井では全 fold が honest。")
    print(f"{'列':16s} {'(b) 学習井で':>18s} {'honest':>18s} {'★test 予測値':>18s}")
    for c in CONF:
        b = np.concatenate(per_fold_mean[c]).astype(np.float64)
        h = np.array(out[c]["honest"])
        # test では 5本とも honest 相当 → 平均は honest の平均、sd は独立平均で縮む
        print(f"{c:16s} {b.mean():9.4f}/{b.std():8.4f} {h[0]:9.4f}/{h[1]:8.4f} "
              f"{h[0]:9.4f}/(sd 縮小)")
        out[c]["b_on_train"] = [b.mean(), b.std()]

    leak_confirmed = out["conf_ver_gap"]["ratio_mean"] < 0.85
    print(f"\n★仮説判定: leaky/honest の ver_gap 比 = {out['conf_ver_gap']['ratio_mean']:.3f}")
    print(f"  → {'交絡が確認された。test 井では (b) は学習分布を再現する = U1 は deploy 可能' if leak_confirmed else '交絡では説明できない。U1 の confidence は要再設計'}")
    (EXP_DIR / "artifacts" / "conf_fold_leak.json").write_text(
        json.dumps({"n_wells": len(wells), "per_col": out,
                    "leak_confirmed": bool(leak_confirmed)}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
