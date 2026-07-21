"""exp264 / STEP 2 — wody_wody CNN-SDF (GeoSteerNet v3.1) のローカル OOF 推論。

build_folds.py で再構成した geo-kmeans 分割 (fingerprint 一致済み) を使い、
各 fold の val 井をその fold の best ckpt で推論 → 773 井 OOF を作る。

  --matrix を付けると 5 モデル × 全井 の総当たり行列を計算する。
  これは (a) 分割再構成の実証的検証 (自分の val fold のモデルだけ誤差が大きいはず)
  と (b) 5-fold 平均(in-sample)の参考値 を得るため。

出力:
  oof_preds.npz     … well_id -> 評価ゾーンの予測 TVT (float32, argmin / viterbi 別)
  oof_per_well.csv  … 井別 n_eval / se / rmse / level(平均符号付き誤差)
  matrix_per_well.csv (--matrix 時) … 井 × fold の RMSE 行列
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
os.environ.setdefault("ROGII_COMP_DIR", str(REPO / "input"))
sys.path.insert(0, str(EXP_DIR / "port"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from config.cnn_sdf_config import Config  # noqa: E402
from src.dataset import WellboreSDFDataset  # noqa: E402
from src.model import GeoSteerNet, build_viterbi_cost_matrix  # noqa: E402
from src.train import map_h_to_original, viterbi_decode_future  # noqa: E402

WEIGHTS_DIR = REPO / "wody_wody" / "kaggle_infer_v3.1" / "weights"


# ── decode (src/infer.py の _decode_tvt_to_original と同一手順) ────────────────
def decode_to_original(sample, sdf: np.ndarray, seg: np.ndarray, o_len: int, decode: str) -> np.ndarray:
    t_seg_tvt = sample["t_seg_tvt"].numpy()
    h_seg_tvt = sample["h_seg_tvt"].numpy()
    h_ps = int(sample["h_ps"])
    h_s = int(sample["h_s"])
    anchor_t_idx = int(sample["anchor_t_idx"])

    if decode == "argmin":
        best_t_idx = np.argmin(np.abs(sdf), axis=0)
    else:
        best_t_idx = viterbi_decode_future(
            build_viterbi_cost_matrix(sdf, seg),
            anchor_t_idx=anchor_t_idx,
            H_H=Config.H_H,
            transition_penalty=0.10,
        )

    pred_tvt_H = t_seg_tvt[best_t_idx].copy()
    pred_tvt_H[: Config.H_H] = h_seg_tvt[: Config.H_H]

    orig_tvt = sample["orig_tvt"].numpy()
    anchor_tvt = float(orig_tvt[h_ps]) if h_ps < o_len else None
    return map_h_to_original(
        pred_tvt_H, o_len=o_len, h_ps=h_ps, H_S=h_s,
        H_H=Config.H_H, H_F=Config.H_F, anchor_tvt=anchor_tvt,
    )


def load_models(device: str, folds: list[int]) -> dict[int, GeoSteerNet]:
    models = {}
    for f in folds:
        path = WEIGHTS_DIR / f"fold_{f}_best.pth"
        m = GeoSteerNet().to(device)
        m.output_type = ["inference"]
        state = torch.load(path, map_location=device, weights_only=True)
        m.load_state_dict(state)
        m.eval()
        models[f] = m
        print(f"  loaded fold {f}: {path.name}", flush=True)
    return models


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=Config.DEVICE)
    ap.add_argument("--limit", type=int, default=0, help="先頭 N 井だけ (ベンチ用)")
    ap.add_argument("--matrix", action="store_true", help="5 モデル × 全井の総当たり")
    ap.add_argument("--tag", default="", help="出力ファイル名の接尾辞")
    args = ap.parse_args()

    device = args.device
    torch.manual_seed(Config.SEED)
    print(f"device={device}  torch={torch.__version__}")

    fold_of: dict[str, int] = json.loads((EXP_DIR / "folds.json").read_text())["fold_of"]
    train_dir = Path(Config.TRAIN_DIR)
    well_files = sorted(train_dir.glob(f"*{Config.HORIZONTAL_SUFFIX}"))
    if args.limit:
        well_files = well_files[: args.limit]

    models = load_models(device, list(range(Config.N_FOLDS)))

    rows: list[dict] = []
    matrix_rows: list[dict] = []
    preds: dict[str, np.ndarray] = {}
    eval_mask_mismatch = 0
    t0 = time.time()

    for wi, wf in enumerate(well_files):
        wid = wf.name.split("__")[0]
        own_fold = fold_of[wid]
        df = pd.read_csv(wf)
        o_len = len(df)
        tvt_true = df["TVT"].values.astype(np.float64)
        eval_mask = df["TVT_input"].isna().values          # ★ コンペ定義の評価ゾーン
        ps_idx = int(np.flatnonzero(~eval_mask)[-1])
        suffix_mask = np.zeros(o_len, dtype=bool)
        suffix_mask[ps_idx + 1:] = True
        if not np.array_equal(eval_mask, suffix_mask):
            eval_mask_mismatch += 1

        sample = WellboreSDFDataset(well_files=[wf], is_train=False)[0]
        batch = {k: (v.unsqueeze(0).to(device) if torch.is_tensor(v) else v)
                 for k, v in sample.items()}

        run_folds = list(models) if args.matrix else [own_fold]
        for f in run_folds:
            with torch.no_grad():
                out = models[f](batch)
            sdf = out["sdf"][0, 0].float().cpu().numpy()
            seg = out["seg"][0, 0].float().cpu().numpy()

            rec = {"well_id": wid, "fold_model": f, "own_fold": own_fold,
                   "is_oof": int(f == own_fold), "n_eval": int(eval_mask.sum())}
            for decode in ("argmin", "viterbi"):
                pred = decode_to_original(sample, sdf, seg, o_len, decode)
                err = pred[eval_mask] - tvt_true[eval_mask]
                rec[f"se_{decode}"] = float(np.sum(err ** 2))
                rec[f"rmse_{decode}"] = float(np.sqrt(np.mean(err ** 2)))
                rec[f"level_{decode}"] = float(np.mean(err))
                if f == own_fold:
                    preds[f"{wid}__{decode}"] = pred[eval_mask].astype(np.float32)
            if f == own_fold:
                rows.append(rec)
            if args.matrix:
                matrix_rows.append(rec)

        if (wi + 1) % 10 == 0 or wi == len(well_files) - 1:
            el = time.time() - t0
            done = wi + 1
            print(f"  [{done}/{len(well_files)}] {el/done:.2f}s/well  eta {(len(well_files)-done)*el/done/60:.1f}min",
                  flush=True)
        if (wi + 1) % 100 == 0:
            pd.DataFrame(rows).to_csv(EXP_DIR / f"oof_per_well{args.tag}.partial.csv", index=False)

    per_well = pd.DataFrame(rows)
    per_well.to_csv(EXP_DIR / f"oof_per_well{args.tag}.csv", index=False)
    np.savez_compressed(EXP_DIR / f"oof_preds{args.tag}.npz", **preds)
    if matrix_rows:
        pd.DataFrame(matrix_rows).to_csv(EXP_DIR / f"matrix_per_well{args.tag}.csv", index=False)

    n = int(per_well["n_eval"].sum())
    print("\n" + "=" * 60)
    print(f"wells={len(per_well)}  eval points={n:,}  "
          f"eval-mask != PS-suffix on {eval_mask_mismatch} wells")
    for decode in ("argmin", "viterbi"):
        pooled = float(np.sqrt(per_well[f"se_{decode}"].sum() / n))
        print(f"  OOF pooled RMSE [{decode:7s}] = {pooled:.4f} ft   "
              f"(well-mean {per_well[f'rmse_{decode}'].mean():.4f})")
    print(f"elapsed {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
