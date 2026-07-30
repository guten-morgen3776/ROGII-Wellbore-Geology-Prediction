"""exp284 / STEP 1 — 773井 honest OOF を「版 × 復号」の要因計画で実測する。

ensemble_submit.ipynb が主張する OOF 7.448 ft には 3 つの変更が同時に乗っている:
  (A) far-region FP loss     … v3.1 → v3.51 の学習側の変更
  (B) 2版アンサンブル        … v3.1 と v3.51 の sdf/seg マップを 0.5/0.5 平均
  (C) dual decode            … 0.5*vit_best + 0.5*argmin_savgol
これを 3(版) × 5(復号) = 15 セルで**同一の井ループから**測り、切り分け可能にする。

版軸 (map レベル):
  v31   … kaggle_infer_v3.1 の fold ckpt
  v351  … kaggle_infer_v3.51 の fold ckpt
  avg   … 上記 sdf/seg を 0.5/0.5 平均(notebook の版アンサンブル)

復号軸:
  argmin     … argmin|sdf|                              (exp264 正準 / 実測 public LB 6.3)
  argmin_sg  … argmin + savgol(101,3) future のみ        (notebook の新規)
  vit_e264   … viterbi cost=|sdf|-1.0*seg, penalty=0.10 (exp264 正準 / 実測 public LB 6.943)
  vit_best   … viterbi cost=|sdf|,          penalty=0.05 (notebook の新規)
  fused      … 0.5*vit_best + 0.5*argmin_sg             (notebook の出荷レシピ)

★ port は v3.51 のコード 1 本だけを使い、重みだけ差し替える。根拠:
   v3.1 と v3.51 の差分は (a) config の SEG_FAR_FP_* / CV_SPLIT_*、(b) dataset.py の CV 分割関数、
   (c) model.py の do_masked_seg_loss(学習時のみ)の 3 つで、**推論の forward 経路は byte 同一**。
   アーキ関連の config(USE_*/DROPOUT_*/CORRELATION_*/H_*/T_*)は完全一致するので state_dict も互換。
   実際に strict=True でロードできること(missing/unexpected 0)を実行時に assert する。
   さらに v31×argmin が exp264 の 8.0830 を再現するかを内蔵の陰性対照として印字する。

出力: artifacts/oof_per_well.csv, artifacts/oof_preds.npz, artifacts/run_meta.json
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
os.environ.setdefault("ROGII_SPLIT_CSV", str(REPO / "wody_wody" / "geo_kmeans_5fold.csv"))
sys.path.insert(0, str(EXP_DIR / "port"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402

from config.cnn_sdf_config import Config  # noqa: E402
from src.dataset import WellboreSDFDataset  # noqa: E402
from src.model import GeoSteerNet  # noqa: E402
from src.train import map_h_to_original, viterbi_decode_future  # noqa: E402

WEIGHTS = {
    "v31": REPO / "wody_wody" / "kaggle_infer_v3.1" / "weights",
    "v351": REPO / "wody_wody" / "kaggle_infer_v3.51" / "weights",
}
VERSIONS = ["v31", "v351", "avg"]
SAVGOL_WINDOW, SAVGOL_POLY = 101, 3

# (name, kind, seg_w, penalty) — kind は "argmin" / "viterbi"
DECODES = [
    ("argmin",    "argmin",  None, None),
    ("argmin_sg", "argmin",  None, None),   # argmin の結果に savgol を掛ける
    ("vit_e264",  "viterbi", 1.0,  0.10),
    ("vit_best",  "viterbi", 0.0,  0.05),
]
CELLS = [f"{v}_{d}" for v in VERSIONS for d in
         ("argmin", "argmin_sg", "vit_e264", "vit_best", "fused")]

_ABS: dict[int, np.ndarray] = {}


def _abs_diff(T: int) -> np.ndarray:
    if T not in _ABS:
        t = np.arange(T, dtype=np.float32)
        _ABS[T] = np.abs(t[:, None] - t[None, :])
    return _ABS[T]


def decode_to_original(sample, sdf, seg, o_len, kind, seg_w, penalty):
    """src/infer.py の _decode_tvt_to_original と同一手順(seg_w/penalty だけ可変)。"""
    t_seg_tvt = sample["t_seg_tvt"].numpy()
    h_seg_tvt = sample["h_seg_tvt"].numpy()
    h_ps = int(sample["h_ps"])
    h_s = int(sample["h_s"])
    anchor_t_idx = int(sample["anchor_t_idx"])

    if kind == "argmin":
        best = np.argmin(np.abs(sdf), axis=0)
    else:
        cost = np.abs(sdf).astype(np.float32)
        if seg_w and seg_w > 0:
            cost = cost - float(seg_w) * seg.astype(np.float32)
        # viterbi_decode_future は _viterbi_abs_diff をキャッシュ利用する同一実装
        best = viterbi_decode_future(
            cost, anchor_t_idx=anchor_t_idx, H_H=Config.H_H, transition_penalty=float(penalty),
        )

    pred_H = t_seg_tvt[best].copy()
    pred_H[: Config.H_H] = h_seg_tvt[: Config.H_H]
    orig_tvt = sample["orig_tvt"].numpy()
    anchor_tvt = float(orig_tvt[h_ps]) if h_ps < o_len else None
    return map_h_to_original(
        pred_H, o_len=o_len, h_ps=h_ps, H_S=h_s,
        H_H=Config.H_H, H_F=Config.H_F, anchor_tvt=anchor_tvt,
    )


def savgol_future(pred: np.ndarray, ps: int) -> np.ndarray:
    """notebook cell3 の _savgol_future と同一: future 段のみ平滑 + アンカー連続化。"""
    fut = pred[ps:]
    w = min(SAVGOL_WINDOW, len(fut) if len(fut) % 2 == 1 else len(fut) - 1)
    if w < 5:
        return pred.copy()
    if w % 2 == 0:
        w -= 1
    sm = savgol_filter(fut, window_length=w, polyorder=min(SAVGOL_POLY, w - 1))
    sm = sm + (pred[ps] - sm[0])
    out = pred.copy()
    out[ps:] = sm
    return out


def load_models(device: str) -> dict[str, dict[int, GeoSteerNet]]:
    models: dict[str, dict[int, GeoSteerNet]] = {}
    for ver, wdir in WEIGHTS.items():
        models[ver] = {}
        for f in range(Config.N_FOLDS):
            path = wdir / f"fold_{f}_best.pth"
            m = GeoSteerNet().to(device)
            m.output_type = ["inference"]
            state = torch.load(path, map_location=device, weights_only=True)
            incompat = m.load_state_dict(state, strict=True)
            assert not incompat.missing_keys and not incompat.unexpected_keys, (
                f"{ver} fold{f}: state_dict mismatch (single-port assumption broken)"
            )
            m.eval()
            models[ver][f] = m
        print(f"  loaded {ver}: 5 folds from {wdir}", flush=True)
    return models


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=Config.DEVICE)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = args.device
    torch.manual_seed(Config.SEED)
    print(f"device={device}  torch={torch.__version__}")

    fold_of = json.loads((EXP_DIR / "artifacts" / "folds.json").read_text())["fold_of"]
    train_dir = Path(Config.TRAIN_DIR)
    well_files = sorted(train_dir.glob(f"*{Config.HORIZONTAL_SUFFIX}"))
    if args.limit:
        well_files = well_files[: args.limit]
    models = load_models(device)

    rows: list[dict] = []
    preds: dict[str, np.ndarray] = {}
    n_ps_mismatch = 0
    t0 = time.time()

    for wi, wf in enumerate(well_files):
        wid = wf.name.split("__")[0]
        f = fold_of[wid]
        df = pd.read_csv(wf)
        o_len = len(df)
        tvt_true = df["TVT"].values.astype(np.float64)
        eval_mask = df["TVT_input"].isna().values
        ps_idx = int(np.flatnonzero(~eval_mask)[-1])

        sample = WellboreSDFDataset(well_files=[wf], is_train=False)[0]
        if int(sample["h_ps"]) != ps_idx:
            n_ps_mismatch += 1
        batch = {k: (v.unsqueeze(0).to(device) if torch.is_tensor(v) else v)
                 for k, v in sample.items()}

        maps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for ver in ("v31", "v351"):
            with torch.no_grad():
                out = models[ver][f](batch)
            maps[ver] = (out["sdf"][0, 0].float().cpu().numpy(),
                         out["seg"][0, 0].float().cpu().numpy())
        maps["avg"] = (0.5 * (maps["v31"][0] + maps["v351"][0]),
                       0.5 * (maps["v31"][1] + maps["v351"][1]))

        rec = {"well_id": wid, "fold": f, "n_eval": int(eval_mask.sum()), "ps_idx": ps_idx}
        for ver in VERSIONS:
            sdf, seg = maps[ver]
            got: dict[str, np.ndarray] = {}
            for name, kind, seg_w, pen in DECODES:
                if name == "argmin_sg":
                    got[name] = savgol_future(got["argmin"], ps_idx)
                else:
                    got[name] = decode_to_original(sample, sdf, seg, o_len, kind, seg_w, pen)
            got["fused"] = 0.5 * got["vit_best"] + 0.5 * got["argmin_sg"]

            for name, pred in got.items():
                err = pred[eval_mask] - tvt_true[eval_mask]
                cell = f"{ver}_{name}"
                rec[f"se_{cell}"] = float(np.sum(err ** 2))
                rec[f"rmse_{cell}"] = float(np.sqrt(np.mean(err ** 2)))
                rec[f"level_{cell}"] = float(np.mean(err))
                preds[f"{wid}__{cell}"] = pred[eval_mask].astype(np.float32)
        rows.append(rec)

        if (wi + 1) % 10 == 0 or wi == len(well_files) - 1:
            el = time.time() - t0
            done = wi + 1
            print(f"  [{done}/{len(well_files)}] {el/done:.2f}s/well "
                  f"eta {(len(well_files)-done)*el/done/60:.1f}min", flush=True)
        if (wi + 1) % 100 == 0:
            pd.DataFrame(rows).to_csv(EXP_DIR / "artifacts" / f"oof_per_well{args.tag}.partial.csv",
                                      index=False)

    out_dir = EXP_DIR / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_well = pd.DataFrame(rows)
    per_well.to_csv(out_dir / f"oof_per_well{args.tag}.csv", index=False)
    np.savez_compressed(out_dir / f"oof_preds{args.tag}.npz", **preds)

    n = int(per_well["n_eval"].sum())
    print("\n" + "=" * 74)
    print(f"wells={len(per_well)}  eval points={n:,}  h_ps!=PS on {n_ps_mismatch} wells")
    print(f"{'cell':22s} {'pooled RMSE':>12s} {'well-mean':>10s}")
    pooled = {}
    for c in CELLS:
        pooled[c] = float(np.sqrt(per_well[f"se_{c}"].sum() / n))
        print(f"  {c:20s} {pooled[c]:12.4f} {per_well[f'rmse_{c}'].mean():10.4f}")

    ctrl = {"exp264_argmin": 8.083024485895935, "exp264_viterbi": 8.194611662823778}
    print("\n── 陰性対照(exp264 の v3.1 単独と一致するか) ──")
    print(f"  v31_argmin   = {pooled['v31_argmin']:.4f}  vs exp264 {ctrl['exp264_argmin']:.4f}"
          f"  Δ={pooled['v31_argmin']-ctrl['exp264_argmin']:+.4f}")
    print(f"  v31_vit_e264 = {pooled['v31_vit_e264']:.4f}  vs exp264 {ctrl['exp264_viterbi']:.4f}"
          f"  Δ={pooled['v31_vit_e264']-ctrl['exp264_viterbi']:+.4f}")

    (out_dir / f"run_meta{args.tag}.json").write_text(json.dumps({
        "device": str(device), "torch": torch.__version__,
        "n_wells": len(per_well), "n_points": n, "h_ps_mismatch": n_ps_mismatch,
        "pooled": pooled, "control_exp264": ctrl,
        "elapsed_min": (time.time() - t0) / 60,
    }, indent=2))
    print(f"\nelapsed {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
