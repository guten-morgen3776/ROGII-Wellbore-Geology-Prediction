#!/usr/bin/env python3
"""保存済み warp_{ema,raw}_fold{F}.pt から fold の OOF チェックポイントを復元する.

2026-07-22 に PC が落ちたとき、fold0 は学習完了して重みは保存されていたが
OOF 予測はメモリ上にしかなく失われた。predict_well は eval モードの決定的推論で、
norm も train 側から決定的に再計算できるので、**再学習せずに OOF を作り直せる**。

best_ema / best_raw / flat はログから渡す(学習中の val 系列は再現できないため)。

  VENV=EXP/exp008/.venv/bin/python
  $VENV EXP/exp276/recover_fold.py --fold 0 --best-ema 9.6090 --best-raw 9.4953 --flat 14.2156
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp204"))
sys.path.insert(0, str(HERE.parent / "exp266"))
import joblib  # noqa: E402
from warp_model import WARP_U2Net  # noqa: E402
from train_warp import compute_norm, pooled_rmse, predict_well, DEVICE  # noqa: E402
from foldmap import fold_of  # noqa: E402

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--tag", default="csv")
    ap.add_argument("--best-ema", type=float, required=True)
    ap.add_argument("--best-raw", type=float, required=True)
    ap.add_argument("--flat", type=float, required=True)
    args = ap.parse_args()

    wells = joblib.load(CACHE)
    fmap = fold_of()
    for w in wells:
        w["fold"] = int(fmap[w["wid"]])
    tr = [w for w in wells if w["fold"] != args.fold]
    va = [w for w in wells if w["fold"] == args.fold]
    norm = compute_norm(tr)                       # 学習時と同一(train 側のみ・決定的)
    flat = pooled_rmse(va, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in va})
    print(f"fold{args.fold}: train={len(tr)}井 val={len(va)}井 flat={flat:.4f} "
          f"(ログ値 {args.flat:.4f})", flush=True)
    assert abs(flat - args.flat) < 5e-3, "flat が一致しない = fold/データが学習時と違う"

    preds = {}
    for kind in ("ema", "raw"):
        p = HERE / f"warp_{kind}_fold{args.fold}.pt"
        assert p.exists(), f"{p} が無い"
        sd = torch.load(p, map_location="cpu")
        model = WARP_U2Net(in_ch=tr[0]["features"].shape[1], tw_T=tr[0]["tw_tokens"].shape[0],
                           use_typewell=True).to(DEVICE)
        model.load_state_dict(sd); model.eval()
        preds[kind] = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
        got = pooled_rmse(va, preds[kind])
        exp = args.best_ema if kind == "ema" else args.best_raw
        ok = abs(got - exp) < 5e-3
        print(f"  {kind}: fold内 pooled={got:.4f}  ログ best{kind.upper()}={exp:.4f}  "
              f"{'OK' if ok else '🔴 不一致'}", flush=True)
        assert ok, f"{kind} の再現に失敗。重みか norm が学習時と違う"

    wid_f = sorted(preds["raw"])
    ck = HERE / f"_ckpt_fold{args.fold}_{args.tag}.npz"
    np.savez_compressed(ck, wid=np.array(wid_f),
                        n=np.array([len(preds["raw"][w]) for w in wid_f]),
                        pred_ema=np.concatenate([preds["ema"][w] for w in wid_f]),
                        pred_raw=np.concatenate([preds["raw"][w] for w in wid_f]),
                        best_ema=args.best_ema, best_raw=args.best_raw, flat=flat)
    print(f"saved {ck}", flush=True)


if __name__ == "__main__":
    main()
