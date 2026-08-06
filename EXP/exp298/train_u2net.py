"""exp298 STEP1/STEP2 — U2Net421 の 5fold honest OOF を作る。

  # STEP1 fold0 のエポック診断(val 曲線を毎 epoch 記録。★形状を見るだけで best は採らない)
  EXP/exp008/.venv/bin/python EXP/exp298/train_u2net.py --diag --folds 0 --epochs 20 --seed 42

  # STEP2 本番(固定エポック・early stopping なし)
  EXP/exp008/.venv/bin/python EXP/exp298/train_u2net.py --seed 42 --epochs <E>
  EXP/exp008/.venv/bin/python EXP/exp298/train_u2net.py --seed 43 --epochs <E>

fold ごとに QT を outer train のみで fit → 全行を fp16 scratch memmap に変換 → 学習 → held fold を予測。
中断しても fold 単位で resume する(artifacts/parts/ に部分 OOF を置く)。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common298 as C  # noqa: E402

C.set_threads(4)


def run(args) -> int:
    import torch

    tag = args.tag or (f"diag_s{args.seed}" if args.diag else f"s{args.seed}")
    C.ART.mkdir(parents=True, exist_ok=True)
    parts = C.ART / "parts"
    parts.mkdir(exist_ok=True)
    C.SCRATCH.mkdir(exist_ok=True)

    X, y, fold, well, meta = C.load_matrix()
    starts, ends, wids = C.well_segments(well)
    wfold = fold[starts]                       # 井ごとの fold(行 fold と一致することを確認)
    for i, (s, e) in enumerate(zip(starts, ends)):
        assert (fold[s:e] == wfold[i]).all(), "井の中で fold が割れている"

    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"[cfg] tag={tag} seed={args.seed} epochs={args.epochs} device={dev} "
          f"window={C.WINDOW} stride={C.STRIDE} batch={args.batch}", flush=True)

    hist_all, gate_rows = {}, {}
    for k in args.folds:
        t_fold = time.time()
        part = parts / f"oof_{tag}_f{k}.npy"
        if part.exists() and not args.force:
            print(f"[fold{k}] RESUME {part.name}", flush=True)
            continue

        tr_rows = np.flatnonzero(fold != k)
        va_rows = np.flatnonzero(fold == k)

        # --- QT: outer train 行のみで fit(G3) ---
        t0 = time.time()
        qt, fit_rows = C.fit_qt(X, tr_rows, seed=args.seed + k)
        inter = np.intersect1d(fit_rows, va_rows)
        assert inter.size == 0, f"G3 リーク: fit 行と held fold の交差 {inter.size}"
        print(f"[fold{k}] QT fit rows={len(fit_rows):,} (held 交差 0) {time.time()-t0:.0f}s", flush=True)

        zpath = C.SCRATCH / f"Z_f{k}.f16.memmap"
        C.transform_to_scratch(X, qt, zpath, log=lambda s: print(s, flush=True))
        Z = C.open_scratch(zpath)

        # --- 学習(★held fold は一切見ない) ---
        tr_keep = (wfold != k)
        va_keep = (wfold == k)
        cfg = C.TrainCfg(epochs=args.epochs, batch=args.batch, seed=args.seed * 1000 + k)
        model, hist = C.train_model(Z, y, starts, ends, tr_keep, cfg, dev,
                                    log=lambda s: print(s, flush=True),
                                    val_keep=(va_keep if args.diag else None))
        hist_all[str(k)] = hist

        # --- held fold を全行予測 ---
        pred = np.zeros(len(y), np.float32)
        C.predict_rows(model, Z, starts, ends, va_keep, dev, out=pred)
        r = C.pooled_rmse(pred[va_rows], y[va_rows])
        np.save(part, pred[va_rows].astype(np.float32))
        gate_rows[str(k)] = {"rmse": r, "n_val": int(len(va_rows)),
                             "secs": time.time() - t_fold}
        print(f"[fold{k}] ★ val rmse = {r:.4f}  ({time.time()-t_fold:.0f}s)", flush=True)

        torch.save(model.state_dict(), C.ART / f"ckpt_{tag}_f{k}.pt")
        del model, Z
        if dev.type == "mps":
            torch.mps.empty_cache()
        if not args.keep_scratch:
            zpath.unlink(missing_ok=True)

        (C.ART / f"hist_{tag}.json").write_text(json.dumps(
            {"hist": hist_all, "folds": gate_rows, "epochs": args.epochs,
             "seed": args.seed, "batch": args.batch}, indent=2))

    # --- 5 fold 揃っていれば OOF を組み立てる ---
    if all((parts / f"oof_{tag}_f{k}.npy").exists() for k in range(5)):
        oof = np.zeros(len(y), np.float32)
        per_fold = {}
        for k in range(5):
            va = np.flatnonzero(fold == k)
            oof[va] = np.load(parts / f"oof_{tag}_f{k}.npy")
            per_fold[k] = C.pooled_rmse(oof[va], y[va])
        pooled = C.pooled_rmse(oof, y)
        np.save(C.ART / f"oof_u2net421_{tag}.npy", oof)
        info = {"tag": tag, "seed": args.seed, "epochs": args.epochs, "batch": args.batch,
                "pooled_rmse": pooled, "fold_rmse": per_fold,
                "window": C.WINDOW, "stride": C.STRIDE, "n_rows": int(len(y))}
        (C.ART / f"arm_u2net421_{tag}.json").write_text(json.dumps(info, indent=2))
        print(f"\n★ [{tag}] standalone 773 honest CV = {pooled:.4f}")
        print(f"  fold別 = {[round(per_fold[k], 4) for k in range(5)]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--diag", action="store_true", help="毎 epoch の val RMSE を記録(診断用)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--keep-scratch", action="store_true")
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
