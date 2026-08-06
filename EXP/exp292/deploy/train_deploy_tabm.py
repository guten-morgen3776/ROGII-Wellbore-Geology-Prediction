#!/usr/bin/env python3
"""exp292 deploy STEP-A — TabM の **fold モデルと前処理を保存**する.

[../train_arms421.py](../train_arms421.py) は OOF しか保存していないため、提出用に
モデル重みが無い。**同じ seed・同じ fold・同じ設定で再学習し、成果物を保存する**。

★TabM は同一 seed に対して決定論的であることを実測済([README §13-4](../README.md))なので、
  再学習した OOF は保存済み OOF と **bit 一致するはず**。それをゲートにする(G-DET)。

保存物(datasets/rogii-exp292-tabm/):
  tabm_s{seed}_fold{k}.pt    … state_dict
  prep_s{seed}_fold{k}.npz   … QT の quantiles_/references_ と y の mu/sd
  meta.json                  … 特徴名(421)・アーキ・seed/fold 一覧・OOF ハッシュ

使い方:
  EXP/exp008/.venv/bin/python EXP/exp292/deploy/train_deploy_tabm.py --seeds 42 43
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import QuantileTransformer

HERE = Path(__file__).resolve().parent
E292 = HERE.parent
REPO = E292.parents[1]
OUT = HERE / "datasets" / "rogii-exp292-tabm"
sys.path.insert(0, str(E292))
from common292 import load_data421          # noqa: E402
from tabm import fit_model, pick_device     # noqa: E402

STRIDE, EPOCHS, BATCH, WIDTH, K, DEPTH, DROPOUT = 3, 10, 2048, 512, 32, 3, 0.1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    X, y, well, fold, feats = load_data421()
    assert len(feats) == 421, f"421列でない: {len(feats)}"
    n = len(y)
    print(f"[cfg] rows={n:,} feats=421 device={pick_device()} "
          f"stride={STRIDE} epochs={EPOCHS} batch={BATCH} width={WIDTH} k={K}", flush=True)

    meta = {"feats": feats, "arch": {"k": K, "width": WIDTH, "depth": DEPTH, "dropout": DROPOUT},
            "train": {"stride": STRIDE, "epochs": EPOCHS, "batch": BATCH},
            "seeds": args.seeds, "folds": [], "gate": {}}

    for seed in args.seeds:
        oof = np.empty(n, np.float64)
        for k in range(5):
            t0 = time.time()
            if (OUT / f"tabm_s{seed}_fold{k}.pt").exists() and (OUT / f"prep_s{seed}_fold{k}.npz").exists():
                print(f"  s{seed} fold{k} 既存 — skip(再開)", flush=True)
                _done_skip = True
            else:
                _done_skip = False
            trm = fold != k
            sub = np.zeros(n, bool)
            sub[::STRIDE] = True
            trs = np.flatnonzero(trm & sub)
            va = np.flatnonzero(fold == k)

            # ★メモリ: fit_transform は 入力float64 3.4GB + 出力float64 3.4GB + float32 1.7GB
            #   = ピーク 8.5GB を確保し、RAM 17GB のこの機体ではスワップして 2倍以上遅くなった
            #   (2026-08-02 実測: fold1 が想定26分に対し 51分経っても終わらず)。
            #   fit と transform を分け、fit 用の float64 を捨ててから chunk で変換する
            #   → ピーク 3.4GB。★fit は float64 全行で行う(学習時と bit 一致させるため)
            qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                     subsample=200_000, random_state=seed)
            _Xf = np.asarray(X[trs], np.float64)
            qt.fit(_Xf)
            del _Xf
            Ztr = np.empty((len(trs), X.shape[1]), np.float32)
            for _s in range(0, len(trs), 200_000):
                _r = trs[_s:_s + 200_000]
                Ztr[_s:_s + len(_r)] = qt.transform(np.asarray(X[_r], np.float64)).astype(np.float32)
            if _done_skip:
                import torch as _t
                from tabm import TabM as _TabM
                _pz = np.load(OUT / f"prep_s{seed}_fold{k}.npz")
                model = _TabM(X.shape[1], k=K, width=WIDTH, depth=DEPTH, dropout=DROPOUT)
                model.load_state_dict(_t.load(OUT / f"tabm_s{seed}_fold{k}.pt", map_location="cpu"))
                dev = pick_device(); model = model.to(dev).eval()
                mu, sd = float(_pz["mu"]), float(_pz["sd"])
                info = {"hist": [float("nan")], "epochs_run": EPOCHS}
                del Ztr
            else:
                model, dev, mu, sd, info = fit_model(Ztr, y[trs], k=K, width=WIDTH, depth=DEPTH,
                                                     dropout=DROPOUT, epochs=EPOCHS, batch=BATCH,
                                                     seed=seed)
                del Ztr

            if not _done_skip:
                torch.save({kk: v.cpu() for kk, v in model.state_dict().items()},
                           OUT / f"tabm_s{seed}_fold{k}.pt")
                np.savez_compressed(OUT / f"prep_s{seed}_fold{k}.npz",
                                    # ★float64 必須。float32 だと大きい値の列(|x|~1e5)で
                                    #   有効桁が足りず transform が sklearn と 5e-3 ずれる(実測)
                                    quantiles=qt.quantiles_.astype(np.float64),
                                    references=qt.references_.astype(np.float64),
                                    mu=np.float64(mu), sd=np.float64(sd))

            # 予測(検算用の OOF)
            from tabm import predict
            pred = np.empty(len(va), np.float64)
            CH = 200_000
            for s in range(0, len(va), CH):
                r = va[s:s + CH]
                Zva = qt.transform(np.asarray(X[r], np.float64)).astype(np.float32)
                pred[s:s + len(r)] = predict(model, Zva, dev, 4096) * sd + mu
                del Zva
            oof[va] = pred
            meta["folds"].append({"seed": seed, "fold": k, "n_train": int(len(trs)),
                                  "rmse": float(np.sqrt(np.mean((pred - y[va]) ** 2))),
                                  "epochs_run": info["epochs_run"], "secs": time.time() - t0})
            print(f"  s{seed} fold{k} rmse={meta['folds'][-1]['rmse']:.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)

        np.save(OUT / f"oof_s{seed}.npy", oof.astype(np.float32))
        # ---- G-DET: 保存済み OOF と bit 一致するか(TabM は同一 seed で決定論的)
        ref_p = E292 / "artifacts" / f"oof_tabm421_s{seed}.npy"
        if ref_p.exists():
            ref = np.load(ref_p).astype(np.float64)
            d = float(np.max(np.abs(ref - oof)))
            meta["gate"][f"maxabs_vs_artifacts_s{seed}"] = d
            print(f"[G-DET] s{seed}: 既存 OOF との max|Δ| = {d:.3e}  "
                  f"{'OK' if d < 1e-5 else '★不一致'}", flush=True)

    mean_oof = np.mean([np.load(OUT / f"oof_s{s}.npy").astype(np.float64) for s in args.seeds], axis=0)
    np.save(OUT / "oof_mean.npy", mean_oof.astype(np.float32))
    meta["gate"]["oof_mean_md5"] = hashlib.md5(mean_oof.astype(np.float32).tobytes()).hexdigest()
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    tot = sum(f.stat().st_size for f in OUT.iterdir())
    print(f"\n[ok] {OUT}  files={len(list(OUT.iterdir()))}  {tot/1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
