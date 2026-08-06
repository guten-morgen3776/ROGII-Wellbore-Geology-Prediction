#!/usr/bin/env python3
"""exp292 STEP1/STEP2 — 421列で Ridge / TabM の **773井 honest OOF** を作る.

ユーザ指示(2026-08-02): 「421列バージョンで step2 に進んでください」

土台 = geo_v5na 411 + exp289 UPF10 = **421列**([dump_features421.py](dump_features421.py))。
分割 = exp287 と同一の geo_kmeans 5fold。**評価は常に全行**(3,783,989)。

  ridge : 全行で学習。α は outer train 内の井単位 GroupKFold(決定的剰余)で 22点から選択
  tabm  : stride3 で学習 → **全行を予測**(exp280 の作法)。seed 42/43/44 を別々に出す

★TabM の epoch について: [§14](README.md) で **epoch は非レバー**と実測した
  (val は ep2 以降 7.15-7.25 で平坦、ep40 完走 7.2063 vs ep10 完走 7.3794 は列数と交絡)。
  よって epoch は **スコアでなく計算量**で決め、probe と同じ **10** に固定する。
  val 曲線を見て選ぶと [[best-over-epochs-is-selection-bias-on-noisy-curves]] に該当するのでやらない。

使い方:
  EXP/exp008/.venv/bin/python EXP/exp292/train_arms421.py --model ridge --cols 421
  EXP/exp008/.venv/bin/python EXP/exp292/train_arms421.py --model tabm  --seed 42
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import QuantileTransformer

E = Path(__file__).resolve().parent
REPO = E.parents[1]
ART = E / "artifacts"
sys.path.insert(0, str(E))
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
from blend import run_blend                                   # noqa: E402
from common292 import load_data421, rho_level, ridge_oof      # noqa: E402
from tabm import fit_model, pick_device, predict              # noqa: E402

ARMS = ["modelb", "warp", "hmm", "sdf"]
BASE_CV = 6.4808
TABM_EPOCHS = 10          # ★§14 = 非レバー。計算量で決めた固定値(val 曲線から選んでいない)


def drop_cols(feats, names):
    g = json.loads((REPO / "EXP/exp282/groups.json").read_text())["groups"]
    idx = {c: i for i, c in enumerate(feats)}
    d = set()
    for nm in names:
        d |= {idx[c] for c in g[nm]["cols"] if c in idx}
    return [i for i in range(len(feats)) if i not in d]


def tabm_oof(X, y, fold, cols, seed, stride=3, epochs=TABM_EPOCHS, batch=2048,
             width=512, bag=0, well_codes=None):
    """stride で学習 → **全行**を予測する 5fold honest OOF.

    bag=0 … 通常(outer train 全体で1モデル)
    bag=B … ★**井グループ bagging**: outer train の井を B 群に分け、各群を抜いた B/(B-1) で
            B モデル学習 → held fold の予測を平均する。

    ★seed σ(初期化のゆらぎ)とは別物を測っている。bagging が削るのは
      「どの訓練**行/井**が当たったか」の分散で、TabM 内部の k=32 member 平均は
      backbone 共有かつ同一バッチなので **こちらは削っていない**。
    """
    n = len(y)
    oof = np.empty(n, np.float64)
    info_all = []
    for k in range(5):
        t0 = time.time()
        trm = (fold != k)
        sub = np.zeros(n, bool)
        sub[::stride] = True
        trs = np.flatnonzero(trm & sub)                 # 学習行(stride)
        va = np.flatnonzero(fold == k)                  # 予測行(全行)

        # ★QT は bagging の有無に関わらず outer train 全体で1回だけ fit する
        #   (①と②の差が bagging だけになるようにする。held fold は一切見ないのでリークなし)
        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                 subsample=200_000, random_state=seed)
        Ztr_all = qt.fit_transform(np.asarray(X[trs][:, cols], np.float64)).astype(np.float32)

        if bag:
            grp = (well_codes[trs] % bag).astype(np.int64)
            members = [(np.flatnonzero(grp != b), b) for b in range(bag)]
        else:
            members = [(np.arange(len(trs)), 0)]

        models, losses = [], []
        for sel, b in members:
            m, dev, mu, sd, info = fit_model(Ztr_all[sel], y[trs][sel], epochs=epochs,
                                             batch=batch, width=width, seed=seed + 100 * b)
            models.append((m, dev, mu, sd))
            losses.append(info["hist"][-1])
        del Ztr_all

        # ★予測は全行。行チャンクに割って (750k x 421) の float64 を一度に持たない
        pred = np.zeros(len(va), np.float64)
        CH = 200_000
        for s in range(0, len(va), CH):
            r = va[s:s + CH]
            Zva = qt.transform(np.asarray(X[r][:, cols], np.float64)).astype(np.float32)
            acc = np.zeros(len(r))
            for (m, dev, mu, sd) in models:
                acc += predict(m, Zva, dev, 4096) * sd + mu
            pred[s:s + len(r)] = acc / len(models)
            del Zva
        oof[va] = pred
        info_all.append({"fold": k, "n_train": int(len(trs)), "n_val": int(len(va)),
                         "n_members": len(models), "final_train_loss": float(np.mean(losses)),
                         "rmse": float(np.sqrt(np.mean((pred - y[va]) ** 2))), "secs": time.time() - t0})
        print(f"  fold{k} train={len(trs):,} val={len(va):,} members={len(models)} "
              f"rmse={info_all[-1]['rmse']:.4f} {time.time()-t0:.0f}s", flush=True)
    return oof, info_all


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ridge", "tabm"], required=True)
    ap.add_argument("--cols", default="421", choices=["421", "397", "375"],
                    help="421=全列 / 397=dup除去(A2 対照) / 375=cell28")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stride", type=int, default=3, help="tabm の学習行間引き(予測は常に全行)")
    ap.add_argument("--epochs", type=int, default=TABM_EPOCHS)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--bag", type=int, default=0,
                    help="★井グループ bagging の群数(0=無し)。seed σ とは別の分散を叩く")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    X, y, well, fold, feats = load_data421()
    assert len(feats) == 421, f"421列でない: {len(feats)}"
    base = np.load(ART / "arms_base.npz", allow_pickle=True)
    t = base["truth"].astype(np.float64)
    assert np.allclose(y, t, atol=1e-6), "行順ゲート: y と canonical truth が不一致"
    arms = {k: base[k].astype(np.float64) for k in ARMS}
    uw, well_codes = np.unique(well, return_inverse=True)
    nw = len(uw)

    cols = {"421": list(range(421)),
            "397": drop_cols(feats, ["dup"]),
            "375": drop_cols(feats, ["dup", "spread", "membpath"])}[args.cols]
    tag = args.tag or (f"{args.model}{args.cols}" + (f"_s{args.seed}" if args.model == "tabm" else "")
                       + (f"_bag{args.bag}" if args.bag else ""))
    print(f"=== exp292 {tag}  p={len(cols)}  rows={len(y):,}  device={pick_device()}", flush=True)

    t0 = time.time()
    if args.model == "ridge":
        grid = np.logspace(-2, 9, 34)
        oof, alphas = ridge_oof(X, y, fold, cols, alphas=grid,
                                well_codes=well_codes, seed=args.seed, verbose=True)
        # ★α が端点に来たら探索が切れている(2026-08-02 に上限 1e5 で実際に起きた)
        lo = sum(1 for a in alphas if a <= grid[0] * 1.001)
        hi = sum(1 for a in alphas if a >= grid[-1] * 0.999)
        if lo or hi:
            print(f"  ⚠α が端点: 下限 {lo}/5 上限 {hi}/5 → グリッドを広げる必要あり", flush=True)
        extra = {"alphas": alphas, "alpha_grid": [float(grid[0]), float(grid[-1])],
                 "alpha_at_bound": {"low": lo, "high": hi}}
    else:
        oof, info = tabm_oof(X, y, fold, cols, args.seed, stride=args.stride,
                             epochs=args.epochs, batch=args.batch, width=args.width,
                             bag=args.bag, well_codes=well_codes)
        extra = {"folds": info, "stride": args.stride, "epochs": args.epochs,
                 "batch": args.batch, "width": args.width, "bag": args.bag}

    sa = float(np.sqrt(np.mean((oof - t) ** 2)))
    rho = {k: rho_level(oof, v, t, well_codes, nw) for k, v in arms.items()}
    r5, _ = run_blend([arms[k] for k in ARMS] + [oof], t, fold, winsor=True, cubic=True)
    w5 = np.mean(r5["held_weights"], axis=0)

    out = {"tag": tag, "model": args.model, "n_cols": len(cols), "seed": args.seed,
           "standalone": sa, "rho_level": rho, "blend5_cv": r5["cv"],
           "blend5_delta": r5["cv"] - BASE_CV, "weight_new": float(w5[-1]),
           "weights": dict(zip(ARMS + ["new"], np.round(w5, 4).tolist())),
           "fold_rmse": r5["fold_rmse"], "secs": time.time() - t0, **extra}
    np.save(ART / f"oof_{tag}.npy", oof.astype(np.float32))
    (ART / f"arm_{tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n[{tag}] standalone={sa:.4f}  ρ(modelb)={rho['modelb']:+.3f}  "
          f"blend5={r5['cv']:.4f} (Δ{r5['cv']-BASE_CV:+.4f})  w_new={w5[-1]:.3f}  "
          f"{time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
