#!/usr/bin/env python3
"""exp292 STEP0c(TabM 側)— 特徴量数スイープの縮小版(§5B-3).

縮小の内訳: **fold 0 のみ / stride 6 / epoch 固定(early stopping 無し)/ seed 1本**。
epoch を固定するのは構成間を比較可能にするため(early stopping を入れると
「何 epoch 回ったか」が構成間で変わり、列数の効果と交絡する)。

★終点3つ:
  standalone RMSE(fold0)/ ρ_level(vs 各既存アーム)/ **blend proxy**

  blend proxy = fold0 行だけで凸重みを **in-sample** に最適化したときの RMSE。
  fold 0 しか無いので held-fold crossfit ができず honest ではない。
  絶対値は楽観的だが、**全構成に同じ処理をするので構成間の順位比較には使える**。
  ★これで形を掴んでから、有望な列数だけを 5fold フルで測り直す(STEP2)。

stride 6 の行列(630k x 411, 1.04GB)は RAM に載るので一度だけ読む。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.preprocessing import QuantileTransformer

E = Path(__file__).resolve().parent
REPO = E.parents[1]
ART = E / "artifacts"
sys.path.insert(0, str(E))
from common292 import colsets, load_data, rho_level   # noqa: E402
from tabm import fit_predict, pick_device            # noqa: E402

ARMS = ["modelb", "warp", "hmm", "sdf"]


def convex_rmse(mat, t):
    """in-sample の凸結合最小 RMSE(和1・非負)。blend proxy 用."""
    res = mat - t[None, :]
    C = (res @ res.T) / mat.shape[1]
    n = C.shape[0]
    r = minimize(lambda w: float(w @ C @ w), np.full(n, 1.0 / n), jac=lambda w: 2.0 * C @ w,
                 method="SLSQP", bounds=[(0.0, 1.0)] * n,
                 constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0,
                              "jac": lambda w: np.ones(n)}, options={"maxiter": 500, "ftol": 1e-12})
    return float(np.sqrt(r.fun)), r.x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    ART.mkdir(parents=True, exist_ok=True)
    X, y, well, fold, feats = load_data()
    base = np.load(ART / "arms_base.npz", allow_pickle=True)
    t_all = base["truth"].astype(np.float64)
    arms_all = {k: base[k].astype(np.float64) for k in ARMS}
    _, well_codes = np.unique(well, return_inverse=True)

    n = len(y)
    U = np.arange(0, n, args.stride)
    print(f"[probe] stride={args.stride} rows={len(U):,} device={pick_device()}", flush=True)

    t0 = time.time()
    Xu = np.ascontiguousarray(X[U])                      # (|U|, 411) float32 ~1.0GB
    print(f"[load] X[{len(U):,} x {Xu.shape[1]}] {Xu.nbytes/1e9:.2f} GB  {time.time()-t0:.0f}s", flush=True)
    yu, foldu, codesu, tu = y[U], fold[U], well_codes[U], t_all[U]
    armsu = {k: v[U] for k, v in arms_all.items()}
    nw = int(well_codes.max()) + 1

    trm, vam = foldu != args.fold, foldu == args.fold
    print(f"[split] fold{args.fold}: train={trm.sum():,} val={vam.sum():,}", flush=True)

    # 参照 = 既存4アームだけの blend proxy(fold0 in-sample)
    A4 = np.vstack([armsu[k][vam] for k in ARMS])
    ref, w4 = convex_rmse(A4, tu[vam])
    print(f"[ref] 4arm blend proxy(fold{args.fold}, in-sample) = {ref:.4f} "
          f"w={dict(zip(ARMS, np.round(w4,3)))}", flush=True)

    cs = colsets(feats)
    if args.only:
        keep = set(args.only.split(","))
        cs = {k: v for k, v in cs.items() if k in keep}

    outp = ART / f"sweep_tabm_probe_f{args.fold}.json"
    res = json.loads(outp.read_text()) if outp.exists() else {}
    res["_meta"] = {"stride": args.stride, "fold": args.fold, "epochs": args.epochs,
                    "k": args.k, "width": args.width, "seed": args.seed,
                    "ref_blend_proxy": ref, "rows": int(len(U))}

    for name, cols in cs.items():
        if name in res:
            print(f"[skip] {name}", flush=True)
            continue
        t1 = time.time()
        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                 subsample=200_000, random_state=args.seed)
        Ztr = qt.fit_transform(Xu[trm][:, cols].astype(np.float64)).astype(np.float32)
        Zva = qt.transform(Xu[vam][:, cols].astype(np.float64)).astype(np.float32)

        pred, info = fit_predict(Ztr, yu[trm], Zva, k=args.k, width=args.width,
                                 epochs=args.epochs, batch=args.batch, seed=args.seed)
        del Ztr, Zva

        sa = float(np.sqrt(np.mean((pred - tu[vam]) ** 2)))
        rho = {k: rho_level(pred, armsu[k][vam], tu[vam], codesu[vam], nw) for k in ARMS}
        prox, w5 = convex_rmse(np.vstack([A4, pred]), tu[vam])

        res[name] = {"n_cols": len(cols), "standalone_fold": sa, "rho_level": rho,
                     "blend_proxy": prox, "blend_proxy_delta": prox - ref,
                     "weight_new": float(w5[-1]), "secs": time.time() - t1,
                     "epochs_run": info["epochs_run"], "final_train_loss": info["hist"][-1]}
        outp.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        np.save(ART / f"tabmprobe_{name}_f{args.fold}.npy", pred.astype(np.float32))
        print(f"[{name:12s}] p={len(cols):3d}  standalone={sa:7.4f}  ρ(modelb)={rho['modelb']:+.3f}  "
              f"proxy={prox:.4f} (Δ{prox-ref:+.4f})  w_new={w5[-1]:.3f}  {time.time()-t1:.0f}s", flush=True)

    print(f"\n[ok] {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
