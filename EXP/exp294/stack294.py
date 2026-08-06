#!/usr/bin/env python3
"""exp294 STEP2-4 — L2 スタッカ(README §5-§6-1)を N(nested)/ C(cheap)の両方で作る.

モデル族:
  R  Ridge(標準化+切片、α は井 index の決定的剰余 4分割で選択)   目的変数 y
  G  LGBM                                                        目的変数 y
  Gr LGBM 残差(★fit 内で凸ブレンド+奇3次を train 行だけで fit し、その残差を学習)
  L  softmax MoE(5アームの argmin ラベル、学習行 stride4)→ Σ p_i·a_i

★Gr / L の内部ブレンドは **fit_predict に渡された train_mask だけ**で fit する。
  外の base ブレンド(held fold の真値で fit された重み)を使うと、スタッカの学習側に
  held fold の真値が漏れる。

使い方: python3 stack294.py [--only ID,ID] [--seeds 42,43,44]
出力: artifacts/stack_{id}_{C|N}_s{seed}.npy(float32) / artifacts/stack294_cols.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parent
sys.path.insert(0, str(E))
from common294 import (ARM_NAMES, ART, N_FOLD, basis, cheap_stack, col_subset,  # noqa: E402
                       fit_cubic, level_swing, load_arms, load_meta, nested_stack,
                       rho_level, rmse, solve_weights, winsorize)

CONFIGS = [  # (id, family, 入力段)
    ("R_x0", "R", "x0"), ("R_x1", "R", "x1"), ("R_x3", "R", "x3"),
    ("G_x0", "G", "x0"), ("G_x2", "G", "x2"), ("G_x3", "G", "x3"),
    ("Gr_x0", "Gr", "x0"), ("Gr_x3", "Gr", "x3"),
    ("L_x3", "L", "x3"),
]
ALPHAS = np.logspace(-3, 8, 34)
LGB_PARAMS = dict(n_estimators=1500, learning_rate=0.05, num_leaves=63, max_depth=6,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, max_bin=127,
                  min_child_samples=200, n_jobs=8, verbose=-1)
ES_ROUNDS = 30
STRIDE_L = 4


# ------------------------------------------------------------------ Ridge


def _gram(X, mask, y, mu, sd, grp, ngrp, chunk=524_288):
    p = X.shape[1]
    G = np.zeros((ngrp, p + 1, p + 1))
    b = np.zeros((ngrp, p + 1))
    yy = np.zeros(ngrp)
    cnt = np.zeros(ngrp)
    n = len(y)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        m = mask[s:e]
        if not m.any():
            continue
        Z = np.asarray(X[s:e], np.float64)[m]
        Z = (Z - mu) / sd
        Z = np.hstack([Z, np.ones((len(Z), 1))])
        yv, gg = y[s:e][m], grp[s:e][m]
        for gi in range(ngrp):
            mm = gg == gi
            if not mm.any():
                continue
            Zi, yi = Z[mm], yv[mm]
            G[gi] += Zi.T @ Zi
            b[gi] += Zi.T @ yi
            yy[gi] += float(yi @ yi)
            cnt[gi] += int(mm.sum())
    return G, b, yy, cnt


def _moments(X, mask, chunk=524_288):
    n = X.shape[0]
    s1 = np.zeros(X.shape[1])
    s2 = np.zeros(X.shape[1])
    c = 0
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        m = mask[s:e]
        if not m.any():
            continue
        Z = np.asarray(X[s:e], np.float64)[m]
        s1 += Z.sum(0)
        s2 += (Z * Z).sum(0)
        c += len(Z)
    mu = s1 / c
    sd = np.sqrt(np.maximum(s2 / c - mu ** 2, 1e-12))
    return mu, np.maximum(sd, 1e-8)


def _solve(Gm, bv, alphas):
    P = np.ones(Gm.shape[0])
    P[-1] = 0.0
    eye = 1e-9 * np.eye(Gm.shape[0])
    return {a: np.linalg.solve(Gm + a * np.diag(P) + eye, bv) for a in alphas}


def make_ridge(X, y, code, log):
    def fit_predict(tr, pr, tag):
        mu, sd = _moments(X, tr)
        grp = (code % 4).astype(np.int8)
        G, b, yy, cnt = _gram(X, tr, y, mu, sd, grp, 4)
        Gall, ball = G.sum(0), b.sum(0)
        score = {a: 0.0 for a in ALPHAS}
        for i in range(4):
            Gi, bi = Gall - G[i], ball - b[i]
            for a, w in _solve(Gi, bi, ALPHAS).items():
                score[a] += (yy[i] - 2 * (w @ b[i]) + w @ G[i] @ w) / max(cnt[i], 1) / 4
        best = min(score, key=score.get)
        log.setdefault("alpha", []).append(float(best))
        w = _solve(Gall, ball, [best])[best]
        Z = np.asarray(X[pr], np.float64)
        return ((Z - mu) / sd) @ w[:-1] + w[-1]
    return fit_predict


# ------------------------------------------------------------------ LGBM


def make_lgbm(X, y, code, seed, residual: bool, A, log):
    import lightgbm as lgb

    def fit_predict(tr, pr, tag):
        es = (code % 10) == 0
        Xtr = X[tr]
        ytr = y[tr]
        base_pr = None
        if residual:
            Aw = winsorize(A)
            w = solve_weights(Aw[:, tr], y[tr], True)
            c = fit_cubic(w @ Aw[:, tr], y[tr])
            ytr = ytr - basis(w @ Aw[:, tr]) @ c
            base_pr = basis(w @ Aw[:, pr]) @ c
            log.setdefault("resid_w", []).append(np.round(w, 4).tolist())
        e = es[tr]
        m = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
        m.fit(Xtr[~e], ytr[~e], eval_X=Xtr[e], eval_y=ytr[e], eval_metric="l2",
              callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False)])
        log.setdefault("best_iter", []).append(int(m.best_iteration_ or LGB_PARAMS["n_estimators"]))
        del Xtr
        out = m.predict(X[pr], num_iteration=m.best_iteration_)
        return out + base_pr if residual else out
    return fit_predict


def make_moe(X, y, code, seed, A, log):
    import lightgbm as lgb
    lab_full = np.argmin(np.abs(A - y[None, :]), axis=0).astype(np.int8)

    def fit_predict(tr, pr, tag):
        sel = np.zeros(len(y), bool)
        idx = np.flatnonzero(tr)[::STRIDE_L]
        sel[idx] = True
        es = ((code % 10) == 0) & sel
        fit_m = sel & ~es
        Xf = X[fit_m]
        Xe = X[es]
        m = lgb.LGBMClassifier(objective="multiclass", num_class=5, random_state=seed,
                               **{k: v for k, v in LGB_PARAMS.items()})
        m.fit(Xf, lab_full[fit_m], eval_X=Xe, eval_y=lab_full[es], eval_metric="multi_logloss",
              callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False)])
        log.setdefault("best_iter", []).append(int(m.best_iteration_ or LGB_PARAMS["n_estimators"]))
        del Xf, Xe
        P = m.predict_proba(X[pr], num_iteration=m.best_iteration_)
        log.setdefault("mean_prob", []).append(np.round(P.mean(0), 4).tolist())
        return np.einsum("ij,ji->i", P, A[:, pr])
    return fit_predict


# ------------------------------------------------------------------ main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--modes", default="C,N")
    ap.add_argument("--inner", default="wellmod", help="N モードの内側分割: wellmod | geo")
    a = ap.parse_args()
    want = set(a.only.split(",")) if a.only else None
    seeds = [int(s) for s in a.seeds.split(",")]
    modes = a.modes.split(",")

    arms, t, fold, wells, code = load_arms()
    nw = int(code.max()) + 1
    n = len(t)
    M, cols, groups = load_meta()
    Mall = np.asarray(M)                      # 0.9GiB を一度だけ RAM に載せる
    A = np.vstack([arms[k] for k in ARM_NAMES]).astype(np.float64)
    base = np.load(ART / "oof_base_v5.npy")
    out_path = ART / "stack294_cols.json"
    summary = json.loads(out_path.read_text()) if out_path.exists() else {}

    for cid, fam, xk in CONFIGS:
        if want and cid not in want:
            continue
        sub = col_subset(cols, groups, xk)
        X = np.ascontiguousarray(Mall[:, sub])
        use_seeds = seeds if fam in ("G", "Gr", "L") else [0]
        for seed in use_seeds:
            for mode in modes:
                mtag = mode if not (mode == "N" and a.inner == "geo") else "N2"
                key = f"{cid}|{mtag}|s{seed}"
                fn = ART / f"stack_{cid}_{mtag}_s{seed}.npy"
                if fn.exists() and key in summary:
                    print(f"[skip] {key}", flush=True)
                    continue
                log = {}
                if fam == "R":
                    fp = make_ridge(X, t, code, log)
                elif fam in ("G", "Gr"):
                    fp = make_lgbm(X, t, code, seed, fam == "Gr", A, log)
                else:
                    fp = make_moe(X, t, code, seed, A, log)
                t0 = time.time()
                print(f"[{key}] p={len(sub)} 開始", flush=True)
                if mode == "C":
                    col = cheap_stack(fp, fold, n, tag=key)
                    np.save(fn, col.astype(np.float32))
                    r = {"standalone": rmse(col, t),
                         "rho_level_vs_base": rho_level(col, base, t, code, nw),
                         **level_swing(col, t, code, nw)}
                else:
                    sbf, nfit = nested_stack(fp, fold, code, n, tag=key, inner=a.inner)
                    np.save(fn, np.vstack(sbf).astype(np.float32))
                    held = np.empty(n)
                    for k in range(N_FOLD):
                        held[fold == k] = sbf[k][fold == k]
                    r = {"standalone": rmse(held, t), "n_fit": nfit,
                         "rho_level_vs_base": rho_level(held, base, t, code, nw),
                         **level_swing(held, t, code, nw)}
                r["sec"] = round(time.time() - t0, 1)
                r["log"] = {k: (v if len(v) <= 25 else v[:25]) for k, v in log.items()}
                summary[key] = r
                out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
                print(f"[{key}] standalone={r['standalone']:.4f} "
                      f"ρ_level(vs base)={r['rho_level_vs_base']:.3f} "
                      f"level={r['level_mse']:.3f}/swing={r['swing_mse']:.3f} "
                      f"({r['sec']}s)", flush=True)
    print(f"\n[ok] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
