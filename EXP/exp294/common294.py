#!/usr/bin/env python3
"""exp294 共通部 — アーム読み込み / メタ特徴の仕様 / nested crossfit ドライバ / level-swing 分解.

★方針(README §3): 線形層(L3)は [exp287/blend.py](../exp287/blend.py) の
`solve_weights` / `fit_cubic` / `basis` / `winsorize` を **import して使う**(fork しない)。
本ファイルが足すのは「outer fold ごとにアーム行列が変わる」nested 版のドライバだけ。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parent
REPO = E.parents[1]
ART = E / "artifacts"
E292 = REPO / "EXP" / "exp292"
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
from blend import basis, fit_cubic, solve_weights, winsorize  # noqa: E402

ARM_NAMES = ["modelb", "warp", "hmm", "sdf", "tabm"]
EXPECT_FLAT = 15.9099
EXPECT_STANDALONE = {"modelb": 6.6913, "warp": 11.0542, "hmm": 11.0444,
                     "sdf": 7.5081, "tabm": 6.7058}
EXPECT_BASE = 6.3134

N_FOLD = 5
N_INNER = 4
CHUNK = 262_144

# ---- メタ特徴の仕様(README §4)。B/C は X421 の列名、A/A'/D は導出
B_COLS = ["md_since", "known_len", "eval_len", "dz", "dxy", "frac", "slp_all", "slp_200",
          "slp_50", "slp_z", "gr", "gr_m21", "gr_na_frac", "ktvt_range", "tw_range", "last_tvt"]
C_COLS = ["upf_entropy", "upf_top_prob", "upf_top2_gap_ft", "upf_neartie_10_25",
          "upf_mode_std", "pf_ancc_std", "pf_z_std", "src_stack_quad_std"]


# ------------------------------------------------------------------ データ


def load_arms():
    """exp292 §17 の5アーム + truth/fold/wells(exp293/blend_m2.py と同一の出所)."""
    base = np.load(E292 / "artifacts" / "arms_base.npz", allow_pickle=True)
    t = base["truth"].astype(np.float64)
    fold = base["folds"].astype(np.int8)
    wells = base["wells"].astype(str)
    arms = {
        "modelb": np.load(REPO / "EXP/exp289/artifacts/modelb/upf10_s42/oof.npy").astype(np.float64),
        "warp": base["warp"].astype(np.float64),
        "hmm": base["hmm"].astype(np.float64),
        "sdf": base["sdf"].astype(np.float64),
        "tabm": 0.5 * (np.load(E292 / "artifacts" / "oof_tabm421_s42.npy").astype(np.float64)
                       + np.load(E292 / "artifacts" / "oof_tabm421_s43.npy").astype(np.float64)),
    }
    _, code = np.unique(wells, return_inverse=True)
    return arms, t, fold, wells, code.astype(np.int32)


def rmse(a, t):
    return float(np.sqrt(np.mean((np.asarray(a, np.float64) - t) ** 2)))


def load_x421():
    meta = json.loads((E292 / "artifacts" / "meta421.json").read_text())
    X = np.memmap(E292 / "artifacts" / "X421.f32.memmap", dtype=np.float32, mode="r",
                  shape=(meta["nrow"], meta["ncol"]))
    return X, meta["feats"]


def load_meta():
    m = json.loads((ART / "meta64.json").read_text())
    M = np.memmap(ART / "M64.f32.memmap", dtype=np.float32, mode="r",
                  shape=(m["nrow"], m["ncol"]))
    return M, m["cols"], m["groups"]


def col_subset(cols, groups, upto: str):
    """x0=A / x1=A+A' / x2=A+A'+B / x3=全部 の列 index."""
    order = {"x0": ["A"], "x1": ["A", "Ap"], "x2": ["A", "Ap", "B"],
             "x3": ["A", "Ap", "B", "C", "D"]}[upto]
    keep = set()
    for g in order:
        keep.update(groups[g])
    return sorted(idx for idx, c in enumerate(cols) if c in keep)


# ------------------------------------------------------------------ level / swing


def level_swing(pred, t, code, nw):
    """残差を井別平均(level)と残り(swing)に分ける。MSE は pooled で加算的."""
    res = np.asarray(pred, np.float64) - t
    cnt = np.bincount(code, minlength=nw).astype(np.float64)
    lev = np.bincount(code, weights=res, minlength=nw) / np.maximum(cnt, 1)
    lev_row = lev[code]
    return {"level_mse": float(np.mean(lev_row ** 2)),
            "swing_mse": float(np.mean((res - lev_row) ** 2)),
            "rmse": float(np.sqrt(np.mean(res ** 2)))}


def rho_level(a, b, t, code, nw):
    cnt = np.bincount(code, minlength=nw).astype(np.float64)
    la = np.bincount(code, weights=np.asarray(a, np.float64) - t, minlength=nw) / cnt
    lb = np.bincount(code, weights=np.asarray(b, np.float64) - t, minlength=nw) / cnt
    return float(np.corrcoef(la, lb)[0, 1])


def well_bootstrap(pred, ref, t, code, n_boot=2000, seed=0):
    nw = int(code.max()) + 1
    sp = np.bincount(code, weights=(pred - t) ** 2, minlength=nw)
    sr = np.bincount(code, weights=(ref - t) ** 2, minlength=nw)
    cnt = np.bincount(code, minlength=nw).astype(np.float64)
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.integers(0, nw, nw)
        n = cnt[s].sum()
        d[b] = np.sqrt(sp[s].sum() / n) - np.sqrt(sr[s].sum() / n)
    return {"delta_p05": float(np.percentile(d, 5)), "delta_p50": float(np.percentile(d, 50)),
            "delta_p95": float(np.percentile(d, 95)), "p_improve": float((d < 0).mean())}


# ------------------------------------------------------------------ L3(nested 版)


def run_blend_nested(arm_cols, stack_by_fold, t, fold):
    """outer fold ごとにスタッカ列が入れ替わる版の held-fold crossfit ブレンド.

    arm_cols       : list[np.ndarray]  固定アーム(全 fold 共通)
    stack_by_fold  : list[np.ndarray] | None
        stack_by_fold[k] は **outer fold k を held にしたときに使う長さ n の列**。
        - 行 i が fold≠k  → 内側 crossfit 予測(その行を学習に使っていないモデル)
        - 行 i が fold==k → folds≠k 全体で学習したモデルの予測
        None なら固定アームだけでブレンド(= exp287 run_blend と同一)。
    """
    n = len(t)
    pred = np.empty(n, np.float64)
    ws, cs, folds = [], [], []
    base_stack = np.vstack(arm_cols).astype(np.float64)
    for k in range(N_FOLD):
        A = base_stack if stack_by_fold is None else \
            np.vstack([base_stack, stack_by_fold[k][None, :].astype(np.float64)])
        A = winsorize(A)
        v, tr = fold == k, fold != k
        w = solve_weights(A[:, tr], t[tr], True)
        c = fit_cubic(w @ A[:, tr], t[tr])
        pred[v] = basis(w @ A[:, v]) @ c
        ws.append(w.tolist())
        cs.append(c.tolist())
        folds.append(float(np.sqrt(np.mean((pred[v] - t[v]) ** 2))))
    return {"cv": float(np.sqrt(np.mean((pred - t) ** 2))), "fold_rmse": folds,
            "held_weights": ws, "held_cubic": cs,
            "mean_weights": np.mean(ws, axis=0).tolist()}, pred


# ------------------------------------------------------------------ nested crossfit ドライバ


def inner_groups(fold, code, k, mode="geo"):
    """outer fold k の学習側(folds≠k)を内側分割する。戻り値 = (group 配列, group ラベル列).

    mode="wellmod": 井 index の決定的剰余 4分割(初版。★内側が地理ランダム split になる)
    mode="geo"    : ★残り4つの **geo fold そのもの** を内側 fold にする。
      初版(wellmod)は外側の geo_kmeans と分割構造が違うため、内側 validation が
      「地理的に近い井に囲まれた易しい行」になり、重み fit 用の列が held fold での
      実力より良く見える(実測 §13-4: N の train-fit RMSE が C より 0.06〜0.23 も良い)。
      → 線形層がスタッカを過大評価する。内側は外側と同じ地理構造にする。
    """
    if mode == "geo":
        return fold.astype(np.int64), [j for j in range(N_FOLD) if j != k]
    return ((code + k) % N_INNER).astype(np.int64), list(range(N_INNER))


def nested_stack(fit_predict, fold, code, n, tag="", verbose=True, inner="geo"):
    """strict nested crossfit(README §3-1 の N)。25 fit で stack_by_fold を作る.

    fit_predict(train_mask, pred_mask, seed_tag) -> np.ndarray(pred_mask の行数分)
    戻り値: (stack_by_fold(list 長 N_FOLD), n_fit)
    """
    out = []
    nfit = 0
    for k in range(N_FOLD):
        col = np.empty(n, np.float64)
        outer_tr = fold != k
        held = fold == k
        col[held] = fit_predict(outer_tr, held, f"{tag}k{k}_outer")
        nfit += 1
        grp, labels = inner_groups(fold, code, k, inner)
        for j in labels:
            tr = outer_tr & (grp != j)
            va = outer_tr & (grp == j)
            col[va] = fit_predict(tr, va, f"{tag}k{k}_in{j}")
            nfit += 1
        out.append(col)
        if verbose:
            print(f"    [nested-{inner}] outer fold {k} done ({nfit} fits)", flush=True)
    return out, nfit


def cheap_stack(fit_predict, fold, n, tag="", verbose=True):
    """素朴な 5fold crossfit(README §3-1 の C)。5 fit."""
    col = np.empty(n, np.float64)
    for k in range(N_FOLD):
        col[fold == k] = fit_predict(fold != k, fold == k, f"{tag}k{k}")
        if verbose:
            print(f"    [cheap] fold {k} done", flush=True)
    return col
