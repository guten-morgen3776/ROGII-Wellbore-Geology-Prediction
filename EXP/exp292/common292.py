#!/usr/bin/env python3
"""exp292 共通部 — データ読み込み / 列集合 / 前処理 / Ridge(Gram 法) / ρ_level.

★実測で判明した簡略化(2026-08-01, STEP0 後):
  411列の memmap には **非有限値が1つも無い**(dump ログ `non-finite->NaN=0` を独立に再検算)。
  → 設計 §4-2 の「NaN 中央値補完 + isnan インジケータ列」は **不要**。実装しない。
  定数列が1本あるが QuantileTransformer は定数を返し、Ridge の α がそれを吸収するので放置する。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import QuantileTransformer

E = Path(__file__).resolve().parent
REPO = E.parents[1]
A280 = REPO / "EXP" / "exp280" / "artifacts"
CANON = REPO / "yiyu_" / "ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729" / "frozen_oof" / "canonical_compact.npz"

CHUNK = 262_144
QT_FIT_ROWS = 200_000


# ------------------------------------------------------------------ データ


def load_data():
    meta = json.loads((A280 / "meta.json").read_text())
    n, k = meta["nrow"], meta["ncol"]
    X = np.memmap(A280 / "X.f32.memmap", dtype=np.float32, mode="r", shape=(n, k))
    y = np.load(A280 / "y.npy").astype(np.float64)
    well = np.load(A280 / "well.npy").astype(str)
    fold = np.load(A280 / "fold.npy").astype(np.int8)
    return X, y, well, fold, meta["feats"]


def load_data421():
    """★本番の土台(2026-08-02 ユーザ指示)= geo_v5na 411 + exp289 UPF10 = **421列**.

    [dump_features421.py](dump_features421.py) の出力を読む。先頭411列は exp280 の
    ダンプと順序込みで一致することをダンプ時にゲート済み。
    """
    meta = json.loads((E / "artifacts" / "meta421.json").read_text())
    n, k = meta["nrow"], meta["ncol"]
    X = np.memmap(E / "artifacts" / "X421.f32.memmap", dtype=np.float32, mode="r", shape=(n, k))
    y = np.load(E / "artifacts" / "y421.npy").astype(np.float64)
    well = np.load(E / "artifacts" / "well421.npy").astype(str)
    fold = np.load(E / "artifacts" / "fold421.npy").astype(np.int8)
    return X, y, well, fold, meta["feats"]


def colsets(feats: list[str]) -> dict[str, list[int]]:
    """軸A(exp282 入れ子・LGBM 由来)と 軸B(ランダム・モデル非依存)の列 index を返す."""
    idx = {c: i for i, c in enumerate(feats)}
    g = json.loads((REPO / "EXP" / "exp282" / "groups.json").read_text())["groups"]
    drop = {name: [idx[c] for c in g[name]["cols"] if c in idx] for name in g}

    allc = list(range(len(feats)))
    def minus(*names):
        d = set().union(*(drop[n] for n in names))
        return [i for i in allc if i not in d]

    out = {}
    # ---- 軸A: 入れ子(LGBM の gain / 冗長解析に由来する。exp288 の罠に注意)
    out["A_411"] = allc
    out["A_397"] = minus("dup")                                  # 罰則分割効果のみ
    out["A_375"] = minus("dup", "spread", "membpath")            # exp282 cell28(CV 最良)
    out["A_272"] = minus("dup", "spread", "membpath", "warporig", "smallclus", "unused")

    # ---- 軸B: ランダム部分集合(モデル非依存に「次元数の効果」を測る本命)
    for size in (100, 200, 300, 411):
        for d in range(3):
            rng = np.random.default_rng(1000 * size + d)
            out[f"B_{size}_d{d}"] = sorted(rng.choice(len(feats), size=size, replace=False).tolist())
    return out


# ------------------------------------------------------------------ ρ_level


def well_level(res: np.ndarray, well_codes: np.ndarray, nw: int) -> np.ndarray:
    """井ごとの平均残差(level offset)."""
    s = np.bincount(well_codes, weights=res, minlength=nw)
    c = np.bincount(well_codes, minlength=nw).astype(np.float64)
    return s / np.maximum(c, 1)


def rho_level(pred_a, pred_b, truth, well_codes, nw) -> float:
    la = well_level(pred_a - truth, well_codes, nw)
    lb = well_level(pred_b - truth, well_codes, nw)
    return float(np.corrcoef(la, lb)[0, 1])


# ------------------------------------------------------------------ Ridge(Gram 法)


def _iter_blocks(X, mask, cols, n):
    """★連続スライスで読む。`X[row_idx][:, cols]` は 411列すべてを materialize して
    1 チャンク 430MB の中間物を作る(実測: 物理 RAM 17GB では致命的)。
    `X[s:e, cols]` なら必要列だけを materialize する(実測 4x 速い)。"""
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        m = mask[s:e]
        if not m.any():
            continue
        yield s, e, m, np.asarray(X[s:e, cols], np.float64)[m]


def _qt_fit(X, mask, cols, n, seed=0):
    """★連続ブロックを散らしてサンプルする(ランダム行 gather は 200k で 2.2s かかる)."""
    idx = np.flatnonzero(mask)
    if len(idx) > QT_FIT_ROWS:
        nblk, blk = 40, QT_FIT_ROWS // 40
        starts = np.linspace(0, len(idx) - blk, nblk).astype(int)
        idx = np.concatenate([idx[s:s + blk] for s in starts])
    sub = np.empty((len(idx), len(cols)), np.float64)
    o = 0
    for s in range(0, n, CHUNK):
        sel = idx[(idx >= s) & (idx < min(s + CHUNK, n))]
        if not len(sel):
            continue
        sub[o:o + len(sel)] = np.asarray(X[s:min(s + CHUNK, n), cols], np.float64)[sel - s]
        o += len(sel)
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                             subsample=QT_FIT_ROWS, random_state=seed, copy=True)
    qt.fit(sub[:o])
    return qt


def _accumulate(X, y, mask, cols, qt, grp_full, ngrp, n):
    """[Z,1]'[Z,1] と [Z,1]'y と y'y をグループ別に貯める(Z = QT 変換済み)."""
    p = len(cols)
    G = np.zeros((ngrp, p + 1, p + 1))
    b = np.zeros((ngrp, p + 1))
    yy = np.zeros(ngrp)
    cnt = np.zeros(ngrp)
    for s, e, m, raw in _iter_blocks(X, mask, cols, n):
        Z = np.hstack([qt.transform(raw), np.ones((len(raw), 1))])
        yv = y[s:e][m]
        gg = grp_full[s:e][m]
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


def _solve_all_alphas(Gm, bv, alphas):
    """(G + a*diag(P)) w = b を各 α について解く(切片は罰則しない).

    Gm は (p+1)x(p+1) と小さいので愚直に解いて十分速い(411列でも 10 α で数十 ms)。
    """
    P = np.ones(Gm.shape[0])
    P[-1] = 0.0                                  # 切片は無罰則
    eye = 1e-9 * np.eye(Gm.shape[0])
    return {a: np.linalg.solve(Gm + a * np.diag(P) + eye, bv) for a in alphas}


def ridge_oof(X, y, fold, cols, alphas=None, n_inner=5, well_codes=None, seed=0,
              universe=None, verbose=False):
    """outer geo 5fold の honest OOF を返す。α は outer train 内の井単位 GroupKFold で選ぶ.

    ★α 選択の安定化(2026-08-01 実測を受けて):
      内側分割の乱数系列を変えただけで standalone が 0.064 動いた(7.0995 -> 7.0353)。
      原因は ①α グリッドが 10点(4.6x 刻み)と粗い ②内側分割が seed 依存。
      → グリッドを 22点(2.2x 刻み)に細かくし、内側分割を **井 index の決定的剰余**にする
        (seed を変えても動かない = 構成間の比較にノイズを持ち込まない)。
    """
    if alphas is None:
        # ★2026-08-02: 上限 1e5 が fold によって張り付いていた(A_411 で 5fold 中 2fold)。
        #   全行 x 421列だと最適 α は n に比例して上がるので上限を 1e9 まで伸ばす。
        #   選ばれた α が端点に来ていないかは呼び出し側で必ず検査する。
        alphas = np.logspace(-2, 9, 34)
    n = len(y)
    oof = np.empty(n, np.float64)
    chosen = []
    # ★決定的な内側分割(井 index の剰余)。全 outer fold・全構成で同一。
    grp_full = (well_codes % n_inner).astype(np.int64)
    uni = np.ones(n, bool) if universe is None else universe
    for k in range(5):
        trm = (fold != k) & uni
        vam = (fold == k) & uni

        qt = _qt_fit(X, trm, cols, n, seed=seed)
        G, b, yy, cnt = _accumulate(X, y, trm, cols, qt, grp_full, n_inner, n)
        Gall, ball = G.sum(0), b.sum(0)

        # 内側 CV の MSE を Gram だけで評価(2 パス目 不要)
        score = {a: 0.0 for a in alphas}
        for i in range(n_inner):
            Gi, bi = Gall - G[i], ball - b[i]
            for a, w in _solve_all_alphas(Gi, bi, alphas).items():
                mse = (yy[i] - 2 * (w @ b[i]) + w @ G[i] @ w) / max(cnt[i], 1)
                score[a] += mse / n_inner
        best = min(score, key=score.get)
        chosen.append(float(best))

        w = _solve_all_alphas(Gall, ball, [best])[best]
        for s, e, m, raw in _iter_blocks(X, vam, cols, n):
            oof[np.flatnonzero(vam[s:e]) + s] = qt.transform(raw) @ w[:-1] + w[-1]
        if verbose:
            print(f"    fold{k} α={best:.3g} "
                  f"rmse={np.sqrt(np.mean((oof[vam]-y[vam])**2)):.4f}", flush=True)
    return oof, chosen
