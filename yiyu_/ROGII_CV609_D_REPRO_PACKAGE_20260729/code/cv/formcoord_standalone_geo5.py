#!/usr/bin/env python3
"""Strict geo5 OOF standalone stratigraphic FormCoord arm.

The deployable variants use only outer-train formation surfaces/Geology and,
for the held well, typewell TVT/GR plus horizontal trajectory and visible TVT
prefix.  Hidden TVT and held-well formation/Geology are scoring-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd
from numba import njit
from scipy.spatial import cKDTree
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "rogii-wellbore-geology-prediction" / "train"
FOLD_CSV = ROOT / "OOF" / "geo_kmeans_5fold.csv"
OUT_DEFAULT = ROOT / "OOF" / "formcoord_standalone_geo5_20260726_v1"
FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
STATE_NAMES = ["PRE"] + FORMATIONS + ["POST"]
SEED = 20260726


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def first_missing(x: np.ndarray) -> int:
    idx = np.flatnonzero(~np.isfinite(x))
    if not len(idx):
        raise ValueError("well has no hidden TVT_input tail")
    return int(idx[0])


def geology_states(tw: pd.DataFrame) -> np.ndarray:
    raw = tw.get("Geology", pd.Series(index=tw.index, dtype=object)).astype("string")
    y = np.full(len(tw), -1, np.int8)
    for k, name in enumerate(FORMATIONS, start=1):
        y[raw.eq(name).fillna(False).to_numpy()] = k
    valid = np.flatnonzero(y >= 1)
    if not len(valid):
        return np.zeros(len(tw), np.int8)
    y[: valid[0]] = 0
    y[valid[-1] + 1 :] = 7
    # Interior annotation holes inherit the nearest preceding interval.
    for i in range(valid[0] + 1, valid[-1] + 1):
        if y[i] < 0:
            y[i] = y[i - 1]
    return y


def marker_truth(tw: pd.DataFrame) -> np.ndarray:
    y = geology_states(tw)
    tvt = tw["TVT"].to_numpy(float)
    out = np.full(6, np.nan)
    for k in range(1, 7):
        idx = np.flatnonzero(y == k)
        if len(idx):
            out[k - 1] = tvt[idx[0]]
    return out


def typewell_features(tw: pd.DataFrame, ps_x: float, ps_y: float) -> np.ndarray:
    tw = tw.sort_values("TVT").reset_index(drop=True)
    tvt = tw["TVT"].to_numpy(float)
    gr = pd.Series(tw["GR"].to_numpy(float)).interpolate(limit_direction="both")
    g = gr.to_numpy(float)
    span = max(float(tvt[-1] - tvt[0]), 1.0)
    cols = [
        tvt,
        tvt - tvt[0],
        tvt[-1] - tvt,
        (tvt - tvt[0]) / span,
        g,
        np.full(len(tvt), ps_x),
        np.full(len(tvt), ps_y),
        np.full(len(tvt), span),
        np.full(len(tvt), np.nanmean(g)),
        np.full(len(tvt), np.nanstd(g)),
    ]
    for w in (5, 11, 21, 51, 101):
        r = gr.rolling(w, center=True, min_periods=1)
        cols.extend([r.mean().to_numpy(), r.std().fillna(0).to_numpy()])
    for lag in (1, 5, 15, 30):
        cols.append(gr.diff(lag).fillna(0).to_numpy())
        cols.append((gr.shift(-lag) - gr.shift(lag)).fillna(0).to_numpy())
    return np.column_stack(cols).astype(np.float32)


@njit(cache=True)
def viterbi_ordered(prob: np.ndarray, advance_penalty: float = 0.35) -> np.ndarray:
    """Monotone stay/advance decoding while allowing missing edge formations."""
    n, s = prob.shape
    emit = np.log(np.maximum(np.minimum(prob, 1.0), 1e-8))
    dp = np.full((n, s), -np.inf, np.float64)
    back = np.zeros((n, s), np.int8)
    for j in range(s):
        dp[0, j] = emit[0, j] - 0.8 * j
    for i in range(1, n):
        for j in range(s):
            stay = dp[i - 1, j]
            adv = -np.inf if j == 0 else dp[i - 1, j - 1] - advance_penalty
            if adv > stay:
                dp[i, j] = emit[i, j] + adv
                back[i, j] = 1
            else:
                dp[i, j] = emit[i, j] + stay
    state = 0
    best = -np.inf
    for j in range(s):
        score = dp[n - 1, j] - 0.25 * (s - 1 - j)
        if score > best:
            best = score
            state = j
    path = np.empty(n, np.int8)
    for i in range(n - 1, -1, -1):
        path[i] = state
        if i and back[i, state]:
            state -= 1
    return path


def decode_markers(tw: pd.DataFrame, prob: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    tvt = tw["TVT"].to_numpy(float)
    state = viterbi_ordered(prob)
    tau = np.full(6, np.nan)
    for k in range(1, 7):
        idx = np.flatnonzero(state == k)
        if len(idx):
            tau[k - 1] = tvt[idx[0]]
    miss = ~np.isfinite(tau)
    tau[miss] = fallback[miss]
    # Projection onto the ordered cone with a conservative 5 ft minimum gap.
    tau = np.clip(tau, tvt[0] - 250.0, tvt[-1] + 250.0)
    for k in range(1, 6):
        tau[k] = max(tau[k], tau[k - 1] + 5.0)
    return tau


class FormationPlaneKNN:
    def __init__(self, well_ids: list[str], k: int = 10):
        rows = []
        for wid in well_ids:
            p = DATA / f"{wid}__horizontal_well.csv"
            df = pd.read_csv(p, usecols=["X", "Y"] + FORMATIONS).dropna()
            if df.empty:
                continue
            rows.append(
                [wid, float(df.X.median()), float(df.Y.median())]
                + [float(df[c].median()) for c in FORMATIONS]
            )
        self.wids = np.asarray([r[0] for r in rows])
        self.xy = np.asarray([r[1:3] for r in rows], float)
        self.f = np.asarray([r[3:] for r in rows], float)
        self.scale = np.where(self.xy.std(0) < 1e-3, 1.0, self.xy.std(0))
        self.tree = cKDTree(self.xy / self.scale)
        self.k = k

    def predict(self, qxy: np.ndarray) -> np.ndarray:
        qxy = np.atleast_2d(qxy).astype(float)
        nf = min(self.k + 5, len(self.xy))
        dist, idx = self.tree.query(qxy / self.scale, k=nf, workers=-1)
        dist, idx = np.atleast_2d(dist), np.atleast_2d(idx)
        order = np.argpartition(dist, min(self.k - 1, nf - 1), axis=1)[:, : self.k]
        d = np.take_along_axis(dist, order, axis=1)
        ii = np.take_along_axis(idx, order, axis=1)
        w = 1.0 / (d + 1e-3)
        xn, yn, fn = self.xy[ii, 0], self.xy[ii, 1], self.f[ii]
        A = np.zeros((len(qxy), 3, 3), float)
        A[:, 0, 0] = (w * xn * xn).sum(1)
        A[:, 0, 1] = A[:, 1, 0] = (w * xn * yn).sum(1)
        A[:, 0, 2] = A[:, 2, 0] = (w * xn).sum(1)
        A[:, 1, 1] = (w * yn * yn).sum(1)
        A[:, 1, 2] = A[:, 2, 1] = (w * yn).sum(1)
        A[:, 2, 2] = w.sum(1)
        A += np.eye(3)[None] * 1e-9
        rhs = np.stack(
            [(w[:, :, None] * xn[:, :, None] * fn).sum(1),
             (w[:, :, None] * yn[:, :, None] * fn).sum(1),
             (w[:, :, None] * fn).sum(1)], axis=1
        )
        try:
            coef = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            coef = np.empty((len(qxy), 3, 6), float)
            for i in range(len(qxy)):
                coef[i] = np.linalg.pinv(A[i], rcond=1e-10) @ rhs[i]
        return (qxy[:, 0, None] * coef[:, 0] + qxy[:, 1, None] * coef[:, 1] + coef[:, 2]).astype(np.float64)


def robust_joint(e: np.ndarray, s: np.ndarray, mode: str) -> tuple[float, float, np.ndarray]:
    """IRLS Huber fit of shared datum, along-track slope, and layer residual."""
    n = len(s)
    yy = e.reshape(-1)
    ss = np.repeat(s, 6)
    kk = np.tile(np.arange(6), n)
    use_slope = mode in {"c2", "c3"}
    use_delta = mode == "c3"
    cols = [np.ones(len(yy))]
    if use_slope:
        cols.append(ss)
    if use_delta:
        # Five contrasts; the sixth delta is minus their sum.
        for j in range(5):
            cols.append((kk == j).astype(float) - (kk == 5).astype(float))
    X = np.column_stack(cols)
    p = X.shape[1]
    penalty = np.zeros(p)
    if use_slope:
        penalty[1] = 30.0
    if use_delta:
        penalty[-5:] = 1000.0
    beta = np.linalg.solve(X.T @ X + np.diag(penalty), X.T @ yy)
    for _ in range(8):
        resid = yy - X @ beta
        scale = 1.4826 * np.median(np.abs(resid - np.median(resid))) + 1e-3
        cutoff = 1.5 * scale
        weight = np.minimum(1.0, cutoff / (np.abs(resid) + 1e-9))
        Xw = X * np.sqrt(weight)[:, None]
        yw = yy * np.sqrt(weight)
        beta = np.linalg.solve(Xw.T @ Xw + np.diag(penalty), Xw.T @ yw)
    c0 = float(np.clip(beta[0], -50.0, 50.0))
    cs = float(np.clip(beta[1], -20.0, 20.0)) if use_slope else 0.0
    delta = np.zeros(6)
    if use_delta:
        delta[:5] = beta[-5:]
        delta[5] = -delta[:5].sum()
        delta = np.clip(delta, -10.0, 10.0)
        delta -= delta.mean()
    return c0, cs, delta


def ordered_surfaces(surf: np.ndarray, min_thickness: float = 1.0) -> np.ndarray:
    out = surf.copy()
    for k in range(1, 6):
        out[:, k] = np.minimum(out[:, k], out[:, k - 1] - min_thickness)
    return out


def formcoord(z: np.ndarray, surf: np.ndarray, tau: np.ndarray) -> np.ndarray:
    surf = ordered_surfaces(surf)
    tau = tau.copy()
    for k in range(1, 6):
        tau[k] = max(tau[k], tau[k - 1] + 5.0)
    count = (z[:, None] < surf).sum(1)
    k = np.clip(count - 1, 0, 4)
    row = np.arange(len(z))
    top, bot = surf[row, k], surf[row, k + 1]
    r = np.clip((z - top) / np.minimum(bot - top, -1.0), -1.0, 2.0)
    return tau[k] + r * (tau[k + 1] - tau[k])


def predict_variants(hw: pd.DataFrame, surf: np.ndarray, tau: np.ndarray) -> dict[str, np.ndarray]:
    tvti = hw.TVT_input.to_numpy(float)
    ps = first_missing(tvti)
    z = hw.Z.to_numpy(float)
    u = tvti[:ps] + z[:ps]
    s = (hw.MD.to_numpy(float)[:ps] - float(hw.MD.iloc[ps - 1])) / 1000.0
    # Prefix-anchored U=TVT+Z continuation with shrunk outer-train surface delta.
    last_tvt = float(tvti[ps - 1])
    z0 = float(z[ps - 1])
    base = last_tvt - (z[ps:] - z0)
    surface_delta = np.nanmedian(surf[ps:] - surf[ps - 1][None], axis=1)
    out = {"u_flat": base}
    for weight in (0.25, 0.50, 1.00):
        out[f"surface_delta_w{int(weight * 100):03d}"] = base + weight * surface_delta
    # A tightly capped visible-prefix U slope is a second non-spatial baseline.
    tail = slice(max(0, ps - 100), ps)
    md_tail = hw.MD.to_numpy(float)[tail]
    u_tail = tvti[tail] + z[tail]
    slope = float(np.polyfit(md_tail - md_tail[-1], u_tail, 1)[0]) if len(u_tail) >= 5 else 0.0
    slope = float(np.clip(slope, -0.01, 0.01))
    extrap = np.clip(slope * (hw.MD.to_numpy(float)[ps:] - float(hw.MD.iloc[ps - 1])), -20.0, 20.0)
    out["u_tail_slope_cap20"] = base + extrap
    # Existing six independent prefix calibrations, combined robustly.
    bk = np.nanmedian(u[:, None] - surf[:ps], axis=0)
    indiv = -z[ps:, None] + surf[ps:] + bk[None]
    out["c0_independent"] = np.nanmedian(indiv, axis=1)
    e = u[:, None] - tau[None] - surf[:ps]
    for mode in ("c1", "c2", "c3"):
        c0, cs, delta = robust_joint(e, s, mode)
        sf = surf + c0 + delta[None]
        sf += cs * ((hw.MD.to_numpy(float) - float(hw.MD.iloc[ps - 1])) / 1000.0)[:, None]
        pred_all = formcoord(z, sf, tau)
        # Visible-prefix replay is a legal continuity calibration.
        replay = tvti[max(0, ps - 50):ps] - pred_all[max(0, ps - 50):ps]
        shift = float(np.nanmedian(replay)) if np.isfinite(replay).any() else 0.0
        out[f"{mode}_formcoord"] = pred_all[ps:] + np.clip(shift, -30.0, 30.0)
    return out


def make_classifier(seed: int, threads: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="multiclass", num_class=8, n_estimators=450,
        learning_rate=0.05, num_leaves=31, max_depth=7,
        min_child_samples=120, subsample=0.85, colsample_bytree=0.85,
        reg_alpha=0.2, reg_lambda=2.0, class_weight="balanced",
        random_state=seed, n_jobs=threads, verbosity=-1,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--row-stride", type=int, default=2)
    ap.add_argument("--trees", type=int, default=450)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    fold_df = pd.read_csv(FOLD_CSV, dtype={"well_id": str})
    fold_of = dict(zip(fold_df.well_id, fold_df.fold))
    ids = [w for w in fold_df.well_id if (DATA / f"{w}__horizontal_well.csv").exists()]
    cache: dict[str, tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]] = {}
    print(f"[data] wells={len(ids)} fold_sha256={sha256(FOLD_CSV)}", flush=True)
    for wid in ids:
        hw = pd.read_csv(DATA / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(DATA / f"{wid}__typewell.csv").sort_values("TVT").reset_index(drop=True)
        ps = first_missing(hw.TVT_input.to_numpy(float))
        X = typewell_features(tw, float(hw.X.iloc[ps - 1]), float(hw.Y.iloc[ps - 1]))
        y = geology_states(tw)
        cache[wid] = (hw, tw, X, y)

    pred_rows: list[pd.DataFrame] = []
    marker_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, float]] = []
    t0 = time.time()
    for fold in range(5):
        tr = [w for w in ids if int(fold_of[w]) != fold]
        va = [w for w in ids if int(fold_of[w]) == fold]
        Xtr, ytr = [], []
        for wid in tr:
            X, y = cache[wid][2], cache[wid][3]
            idx = np.arange(0, len(y), args.row_stride)
            Xtr.append(X[idx]); ytr.append(y[idx])
        Xtr = np.vstack(Xtr); ytr = np.concatenate(ytr)
        clf = make_classifier(SEED + fold, args.threads)
        clf.set_params(n_estimators=args.trees)
        print(f"[fold{fold}] fit marker rows={len(ytr):,} wells={len(tr)}", flush=True)
        clf.fit(Xtr, ytr)
        # Formation surfaces are fitted strictly without the validation fold.
        fi = FormationPlaneKNN(tr)
        # Fold-specific fallback marker gaps from outer-train truths.
        tr_tau = np.vstack([marker_truth(cache[w][1]) for w in tr])
        median_tau = np.nanmedian(tr_tau, axis=0)
        for wid in va:
            hw, tw, X, y = cache[wid]
            prob0 = clf.predict_proba(X)
            prob = np.full((len(X), 8), 1e-8)
            prob[:, clf.classes_.astype(int)] = prob0
            prob /= prob.sum(1, keepdims=True)
            pred_state = viterbi_ordered(prob)
            class_rows.append({"fold": fold, "well_id": wid,
                               "macro_f1": float(f1_score(y, pred_state, labels=np.arange(8), average="macro", zero_division=0))})
            true_tau = marker_truth(tw)
            # Preserve fold-train median layer spacing while locating fallback around
            # the held curve's median level.
            shift = float(np.median(tw.TVT) - np.nanmedian(median_tau))
            fallback = median_tau + shift
            tau = decode_markers(tw, prob, fallback)
            ps = first_missing(hw.TVT_input.to_numpy(float))
            surf = fi.predict(hw[["X", "Y"]].to_numpy(float))
            formal = predict_variants(hw, surf, tau)
            # Oracle marker is explicitly diagnostic-only and never mixed into formal paths.
            oracle_tau = true_tau.copy()
            miss = ~np.isfinite(oracle_tau)
            oracle_tau[miss] = tau[miss]
            oracle_variants = predict_variants(hw, surf, oracle_tau)
            truth = hw.TVT.to_numpy(float)[ps:]
            base = pd.DataFrame({"well_id": wid, "fold": fold,
                                 "row_in_hidden": np.arange(len(truth)), "truth": truth,
                                 **formal,
                                 "oracle_marker_c1": oracle_variants["c1_formcoord"],
                                 "oracle_marker_c3": oracle_variants["c3_formcoord"]})
            pred_rows.append(base)
            for k, name in enumerate(FORMATIONS):
                marker_rows.append({"well_id": wid, "fold": fold, "formation": name,
                                    "tau_true": true_tau[k], "tau_pred": tau[k],
                                    "abs_error": abs(tau[k] - true_tau[k]) if np.isfinite(true_tau[k]) else np.nan})
        print(f"[fold{fold}] complete val_wells={len(va)} elapsed={time.time()-t0:.1f}s", flush=True)

    pred = pd.concat(pred_rows, ignore_index=True)
    markers = pd.DataFrame(marker_rows)
    classes = pd.DataFrame(class_rows)
    variants = [c for c in pred.columns if c not in {"well_id", "fold", "row_in_hidden", "truth"}]
    summary_rows = []
    perwell_rows = []
    for name in variants:
        err = pred[name] - pred.truth
        for (wid, fold), g in pred.assign(_se=err * err).groupby(["well_id", "fold"]):
            perwell_rows.append({"well_id": wid, "fold": fold, "variant": name,
                                 "n": len(g), "rmse": float(np.sqrt(g._se.mean()))})
        folds = []
        for fold, g in pred.groupby("fold"):
            folds.append(float(np.sqrt(np.mean((g[name] - g.truth) ** 2))))
        summary_rows.append({"variant": name,
                             "overall_rmse": float(np.sqrt(np.mean(err ** 2))),
                             **{f"fold{k}_rmse": folds[k] for k in range(5)}})
    summary = pd.DataFrame(summary_rows).sort_values("overall_rmse")
    perwell = pd.DataFrame(perwell_rows)
    c0 = perwell[perwell.variant.eq("c0_independent")][["well_id", "rmse"]].rename(columns={"rmse": "c0_rmse"})
    bucket = c0.assign(bucket=pd.cut(c0.c0_rmse, [-np.inf, 6, 10, np.inf], labels=["good<=6", "medium6-10", "hard>10"]))
    bucket_diag = perwell.merge(bucket, on="well_id").groupby(["variant", "bucket"], observed=True).agg(
        wells=("well_id", "nunique"), mean_rmse=("rmse", "mean"), median_rmse=("rmse", "median")
    ).reset_index()
    pred.to_csv(args.out / "oof_predictions.csv", index=False)
    markers.to_csv(args.out / "marker_oof.csv", index=False)
    classes.to_csv(args.out / "marker_segmentation_metrics.csv", index=False)
    perwell.to_csv(args.out / "per_well_metrics.csv", index=False)
    bucket_diag.to_csv(args.out / "bucket_diagnostics.csv", index=False)
    summary.to_csv(args.out / "SUMMARY.csv", index=False)
    metadata = {
        "fold_csv": str(FOLD_CSV), "fold_sha256": sha256(FOLD_CSV),
        "data_root": str(DATA), "n_wells": len(ids), "seed": SEED,
        "row_stride": args.row_stride, "trees": args.trees,
        "private_safe": True,
        "formal_variants": [v for v in variants if not v.startswith("oracle")],
        "quarantined_diagnostics": [v for v in variants if v.startswith("oracle")],
        "runtime_seconds": time.time() - t0,
        "marker_mae_by_formation": markers.groupby("formation").abs_error.mean().to_dict(),
        "marker_p90_by_formation": markers.groupby("formation").abs_error.quantile(.9).to_dict(),
        "marker_macro_f1_mean": float(classes.macro_f1.mean()),
    }
    (args.out / "SUMMARY.json").write_text(json.dumps(metadata, indent=2), encoding="ascii")
    print("\n" + summary.to_string(index=False), flush=True)
    print("\nmarker MAE:\n" + markers.groupby("formation").abs_error.agg(["count", "mean", "median", lambda x: x.quantile(.9)]).to_string(), flush=True)
    print(f"[done] out={args.out} runtime={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
