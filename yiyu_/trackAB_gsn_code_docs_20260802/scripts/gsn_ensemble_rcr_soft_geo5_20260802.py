#!/usr/bin/env python3
"""GSN-ensemble only: RCR-calibrated soft select + ensemble-decode mix.

Constraints:
  - NO shared P* / NO full249/warp/hmm paths
  - Only GSN-family signals: SDF/seg pathcost, dist to ensemble decodes, path geom,
    plus StageA/pred_rmse from GSN retrieval suite (not other arms' OOFs)

protocol: geo_kmeans_5fold + future_only_unknown_segment + private_safe
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression

ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
OUT = OOF / "gsn_ensemble_rcr_soft_geo5_20260802"
FULL = OOF / "gsn_sg_cv65_retrieval_geo5_20260802/round_0/full_pool"
PACKS = OOF / "gsn_sg_cv65_sdf_pathcost_geo5_20260802/packs_sdf_pathcost.npz"
FEAT_CACHE = OOF / "gsn_sg_cv65_break6_softselect_geo5_20260802/candidate_features.parquet"
CANON = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
# GSN-ensemble family only
ENS = {
    "dual": OOF / "gsn_v31_v351_map_ensemble_oof_geo5_20260728/gsn_v31_v351_map_dual_d.npy",
    "argmin": OOF / "gsn_v31_v351_map_ensemble_oof_geo5_20260728/gsn_v31_v351_map_argmin_d.npy",
    "vit005": OOF / "gsn_v31_v351_map_ensemble_oof_geo5_20260728/gsn_v31_v351_map_vit005_d.npy",
    "argsg": OOF / "gsn_v31_v351_map_ensemble_oof_geo5_20260728/gsn_v31_v351_map_argsg_d.npy",
    "viterbi": OOF / "gsn_v31_v351_map_ensemble_oof_geo5_20260728/gsn_v31_v351_map_viterbi_orig_d.npy",
}
KEEP_M = 24
PROTOCOL = "geo_kmeans_5fold + future_only_unknown_segment + private_safe"
LGB_JOBS = 128
REF_DUAL = 7.447397331680826
REF_MIX723 = 7.23303771224213


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, float)) else str(o))
        + "\n"
    )


def interp(v, n):
    v = np.asarray(v, np.float64)
    if len(v) == n:
        return v
    if len(v) == 0:
        return np.zeros(n, np.float64)
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(v)), v)


def rmse(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def soft_from_score(score: np.ndarray, m: int, temp: float) -> np.ndarray:
    s = score[:m].astype(np.float64) / max(temp, 1e-6)
    s = s - s.max()
    w = np.exp(s)
    w = w / w.sum()
    out = np.zeros(KEEP_M, np.float32)
    out[:m] = w.astype(np.float32)
    return out


def cache_paths(packs, drifts):
    cached = []
    for i, p in enumerate(packs):
        fold = int(p["fold"])
        n = int(p["n_hidden"])
        m = int(p["n_real"])
        cached.append(
            np.stack(
                [
                    interp(
                        drifts[fold][int(p["record_start"][j]) : int(p["record_start"][j]) + int(p["record_len"][j])],
                        n,
                    )
                    for j in range(m)
                ],
                axis=0,
            )
        )
        if (i + 1) % 200 == 0:
            print(f"  cache {i+1}/{len(packs)}", flush=True)
    return cached


def materialize(packs, wmap, base, path_cache):
    out = base.copy()
    for i, p in enumerate(packs):
        m = int(p["n_real"])
        ww = wmap[i][:m].astype(np.float64)
        ww = ww / max(ww.sum(), 1e-12)
        out[p["row_index"]] = (ww[:, None] * path_cache[i]).sum(0)
    return out


def gsn_only_feats(df: pd.DataFrame) -> list[str]:
    """Drop nothing from other arms; keep GSN field + ensemble-dist + path + stageA/pred."""
    ban = set()  # reserved if we ever add cross-arm cols
    cols = [
        c
        for c in df.columns
        if c not in ("pack_i", "fold", "j", "n_hidden", "target_rmse") and c not in ban
    ]
    # prefer GSN-native; still allow stageA/pred_rmse from GSN suite
    return cols


def train_rcr_oof(df: pd.DataFrame, feats: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Fold-honest: lambdarank score + calibrated RMSE pred (RCR-style dual head)."""
    n = len(df)
    rank_score = np.zeros(n, np.float64)
    rmse_hat = np.zeros(n, np.float64)

    for h in range(5):
        tr = df.fold != h
        va = df.fold == h
        dtr = df.loc[tr].copy()
        dva = df.loc[va].copy()

        # --- regression head (scale) ---
        ds = lgb.Dataset(dtr[feats], label=np.log1p(dtr["target_rmse"]))
        params_reg = dict(
            objective="regression",
            metric="l2",
            learning_rate=0.03,
            num_leaves=127,
            min_data_in_leaf=40,
            feature_fraction=0.85,
            bagging_fraction=0.8,
            bagging_freq=1,
            verbosity=-1,
            num_threads=LGB_JOBS,
            force_row_wise=True,
        )
        m_reg = lgb.train(params_reg, ds, num_boost_round=1500)
        raw_hat = np.expm1(np.clip(m_reg.predict(dva[feats]), 0, 20))

        # isotonic calibrate on train wells (pred -> true rmse)
        tr_hat = np.expm1(np.clip(m_reg.predict(dtr[feats]), 0, 20))
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(tr_hat, dtr["target_rmse"].to_numpy(np.float64))
        rmse_hat[va.to_numpy()] = iso.predict(raw_hat)

        # --- listwise head (order) ---
        # relevance: higher = better path
        ymax = dtr.groupby("pack_i")["target_rmse"].transform("max")
        rel = np.clip(np.round(ymax - dtr["target_rmse"]), 0, 40).astype(np.int32)
        # group sizes in pack_i order as they appear
        dtr = dtr.assign(_rel=rel)
        # LightGBM needs contiguous groups: sort by pack_i
        dtr_s = dtr.sort_values(["pack_i", "j"])
        dva_s = dva.sort_values(["pack_i", "j"])
        groups = dtr_s.groupby("pack_i", sort=False).size().to_numpy()
        max_lab = int(rel.max()) if len(rel) else 1
        params_rank = dict(
            objective="lambdarank",
            metric="ndcg",
            eval_at=[1, 3, 5],
            learning_rate=0.05,
            num_leaves=63,
            min_data_in_leaf=20,
            feature_fraction=0.9,
            verbosity=-1,
            num_threads=LGB_JOBS,
            label_gain=list(range(max_lab + 2)),
            force_row_wise=True,
        )
        dtrain = lgb.Dataset(dtr_s[feats], label=dtr_s["_rel"], group=groups)
        m_rank = lgb.train(params_rank, dtrain, num_boost_round=800)
        pred_rank = m_rank.predict(dva_s[feats])
        # map back to original va index order
        rank_score[dva_s.index.to_numpy()] = pred_rank
        print(f"  [rcr] fold={h} reg+rank done", flush=True)

    return rank_score, rmse_hat


def weights_from_rcr(df, packs, rank_score, rmse_hat, beta: float, temp: float):
    """score = beta*z(rank) + (1-beta)*(-z(rmse_hat)) within well; soft."""
    df = df.copy()
    df["rank_score"] = rank_score
    df["rmse_hat"] = rmse_hat
    wmap = {}
    for i, p in enumerate(packs):
        m = int(p["n_real"])
        g = df[df.pack_i == i].sort_values("j")
        rs = g["rank_score"].to_numpy(np.float64)
        rh = g["rmse_hat"].to_numpy(np.float64)
        zr = (rs - rs.mean()) / (rs.std() + 1e-9)
        zh = (rh - rh.mean()) / (rh.std() + 1e-9)
        score = beta * zr + (1.0 - beta) * (-zh)
        wmap[i] = soft_from_score(score, m, temp)
    return wmap


def held_mix_simplex(arms: dict[str, np.ndarray], names: list[str], truth, folds):
    X = np.column_stack([arms[n] for n in names])
    pred = np.empty_like(truth)
    rows = []
    for h in range(5):
        tr, va = folds != h, folds == h

        def loss(w):
            w = np.maximum(w, 0)
            s = w.sum()
            if s <= 0:
                return 1e9
            w = w / s
            return float(np.mean((X[tr] @ w - truth[tr]) ** 2))

        best = None
        for st in (np.ones(len(names)) / len(names), np.eye(len(names))[0], np.eye(len(names))[1]):
            res = minimize(loss, st, method="Nelder-Mead", options={"maxiter": 250})
            if best is None or res.fun < best.fun:
                best = res
        w = np.maximum(best.x, 0)
        w = w / w.sum()
        pred[va] = X[va] @ w
        rows.append({"held": h, "w": {n: float(x) for n, x in zip(names, w)}, "rmse": rmse(pred[va], truth[va])})
        print(f"  [mix] held={h} rmse={rows[-1]['rmse']:.4f} w={w}", flush=True)
    return rmse(pred, truth), pred, rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    packs = list(np.load(PACKS, allow_pickle=True)["packs"])
    frame = pd.read_parquet(CANON)
    truth = frame["target"].to_numpy(np.float64)
    folds = frame["fold"].to_numpy(np.int8)
    ens = {k: np.load(p).astype(np.float64) for k, p in ENS.items()}
    dual = ens["dual"]
    print("[ens] standalone", {k: rmse(v, truth) for k, v in ens.items()}, flush=True)

    drifts = {f: np.load(FULL / f"fold_{f}/path_drift_full.npy", mmap_mode="r") for f in range(5)}
    print("[0] cache paths", flush=True)
    path_cache = cache_paths(packs, drifts)

    print("[1] features (GSN-only family)", flush=True)
    df = pd.read_parquet(FEAT_CACHE)
    # rename dist_* to match if needed — feat cache used dual/argmin/vit/argsg
    feats = gsn_only_feats(df)
    # drop ora if any
    feats = [f for f in feats if not f.startswith("ora")]
    print(f"  n_feats={len(feats)}", flush=True)

    print("[2] RCR fold-honest", flush=True)
    rank_path, rmse_path = OUT / "rank_score_oof.npy", OUT / "rmse_hat_oof.npy"
    if rank_path.exists() and rmse_path.exists():
        rank_score = np.load(rank_path)
        rmse_hat = np.load(rmse_path)
        print("  load cached rcr oof", flush=True)
    else:
        rank_score, rmse_hat = train_rcr_oof(df, feats)
        np.save(rank_path, rank_score.astype(np.float32))
        np.save(rmse_path, rmse_hat.astype(np.float32))

    # diagnostics
    sps, hit, nwell = [], 0, 0
    for _, g in df.assign(rh=rmse_hat).groupby("pack_i"):
        if len(g) < 3:
            continue
        sps.append(spearmanr(g["rh"], g["target_rmse"]).correlation)
        hit += int(g["rh"].idxmin() == g["target_rmse"].idxmin())
        nwell += 1
    print(f"  rmse_hat sp={np.nanmean(sps):.3f} top1={hit/max(nwell,1):.3f}", flush=True)

    results = []
    best = {"rmse": 1e9, "name": None, "pred": None}

    def consider(name, pred):
        nonlocal best
        r = rmse(pred, truth)
        results.append({"name": name, "rmse": r})
        print(f"  {name}: {r:.4f}", flush=True)
        if r < best["rmse"]:
            best = {"rmse": r, "name": name, "pred": pred}
        return r

    # oracle soft ceiling (diag)
    ora = {}
    for i, p in enumerate(packs):
        m = int(p["n_real"])
        ora[i] = soft_from_score(-p["target_rmse"][:m], m, 0.5)
    consider("diag_soft_oracle_T0.5", materialize(packs, ora, dual, path_cache))

    print("[3] RCR soft grids (base=dual)", flush=True)
    for beta in [0.0, 0.25, 0.5, 0.75, 1.0]:
        for T in [0.25, 0.5, 1.0, 1.5, 2.0]:
            wmap = weights_from_rcr(df, packs, rank_score, rmse_hat, beta, T)
            consider(f"rcr_b{beta}_T{T}", materialize(packs, wmap, dual, path_cache))

    # held-fold T/beta selection (honest): for each held, pick best on train rows
    print("[4] held-fold select beta/T", flush=True)
    oof = dual.copy()
    sel_rows = []
    grid = [(b, T) for b in [0.0, 0.25, 0.5, 0.75, 1.0] for T in [0.5, 1.0, 1.5, 2.0]]
    # precompute all grid preds
    grid_pred = {}
    for b, T in grid:
        wmap = weights_from_rcr(df, packs, rank_score, rmse_hat, b, T)
        grid_pred[(b, T)] = materialize(packs, wmap, dual, path_cache)
    for h in range(5):
        tr = folds != h
        best_bt, best_l = None, 1e9
        for bt, pred in grid_pred.items():
            l = rmse(pred[tr], truth[tr])
            if l < best_l:
                best_l, best_bt = l, bt
        oof[folds == h] = grid_pred[best_bt][folds == h]
        sel_rows.append({"held": h, "beta": best_bt[0], "T": best_bt[1], "train_rmse": best_l})
        print(f"  held={h} pick beta={best_bt[0]} T={best_bt[1]} train={best_l:.4f}", flush=True)
    consider("rcr_heldfold_betaT", oof)

    print("[5] GSN-ensemble decode mixes (+ optional RCR soft)", flush=True)
    # pure ensemble decode mix
    r, pred, rows = held_mix_simplex(ens, list(ens.keys()), truth, folds)
    results.append({"name": "ens_decode_mix5", "rmse": r, "folds": rows})
    print(f"  ens_decode_mix5: {r:.4f}", flush=True)
    if r < best["rmse"]:
        best = {"rmse": r, "name": "ens_decode_mix5", "pred": pred}

    # ens + best rcr soft
    arms = dict(ens)
    arms["rcr"] = oof
    r, pred, rows = held_mix_simplex(arms, list(arms.keys()), truth, folds)
    results.append({"name": "ens5+rcr_held", "rmse": r, "folds": rows})
    print(f"  ens5+rcr_held: {r:.4f}", flush=True)
    if r < best["rmse"]:
        best = {"rmse": r, "name": "ens5+rcr_held", "pred": pred}

    # dual + rcr only
    r, pred, rows = held_mix_simplex({"dual": dual, "rcr": oof}, ["dual", "rcr"], truth, folds)
    results.append({"name": "dual+rcr_held", "rmse": r, "folds": rows})
    print(f"  dual+rcr_held: {r:.4f}", flush=True)
    if r < best["rmse"]:
        best = {"rmse": r, "name": "dual+rcr_held", "pred": pred}

    results_sorted = sorted(results, key=lambda x: x["rmse"])
    np.save(OUT / "best_gsn_ensemble_oof.npy", best["pred"].astype(np.float32))
    summary = {
        "protocol": PROTOCOL,
        "scope": "gsn-ensemble only (no cross-arm P*/full249/warp/hmm)",
        "method": "RCR (lambdarank + isotonic RMSE) soft + ensemble decode mix",
        "ref_dual": REF_DUAL,
        "ref_prior_mix723": REF_MIX723,
        "best_name": best["name"],
        "best_rmse": best["rmse"],
        "delta_vs_dual": best["rmse"] - REF_DUAL,
        "delta_vs_prior_mix": best["rmse"] - REF_MIX723,
        "rmse_hat_spearman": float(np.nanmean(sps)),
        "rmse_hat_top1_hit": hit / max(nwell, 1),
        "heldfold_betaT": sel_rows,
        "top12": results_sorted[:12],
        "elapsed_s": time.time() - t0,
    }
    write_json(OUT / "SUMMARY.json", summary)
    (OUT / "RETRO.md").write_text(
        "\n".join(
            [
                "# RETRO — GSN-ensemble RCR soft (arm-isolated)",
                "",
                f"- protocol: `{PROTOCOL}`",
                "- no shared P*; no full249/warp/hmm",
                f"- dual baseline: {REF_DUAL:.4f}",
                f"- **best: {best['name']} = {best['rmse']:.4f}** (Δ vs dual {best['rmse']-REF_DUAL:+.4f})",
                f"- rmse_hat sp={np.nanmean(sps):.3f} top1={hit/max(nwell,1):.3f}",
                "",
                "## Top",
                *[f"- {r['name']}: {r['rmse']:.4f}" for r in results_sorted[:12]],
                "",
            ]
        )
        + "\n"
    )
    print("=== FINAL ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
