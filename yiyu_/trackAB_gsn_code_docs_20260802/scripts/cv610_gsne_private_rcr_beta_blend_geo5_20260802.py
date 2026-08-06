#!/usr/bin/env python3
"""CV6.10 score push: private Track-A gsn* (dual⊕RCR β) ± TrackB → 5-arm formal CV.

Freeze C354/warp/hmm/m2. Only replace gsn-ensemble slot.
Grid β ∈ {0,0.25,0.5,0.75,1} × sources {rcr, dual⊕rcr, trackb(rcr), trackb(dual⊕rcr)}
Also held-fold adaptive β on best source family.

Acceptance: formal outer CV < 6.101265 (CV6.10 strict D).

protocol: geo_kmeans_5fold + future_only_unknown_segment + private_safe
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
OUT = OOF / "cv610_gsne_private_rcr_beta_blend_geo5_20260802"
CANON = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
FOLD_CSV = OOF / "geo_kmeans_5fold.csv"
EXPECTED_FOLD_SHA = "ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da"
C354 = OOF / "cv609_strict_geo5_rebuild_20260729/D_354_strict_v2/c_model/oof/oof.npy"
GSNE = OOF / "gsn_v31_v351_map_ensemble_oof_geo5_20260728/gsn_v31_v351_map_dual_d.npy"
RCR = OOF / "gsn_ensemble_rcr_soft_geo5_20260802/rcr_heldfold_oof.npy"
BEST_DUAL_RCR = OOF / "gsn_ensemble_rcr_soft_geo5_20260802/best_gsn_ensemble_oof.npy"
WARP = OOF / "cv609_strict_geo5_rebuild_20260729/warp_final_geo5_checkpoint_replay/oof_final_geo5_checkpoint_replay_d.npy"
HMM = OOF / "hmm_exp224/oof.npy"
M2 = OOF / "cv62_m2_bc_ablation_geo5_20260729/m2_nested/foldout.npy"
REF_CV610 = 6.101265172372747
KAPPA = 1.25
RIDGE_ALPHA = 100.0
CORE = ["pf_ancc_d", "beam_mean_d", "cal_proj_d", "noc_proj_d"]
INITIAL = np.array([0.4666, 0.4461, 0.0753, 0.0120, 0.0], np.float64)
BETAS = [0.0, 0.25, 0.5, 0.75, 1.0]
PROTOCOL = "geo_kmeans_5fold + future_only_unknown_segment + private_safe"
NAMES = ["fg2_nupf_a2_m2", "gsn_star", "warp", "hmm", "m2"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, float)) else str(o))
        + "\n"
    )


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def resid_corr(a, b, y):
    return float(np.corrcoef(a - y, b - y)[0, 1])


def fit_relative_core(base, path, y, folds, tag: str):
    X = np.nan_to_num(
        np.column_stack([base] + [path[c] - base for c in CORE]),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    pred = np.empty(len(y), dtype=np.float64)
    model_dir = OUT / "models" / tag
    model_dir.mkdir(parents=True, exist_ok=True)
    for held in range(5):
        tr = folds != held
        va = folds == held
        model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        model.fit(X[tr], y[tr])
        pred[va] = model.predict(X[va])
        dump(model, model_dir / f"fold{held}.joblib")
        print(f"  [trackb] {tag} fold={held} rmse={rmse(pred[va], y[va]):.6f}", flush=True)
    return pred


def basis(v):
    return np.column_stack([v, v * np.abs(v), v**3])


def fit_cubic(v, truth):
    x = basis(v)
    scale = np.maximum(np.sqrt(np.mean(x * x, axis=0)), 1e-12)
    coef, *_ = np.linalg.lstsq(x / scale, truth, rcond=None)
    return coef / scale


def winsorize(arms):
    median = np.median(arms, axis=0)
    spread = np.std(arms, axis=0)
    return np.clip(arms, median - KAPPA * spread, median + KAPPA * spread)


def profiled(weights, arms, truth):
    value = weights @ arms
    coef = fit_cubic(value, truth)
    pred = basis(value) @ coef
    residual = pred - truth
    derivative = coef[0] + 2 * coef[1] * np.abs(value) + 3 * coef[2] * value**2
    grad = 2 * np.mean(arms * (residual * derivative)[None, :], axis=1)
    return float(np.mean(residual**2)), grad


def solve_convex(gram):
    n = gram.shape[0]

    def obj(w):
        return float(w @ gram @ w), 2 * gram @ w

    best = None
    for start in (np.full(n, 1 / n), np.eye(n)[0], np.eye(n)[1]):
        res = minimize(
            obj,
            start,
            method="SLSQP",
            jac=True,
            bounds=[(0, 1)] * n,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)},
            options={"ftol": 1e-12, "maxiter": 200},
        )
        if best is None or res.fun < best.fun:
            best = res
    w = np.maximum(best.x, 0)
    return w / w.sum()


def solve_profiled(arms, truth, starts):
    best = None
    n = arms.shape[0]
    for start in starts:
        res = minimize(
            lambda w: profiled(w, arms, truth),
            start,
            method="SLSQP",
            jac=True,
            bounds=[(0, 1)] * n,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)},
            options={"ftol": 1e-12, "maxiter": 150},
        )
        if best is None or res.fun < best.fun:
            best = res
    if best is None or not best.success:
        raise RuntimeError("profiled solve failed")
    w = np.maximum(best.x, 0)
    return w / w.sum()


def postprocess_formal(raw_arms: np.ndarray, y: np.ndarray, folds: np.ndarray):
    """Full held-fold outer CV (formal)."""
    arms = winsorize(raw_arms)
    pred = np.empty_like(y)
    rows = []
    n = raw_arms.shape[0]
    for held in range(5):
        valid = folds == held
        train = ~valid
        residual = arms[:, train] - y[train][None, :]
        convex = solve_convex((residual @ residual.T) / train.sum())
        weights = solve_profiled(arms[:, train], y[train], [INITIAL.copy(), convex, np.full(n, 1 / n)])
        coef = fit_cubic(weights @ arms[:, train], y[train])
        pred[valid] = basis(weights @ arms[:, valid]) @ coef
        rows.append(
            {
                "held_fold": held,
                **{f"weight_{NAMES[i]}": float(weights[i]) for i in range(n)},
                "cubic_coef": coef.tolist(),
                "valid_rmse": rmse(pred[valid], y[valid]),
            }
        )
    return pred, rmse(pred, y), rows


def _eval_one(payload):
    """Worker: evaluate one (source, beta) formal CV."""
    name, beta, gsn, c354, warp, hmm, m2, y, folds = payload
    raw = np.vstack([c354, gsn, warp, hmm, m2])
    pred, formal, rows = postprocess_formal(raw, y, folds)
    return {
        "name": name,
        "beta": beta,
        "gsn_standalone": rmse(gsn, y),
        "corr_vs_c354": resid_corr(gsn, c354, y),
        "formal_outer_rmse": formal,
        "delta_vs_cv610": formal - REF_CV610,
        "fold_rows": rows,
        "pred": pred.astype(np.float32),
    }


def held_adaptive_beta(dual, src, c354, warp, hmm, m2, y, folds, betas, tag: str):
    """For each held fold pick β on train-only formal proxy (train RMSE after fit on train)."""
    arms_base = None  # placeholder
    pred = np.empty_like(y)
    chosen = []
    for held in range(5):
        valid = folds == held
        train = ~valid
        best_b, best_score = None, 1e18
        scan = []
        for b in betas:
            gsn = (1.0 - b) * dual + b * src
            raw = np.vstack([c354, gsn, warp, hmm, m2])
            arms = winsorize(raw)
            residual = arms[:, train] - y[train][None, :]
            convex = solve_convex((residual @ residual.T) / train.sum())
            weights = solve_profiled(
                arms[:, train], y[train], [INITIAL.copy(), convex, np.full(5, 0.2)]
            )
            coef = fit_cubic(weights @ arms[:, train], y[train])
            train_pred = basis(weights @ arms[:, train]) @ coef
            score = rmse(train_pred, y[train])
            scan.append({"beta": b, "train_rmse": score})
            if score < best_score:
                best_score, best_b = score, b
        gsn = (1.0 - best_b) * dual + best_b * src
        raw = np.vstack([c354, gsn, warp, hmm, m2])
        arms = winsorize(raw)
        residual = arms[:, train] - y[train][None, :]
        convex = solve_convex((residual @ residual.T) / train.sum())
        weights = solve_profiled(arms[:, train], y[train], [INITIAL.copy(), convex, np.full(5, 0.2)])
        coef = fit_cubic(weights @ arms[:, train], y[train])
        pred[valid] = basis(weights @ arms[:, valid]) @ coef
        chosen.append(
            {
                "held_fold": held,
                "beta": best_b,
                "train_rmse": best_score,
                "valid_rmse": rmse(pred[valid], y[valid]),
                "scan": scan,
                **{f"weight_{NAMES[i]}": float(weights[i]) for i in range(5)},
            }
        )
        print(f"[adapt:{tag}] held={held} β={best_b} train={best_score:.6f} valid={chosen[-1]['valid_rmse']:.6f}", flush=True)
    formal = rmse(pred, y)
    return pred, formal, chosen


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "preds").mkdir(exist_ok=True)
    if sha256(FOLD_CSV) != EXPECTED_FOLD_SHA:
        raise RuntimeError("fold sha mismatch")

    print("[load]", flush=True)
    df = pd.read_parquet(CANON, columns=["fold", "target"] + CORE)
    y = df["target"].to_numpy(np.float64)
    folds = df["fold"].to_numpy(np.int8)
    path = {c: df[c].to_numpy(np.float64) for c in CORE}

    c354 = np.load(C354).astype(np.float64)
    dual = np.load(GSNE).astype(np.float64)
    rcr = np.load(RCR).astype(np.float64)
    best_mix = np.load(BEST_DUAL_RCR).astype(np.float64)
    warp = np.load(WARP).astype(np.float64)
    hmm = np.load(HMM).astype(np.float64)
    m2 = np.load(M2).astype(np.float64)

    print(
        f"[base] dual={rmse(dual,y):.4f} rcr={rmse(rcr,y):.4f} best_mix={rmse(best_mix,y):.4f} "
        f"c354={rmse(c354,y):.4f} corr(dual,c354)={resid_corr(dual,c354,y):.4f}",
        flush=True,
    )

    print("[trackb] fit on rcr / best_mix", flush=True)
    rcr_tb = fit_relative_core(rcr, path, y, folds, "rcr")
    best_tb = fit_relative_core(best_mix, path, y, folds, "best_dual_rcr")
    np.save(OUT / "rcr_trackb_oof.npy", rcr_tb.astype(np.float32))
    np.save(OUT / "best_dual_rcr_trackb_oof.npy", best_tb.astype(np.float32))
    print(f"[trackb] rcr→{rmse(rcr_tb,y):.4f} best_mix→{rmse(best_tb,y):.4f}", flush=True)

    sources = {
        "rcr": rcr,
        "best_dual_rcr": best_mix,
        "trackb_rcr": rcr_tb,
        "trackb_best_dual_rcr": best_tb,
    }

    # build job list: gsn* = (1-β)·dual + β·src  (β=0 → pure dual once)
    jobs = []
    # always include pure dual once
    jobs.append(("dual_beta0", 0.0, dual.copy()))
    for src_name, src in sources.items():
        for b in BETAS:
            if b == 0.0:
                continue  # already covered
            gsn = (1.0 - b) * dual + b * src
            jobs.append((f"{src_name}_beta{b}", b, gsn))

    print(f"[grid] {len(jobs)} formal evaluations (parallel)", flush=True)
    payloads = [
        (name, beta, gsn, c354, warp, hmm, m2, y, folds) for name, beta, gsn in jobs
    ]
    results = []
    # parallelize — each job is CPU-heavy SLSQP; use ~10 workers
    with ProcessPoolExecutor(max_workers=min(10, len(payloads)), mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(_eval_one, p): p[0] for p in payloads}
        for fut in as_completed(futs):
            r = fut.result()
            pred = r.pop("pred")
            np.save(OUT / "preds" / f"{r['name']}.npy", pred)
            results.append(r)
            print(
                f"  [grid] {r['name']}: formal={r['formal_outer_rmse']:.6f} "
                f"Δ={r['delta_vs_cv610']:+.6f} gsn={r['gsn_standalone']:.4f} "
                f"corr_c354={r['corr_vs_c354']:.4f}",
                flush=True,
            )

    results.sort(key=lambda r: r["formal_outer_rmse"])
    pd.DataFrame([{k: v for k, v in r.items() if k != "fold_rows"} for r in results]).to_csv(
        OUT / "grid_results.csv", index=False
    )

    # held-fold adaptive β for top source families
    adapt_rows = []
    for tag, src in [("rcr", rcr), ("best_dual_rcr", best_mix), ("trackb_rcr", rcr_tb)]:
        print(f"[adapt] source={tag}", flush=True)
        pred, formal, chosen = held_adaptive_beta(dual, src, c354, warp, hmm, m2, y, folds, BETAS, tag)
        np.save(OUT / "preds" / f"adapt_{tag}.npy", pred.astype(np.float32))
        row = {
            "name": f"adapt_{tag}",
            "formal_outer_rmse": formal,
            "delta_vs_cv610": formal - REF_CV610,
            "gsn_standalone": None,
            "corr_vs_c354": None,
            "chosen_betas": [c["beta"] for c in chosen],
            "fold_rows": chosen,
        }
        # standalone of the pieced gsn*
        gsn_star = np.empty_like(y)
        for c in chosen:
            held = c["held_fold"]
            b = c["beta"]
            gsn_star[folds == held] = ((1.0 - b) * dual + b * src)[folds == held]
        row["gsn_standalone"] = rmse(gsn_star, y)
        row["corr_vs_c354"] = resid_corr(gsn_star, c354, y)
        adapt_rows.append(row)
        print(f"  [adapt] {tag}: formal={formal:.6f} Δ={formal - REF_CV610:+.6f}", flush=True)

    all_rows = results + adapt_rows
    all_rows.sort(key=lambda r: r["formal_outer_rmse"])
    best = all_rows[0]
    if (OUT / "preds" / f"{best['name']}.npy").exists():
        best_pred = np.load(OUT / "preds" / f"{best['name']}.npy")
    else:
        best_pred = np.load(OUT / "preds" / f"{best['name']}.npy")
    np.save(OUT / "best_joint_weight_cubic_outer_oof.npy", best_pred.astype(np.float32))

    beat = [r for r in all_rows if r["formal_outer_rmse"] < REF_CV610 - 1e-9]
    summary = {
        "protocol": PROTOCOL,
        "ref_cv610_strict_d": REF_CV610,
        "method": "private gsn* = (1-β)·dual + β·{rcr|best_dual_rcr|trackb_*}; CV6.10 D elsewhere",
        "n_grid": len(results),
        "n_adapt": len(adapt_rows),
        "best": {k: best[k] for k in best if k != "fold_rows"},
        "best_fold_rows": best.get("fold_rows"),
        "beat_cv610_count": len(beat),
        "beat_cv610": [{k: r[k] for k in r if k != "fold_rows"} for r in beat[:10]],
        "top10": [{k: r[k] for k in r if k != "fold_rows"} for r in all_rows[:10]],
        "grid_results": [{k: r[k] for k in r if k != "fold_rows"} for r in results],
        "adapt_results": [{k: r[k] for k in r if k != "fold_rows"} for r in adapt_rows],
        "elapsed_s": time.time() - t0,
    }
    write_json(OUT / "SUMMARY.json", summary)
    (OUT / "RETRO.md").write_text(
        "\n".join(
            [
                "# CV6.10 gsn* private RCR β sweep",
                "",
                f"- protocol: `{PROTOCOL}`",
                f"- ref CV6.10: **{REF_CV610:.6f}**",
                f"- **best: {best['name']} → {best['formal_outer_rmse']:.6f}** (Δ={best['delta_vs_cv610']:+.6f})",
                f"- beat CV6.10 count: {len(beat)}",
                "",
                "## Top5",
                "",
                *[
                    f"- `{r['name']}`: {r['formal_outer_rmse']:.6f} (Δ={r['delta_vs_cv610']:+.6f})"
                    for r in all_rows[:5]
                ],
            ]
        )
        + "\n"
    )
    print("=== FINAL ===", flush=True)
    print(
        json.dumps(
            {
                "best_name": best["name"],
                "best_formal": best["formal_outer_rmse"],
                "delta_vs_cv610": best["delta_vs_cv610"],
                "beat_cv610_count": len(beat),
                "top5": [
                    {"name": r["name"], "formal": r["formal_outer_rmse"], "delta": r["delta_vs_cv610"]}
                    for r in all_rows[:5]
                ],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
