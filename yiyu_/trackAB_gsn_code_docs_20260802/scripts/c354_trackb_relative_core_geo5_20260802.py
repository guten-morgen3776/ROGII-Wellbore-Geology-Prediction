#!/usr/bin/env python3
"""C354 with Track-B relative_core sg_paths → blend warp/hmm/gsn-ensemble.

Track B sg_path (per arm):
  X = [arm, Δpf_ancc, Δbeam_mean, Δcal_proj, Δnoc_proj]
  fold-honest Ridge(α=100)+StandardScaler → continuous path

Into C354:
  A2(49): full249 = original OOF; warp/hmm/stride = Track-B relative_core
  M2(20): gs = Track-B relative_core on gsn_d

Then formal blend (user request):
  c354_trackb + warp + hmm + gsn_ensemble
  Winsor(κ=1.25) + held-fold convex + odd cubic

protocol: geo_kmeans_5fold + future_only_unknown_segment + private_safe
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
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
sys.path[:0] = [str(ROOT / "cv")]
from train_full249_whs_a2_nested_geo5_20260724 import a2_from_paths, finite_fill  # noqa: E402

OUT = ROOT / "OOF/c354_trackb_relative_core_geo5_20260802"
CANON = ROOT / "OOF/sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
DATA = ROOT / "datasets/rogii-wellbore-geology-prediction/train"
A2_TEMPLATE = ROOT / "OOF/full249_whs_a2_nested_geo5_20260724/a2_features.json"
UPF_ROOT = ROOT / "OOF/upf10_nested_geo5_20260726"
ORIG_C354 = ROOT / "OOF/cv62_m2_bc_ablation_geo5_20260729/c_model/oof/oof.npy"
GSNE = ROOT / "OOF/gsn_v31_v351_map_ensemble_oof_geo5_20260728/gsn_v31_v351_map_dual_d.npy"
WARP_ARM = ROOT / "OOF/OOF_exp265/warp_d.npy"
HMM_ARM = ROOT / "OOF/OOF_exp265/hmm_d.npy"
FOLD_CSV = ROOT / "OOF/geo_kmeans_5fold.csv"
EXPECTED_FOLD_SHA = "ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da"
REF_CV609 = 6.093587739803292
KAPPA = 1.25
WORKERS = 128
RIDGE_ALPHA = 100.0
CORE = ["pf_ancc_d", "beam_mean_d", "cal_proj_d", "noc_proj_d"]
PROTOCOL = "geo_kmeans_5fold + future_only_unknown_segment + private_safe"

ARM_BASES = {
    "full249": ROOT / "OOF/full249_geo5fold_current/oof/oof.npy",
    "warp": ROOT / "OOF/OOF_exp265/warp_d.npy",
    "hmm": ROOT / "OOF/OOF_exp265/hmm_d.npy",
    "stride": ROOT / "OOF/exp284_exp249_fgsg_m2sg_stridesg462_geo5_20260731/stride_nested_foldout.npy",
    "gs": ROOT / "OOF/OOF_exp265/gsn_d.npy",
}
# reuse prior Track-B OOFs when present (same recipe)
PRIOR_TRACKB = ROOT / "OOF/arm_relative_core_direct_blend_geo5_20260802"
PRIOR_MAP = {
    "warp": PRIOR_TRACKB / "warp_relative_core_oof.npy",
    "hmm": PRIOR_TRACKB / "hmm_relative_core_oof.npy",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, float)) else str(o)) + "\n")


def rmse(pred, truth):
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def fit_relative_core(base: np.ndarray, path: dict[str, np.ndarray], y: np.ndarray, folds: np.ndarray, name: str) -> np.ndarray:
    cols = [base] + [path[c] - base for c in CORE]
    X = np.nan_to_num(np.column_stack(cols), nan=0.0, posinf=0.0, neginf=0.0)
    pred = np.empty(len(y), dtype=np.float64)
    model_dir = OUT / "models" / name
    model_dir.mkdir(parents=True, exist_ok=True)
    for held in range(5):
        tr = folds != held
        va = folds == held
        model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        model.fit(X[tr], y[tr])
        pred[va] = model.predict(X[va])
        dump(model, model_dir / f"relative_core_fold{held}.joblib")
        print(f"  [trackb] {name} fold={held} rmse={rmse(pred[va], y[va]):.6f}", flush=True)
    return pred


def build_trackb_sg_props(frame: pd.DataFrame, truth: np.ndarray) -> dict[str, np.ndarray]:
    props_dir = OUT / "sg_props"
    props_dir.mkdir(parents=True, exist_ok=True)
    marker = props_dir / "SUMMARY.json"
    if marker.exists() and all((props_dir / f"{a}_sg_prop_d.npy").exists() for a in ARM_BASES):
        print("[props] load existing", flush=True)
        return {a: np.load(props_dir / f"{a}_sg_prop_d.npy") for a in ARM_BASES}

    path = {c: frame[c].to_numpy(np.float64) for c in CORE}
    folds = frame["fold"].to_numpy(np.int8)
    if not np.isfinite(np.column_stack(list(path.values()))).all():
        raise RuntimeError("core path arms non-finite")

    props: dict[str, np.ndarray] = {}
    rows = []
    for arm, base_path in ARM_BASES.items():
        base = np.load(base_path).astype(np.float64)
        if len(base) != len(frame):
            raise RuntimeError(f"{arm}: length mismatch")
        br = rmse(base, truth)

        if arm == "full249":
            # keep original full249 identity in A2 (user asked to replace warp/hmm/stride/gsn only)
            prop = base.copy()
            mode = "original_full249_oof"
        elif arm in PRIOR_MAP and PRIOR_MAP[arm].exists():
            prop = np.load(PRIOR_MAP[arm]).astype(np.float64)
            mode = f"reuse_prior_trackb:{PRIOR_MAP[arm]}"
            print(f"[props] {arm}: reuse prior TrackB", flush=True)
        else:
            print(f"[props] {arm}: fit relative_core", flush=True)
            prop = fit_relative_core(base, path, truth, folds, arm)
            mode = "trackb_relative_core_ridge100"

        props[arm] = prop.astype(np.float32)
        np.save(props_dir / f"{arm}_sg_prop_d.npy", props[arm])
        r = rmse(prop, truth)
        rows.append({"arm": arm, "mode": mode, "base_rmse": br, "sg_prop_rmse": r, "delta": r - br})
        print(f"[props] {arm}: base={br:.4f} prop={r:.4f} Δ={r-br:+.4f} ({mode})", flush=True)

    write_json(
        marker,
        {
            "protocol": PROTOCOL,
            "method": "TrackB relative_core for warp/hmm/stride/gs; full249 kept original",
            "core_path_arms": CORE,
            "arms": rows,
        },
    )
    return props


def _sidecar_one(payload):
    wid, s, e, hpath, a2_names = payload["wid"], payload["s"], payload["e"], payload["hpath"], payload["a2_names"]
    hw = pd.read_csv(hpath, usecols=["MD", "Z", "TVT_input"])
    tvt_in = pd.to_numeric(hw["TVT_input"], errors="coerce").to_numpy(np.float64)
    hidden = ~np.isfinite(tvt_in)
    if int(hidden.sum()) != e - s:
        raise RuntimeError(f"{wid}: hidden mismatch {hidden.sum()} vs {e-s}")
    md = finite_fill(pd.to_numeric(hw["MD"], errors="coerce").to_numpy(), 0.0)[hidden]
    z = finite_fill(pd.to_numeric(hw["Z"], errors="coerce").to_numpy(), 0.0)[hidden]
    names, block = a2_from_paths(payload["f249"], payload["warp"], payload["hmm"], payload["stride"], md, z)
    idx = [names.index(nm) for nm in a2_names]
    out = block[:, idx].astype(np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError(f"{wid}: non-finite A2")
    return wid, s, e, out


def build_a2_sidecars(props: dict[str, np.ndarray], frame: pd.DataFrame) -> Path:
    a2_root = OUT / "a2_trackb"
    side_dir = a2_root / "sidecars"
    side_dir.mkdir(parents=True, exist_ok=True)
    marker = a2_root / "SIDECAR_META.json"
    if marker.exists() and all((side_dir / f"a2_sidecar_outer{k}.npy").exists() for k in range(5)):
        print("[a2] sidecars exist", flush=True)
        return a2_root

    a2_names = json.loads(A2_TEMPLATE.read_text())
    wells = frame["well"].astype(str).to_numpy()
    order = pd.Series(wells)
    starts: dict[str, tuple[int, int]] = {}
    cursor = 0
    well_order = []
    for w, g in order.groupby(order, sort=False):
        starts[str(w)] = (cursor, cursor + len(g))
        well_order.append(str(w))
        cursor += len(g)

    hpaths = {}
    for wid in well_order:
        p = DATA / f"{wid}__horizontal_well.csv"
        if not p.exists():
            matches = sorted(DATA.glob(f"{wid}__*horizontal_well.csv"))
            if not matches:
                raise FileNotFoundError(wid)
            p = matches[0]
        hpaths[wid] = str(p)

    f249, warp, hmm, stride = props["full249"], props["warp"], props["hmm"], props["stride"]
    payloads = []
    for wid in well_order:
        s, e = starts[wid]
        payloads.append(
            {
                "wid": wid,
                "s": s,
                "e": e,
                "hpath": hpaths[wid],
                "a2_names": a2_names,
                "f249": f249[s:e],
                "warp": warp[s:e],
                "hmm": hmm[s:e],
                "stride": stride[s:e],
            }
        )

    print(f"[a2] build sidecars wells={len(well_order)} workers={WORKERS}", flush=True)
    mat = np.full((len(frame), len(a2_names)), np.nan, np.float32)
    done = 0
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=get_context("fork")) as ex:
        futs = [ex.submit(_sidecar_one, p) for p in payloads]
        for fut in as_completed(futs):
            _w, s, e, block = fut.result()
            mat[s:e] = block
            done += 1
            if done % 100 == 0 or done == len(well_order):
                print(f"  a2 {done}/{len(well_order)}", flush=True)
    if not np.isfinite(mat).all():
        raise RuntimeError("A2 NaNs")

    for outer in range(5):
        np.save(side_dir / f"a2_sidecar_outer{outer}.npy", mat)
    (a2_root / "a2_features.json").write_text(json.dumps(a2_names, indent=2) + "\n")
    write_json(
        marker,
        {
            "a2_names": a2_names,
            "path_mode": "trackb_relative_core_warp_hmm_stride__full249_original",
            "path_sources": {k: str(OUT / f"sg_props/{k}_sg_prop_d.npy") for k in ("full249", "warp", "hmm", "stride")},
            "protocol": PROTOCOL,
        },
    )
    return a2_root


def prepare_m2_from_gs(gs_prop: np.ndarray) -> Path:
    m2_root = OUT / "m2_from_gs_trackb"
    m2_root.mkdir(parents=True, exist_ok=True)
    nested = np.stack([gs_prop.astype(np.float32)] * 5, axis=0)
    np.save(m2_root / "m2_nested_by_outer.npy", nested)
    np.save(m2_root / "foldout.npy", gs_prop.astype(np.float32))
    write_json(
        m2_root / "SUMMARY.json",
        {
            "note": "M2 path = TrackB relative_core(gsn_d) broadcast to 5 outers",
            "source": str(OUT / "sg_props/gs_sg_prop_d.npy"),
            "shape_nested": list(nested.shape),
        },
    )
    return m2_root


def train_fold(fold: int, threads: int, a2_root: Path, m2_root: Path) -> dict:
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "cv/train_fg2_nupf_a2_m2_onefold_20260729.py"),
        "--fold",
        str(fold),
        "--out-root",
        str(OUT / "c_model"),
        "--upf-root",
        str(UPF_ROOT),
        "--a2-root",
        str(a2_root),
        "--m2-root",
        str(m2_root),
        "--threads",
        str(threads),
        "--n-estimators",
        "8000",
        "--early-stopping",
        "200",
    ]
    print(f"[train] fold={fold} threads={threads}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"fold {fold} rc={proc.returncode}")
    return {"fold": fold, "elapsed_s": time.time() - t0}


def assemble_c354(frame: pd.DataFrame) -> tuple[np.ndarray, dict]:
    pred = np.full(len(frame), np.nan, np.float64)
    fold_rows = []
    for fold in range(5):
        path = OUT / f"c_model/fold_{fold}/FG2_NUPF_A2_M2/oof_fold{fold}.parquet"
        d = pd.read_parquet(path)
        pos = pd.Series(np.arange(len(frame)), index=frame["id"].astype(str))
        idx = pos.reindex(d["id"].astype(str)).to_numpy()
        if np.isnan(idx).any():
            raise RuntimeError(f"fold{fold} id align fail")
        idx = idx.astype(np.int64)
        col = "pred" if "pred" in d.columns else "oof"
        pred[idx] = d[col].to_numpy(np.float64)
        mask = frame["fold"].to_numpy() == fold
        fold_rows.append({"fold": fold, "rmse": rmse(pred[mask], frame.loc[mask, "target"].to_numpy(np.float64))})
    if not np.isfinite(pred).all():
        raise RuntimeError("C354 OOF incomplete")
    oof_dir = OUT / "c_model/oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    np.save(oof_dir / "oof.npy", pred.astype(np.float32))
    truth = frame["target"].to_numpy(np.float64)
    orig = np.load(ORIG_C354).astype(np.float64)
    summary = {
        "experiment": "C354 TrackB relative_core sg_paths (A2: f249 orig + warp/hmm/stride RC; M2: gsn_d RC)",
        "protocol": PROTOCOL,
        "rmse": rmse(pred, truth),
        "baseline_c354_rmse": rmse(orig, truth),
        "delta_vs_baseline_c354": rmse(pred, truth) - rmse(orig, truth),
        "folds": fold_rows,
        "oof": str(oof_dir / "oof.npy"),
    }
    write_json(oof_dir / "SUMMARY.json", summary)
    write_json(OUT / "C354_SUMMARY.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return pred.astype(np.float64), summary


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


def postprocess_4arm(c354: np.ndarray, frame: pd.DataFrame) -> dict:
    """c354 + warp + hmm + gsn_ensemble (user request)."""
    names = ["c354_trackb", "warp", "hmm", "gsn_ensemble"]
    truth = frame["target"].to_numpy(np.float64)
    folds = frame["fold"].to_numpy(np.int8)
    raw = np.vstack(
        [
            c354.astype(np.float64),
            np.load(WARP_ARM).astype(np.float64),
            np.load(HMM_ARM).astype(np.float64),
            np.load(GSNE).astype(np.float64),
        ]
    )
    if raw.shape != (4, len(truth)) or not np.isfinite(raw).all():
        raise RuntimeError("arm alignment failed")
    arms = winsorize(raw)
    pred = np.empty_like(truth)
    rows = []
    initial = np.array([0.45, 0.15, 0.10, 0.30], np.float64)
    for held in range(5):
        valid = folds == held
        train = ~valid
        residual = arms[:, train] - truth[train][None, :]
        convex = solve_convex((residual @ residual.T) / train.sum())
        weights = solve_profiled(arms[:, train], truth[train], [initial, convex, np.full(4, 0.25)])
        coef = fit_cubic(weights @ arms[:, train], truth[train])
        pred[valid] = basis(weights @ arms[:, valid]) @ coef
        rows.append(
            {
                "held_fold": held,
                **{f"weight_{n}": float(w) for n, w in zip(names, weights)},
                "cubic_coef": coef.tolist(),
                "valid_rmse": rmse(pred[valid], truth[valid]),
            }
        )
        print(f"[post] held={held} cv={rows[-1]['valid_rmse']:.6f} w={weights}", flush=True)

    formal = rmse(pred, truth)
    np.save(OUT / "joint_weight_cubic_outer_oof.npy", pred.astype(np.float32))
    pd.DataFrame(rows).to_csv(OUT / "fold_weights.csv", index=False)

    full_w = solve_profiled(
        arms, truth, [initial, np.mean([[r[f"weight_{n}"] for n in names] for r in rows], 0), np.full(4, 0.25)]
    )
    full_c = fit_cubic(full_w @ arms, truth)
    full_pred = basis(full_w @ arms) @ full_c
    full_rmse = rmse(full_pred, truth)
    standalone = {n: rmse(raw[i], truth) for i, n in enumerate(names)}

    summary = {
        "protocol": PROTOCOL,
        "method": "Winsor(k=1.25) + held-fold convex weights + odd cubic",
        "arms": names,
        "arm_sources": {
            "c354_trackb": str(OUT / "c_model/oof/oof.npy"),
            "warp": str(WARP_ARM),
            "hmm": str(HMM_ARM),
            "gsn_ensemble": str(GSNE),
        },
        "formal_outer_rmse": formal,
        "fullfit_diagnostic_rmse": full_rmse,
        "ref_cv609_d": REF_CV609,
        "delta_vs_cv609_d": formal - REF_CV609,
        "standalone_rmse": standalone,
        "fold_rows": rows,
        "fullfit_weights": {n: float(w) for n, w in zip(names, full_w)},
        "fullfit_cubic": full_c.tolist(),
        "note_fullfit": "diagnostic only; formal CV is held-fold outer",
    }
    write_json(OUT / "POSTPROCESS_SUMMARY.json", summary)
    print(
        json.dumps(
            {k: summary[k] for k in ("formal_outer_rmse", "delta_vs_cv609_d", "standalone_rmse", "fullfit_diagnostic_rmse")},
            indent=2,
        ),
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "props", "a2", "train", "assemble", "post"), default="all")
    ap.add_argument("--fold-threads", type=int, default=25)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if sha256(FOLD_CSV) != EXPECTED_FOLD_SHA:
        raise RuntimeError("fold map sha mismatch")

    # need CORE columns for TrackB; keep full frame for A2/train align
    frame = pd.read_parquet(CANON)
    truth = frame["target"].to_numpy(np.float64)

    props = None
    if args.stage in ("all", "props", "a2"):
        props = build_trackb_sg_props(frame, truth)

    a2_root = m2_root = None
    if args.stage in ("all", "a2"):
        if props is None:
            props = {a: np.load(OUT / f"sg_props/{a}_sg_prop_d.npy") for a in ARM_BASES}
        a2_root = build_a2_sidecars(props, frame)
        m2_root = prepare_m2_from_gs(props["gs"])

    if args.stage in ("all", "train"):
        a2_root = a2_root or (OUT / "a2_trackb")
        m2_root = m2_root or (OUT / "m2_from_gs_trackb")
        (OUT / "c_model").mkdir(parents=True, exist_ok=True)
        pending = [f for f in range(5) if not (OUT / f"c_model/fold_{f}/SUMMARY.json").exists()]
        if pending:
            print(f"[train] pending folds {pending} parallel threads/fold={args.fold_threads}", flush=True)
            with ProcessPoolExecutor(max_workers=len(pending), mp_context=get_context("spawn")) as ex:
                futs = {ex.submit(train_fold, f, args.fold_threads, a2_root, m2_root): f for f in pending}
                for fut in as_completed(futs):
                    print(json.dumps(fut.result(), indent=2), flush=True)

    c354 = None
    if args.stage in ("all", "assemble", "post"):
        if (OUT / "c_model/oof/oof.npy").exists() and args.stage == "post":
            c354 = np.load(OUT / "c_model/oof/oof.npy").astype(np.float64)
        else:
            c354, _ = assemble_c354(frame)

    if args.stage in ("all", "post"):
        if c354 is None:
            c354 = np.load(OUT / "c_model/oof/oof.npy").astype(np.float64)
        post = postprocess_4arm(c354, frame)
        post["elapsed_s"] = time.time() - t0
        write_json(OUT / "SUMMARY.json", post)
        (OUT / "RETRO.md").write_text(
            "\n".join(
                [
                    "# RETRO — C354 TrackB relative_core sg_paths + 4-arm postprocess",
                    "",
                    f"- protocol: `{PROTOCOL}`",
                    "- A2: full249=original; warp/hmm/stride=TrackB relative_core",
                    "- M2: gs=TrackB relative_core(gsn_d)",
                    "- blend arms: c354_trackb + warp + hmm + gsn_ensemble",
                    f"- C354 standalone: see C354_SUMMARY.json",
                    f"- **formal CV: {post['formal_outer_rmse']:.6f}**",
                    f"- ref CV6.09 D: {REF_CV609:.6f} (Δ={post['delta_vs_cv609_d']:+.6f})",
                    f"- fullfit diagnostic: {post['fullfit_diagnostic_rmse']:.6f}",
                ]
            )
            + "\n"
        )
        print("=== FINAL ===", flush=True)
        print(json.dumps(post, indent=2), flush=True)


if __name__ == "__main__":
    main()
