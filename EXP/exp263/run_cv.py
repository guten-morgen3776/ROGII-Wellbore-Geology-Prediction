#!/usr/bin/env python3
"""exp263: WARP-lite residual-rate corrector — honest 773-well CV.

Faithful port of the E132 WARP-lite deployment artifact
(pub_nb/rogii-e132-warp-lite-residual-rate.zip). The MECHANISM is imported
byte-for-byte from warp_lite_core.py (build_well_rows / typewell_alignment_
features / make_model / bounded_correction). We only change:

  * DATA SOURCE : 773 train wells (input/train/*.csv), eval zone = TVT_input NaN
  * BASE        : persistence (last_known_tvt), a fully self-contained control.
                  Its pooled RMSE MUST reproduce 15.9099 (exp001) — that is the
                  harness-correctness check demanded by CLAUDE.md.

WARP-lite therefore becomes a standalone TVT predictor
    pred = carry + weight * cap * tanh( cumsum(rate * dmd) / cap )
with `rate` the well-isolated 5-fold GroupKFold OOF of the residual-rate model.

We report the deployment policy (sg15/cap12/w0.25, |move|<=3ft) AND the full
policy grid (smooth x cap x weight, incl weight=1.0) so the throttle-vs-standalone
picture is explicit.
"""
import os
import sys
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import warp_lite_core as wl  # faithful, unmodified port

ROOT = HERE.parents[1]
TRAIN = ROOT / "input" / "train"
N_JOBS = 8
N_SPLITS = 5


def build_one(hw_path):
    """Build WARP-lite features for one train well over its eval zone.

    Reuses the artifact's build_well_rows unchanged by feeding it an `aligned`
    frame (well/row_idx/id/base/tvt_true) and test_dir=input/train.
    """
    well = Path(hw_path).stem.replace("__horizontal_well", "")
    hw = pd.read_csv(hw_path)
    tvt_in = pd.to_numeric(hw["TVT_input"], errors="coerce").to_numpy(float)
    tvt = pd.to_numeric(hw["TVT"], errors="coerce").to_numpy(float)
    known = np.flatnonzero(np.isfinite(tvt_in))
    eval_rows = np.flatnonzero(~np.isfinite(tvt_in))
    if len(known) == 0 or len(eval_rows) == 0:
        return None
    last_known_tvt = float(tvt_in[known[-1]])
    aligned = pd.DataFrame(
        {
            "well": str(well),
            "row_idx": eval_rows.astype(int),
            "id": [f"{well}_{int(r)}" for r in eval_rows],
            "base": last_known_tvt,  # persistence control
            "tvt_true": tvt[eval_rows],
        }
    )
    try:
        return wl.build_well_rows(str(well), aligned, TRAIN, "base")
    except Exception as exc:  # pragma: no cover
        return ("ERR", well, repr(exc)[:200])


def main():
    t0 = time.time()
    files = sorted(glob.glob(str(TRAIN / "*__horizontal_well.csv")))
    print(f"wells: {len(files)}", flush=True)

    out = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(build_one)(f) for f in files)
    errs = [r for r in out if isinstance(r, tuple)]
    frames = [r for r in out if isinstance(r, pd.DataFrame)]
    for e in errs:
        print("BUILD ERR", e, flush=True)
    print(f"built {len(frames)} wells, {len(errs)} errors, "
          f"feat build {time.time()-t0:.0f}s", flush=True)

    frame = pd.concat(frames, ignore_index=True)
    frame.index = np.arange(len(frame))
    cols = wl.feature_columns(frame)
    print(f"rows {len(frame)}, features {len(cols)}", flush=True)

    mat = frame[cols].to_numpy(float)
    if not np.isfinite(mat).all():
        bad = [c for c in cols if not np.isfinite(frame[c].to_numpy(float)).all()]
        print("WARN non-finite features:", bad, flush=True)

    groups = frame["well"].to_numpy()
    gkf = GroupKFold(n_splits=N_SPLITS)
    oof = np.full(len(frame), np.nan)
    fold_id = np.full(len(frame), -1, dtype=int)
    for fold, (tr, va) in enumerate(gkf.split(frame.index.to_numpy(), groups=groups)):
        tr_mask = np.zeros(len(frame), bool)
        tr_mask[tr] = True
        va_mask = np.zeros(len(frame), bool)
        va_mask[va] = True
        pred, _ = wl.fit_predict(frame, tr_mask, va_mask, cols, seed=132 + fold)
        oof[va] = pred
        fold_id[va] = fold
        print(f"fold {fold}: train {int(tr_mask.sum())} valid {int(va_mask.sum())} "
              f"valid_wells {frame.loc[va_mask,'well'].nunique()}  "
              f"{time.time()-t0:.0f}s", flush=True)
    assert np.isfinite(oof).all(), "OOF rate incomplete"

    base = frame["base"].to_numpy(float)
    truth = frame["tvt_true"].to_numpy(float)
    base_rmse = wl.rmse(truth, base)
    print(f"\nBASE (persistence) pooled RMSE = {base_rmse:.4f}  "
          f"(exp001 anchor 15.9099)", flush=True)

    # full policy grid
    grid = {}
    corr_cache = {}
    for smooth in (15, 31, 63):
        for cap in (4.0, 8.0, 12.0):
            corr = wl.bounded_correction(frame, oof, smoothing_window=smooth, cap=cap)
            corr_cache[(smooth, cap)] = corr
            for w in (0.25, 0.5, 0.75, 1.0):
                pred = base + w * corr
                grid[f"smooth{smooth}_cap{cap:g}_w{w:g}"] = float(wl.rmse(truth, pred))

    deploy_key = "smooth15_cap12_w0.25"
    deploy = grid[deploy_key]
    best_key = min(grid, key=grid.get)
    print(f"DEPLOY policy (sg15/cap12/w0.25) pooled = {deploy:.4f}  "
          f"(gain {base_rmse-deploy:+.4f})", flush=True)
    print(f"BEST grid = {best_key}: {grid[best_key]:.4f}  "
          f"(gain {base_rmse-grid[best_key]:+.4f})", flush=True)

    # per-well diagnostics for deploy + best (uses artifact's score_candidate)
    full = np.ones(len(frame), bool)

    def parse_key(k):
        s = int(k.split("smooth")[1].split("_")[0])
        c = float(k.split("cap")[1].split("_")[0])
        w = float(k.split("_w")[1])
        return s, c, w

    diag = {}
    for label, key in (("deploy", deploy_key), ("best", best_key)):
        s, c, w = parse_key(key)
        pred = base + w * corr_cache[(s, c)]
        diag[label] = wl.score_candidate(frame, pred, full, key)

    # per-fold RMSE at deploy for variance context
    s, c, w = parse_key(deploy_key)
    pred_deploy = base + w * corr_cache[(s, c)]
    fold_rmse = {}
    for fold in range(N_SPLITS):
        m = fold_id == fold
        fold_rmse[fold] = dict(
            base=float(wl.rmse(truth[m], base[m])),
            deploy=float(wl.rmse(truth[m], pred_deploy[m])),
        )

    res = dict(
        base_persistence=float(base_rmse),
        deploy_sg15_cap12_w025=float(deploy),
        best_key=best_key,
        best_rmse=float(grid[best_key]),
        grid=grid,
        diag=diag,
        fold_rmse=fold_rmse,
        n_rows=int(len(frame)),
        n_wells=int(frame["well"].nunique()),
        n_features=len(cols),
        feature_cols=cols,
        build_errors=[list(e) for e in errs],
        runtime_s=time.time() - t0,
    )
    (HERE / "res_773cv.json").write_text(json.dumps(res, indent=2))

    # persist OOF for later blend/correlation work (compact)
    well_codes, well_index = pd.factorize(frame["well"].to_numpy())
    np.savez_compressed(
        HERE / "oof_773.npz",
        oof_rate=oof.astype(np.float32),
        base=base.astype(np.float32),
        truth=truth.astype(np.float32),
        pred_deploy=pred_deploy.astype(np.float32),
        fold_id=fold_id.astype(np.int8),
        well_code=well_codes.astype(np.int32),
        well_index=np.asarray(well_index, dtype=object),
        row_idx=frame["row_idx"].to_numpy(np.int32),
    )
    print("saved res_773cv.json, oof_773.npz", flush=True)

    _plot(res, base, truth, corr_cache, grid)
    print(f"DONE {time.time()-t0:.0f}s", flush=True)
    return res


def _plot(res, base, truth, corr_cache, grid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for fp in [
        "/Users/aokitenju/.pyenv/versions/3.12.8/lib/python3.12/site-packages/"
        "japanize_matplotlib/fonts/ipaexg.ttf",
    ] + glob.glob(str(Path.home() / ".pyenv/versions/*/lib/*/site-packages/"
                       "japanize_matplotlib/fonts/ipaexg.ttf")):
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break

    base_rmse = res["base_persistence"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))

    # (a) weight sweep at cap12 for each smoothing
    for smooth, color in zip((15, 31, 63), ("#c0392b", "#2980b9", "#27ae60")):
        ws = [0.25, 0.5, 0.75, 1.0]
        ys = [grid[f"smooth{smooth}_cap12_w{w:g}"] for w in ws]
        ax[0].plot(ws, ys, "o-", color=color, label=f"SG窓={smooth}")
    ax[0].axhline(base_rmse, ls="--", color="gray", label=f"persistence {base_rmse:.3f}")
    ax[0].axvline(0.25, ls=":", color="k", alpha=0.5)
    ax[0].set_xlabel("weight (デプロイ既定=0.25)")
    ax[0].set_ylabel("pooled RMSE (773井 honest CV)")
    ax[0].set_title("WARP-lite: cap12 での weight 掃引")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    # (b) key configs bar
    keys = ["base", "deploy\nsg15/cap12/w0.25", f"best\n{res['best_key']}"]
    vals = [base_rmse, res["deploy_sg15_cap12_w025"], res["best_rmse"]]
    colors = ["#95a5a6", "#e67e22", "#c0392b"]
    b = ax[1].bar(keys, vals, color=colors)
    for rect, v in zip(b, vals):
        ax[1].text(rect.get_x() + rect.get_width() / 2, v + 0.05, f"{v:.3f}",
                   ha="center", va="bottom", fontsize=10)
    ax[1].set_ylabel("pooled RMSE")
    ax[1].set_ylim(0, base_rmse * 1.12)
    ax[1].set_title("base(persistence) vs WARP-lite 補正")
    ax[1].grid(alpha=0.3, axis="y")

    fig.suptitle("exp263  WARP-lite residual-rate  honest 773-well CV "
                 "(base=persistence)", fontsize=13)
    fig.tight_layout()
    fig.savefig(HERE / "exp263_773cv.png", dpi=130)
    print("saved exp263_773cv.png", flush=True)


if __name__ == "__main__":
    main()
