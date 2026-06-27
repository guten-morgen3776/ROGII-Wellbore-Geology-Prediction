"""
exp137 — SCA-U2Net CV (local) using the published trained weights.

!!! WARNING: the pooled CV printed by THIS script (8.3188) is LEAKY, do not use it. !!!
A cross-fold diagnostic proved that `GroupKFold(5).split(groups=wids)` here does NOT
reproduce the partition the 5 shipped models were trained on (recovered true fold sizes
[178,158,118,129,190] != GroupKFold's ~[155]*5). So ~80% of wells get predicted by a
model that TRAINED on them => 8.32 is leak-optimistic.
==> The LEAK-FREE honest CV = 10.7590, computed by `recover_honest.py` (run that instead).
This file is kept to document how the leak was found.

exp137 — SCA-U2Net honest CV (local) using the published trained weights.

What this does
--------------
The public notebook `pub_nb/rogii-sca-u2net.ipynb` trains 5 GroupKFold(5) fold models
and reports CV RMSE(TVT) = 9.5521. We were given ONLY the trained weights
(`sca-u2net-artifacts.zip` -> EXP/exp137/artifacts/) and want to reproduce that
honest OOF CV locally, on the full 773 train wells, with no leakage.

Honesty argument
----------------
- Each fold model k was trained with GroupKFold(5); it never saw its own val-fold wells.
- We predict every well with the model of the fold where that well was in *validation*
  (GroupKFold's wid->fold map is unique given the wid SET, independent of array order).
  => the NN never trained on the well it predicts (no target leak at the model level).
- Features are built EXACTLY as in the notebook (spatial imputers from all 773 wells,
  self-well excluded via `self_wid`). This is the only faithful way to evaluate the
  *frozen* weights: changing imputer construction would shift the feature distribution
  away from what the weights were trained on. The features never use the target well's
  own eval-zone TVT/formation (self excluded), so there is no target leak in features.
- Residual caveat (documented, NOT a target leak): during CV a val well can find another
  val well among its spatial neighbors, whereas at deploy a test well draws neighbors
  only from train. This is second-order (val wells are a random subset, ~symmetric noise),
  same offset-UK construction the project already accepts (exp106 etc.).

Sanity check
------------
Flat-persistence pooled RMSE over the retained eval set must equal exp001's 15.9099
(CLAUDE.md), confirming the aggregation matches the official 773-well CV harness.

Run:
    EXP/exp008/.venv/bin/python EXP/exp137/cv_local.py
"""

import os
# Limit BLAS / numba oversubscription inside spawned workers BEFORE importing numpy-heavy libs.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import u2net_core as U

TRAIN_DIR = U.CFG.dataset_path / "train"
FEAT_CACHE = HERE / "features_cache.pkl"
OOF_CSV = HERE / "oof_honest.csv"
PLOT_PNG = HERE / "honest_cv.png"
N_SPLITS = 5


# ---------------------------------------------------------------------------
# Feature building (spawn-safe parallel, order-preserving, None-filtered)
# ---------------------------------------------------------------------------
def build_features_parallel(n_jobs=None):
    if FEAT_CACHE.exists():
        print(f"[feat] loading cache {FEAT_CACHE}")
        return joblib.load(FEAT_CACHE)

    hw_paths = sorted(TRAIN_DIR.glob("*__horizontal_well.csv"))
    all_wids = [p.stem.replace("__horizontal_well", "") for p in hw_paths]
    print(f"[feat] building spatial imputers from {len(all_wids)} wells ...")
    t0 = time.time()
    fi = U.FormationPlaneKNN(all_wids, TRAIN_DIR)
    di = U.DenseANCCImputer(all_wids, TRAIN_DIR)
    print(f"[feat] imputers built in {time.time()-t0:.0f}s")

    args = []
    for hw_p in hw_paths:
        wid = hw_p.stem.replace("__horizontal_well", "")
        tw_p = TRAIN_DIR / f"{wid}__typewell.csv"
        if tw_p.exists():
            args.append((str(hw_p), str(tw_p)))

    n_jobs = n_jobs or U.NCPU
    print(f"[feat] building features for {len(args)} wells (n_jobs={n_jobs}, spawn) ...")
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_jobs, initializer=U._init_worker, initargs=(fi, di)) as pool:
        raw = pool.starmap(U._build_one_well_safe, args, chunksize=4)
    results = [r for r in raw if r is not None]
    print(f"[feat] built {len(results)}/{len(args)} wells in {time.time()-t0:.0f}s")

    joblib.dump(results, FEAT_CACHE, compress=3)
    print(f"[feat] cached -> {FEAT_CACHE}")
    return results


# ---------------------------------------------------------------------------
# Honest OOF inference
# ---------------------------------------------------------------------------
def load_fold_models(device):
    norm = joblib.load(U.NORM_FILE)
    mean, std = norm["mean"].astype(np.float32), norm["std"].astype(np.float32)
    models = []
    for f in range(N_SPLITS):
        m = U.SCA_U2Net_Reg(U.UCFG)
        ckpt = Path(U.MODEL_DIR) / f"sca_u2net_fold{f}.pt"
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        m.eval()
        models.append(m)
    print(f"[model] loaded {len(models)} fold models; norm mean/std dim={mean.shape}")
    return models, mean, std


def run_honest_cv(well_data, models, mean, std, device, apply_sg=False):
    wids = np.array([d["wid"] for d in well_data])
    n = len(well_data)
    gkf = GroupKFold(n_splits=N_SPLITS)

    oof = {}                # wid -> pred delta (np.float32)
    fold_of = {}            # wid -> fold
    for fold, (_, va_idx) in enumerate(gkf.split(np.arange(n), groups=wids)):
        model = models[fold].to(device)
        for i in va_idx:
            d = well_data[i]
            pred_delta = U.predict_well_oof(model, d, mean, std, device,
                                            U.TRCFG.window_size, U.TRCFG.stride)
            if apply_sg:
                pred_delta = U.postprocess_predictions(pred_delta, d["md_since"], apply_sg=True)
            oof[d["wid"]] = pred_delta.astype(np.float32)
            fold_of[d["wid"]] = fold
        model.cpu()
        print(f"[oof] fold {fold}: predicted {len(va_idx)} val wells")
    return oof, fold_of


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def pooled_rmse(true_arr, pred_arr):
    t = np.concatenate(true_arr); p = np.concatenate(pred_arr)
    return float(np.sqrt(np.mean((t - p) ** 2)))


def main():
    device = U.DEVICE
    print("=" * 70)
    print(f" exp137 SCA-U2Net honest CV (device={device})")
    print("=" * 70)

    well_data = build_features_parallel()
    print(f"[main] retained wells: {len(well_data)}")
    n_eval = sum(d["features"].shape[0] for d in well_data)
    print(f"[main] total eval points: {n_eval:,}")

    models, mean, std = load_fold_models(device)
    oof, fold_of = run_honest_cv(well_data, models, mean, std, device, apply_sg=False)

    # ---- pooled metrics (honest OOF) ----
    true_tvt, pred_tvt, persist_tvt = [], [], []
    rows = []
    per_well = []
    for d in well_data:
        wid = d["wid"]
        last = d["last_tvt"]
        tgt = d["target"]                  # = true_tvt - last
        tt = tgt + last
        pp = oof[wid] + last
        true_tvt.append(tt); pred_tvt.append(pp)
        persist_tvt.append(np.full_like(tt, last))  # flat persistence = last_tvt
        rmse_w = float(np.sqrt(np.mean((tt - pp) ** 2)))
        per_well.append((wid, fold_of[wid], rmse_w, len(tgt)))
        for i in range(len(tgt)):
            rows.append({"wid": wid, "fold": fold_of[wid], "idx": i,
                         "md_since": float(d["md_since"][i]),
                         "true_tvt": float(tt[i]), "pred_tvt": float(pp[i]),
                         "last_tvt": float(last)})

    cv_tvt = pooled_rmse(true_tvt, pred_tvt)
    persist = pooled_rmse(true_tvt, persist_tvt)

    print("\n" + "=" * 70)
    print(f" HONEST CV RMSE (TVT, pooled, no-SG): {cv_tvt:.4f}")
    print(f" Reported notebook CV (TVT):          9.5521")
    print(f" SANITY flat-persistence pooled:      {persist:.4f}  (target 15.9099)")
    print("=" * 70)

    # per-fold breakdown
    print("\n[fold breakdown]")
    for f in range(N_SPLITS):
        tt = [t for (wid, fo, *_), t in zip(per_well, true_tvt) if fo == f]
        pp = [p for (wid, fo, *_), p in zip(per_well, pred_tvt) if fo == f]
        if tt:
            r = pooled_rmse(tt, pp)
            nw = sum(1 for w in per_well if w[1] == f)
            print(f"  fold {f}: {nw} wells, pooled TVT RMSE = {r:.4f}")

    # also report SG-smoothed variant (matches test-time post-proc) for reference
    oof_sg, _ = run_honest_cv(well_data, models, mean, std, device, apply_sg=True)
    pred_tvt_sg = [oof_sg[d["wid"]] + d["last_tvt"] for d in well_data]
    cv_tvt_sg = pooled_rmse(true_tvt, pred_tvt_sg)
    print(f"\n[ref] HONEST CV with Savitzky-Golay post-proc: {cv_tvt_sg:.4f}")

    # ---- save OOF + per-well ----
    pd.DataFrame(rows).to_csv(OOF_CSV, index=False)
    pw = pd.DataFrame(per_well, columns=["wid", "fold", "rmse_tvt", "n_eval"]).sort_values(
        "rmse_tvt", ascending=False)
    pw.to_csv(HERE / "per_well_rmse.csv", index=False)
    print(f"[save] {OOF_CSV.name}, per_well_rmse.csv")
    print("\n[worst 10 wells]")
    for _, r in pw.head(10).iterrows():
        print(f"  {r.wid} fold{int(r.fold)}: RMSE={r.rmse_tvt:.2f} (n={int(r.n_eval)})")

    _make_plot(true_tvt, pred_tvt, per_well, cv_tvt, persist, cv_tvt_sg)
    print(f"[save] {PLOT_PNG.name}")
    return cv_tvt


def _make_plot(true_tvt, pred_tvt, per_well, cv_tvt, persist, cv_tvt_sg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa
    except Exception:
        pass

    tt = np.concatenate(true_tvt); pp = np.concatenate(pred_tvt)
    err = pp - tt
    rmses = np.array([w[2] for w in per_well])

    fig, ax = plt.subplots(2, 2, figsize=(13, 10))

    # (1) true vs pred scatter (subsample)
    idx = np.random.RandomState(0).choice(len(tt), size=min(20000, len(tt)), replace=False)
    ax[0, 0].scatter(tt[idx], pp[idx], s=3, alpha=0.25)
    lo, hi = np.percentile(tt, [0.5, 99.5])
    ax[0, 0].plot([lo, hi], [lo, hi], "r-", lw=1)
    ax[0, 0].set_xlabel("true TVT"); ax[0, 0].set_ylabel("pred TVT")
    ax[0, 0].set_title(f"honest OOF: true vs pred (CV={cv_tvt:.3f})")

    # (2) error histogram
    ax[0, 1].hist(np.clip(err, -40, 40), bins=80, color="steelblue")
    ax[0, 1].axvline(0, color="r", lw=1)
    ax[0, 1].set_xlabel("pred - true (ft)"); ax[0, 1].set_ylabel("count")
    ax[0, 1].set_title(f"残差ヒストグラム  std={err.std():.2f}ft")

    # (3) per-well RMSE distribution
    ax[1, 0].hist(np.clip(rmses, 0, 60), bins=60, color="darkorange")
    ax[1, 0].axvline(np.median(rmses), color="b", lw=1, label=f"median={np.median(rmses):.2f}")
    ax[1, 0].set_xlabel("per-well TVT RMSE (ft)"); ax[1, 0].set_ylabel("wells")
    ax[1, 0].set_title("井戸別RMSE分布 (fat tail)")
    ax[1, 0].legend()

    # (4) summary bars
    labels = ["persistence\n(sanity)", "U2Net honest\n(no-SG)", "U2Net honest\n(+SG)", "reported\n9.5521"]
    vals = [persist, cv_tvt, cv_tvt_sg, 9.5521]
    colors = ["gray", "seagreen", "mediumseagreen", "lightgray"]
    bars = ax[1, 1].bar(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        ax[1, 1].text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.3f}", ha="center", fontsize=9)
    ax[1, 1].set_ylabel("pooled TVT RMSE (ft)")
    ax[1, 1].set_title("honest CV サマリ")
    ax[1, 1].axhline(15.9099, color="gray", ls=":", lw=1)

    fig.suptitle("exp137 SCA-U2Net honest OOF CV (frozen公開重み, 773井, leak-free)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(PLOT_PNG, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
