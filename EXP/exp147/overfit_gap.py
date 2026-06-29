"""
exp147 — overfitting A/B: 6-stage (exp144 full64) vs 5-stage (exp147, deepest pool removed).
The user's stated goal for removing the pool was to cut params and REDUCE OVERFITTING, so measure the
generalization gap directly: per fold, pooled TVT RMSE on TRAIN wells vs VAL wells (val = honest CV).
Same GroupKFold(5) split for both arches (identical cache order), same train-well subsample.

Out: gap_numbers.json
Run: EXP/exp008/.venv/bin/python EXP/exp147/overfit_gap.py
"""
import os, sys, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np, joblib, torch
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "EXP" / "exp137")); sys.path.insert(0, str(HERE))
import u2net_core as U          # noqa: E402
from model5 import SCA_U2Net_Reg_5  # noqa: E402

CACHE = ROOT / "EXP" / "exp144" / "features_cache_aug.pkl"
DEV = U.DEVICE
RNG = np.random.default_rng(0)
N_TRAIN_SAMPLE = 155   # match val fold size for a symmetric gap estimate


def pooled_tvt_rmse(model, mean, std, wells):
    tt, pp = [], []
    for d in wells:
        pred = U.predict_well_oof(model, d, mean, std, DEV, 512, 256) + d["last_tvt"]
        tt.append(d["target"] + d["last_tvt"]); pp.append(pred)
    return float(np.sqrt(np.mean((np.concatenate(tt) - np.concatenate(pp)) ** 2)))


def run_arch(name, ckpt_dir, norm_path, model_factory, folds):
    norm = joblib.load(norm_path); mean, std = norm["mean"], norm["std"]
    per_fold = []
    for fold, (tr_idx, va_idx, tr_samp) in enumerate(folds):
        model = model_factory().to(DEV)
        model.load_state_dict(torch.load(Path(ckpt_dir) / f"fold{fold}.pt", map_location=DEV, weights_only=True))
        model.eval()
        val_rmse = pooled_tvt_rmse(model, mean, std, va_idx)
        train_rmse = pooled_tvt_rmse(model, mean, std, tr_samp)
        per_fold.append({"fold": fold, "train_rmse": train_rmse, "val_rmse": val_rmse,
                         "gap": val_rmse - train_rmse})
        print(f"  [{name}] fold{fold}: train={train_rmse:.3f}  val={val_rmse:.3f}  gap={val_rmse-train_rmse:+.3f}", flush=True)
        model.cpu(); del model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    mtr = float(np.mean([p["train_rmse"] for p in per_fold]))
    mva = float(np.mean([p["val_rmse"] for p in per_fold]))
    return {"per_fold": per_fold, "mean_train_rmse": mtr, "mean_val_rmse": mva, "mean_gap": mva - mtr}


def main():
    wd = joblib.load(CACHE)
    wids = np.array([d["wid"] for d in wd])
    gkf = GroupKFold(5)
    folds = []
    for tr, va in gkf.split(np.arange(len(wd)), groups=wids):
        tr_samp_idx = RNG.choice(tr, min(N_TRAIN_SAMPLE, len(tr)), replace=False)
        folds.append(([wd[i] for i in tr], [wd[i] for i in va], [wd[i] for i in tr_samp_idx]))
    # note: tr stored but unused (we use the sample); kept for clarity
    folds = [(None, va, samp) for (_, va, samp) in folds]

    cfg = U.UNetRegConfig(in_ch=64)
    print("=== 6-stage (exp144 full64) ===", flush=True)
    r6 = run_arch("6-stage", ROOT / "EXP/exp144/retrain/full64", ROOT / "EXP/exp144/retrain/full64/norm.pkl",
                  lambda: U.SCA_U2Net_Reg(cfg), folds)
    print("=== 5-stage (exp147 pool removed) ===", flush=True)
    r5 = run_arch("5-stage", HERE / "retrain/pool5_full64", HERE / "retrain/pool5_full64/norm.pkl",
                  lambda: SCA_U2Net_Reg_5(cfg), folds)

    out = {"note": "pooled TVT RMSE on sampled train wells vs val wells, same GroupKFold(5) split & "
                   "same train subsample for both arches. gap = val - train = generalization gap.",
           "n_train_sample_per_fold": N_TRAIN_SAMPLE,
           "6stage_params": 399477, "5stage_params": 331311,
           "6stage": r6, "5stage": r5,
           "gap_change_5_minus_6": r5["mean_gap"] - r6["mean_gap"],
           "val_change_5_minus_6": r5["mean_val_rmse"] - r6["mean_val_rmse"],
           "train_change_5_minus_6": r5["mean_train_rmse"] - r6["mean_train_rmse"]}
    json.dump(out, open(HERE / "gap_numbers.json", "w"), indent=2)
    print(f"\n{'='*66}")
    print(f"  6-stage: train {r6['mean_train_rmse']:.3f}  val {r6['mean_val_rmse']:.3f}  gap {r6['mean_gap']:+.3f}")
    print(f"  5-stage: train {r5['mean_train_rmse']:.3f}  val {r5['mean_val_rmse']:.3f}  gap {r5['mean_gap']:+.3f}")
    print(f"  -> gap change (5-6) = {out['gap_change_5_minus_6']:+.3f} ft  (negative = LESS overfitting)")
    print(f"  -> val change (5-6) = {out['val_change_5_minus_6']:+.3f} ft  (negative = better generalization)")
    print(f"{'='*66}", flush=True)


if __name__ == "__main__":
    main()
