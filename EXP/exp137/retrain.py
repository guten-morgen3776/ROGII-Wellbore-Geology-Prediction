"""
exp137 add-on — RETRAIN SCA-U2Net with a refined feature subset, clean honest CV.

Why: ablation on the frozen weights showed 40/56 features are ~unused and removing the
25 individually-harmful ones drops the frozen honest CV 10.76 -> 10.22 (but that subset was
chosen on the eval wells = mildly optimistic). This script does the proper test: RETRAIN
5-fold on the refined subset with a fold split WE control, so each val well is predicted by a
model that never trained on it => honest CV is clean (no fold-recovery needed).

A/B:
  full56   : all 56 features  (CONTROL — checks our training harness reproduces ~10.76)
  keep_pos : drop features with ablation dImp<0 (keep 31) — the refined set

Selection-bias note: the feature ranking comes from the global frozen-model ablation
(feat_importance.npy), applied once (same practical protocol as exp075 HGB pruning).
Mild optimism possible; the CONTROL vs refined A/B (identical split+harness) isolates the
genuine pruning effect.

Run:  EXP/exp008/.venv/bin/python EXP/exp137/retrain.py
Resumable: existing fold checkpoints under retrain/<tag>/ are reused.
"""
import os, sys, time, json
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np, pandas as pd, joblib, torch
from sklearn.model_selection import GroupKFold
sys.path.insert(0, str(Path(__file__).resolve().parent))
import u2net_core as U

HERE = Path(__file__).resolve().parent
OUT = HERE / "retrain"; OUT.mkdir(exist_ok=True)
DEV = U.DEVICE
N_SPLITS = 5


def slice_well_data(well_data, keep_idx):
    keep = np.array(keep_idx, int)
    out = []
    for d in well_data:
        dd = dict(d)
        dd["features"] = d["features"][:, keep].copy()
        out.append(dd)
    return out


def train_variant(tag, well_data_full, keep_idx, cfg_t):
    keep_idx = list(keep_idx)
    K = len(keep_idx)
    vdir = OUT / tag; vdir.mkdir(exist_ok=True)
    print(f"\n{'='*64}\n[{tag}] K={K} features\n{'='*64}", flush=True)

    wd = slice_well_data(well_data_full, keep_idx)
    wids = np.array([d["wid"] for d in wd])
    n = len(wd)

    # global norm stats on the subset
    cat = np.concatenate([d["features"] for d in wd], 0)
    mean = cat.mean(0).astype(np.float32)
    std = np.maximum(cat.std(0), 1e-6).astype(np.float32)
    del cat
    joblib.dump({"mean": mean, "std": std, "keep_idx": keep_idx,
                 "feat_names": [U.FEATURE_NAMES[i] for i in keep_idx]}, vdir / "norm.pkl")

    cfg_u = U.UNetRegConfig(in_ch=K)
    gkf = GroupKFold(n_splits=N_SPLITS)
    oof = {}
    fold_rmse = []
    for fold, (tr, va) in enumerate(gkf.split(np.arange(n), groups=wids)):
        ckpt = vdir / f"fold{fold}.pt"
        train_data = [wd[i] for i in tr]; val_data = [wd[i] for i in va]
        if ckpt.exists():
            model = U.SCA_U2Net_Reg(cfg_u).to(DEV)
            model.load_state_dict(torch.load(ckpt, map_location=DEV, weights_only=True))
            model.eval()
            vp = {}
            for d in val_data:
                vp[d["wid"]] = U.predict_well_oof(model, d, mean, std, DEV,
                                                  cfg_t.window_size, cfg_t.stride)
            tt = np.concatenate([d["target"] for d in val_data])
            pp = np.concatenate([vp[d["wid"]] for d in val_data])
            vr = float(np.sqrt(np.mean((tt - pp) ** 2)))
            print(f"[{tag}] fold{fold} RESUME val_rmse(delta)={vr:.4f}", flush=True)
        else:
            t0 = time.time()
            model, vr, vp = U.train_one_fold(fold, train_data, val_data, mean, std, DEV, cfg_t, cfg_u)
            torch.save(model.state_dict(), ckpt)
            print(f"[{tag}] fold{fold} val_rmse(delta)={vr:.4f}  ({time.time()-t0:.0f}s, saved)", flush=True)
        oof.update(vp)
        fold_rmse.append(vr)
        model.cpu(); del model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # honest pooled TVT RMSE
    tt, pp, persist = [], [], []
    rows = []
    for d in wd:
        last = d["last_tvt"]; truth = d["target"] + last; pred = oof[d["wid"]] + last
        tt.append(truth); pp.append(pred); persist.append(np.full_like(truth, last))
        for i in range(len(truth)):
            rows.append({"wid": d["wid"], "idx": i, "true_tvt": float(truth[i]),
                         "pred_tvt": float(pred[i]), "last_tvt": float(last)})
    cv = float(np.sqrt(np.mean((np.concatenate(tt) - np.concatenate(pp)) ** 2)))
    pers = float(np.sqrt(np.mean((np.concatenate(tt) - np.concatenate(persist)) ** 2)))
    pd.DataFrame(rows).to_csv(vdir / "oof.csv", index=False)
    summary = {"tag": tag, "K": K, "honest_cv_tvt": cv, "persistence": pers,
               "fold_rmse_delta": fold_rmse, "keep_idx": keep_idx}
    json.dump(summary, open(vdir / "summary.json", "w"), indent=2)
    print(f"[{tag}] ★ honest CV (TVT) = {cv:.4f}   persist={pers:.4f} (target 15.9099)", flush=True)
    return cv


def main():
    well_data = joblib.load(HERE / "features_cache.pkl")
    imp = np.load(HERE / "feat_importance.npy")
    keep_pos = [i for i in range(56) if imp[i] >= 0.0]   # drop the 25 harmful (dImp<0)

    cfg_t = U.TrainConfig()  # faithful: window512 stride256 bs32 epochs50 patience7
    print(f"[cfg] window={cfg_t.window_size} stride={cfg_t.stride} bs={cfg_t.batch_size} "
          f"epochs={cfg_t.epochs} patience={cfg_t.patience} device={DEV}", flush=True)
    print(f"[sel] keep_pos = {len(keep_pos)} feats: {[U.FEATURE_NAMES[i] for i in keep_pos]}", flush=True)

    results = {}
    # primary result first (refined subset), control second
    results["keep_pos"] = train_variant("keep_pos", well_data, keep_pos, cfg_t)
    results["full56"] = train_variant("full56", well_data, list(range(56)), cfg_t)

    print(f"\n{'='*64}\n SUMMARY (honest CV TVT, clean 5-fold our split)\n{'='*64}")
    for k, v in results.items():
        print(f"  {k:10s}: {v:.4f}")
    print(f"  reference: frozen-full honest 10.76 / single-HGB 10.41 / blend 8.06-8.26")


if __name__ == "__main__":
    main()
