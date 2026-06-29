"""
exp144 — retrain the standalone SCA-U2Net on the kitchen-sink 64-feature set, clean honest CV.

Same training harness as exp137/retrain.py (window512 stride256 bs32 ep50 pat7, MPS, GroupKFold(5)
split WE control => each val well predicted by a model that never trained on it => honest CV, no
fold recovery). The well order is identical to exp137's cache, so the GroupKFold folds are the
SAME as exp137 retrain -> full64 vs exp137 full56 (9.4695) is a clean same-split A/B isolating
the +8 features (UK + exp116 dip + PF diagnostics). [exp141 lesson: compare on the same split.]

Variants (argv, default all):
  full64    : all 64 features (the kitchen sink — primary deliverable)
  strong58  : 56 base + uk_dist_d + tvt116_dip_d        (only the two strong structural predictors)
  uk57      : 56 base + uk_dist_d                        (isolate UK)
  nopf59    : 56 base + uk_dist_d + tvt116_dip_d + exp116_bnb  (everything except PF diagnostics)

Out: retrain/<tag>/{fold0..4.pt, norm.pkl, oof.csv, summary.json}

Run: EXP/exp008/.venv/bin/python EXP/exp144/retrain.py [full64 strong58 ...]
Resumable: existing fold checkpoints under retrain/<tag>/ are reused.
"""
import os, sys, time, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np, pandas as pd, joblib, torch
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "EXP" / "exp137"))
import u2net_core as U   # noqa: E402

OUT = HERE / "retrain"; OUT.mkdir(exist_ok=True)
DEV = U.DEVICE
N_SPLITS = 5
FEAT_NAMES = json.load(open(HERE / "feature_names_aug.json"))
NAME2IDX = {n: i for i, n in enumerate(FEAT_NAMES)}

VARIANTS = {
    "full64":   list(range(64)),
    "strong58": list(range(56)) + [NAME2IDX["uk_dist_d"], NAME2IDX["tvt116_dip_d"]],
    "uk57":     list(range(56)) + [NAME2IDX["uk_dist_d"]],
    "nopf59":   list(range(56)) + [NAME2IDX["uk_dist_d"], NAME2IDX["tvt116_dip_d"], NAME2IDX["exp116_bnb"]],
}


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
    print(f"\n{'='*64}\n[{tag}] K={K} features: {[FEAT_NAMES[i] for i in keep_idx[56:]] or 'base56'}\n{'='*64}", flush=True)

    wd = slice_well_data(well_data_full, keep_idx)
    wids = np.array([d["wid"] for d in wd])
    n = len(wd)

    cat = np.concatenate([d["features"] for d in wd], 0)
    mean = cat.mean(0).astype(np.float32)
    std = np.maximum(cat.std(0), 1e-6).astype(np.float32)
    del cat
    joblib.dump({"mean": mean, "std": std, "keep_idx": keep_idx,
                 "feat_names": [FEAT_NAMES[i] for i in keep_idx]}, vdir / "norm.pkl")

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

    tt, pp, persist, rows = [], [], [], []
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
               "fold_rmse_delta": fold_rmse, "keep_idx": keep_idx,
               "new_feats": [FEAT_NAMES[i] for i in keep_idx[56:]]}
    json.dump(summary, open(vdir / "summary.json", "w"), indent=2)
    print(f"[{tag}] ★ honest CV (TVT) = {cv:.4f}   persist={pers:.4f} (target 15.9099)  "
          f"folds={[round(x,3) for x in fold_rmse]}", flush=True)
    return cv


def main():
    tags = sys.argv[1:] or ["full64"]
    well_data = joblib.load(HERE / "features_cache_aug.pkl")
    assert well_data[0]["features"].shape[1] == 64
    cfg_t = U.TrainConfig()
    print(f"[cfg] window={cfg_t.window_size} stride={cfg_t.stride} bs={cfg_t.batch_size} "
          f"epochs={cfg_t.epochs} patience={cfg_t.patience} device={DEV}", flush=True)
    results = {}
    for tag in tags:
        results[tag] = train_variant(tag, well_data, VARIANTS[tag], cfg_t)
    print(f"\n{'='*64}\n SUMMARY (honest CV TVT, clean 5-fold our split)\n{'='*64}")
    print(f"  {'baseline exp137 full56':22s}: 9.4695   (same split)")
    print(f"  {'baseline exp137 refined31':22s}: 9.3045")
    for k, v in results.items():
        print(f"  {k:22s}: {v:.4f}")
    print(f"  reference: single-HGB 10.41 / HGB+likpf 9.54 / blend 8.06-8.26 / LB blend 8.64")


if __name__ == "__main__":
    main()
