"""
exp147 — retrain the 5-stage SCA-U2Net (deepest pool removed) on the exp144 full64 feature set,
clean honest CV, SAME split as exp144 full64 (8.6005) so it is a faithful same-split A/B isolating
the architecture change (exp141 lesson: compare on the same split).

The ONLY change vs exp144/retrain.py is the model class: we monkeypatch
u2net_core.SCA_U2Net_Reg = SCA_U2Net_Reg_5 so U.train_one_fold builds the 5-stage net with byte-for-
byte identical training logic (AdamW lr1e-3 wd1e-4, CosineAnnealing, window512/stride256/bs32/ep50/
patience7/seed49, deep-supervision masked-RMSE over fuse+5 sides, our GroupKFold(5)-by-wid honest CV).

Out: retrain/pool5_full64/{fold0..4.pt, norm.pkl, oof.csv, summary.json}
Run: EXP/exp008/.venv/bin/python EXP/exp147/retrain5.py
Resumable: existing fold checkpoints are reused.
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
sys.path.insert(0, str(HERE))
import u2net_core as U          # noqa: E402
from model5 import SCA_U2Net_Reg_5  # noqa: E402

# --- the single surgical change: train_one_fold builds the 5-stage net ---
U.SCA_U2Net_Reg = SCA_U2Net_Reg_5

CACHE = ROOT / "EXP" / "exp144" / "features_cache_aug.pkl"
OUT = HERE / "retrain" / "pool5_full64"; OUT.mkdir(parents=True, exist_ok=True)
DEV = U.DEVICE
N_SPLITS = 5
TAG = "pool5_full64"
EXP144_CV = 8.6005   # 6-stage same-split reference


def main():
    t_start = time.time()
    well_data = joblib.load(CACHE)
    assert well_data[0]["features"].shape[1] == 64
    wd = well_data
    wids = np.array([d["wid"] for d in wd])
    n = len(wd)
    cfg_t = U.TrainConfig()
    cfg_u = U.UNetRegConfig(in_ch=64)
    print(f"[cfg] model=5-stage(pool removed)  window={cfg_t.window_size} stride={cfg_t.stride} "
          f"bs={cfg_t.batch_size} ep={cfg_t.epochs} pat={cfg_t.patience} seed={cfg_t.seed} device={DEV}", flush=True)
    print(f"[cfg] params: 5-stage={sum(p.numel() for p in SCA_U2Net_Reg_5(cfg_u).parameters()):,} "
          f"(6-stage exp144=399,477)", flush=True)

    cat = np.concatenate([d["features"] for d in wd], 0)
    mean = cat.mean(0).astype(np.float32)
    std = np.maximum(cat.std(0), 1e-6).astype(np.float32)
    del cat
    joblib.dump({"mean": mean, "std": std, "arch": "pool5"}, OUT / "norm.pkl")

    gkf = GroupKFold(n_splits=N_SPLITS)
    oof = {}
    fold_rmse = []
    for fold, (tr, va) in enumerate(gkf.split(np.arange(n), groups=wids)):
        ckpt = OUT / f"fold{fold}.pt"
        train_data = [wd[i] for i in tr]; val_data = [wd[i] for i in va]
        if ckpt.exists():
            model = SCA_U2Net_Reg_5(cfg_u).to(DEV)
            model.load_state_dict(torch.load(ckpt, map_location=DEV, weights_only=True))
            model.eval()
            vp = {d["wid"]: U.predict_well_oof(model, d, mean, std, DEV, cfg_t.window_size, cfg_t.stride)
                  for d in val_data}
            tt = np.concatenate([d["target"] for d in val_data])
            pp = np.concatenate([vp[d["wid"]] for d in val_data])
            vr = float(np.sqrt(np.mean((tt - pp) ** 2)))
            print(f"[{TAG}] fold{fold} RESUME val_rmse(delta)={vr:.4f}", flush=True)
        else:
            t0 = time.time()
            model, vr, vp = U.train_one_fold(fold, train_data, val_data, mean, std, DEV, cfg_t, cfg_u)
            torch.save(model.state_dict(), ckpt)
            print(f"[{TAG}] fold{fold} val_rmse(delta)={vr:.4f}  ({time.time()-t0:.0f}s, saved)", flush=True)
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
    pd.DataFrame(rows).to_csv(OUT / "oof.csv", index=False)
    summary = {"tag": TAG, "arch": "5-stage (deepest pool removed)", "params": 331311,
               "honest_cv_tvt": cv, "exp144_6stage_cv": EXP144_CV, "delta_vs_6stage": cv - EXP144_CV,
               "persistence": pers, "fold_rmse_delta": fold_rmse}
    json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
    print(f"\n{'='*66}")
    print(f"[{TAG}] ★ 5-stage honest CV (TVT) = {cv:.4f}")
    print(f"         6-stage exp144 (same split) = {EXP144_CV:.4f}   delta = {cv-EXP144_CV:+.4f} ft")
    print(f"         persist={pers:.4f} (target 15.9099)  folds={[round(x,3) for x in fold_rmse]}")
    print(f"         params -17.1% (331,311 vs 399,477)   wall={time.time()-t_start:.0f}s")
    print(f"{'='*66}", flush=True)


if __name__ == "__main__":
    main()
