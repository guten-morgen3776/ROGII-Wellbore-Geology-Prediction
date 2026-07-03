"""
exp176 (refined31版) — 5段(exp147 model5) × refined31(31ch, exp137厳選版) × likpf swap A/B。
control_r31(旧likpf) / treat_r31(exp160 likpf) を同一分割で学習。参照 exp137 refined31 6段=9.3045。
オプション: 環境変数 EXP176_SEED で学習seedを変更(multi-seed用, 既定49)。tag に _s{seed} を付す。

Run: EXP/exp008/.venv/bin/python EXP/exp176/retrain_r31.py            # seed49
     EXP176_SEED=7 EXP/exp008/.venv/bin/python EXP/exp176/retrain_r31.py  # 別seed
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
sys.path.insert(0, str(ROOT / "EXP" / "exp147"))
import u2net_core as U               # noqa: E402
from model5 import SCA_U2Net_Reg_5   # noqa: E402
U.SCA_U2Net_Reg = SCA_U2Net_Reg_5

SEED = int(os.environ.get("EXP176_SEED", "49"))
SUF = "" if SEED == 49 else f"_s{SEED}"
RUNS = [
    (f"r31_ctrl{SUF}",  HERE / "features_cache_r31_ctrl.pkl",  "5段 / refined31 / 旧likpf"),
    (f"r31_pf160{SUF}", HERE / "features_cache_r31_pf160.pkl", "5段 / refined31 / exp160-likpf"),
]
DEV = U.DEVICE; N_SPLITS = 5
EXP137_R31 = 9.3045   # exp137 refined31 6段(LB9.158) 参照


def run_one(tag, cache_path, desc):
    OUT = HERE / "retrain" / tag; OUT.mkdir(parents=True, exist_ok=True)
    wd = joblib.load(cache_path); in_ch = wd[0]["features"].shape[1]
    assert in_ch == 31, f"{tag}: in_ch={in_ch}!=31"
    wids = np.array([d["wid"] for d in wd]); n = len(wd)
    cfg_t = U.TrainConfig(); cfg_t.seed = SEED; cfg_u = U.UNetRegConfig(in_ch=in_ch)
    print(f"\n===== [{tag}] {desc}  in_ch={in_ch} seed={SEED} dev={DEV} =====", flush=True)
    cat = np.concatenate([d["features"] for d in wd], 0)
    mean = cat.mean(0).astype(np.float32); std = np.maximum(cat.std(0), 1e-6).astype(np.float32); del cat
    joblib.dump({"mean": mean, "std": std, "in_ch": in_ch, "seed": SEED}, OUT / "norm.pkl")
    gkf = GroupKFold(n_splits=N_SPLITS); oof = {}; fold_rmse = []
    for fold, (tr, va) in enumerate(gkf.split(np.arange(n), groups=wids)):
        ckpt = OUT / f"fold{fold}.pt"
        train_data = [wd[i] for i in tr]; val_data = [wd[i] for i in va]
        if ckpt.exists():
            model = SCA_U2Net_Reg_5(cfg_u).to(DEV)
            model.load_state_dict(torch.load(ckpt, map_location=DEV, weights_only=True)); model.eval()
            vp = {d["wid"]: U.predict_well_oof(model, d, mean, std, DEV, cfg_t.window_size, cfg_t.stride) for d in val_data}
            tt = np.concatenate([d["target"] for d in val_data]); pp = np.concatenate([vp[d["wid"]] for d in val_data])
            vr = float(np.sqrt(np.mean((tt-pp)**2)))
            print(f"[{tag}] fold{fold} RESUME vr={vr:.4f}", flush=True)
        else:
            t0 = time.time()
            model, vr, vp = U.train_one_fold(fold, train_data, val_data, mean, std, DEV, cfg_t, cfg_u)
            torch.save(model.state_dict(), ckpt)
            print(f"[{tag}] fold{fold} vr={vr:.4f} ({time.time()-t0:.0f}s)", flush=True)
        oof.update(vp); fold_rmse.append(vr); model.cpu(); del model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    tt, pp, persist, rows = [], [], [], []
    for d in wd:
        last = d["last_tvt"]; truth = d["target"]+last; pred = oof[d["wid"]]+last
        tt.append(truth); pp.append(pred); persist.append(np.full_like(truth, last))
        for i in range(len(truth)):
            rows.append({"wid": d["wid"], "idx": i, "true_tvt": float(truth[i]), "pred_tvt": float(pred[i]), "last_tvt": float(last)})
    cv = float(np.sqrt(np.mean((np.concatenate(tt)-np.concatenate(pp))**2)))
    pers = float(np.sqrt(np.mean((np.concatenate(tt)-np.concatenate(persist))**2)))
    pd.DataFrame(rows).to_csv(OUT / "oof.csv", index=False)
    json.dump({"tag": tag, "desc": desc, "seed": SEED, "in_ch": in_ch, "honest_cv_tvt": cv,
               "persistence": pers, "fold_rmse_delta": fold_rmse}, open(OUT / "summary.json", "w"), indent=2, ensure_ascii=False)
    print(f"[{tag}] ★ honest CV = {cv:.4f}  persist={pers:.4f}  folds={[round(x,3) for x in fold_rmse]}", flush=True)
    return cv


def main():
    t0 = time.time(); res = {}
    for tag, path, desc in RUNS:
        res[tag] = run_one(tag, path, desc)
    kc, kt = f"r31_ctrl{SUF}", f"r31_pf160{SUF}"
    print(f"\n{'='*70}")
    print(f"[exp176-r31 seed={SEED}] refined31(31ch) × likpf swap A/B")
    print(f"  control (旧likpf)      = {res[kc]:.4f}")
    print(f"  treat   (exp160-likpf) = {res[kt]:.4f}   Δ = {res[kt]-res[kc]:+.4f} ft")
    print(f"  参照 exp137 refined31 6段 = {EXP137_R31:.4f} (LB9.158)")
    print(f"  wall={time.time()-t0:.0f}s\n{'='*70}", flush=True)


if __name__ == "__main__":
    main()
