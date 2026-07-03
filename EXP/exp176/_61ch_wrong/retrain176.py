"""
exp176 (修正版) — 5段SCA-U2Net(exp147 model5, 最深pool削除)を 61ch(=exp137 base56 + PF診断5本,
UK系3本除去)で再学習。control(旧PF) と treatment(exp160正準PF) を同一分割で両方学習=クリーンPF-swap A/B。

アーキ=exp147 model5(byte-identical import)、学習=exp147/retrain5 と同一
(AdamW lr1e-3/Cosine/win512/stride256/bs32/ep50/pat7/seed49/GroupKFold(5)-by-wid)。in_ch=61。

Out: retrain/{ctrl_61,pf160_61}/{fold0..4.pt, norm.pkl, oof.csv, summary.json}
Run: EXP/exp008/.venv/bin/python EXP/exp176/retrain176.py   (resumable)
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
sys.path.insert(0, str(ROOT / "EXP" / "exp147"))   # model5 を exp147 から byte-identical import
import u2net_core as U               # noqa: E402
from model5 import SCA_U2Net_Reg_5   # noqa: E402

U.SCA_U2Net_Reg = SCA_U2Net_Reg_5    # exp147 と同一の唯一の手術: 5段ネット

RUNS = [
    ("ctrl_61",   HERE / "features_cache_176_ctrl.pkl",  "5段 / 旧PF (61ch)"),
    ("pf160_61",  HERE / "features_cache_176_pf160.pkl", "5段 / exp160-PF (61ch)"),
]
DEV = U.DEVICE
N_SPLITS = 5
EXP137_FULL56 = 9.4695   # 6段/56ch(旧PF, UK系無し) 参照


def run_one(tag, cache_path, desc):
    OUT = HERE / "retrain" / tag; OUT.mkdir(parents=True, exist_ok=True)
    wd = joblib.load(cache_path)
    in_ch = wd[0]["features"].shape[1]
    assert in_ch == 61, f"{tag}: in_ch={in_ch} != 61"
    wids = np.array([d["wid"] for d in wd]); n = len(wd)
    cfg_t = U.TrainConfig(); cfg_u = U.UNetRegConfig(in_ch=in_ch)
    print(f"\n===== [{tag}] {desc}  in_ch={in_ch}  device={DEV} =====", flush=True)

    cat = np.concatenate([d["features"] for d in wd], 0)
    mean = cat.mean(0).astype(np.float32); std = np.maximum(cat.std(0), 1e-6).astype(np.float32)
    del cat
    joblib.dump({"mean": mean, "std": std, "arch": "pool5", "in_ch": in_ch}, OUT / "norm.pkl")

    gkf = GroupKFold(n_splits=N_SPLITS); oof = {}; fold_rmse = []
    for fold, (tr, va) in enumerate(gkf.split(np.arange(n), groups=wids)):
        ckpt = OUT / f"fold{fold}.pt"
        train_data = [wd[i] for i in tr]; val_data = [wd[i] for i in va]
        if ckpt.exists():
            model = SCA_U2Net_Reg_5(cfg_u).to(DEV)
            model.load_state_dict(torch.load(ckpt, map_location=DEV, weights_only=True)); model.eval()
            vp = {d["wid"]: U.predict_well_oof(model, d, mean, std, DEV, cfg_t.window_size, cfg_t.stride) for d in val_data}
            tt = np.concatenate([d["target"] for d in val_data]); pp = np.concatenate([vp[d["wid"]] for d in val_data])
            vr = float(np.sqrt(np.mean((tt - pp) ** 2)))
            print(f"[{tag}] fold{fold} RESUME val_rmse(delta)={vr:.4f}", flush=True)
        else:
            t0 = time.time()
            model, vr, vp = U.train_one_fold(fold, train_data, val_data, mean, std, DEV, cfg_t, cfg_u)
            torch.save(model.state_dict(), ckpt)
            print(f"[{tag}] fold{fold} val_rmse(delta)={vr:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        oof.update(vp); fold_rmse.append(vr)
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
    summary = {"tag": tag, "desc": desc, "in_ch": in_ch, "honest_cv_tvt": cv,
               "persistence": pers, "fold_rmse_delta": fold_rmse}
    json.dump(summary, open(OUT / "summary.json", "w"), indent=2, ensure_ascii=False)
    print(f"[{tag}] ★ honest CV (TVT) = {cv:.4f}  persist={pers:.4f}  folds={[round(x,3) for x in fold_rmse]}", flush=True)
    return cv


def main():
    t0 = time.time()
    res = {}
    for tag, path, desc in RUNS:
        res[tag] = run_one(tag, path, desc)
    print(f"\n{'='*70}")
    print(f"[exp176] 61ch = exp137 base56 + PF診断5本 (UK系3本除去)")
    print(f"  control  (5段/旧PF)      = {res['ctrl_61']:.4f}")
    print(f"  treatment(5段/exp160-PF) = {res['pf160_61']:.4f}   ΔPF-swap = {res['pf160_61']-res['ctrl_61']:+.4f} ft")
    print(f"  参考 exp137 full56(6段/旧PF/UK無) = {EXP137_FULL56:.4f}")
    print(f"  wall={time.time()-t0:.0f}s")
    print(f"{'='*70}", flush=True)


if __name__ == "__main__":
    main()
