"""
exp228 — 平滑微分3ch を *追加* した WARP の honest CV(exp207 raw との clean A/B)。

土台は exp207 train_ema を **そのまま import**(損失=RMSE・seed=49+1000f・fold・100ep・batch8・
lmax2560・lr1e-3・decay0.999・EMA harness すべて exp207 と同一)。**唯一の差=特徴が 18ch
(base15 + gr_d1_s6/gr_d1_s8/gr_d2_s8)**。model in_ch は train_fold が features.shape[1] から
自動取得するので配線変更不要。解析は exp216 の analyze(arm vs exp207 baseline vs PF)を再利用。

modes:
  smoke … fold0 を 2ep 回し 18ch 配線と train_fold 動作を確認。
  full  … 5-fold 100ep(RMSE)→ oof_smooth_raw.npz / oof_smooth_ema.npz、両者を analyze。

  ../exp008/.venv/bin/python run228.py --mode smoke
  ../exp008/.venv/bin/python run228.py --mode full
"""
import os, sys, json, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import joblib

HERE = Path(__file__).resolve().parent
EXP207 = HERE.parent / "exp207"
EXP216 = HERE.parent / "exp216"
SMOOTH_CACHE = HERE / "gr_features_smooth_cache.pkl"

sys.path.insert(0, str(EXP207))
sys.path.insert(0, str(EXP216))
import train_ema as te          # exp207 学習コード(同一枠組み・RMSE 損失)
import run216                    # analyze(arm vs exp207 baseline 11.3089 vs PF)を再利用

te.HERE = HERE                   # ★重み保存先を exp228 に振り替え(exp207 非汚染)


def make_args(lr=1e-3, epochs=100, decay=0.999, patience=10):
    return SimpleNamespace(lr=lr, epochs=epochs, batch=8, lmax=2560,
                           decay=decay, patience=patience, no_typewell=False)


def train_full(epochs=100, lr=1e-3):
    wells = joblib.load(SMOOTH_CACHE)
    in_ch = wells[0]["features"].shape[1]
    print(f"[exp228 full] {len(wells)} wells | in_ch={in_ch} (base15+{in_ch-15}) | device={te.DEVICE} "
          f"| epochs={epochs} lr={lr} (損失=RMSE, exp207 と同一設定)", flush=True)
    assert in_ch == 18, f"expected 18ch, got {in_ch}"
    wid_order = [w["wid"] for w in wells]
    oof_raw = {}; oof_ema = {}; info = {}
    t0 = time.time()
    for f in range(5):
        oe, orw, best, best_raw, flat = te.train_fold(f, wells, make_args(lr, epochs))
        oof_ema.update(oe); oof_raw.update(orw)
        info[f] = dict(best_ema=best, best_raw=best_raw, flat=flat)
        print(f"[exp228] fold{f} best_raw={best_raw:.4f} best_ema={best:.4f} flat={flat:.4f} "
              f"Δflat={best_raw-flat:+.4f} ({time.time()-t0:.0f}s)", flush=True)
    true = np.concatenate([w["target_tvt"] for w in wells])
    n = np.array([w["n_eval"] for w in wells])
    for tag, oof in (("raw", oof_raw), ("ema", oof_ema)):
        pred = np.concatenate([oof[w] for w in wid_order])
        np.savez_compressed(HERE / f"oof_smooth_{tag}.npz",
                            wid=np.array(wid_order), pred=pred, true=true, n=n)
    json.dump(info, open(HERE / "info_smooth.json", "w"), indent=2)
    print(f"[exp228] full done in {time.time()-t0:.0f}s", flush=True)

    # ===== analyze(exp216 harness: arm vs exp207 baseline 11.3089 vs PF)=====
    print("\n" + "=" * 70)
    for tag in ("raw", "ema"):
        run216.analyze(HERE / f"oof_smooth_{tag}.npz", tag=f"smooth_{tag}", out_dir=HERE, make_figs=True)


def smoke():
    wells = joblib.load(SMOOTH_CACHE)
    in_ch = wells[0]["features"].shape[1]
    print(f"[smoke] wells={len(wells)} in_ch={in_ch} device={te.DEVICE} save_dir={te.HERE.name}")
    assert in_ch == 18
    t0 = time.time()
    oe, orw, best, best_raw, flat = te.train_fold(0, wells, make_args(epochs=2))
    n_val = len([w for w in wells if w["fold"] == 0])
    print(f"[smoke] 2ep OK: best_raw={best_raw:.3f} best_ema={best:.3f} flat={flat:.3f} "
          f"oof_wells={len(orw)}(==val {n_val}) in {time.time()-t0:.0f}s")
    # baseline 再現チェック(解析ハーネスの健全性): exp207 oof_raw を arm として 11.3089/−1.60 再現
    res = run216.analyze(EXP207 / "oof_raw.npz", tag="smoke_repro", out_dir=HERE, make_figs=False)
    print(f"[smoke][analyze repro] cv={res['cv_arm']:.4f}(=11.3089?) blendΔ={res['blend_delta']:+.3f}(=−1.60?)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    if args.mode == "smoke":
        smoke()
    else:
        train_full(epochs=args.epochs, lr=args.lr)


if __name__ == "__main__":
    main()
