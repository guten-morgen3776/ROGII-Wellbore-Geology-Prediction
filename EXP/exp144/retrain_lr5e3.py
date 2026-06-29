"""
exp144 add-on — retrain full64 with lr=5e-3 (exp145 best lr), full 5-fold clean honest CV.

Identical to retrain.py full64 EXCEPT lr: 1e-3 -> 5e-3. Same 64 features, same GroupKFold(5)
split (same well order), same harness (window512/stride256/bs32/epochs50/patience7, MPS,
early-stop). New tag 'full64_lr5e3' => trains fresh (no checkpoint reuse). Clean lr A/B vs
full64 (honest CV 8.6005). exp145 fold0 showed -0.26ft at lr=5e-3.

Run: EXP/exp008/.venv/bin/python EXP/exp144/retrain_lr5e3.py
Resumable: existing retrain/full64_lr5e3/fold*.pt are reused.
"""
import sys, joblib
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "EXP" / "exp137"))  # u2net_core
sys.path.insert(0, str(HERE))                                # exp144/retrain.py (must win for `import retrain`)
import u2net_core as U
import retrain as R
assert R.__file__.endswith("exp144/retrain.py"), f"wrong retrain module: {R.__file__}"

cfg = U.TrainConfig()
cfg.lr = 5e-3
print(f"[lr5e3] lr={cfg.lr} window={cfg.window_size} epochs={cfg.epochs} patience={cfg.patience} device={U.DEVICE}", flush=True)

wd = joblib.load(HERE / "features_cache_aug.pkl")
assert wd[0]["features"].shape[1] == 64
cv = R.train_variant("full64_lr5e3", wd, list(range(64)), cfg)

print("\n================ lr A/B (full 5-fold honest CV) ================")
print(f"  full64       (lr=1e-3): 8.6005")
print(f"  full64_lr5e3 (lr=5e-3): {cv:.4f}")
print(f"  Δ = {cv - 8.6005:+.4f}ft   (negative = lr=5e-3 better)")
