"""exp162 step6: final-blend honest 773-CV of the LB-7.295 notebook.

final (leak-free, private-equivalent) = 0.55 * sp45_full + 0.45 * fleongg   [cell 35]
The guarded contact override (cell 36) is a pure overlap leak (no-op on private) -> excluded.
The Gold prefix-calibration overlay (cell 38, conservative) is leak-free but a small,
documented non-transfer move -> reported separately (omitted from the headline number).
"""
import numpy as np
from sklearn.metrics import root_mean_squared_error as rmse
SCRATCH = "/private/tmp/claude-501/-Users-aokitenju-kaggle-ROGII-Wellbore-Geology-Prediction/3710912a-7b9f-4345-832e-581ea8968a9d/scratchpad"

A = np.load(f"{SCRATCH}/sp45_full_oof.npz", allow_pickle=True)
B = np.load(f"{SCRATCH}/fleongg_oof.npz", allow_pickle=True)
idA = A["id"].astype(str); ytrue = A["ytrue"].astype(float)
sp45 = A["proj"].astype(float)
mB = dict(zip(B["id"].astype(str), B["pred"].astype(float)))
fle = np.array([mB.get(i, np.nan) for i in idA], dtype=float)
miss = int(np.isnan(fle).sum())
print("fleongg missing ids:", miss)
base = A["base"].astype(float)
if miss: fle[np.isnan(fle)] = base[np.isnan(fle)]

print("persistence            :", round(rmse(ytrue, base), 4))
print("sp45 full              :", round(rmse(ytrue, sp45), 4))
print("fleongg                :", round(rmse(ytrue, fle), 4))
for w in [0.0, 0.3, 0.45, 0.5, 0.55, 0.6, 0.7, 1.0]:
    bl = w * sp45 + (1 - w) * fle
    tag = "  <- shipped (cell35 w_sp45=0.55)" if abs(w-0.55) < 1e-9 else ""
    print(f"blend  w_sp45={w:.2f}     : {rmse(ytrue, bl):.4f}{tag}")
final = 0.55 * sp45 + 0.45 * fle
print("\n*** FINAL (0.55 sp45 + 0.45 fleongg) honest 773-CV =", round(rmse(ytrue, final), 4), "***")
np.savez(f"{SCRATCH}/final_blend_oof.npz", id=idA, ytrue=ytrue, sp45=sp45, fleongg=fle, final=final)
