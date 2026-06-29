"""
exp153 setup: reconstruct exp116 dip-term in DELTA space using harness geometry,
build the candidate-term matrix, verify sanity. Saves terms.npz for formula fitting.

exp116 formula: TVT_pred - TVT_PS = a*dZ + b*dN   with a=-1 (geometric), b = dip.
delta target = TVT_true - TVT_PS = D["target"].
Harness gives D["dz"] = Z_eval - Z_PS, D["md_since"] = MD_eval - MD_PS (= dN).
"""
import numpy as np, pandas as pd, os, sys
ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp152")); import harness as H

D = H.load()
target = D["target"]; well = D["well"]; group = D["group"]
dz = D["dz"]; md_since = D["md_since"]   # dN
print("persistence sanity:", H.rmse(np.zeros_like(target), target))
print("n points:", len(target), "n wells:", len(np.unique(well)))

# per-well dip from exp116
ea = pd.read_csv(os.path.join(ROOT, "EXP/exp116/estimation_accuracy.csv"))
ea["case"] = ea["case"].astype(str)
# map well -> b_pred80 (neighbor-predicted dip, leak-free) and b_am1 (own dip, oracle)
b_pred = dict(zip(ea["case"], ea["b_pred80"]))
b_own  = dict(zip(ea["case"], ea["b_am1"]))
wells_arr = np.array([str(w) for w in well])
bp = np.array([b_pred.get(w, 0.0) for w in wells_arr])
bo = np.array([b_own.get(w, 0.0) for w in wells_arr])

# exp116 term in delta space: a=-1, b=neighbor dip
# dtvt_pred = -dz + b*dN
dip_term_pred = -dz + bp * md_since      # leak-free dip formula (exp116 deploy)
dip_term_own  = -dz + bo * md_since      # oracle own-dip (upper bound of dip formula)

print("\n=== exp116 reproductions (delta space) ===")
print("persistence (delta=0):       ", round(H.rmse(0*target, target),4))
print("pure -dz (a=-1,b=0):         ", round(H.rmse(-dz, target),4))
print("exp116 -dz + b_pred*dN:      ", round(H.rmse(dip_term_pred, target),4))
print("exp116 -dz + b_own*dN (orac):", round(H.rmse(dip_term_own, target),4))

# also fit global scalar c on -dz only, and on (-dz, dN) ... done in fitting script
np.savez(os.path.join(ROOT, "EXP/exp153/terms.npz"),
         target=target, well=wells_arr, group=group,
         dz=dz, md_since=md_since, bp=bp, bo=bo,
         dip_term_pred=dip_term_pred, dip_term_own=dip_term_own,
         hgb_top50=D["hgb_top50"], hgb_likpf=D["hgb_likpf"],
         u2net_ks=D["u2net_ks"], proj_aug=D["proj_aug"], blend=D["blend"])
print("\nsaved terms.npz")
