#!/usr/bin/env python
"""
exp097 ADVERSARIAL VERIFICATION part 3: can a TEST-TIME gate (no label) recover the easy-well
shrink gain, applied to the FULL 310-well pool (easy+hard mixed, the realistic deploy setting)?

The prior agent's persist-gated table applied the global w ONLY within the easy set -> that still
secretly used the easy/hard label to restrict the candidate pool. The fair test: take ALL 310
wells, gate by a LABEL-FREE proxy (move_pred, dominance, etc), shrink the gated ones with the
easy-fit w=0.179, leave the rest as PF, and pool over ALL 310. If the gate fires on hard wells
too (where shrink HURTS, since persist is much worse than PF there), the deployable gain shrinks.
"""
import numpy as np
import pandas as pd

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp097"
eo = pd.read_csv(f"{ROOT}/easy_overmove.csv")
mg = pd.read_csv(f"{ROOT}/merged.csv")
df = eo.merge(mg[["wid", "n_eval", "frac_ambig", "frac_seed_div", "dominance_mean", "eval_md_len"]], on="wid", how="left")

A = df.rmse_base.values**2; C = df.rmse_persist.values**2; n = df.n_eval.values
wst = df.w_star.values; AC = np.sqrt(A*C)
B = np.empty_like(A); interior=(wst>0)&(wst<1); den=1-2*wst
mh=interior&(np.abs(den)<=1e-9); mi=interior&(np.abs(den)>1e-9)
B[mi]=(C[mi]-wst[mi]*(A[mi]+C[mi]))/den[mi]; B[mh]=0.5*(A[mh]+C[mh])-1e-6
B[wst>=1]=A[wst>=1]; B[wst<=0]=C[wst<=0]; B=np.clip(B,-AC,AC)
def mse(w): return w*w*A+2*w*(1-w)*B+(1-w)*(1-w)*C
def pool_mse(warr): return np.sqrt(np.sum(n*mse(warr))/np.sum(n))

rPF = np.sqrt(np.sum(n*A)/np.sum(n))
W = 0.179  # easy-fit shrink
print(f"FULL POOL (310 wells) baseline pure-PF pooled = {rPF:.4f}")
print(f"Apply shrink w={W} to wells passing a LABEL-FREE gate; PF (w=1) elsewhere. Pool over ALL 310.")
print("-" * 80)
is_easy = (df.grp == "easy").values
for gname, gv, thrs in [
    ("move_pred (smaller=flatter, gate move_pred<=thr)", df.move_pred.values, [3, 5, 8, 12]),
    ("dominance_mean (gate >= thr)", df.dominance_mean.values, [1.001, 1.0015, 1.002]),
    ("eval_md_len (gate <= thr)", df.eval_md_len.values, [4300, 4600, 5000]),
]:
    print(f"  gate={gname}")
    for thr in thrs:
        if "move_pred" in gname or "eval_md_len" in gname:
            flag = gv <= thr   # flat / short -> shrink
        else:
            flag = gv >= thr
        warr = np.where(flag, W, 1.0)
        r = pool_mse(warr)
        # how many flagged are actually hard (where shrink hurts)?
        n_flag = flag.sum(); n_flag_hard = (flag & ~is_easy).sum()
        prec = (flag & is_easy).sum() / max(n_flag, 1)
        print(f"    thr={thr:<7}: n_flag={n_flag:3d} (hard_in_flag={n_flag_hard:3d}, easy-precision={prec:.2f}) "
              f"pooled={r:.4f} gain_vs_PF={rPF-r:.4f} ft")
print("-" * 80)
print("ORACLE sort (apply w=0.179 to true-easy only): ")
warr = np.where(is_easy, W, 1.0)
print(f"    pooled={pool_mse(warr):.4f} gain_vs_PF={rPF-pool_mse(warr):.4f} ft "
      f"(this is the ceiling needing the persist_rmse LABEL to sort)")
