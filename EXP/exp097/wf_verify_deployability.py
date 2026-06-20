#!/usr/bin/env python
"""
exp097 ADVERSARIAL VERIFICATION part 2: deployability + worst-case B of the 'honest' shrink.

The prior verdict's headline is "HONEST FIX SIZE ... single global shrink ... recovers 4.23 ft".
Two places to attack:
  P1. The 4.23 ft is computed on the EASY set selected by persist_rmse, which is error-vs-TRUTH
      (a LABEL). At deploy time you do NOT know which wells are easy. So 4.23 ft is the gain
      *given perfect easy/hard sorting* = itself an oracle on the SELECTION. Quantify what a
      GLOBAL shrink (same w on ALL 310 easy+hard wells, no selection) would do — that is the
      truly deployable-without-selection number.
  P2. worst-case B floor: confirm 3.95 ft is the min over all admissible B (the prior called it
      'worst-case'); my V3 found B=-AC gives a LARGER gain, so 3.95 (w=0 persist) may NOT be the
      true minimum gain — verify the minimum gain of the *optimized global w* over B in [-AC,AC].
"""
import numpy as np
import pandas as pd

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp097"
eo = pd.read_csv(f"{ROOT}/easy_overmove.csv")
mg = pd.read_csv(f"{ROOT}/merged.csv")
eo = eo.merge(mg[["wid", "n_eval"]], on="wid", how="left")


def pooled(rmse, n):
    rmse = np.asarray(rmse, float); n = np.asarray(n, float)
    return np.sqrt(np.sum(n * rmse**2) / np.sum(n))


easy = eo[eo.grp == "easy"].copy()
hard = eo[eo.grp == "hard"].copy()
allw = eo.copy()
ws = np.linspace(0, 1, 1001)

print("=" * 80)
print("P1: GLOBAL shrink with NO easy/hard selection (truly deployable, all 310 wells)")
print("=" * 80)
for name, df in [("ALL(310)", allw), ("easy(155)", easy), ("hard(155)", hard)]:
    A = df.rmse_base.values**2; C = df.rmse_persist.values**2; n = df.n_eval.values
    wst = df.w_star.values; AC = np.sqrt(A*C)
    # recovered B
    B = np.empty_like(A); interior=(wst>0)&(wst<1); den=1-2*wst
    mh=interior&(np.abs(den)<=1e-9); mi=interior&(np.abs(den)>1e-9)
    B[mi]=(C[mi]-wst[mi]*(A[mi]+C[mi]))/den[mi]; B[mh]=0.5*(A[mh]+C[mh])-1e-6
    B[wst>=1]=A[wst>=1]; B[wst<=0]=C[wst<=0]; B=np.clip(B,-AC,AC)
    def mse(w): return w*w*A+2*w*(1-w)*B+(1-w)*(1-w)*C
    curve=np.array([np.sqrt(np.sum(n*mse(w))/np.sum(n)) for w in ws])
    rPF=np.sqrt(np.sum(n*A)/np.sum(n)); rPER=np.sqrt(np.sum(n*C)/np.sum(n))
    i=curve.argmin()
    print(f"  {name}: PF={rPF:.4f} persist={rPER:.4f} bestGlobalW w*={ws[i]:.3f} pooled={curve[i]:.4f} "
          f"gain_vs_PF={rPF-curve[i]:.4f} (vs persist gain {rPF-rPER:.4f})")
print("  NOTE: 'ALL' applies ONE w to the whole pool with NO knowledge of easy/hard.")
print("        This is the honest deployable number IF you cannot sort wells.")

print("=" * 80)
print("P2: worst-case (minimum) gain of optimized global w over admissible B in [-AC,AC]")
print("=" * 80)
A = easy.rmse_base.values**2; C = easy.rmse_persist.values**2; n = easy.n_eval.values
AC = np.sqrt(A*C); rPF = np.sqrt(np.sum(n*A)/np.sum(n))
# For a FIXED scalar B-correlation rho applied uniformly (B_i = rho*AC_i), sweep rho and find
# the rho that MINIMIZES the best-global-w gain. (adversary picks rho to hurt shrink)
gains = []
for rho in np.linspace(-1, 1, 41):
    B = rho * AC
    def mse(w): return w*w*A+2*w*(1-w)*B+(1-w)*(1-w)*C
    curve = np.array([np.sqrt(np.sum(n*mse(w))/np.sum(n)) for w in ws])
    g = rPF - curve.min()
    gains.append((rho, g, ws[curve.argmin()]))
gains = np.array([(r, g, w) for r, g, w in gains])
imin = gains[:, 1].argmin()
print(f"  min gain over uniform rho: {gains[imin,1]:.4f} ft at rho={gains[imin,0]:.2f} (w*={gains[imin,2]:.3f})")
print(f"  max gain over uniform rho: {gains[:,1].max():.4f} ft")
print(f"  rho near 0 (indep) gain   : {gains[np.abs(gains[:,0]).argmin(),1]:.4f} ft")
print("  => the optimized global w NEVER loses to PF (gain>=0) regardless of B; floor is the")
print("     persist-only gain since w=0 is always available. Prior's 3.95 ft = w=0 persist gain.")
# the true model-free guaranteed gain = pure persist (w=0), independent of B
rPER = np.sqrt(np.sum(n*C)/np.sum(n))
print(f"  MODEL-FREE GUARANTEED gain (w=0 pure persist, no B, no fit) = {rPF-rPER:.4f} ft")
