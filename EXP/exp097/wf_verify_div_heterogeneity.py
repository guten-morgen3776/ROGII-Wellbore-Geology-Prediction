#!/usr/bin/env python3
"""Check the 'divergence fundamental' claim for heterogeneity & robustness."""
import numpy as np, pandas as pd
sweep = pd.read_csv("particle_seed_sweep.csv")
m = pd.read_csv("merged.csv")
sw = sweep.merge(m[["wid","n_eval"]], on="wid", how="left")

def pooled(df,col,mask=None):
    d = df if mask is None else df[mask]
    d=d.dropna(subset=[col,"n_eval"]); return np.sqrt(np.sum(d.n_eval*d[col]**2)/np.sum(d.n_eval))

div0 = sw[sw.frac_seed_div>0].dropna(subset=["base","hiN","hiS"])
print(f"div>0 n={len(div0)}")
# per-well: did hiN help, hurt, neutral?
dN = div0.hiN - div0.base
dS = div0.hiS - div0.base
print(f"hiN: improved {(dN<-0.1).sum()}, worsened {(dN>0.1).sum()}, neutral {((dN.abs()<=0.1)).sum()}")
print(f"hiN median delta = {dN.median():+.3f} ft, mean = {dN.mean():+.3f} ft")
print(f"hiS: improved {(dS<-0.1).sum()}, worsened {(dS>0.1).sum()}, neutral {((dS.abs()<=0.1)).sum()}")
print(f"hiS median delta = {dS.median():+.3f} ft, mean = {dS.mean():+.3f} ft")
# best of both per well (oracle over compute config) vs base -> upper bound on compute help
div0 = div0.copy()
div0["bestcfg"] = div0[["base","hiN","hiS"]].min(axis=1)
print(f"\nORACLE-best-config pooled = {pooled(div0,'bestcfg'):.2f} vs base {pooled(div0,'base'):.2f} (upper bound on compute help)")
# unbounded: even picking best per-well config (cheating) only gets to:
print(f"  i.e. even cheating config-selection caps gain at {pooled(div0,'base')-pooled(div0,'bestcfg'):.2f} ft")

# bothHi on div>0.5
bh = sw[sw.bothHi.notna()].copy()
print(f"\ndiv>0.5 bothHi available n={len(bh)}")
db = bh.bothHi - bh.base
print(f"bothHi: improved {(db<-0.1).sum()}, worsened {(db>0.1).sum()}")
print(f"bothHi median delta = {db.median():+.3f}, mean = {db.mean():+.3f}")
