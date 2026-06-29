"""Where does the signal live? Decompose target variation.
Since 95% same-formation, the discrete label is constant -> useless. The real target
variation is WITHIN-formation. Quantify: target std overall vs within-(well,form).
Also test: does a FINER discretization (typewell GR-quantile sub-bins) help? i.e. classify
not just formation but typewell DEPTH-position via GR matching -> that IS continuous matching
in disguise. Show discretization just relocates the multimodality problem."""
import sys, os, numpy as np, pandas as pd
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT,"EXP/exp152")); import harness as H
D=H.load(); well=D["well"]; target=D["target"]
c=np.load(f"{ROOT}/EXP/exp153/oracle_cache.npz",allow_pickle=True)
true_form=c["true_form"]

print("target std (=persistence rmse, mean~0):", target.std(), "rmse", H.rmse(0*target,target))
# variance explained by oracle per-(well,formation) mean
df=pd.DataFrame({'w':well,'f':true_form,'t':target})
df['m']=df.groupby(['w','f'])['t'].transform('mean')
ss_tot=(target**2).sum(); ss_res=((target-df['m'].values)**2).sum()
print("oracle (well,form) mean removes var frac:", 1-ss_res/ss_tot, " residual rmse:", np.sqrt(ss_res/len(target)))
# within-well only (no form): per-well mean = the level component
df['mw']=df.groupby('w')['t'].transform('mean')
ss_resw=((target-df['mw'].values)**2).sum()
print("oracle per-WELL mean (level) removes var frac:", 1-ss_resw/ss_tot, " resid rmse:", np.sqrt(ss_resw/len(target)))
# so within-(well) residual after removing level:
print("=> within-well scatter rmse (irreducible by any per-well constant):", np.sqrt(ss_resw/len(target)))

# Among the SAME-formation 95%: does formation give ANY extra over per-well constant? No (constant per well).
# The bottom line: discrete formation label = nearly constant per well -> can't beat per-well constant=persistence.
