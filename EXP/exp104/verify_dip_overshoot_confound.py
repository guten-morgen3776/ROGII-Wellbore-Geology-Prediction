import numpy as np
P = np.load("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp104/exp104_point.npz", allow_pickle=True)
e=P["err_raw"]; d=P["drift_raw"]; dt=P["drift_true"]; h=P["h"]
ex=h>0
e,d,dt=e[ex],d[ex],dt[ex]

# CONFOUND CHECK 1: err_raw = drift_raw - drift_true BY CONSTRUCTION.
# So corr(err, drift_raw) is partly MECHANICAL (err contains +drift_raw).
# The honest question: does predicted drift help or hurt vs ZERO drift (persistence)?
# err_flat magnitude = |drift_true| (since flat err = anchor-true = -drift_true).
# overshoot harms only if |err_raw|>|err_flat| i.e. |drift_raw-drift_true|>|drift_true|.
err_flat_mag = np.abs(dt)            # persistence abs error
worse = np.abs(e) > err_flat_mag      # raw UK worse than just persisting
print("frac extrap where rawUK WORSE than persistence =", round(worse.mean(),4))
# Among the worse ones, is it overshoot (same dir, too far) the dominant cause?
same_dir = np.sign(d)==np.sign(dt)
overshoot = same_dir & (np.abs(d)>np.abs(dt))
wrongdir = np.sign(d)!=np.sign(dt)
print("among WORSE pts: overshoot frac =", round(overshoot[worse].mean(),4),
      " wrongdir frac =", round(wrongdir[worse].mean(),4))
print("among WORSE pts: mean |drift_raw|=",round(np.abs(d[worse]).mean(),2),
      " mean |drift_true|=",round(np.abs(dt[worse]).mean(),2))

# CONFOUND CHECK 2: partial — remove the mechanical drift_true component.
# corr(err, drift_raw) controlling for drift_true. Residualize drift_raw on drift_true.
b = np.cov(d,dt)[0,1]/dt.var()
d_resid = d - b*dt
r_partial = np.corrcoef(e, d_resid)[0,1]
print("partial corr(err_raw, drift_raw | drift_true) =", round(r_partial,4))

# CHECK 3: SSE contribution. Of total extrap SSE, how much from overshoot vs wrongdir vs undershoot?
und = same_dir & (np.abs(d)<np.abs(dt))
sse=lambda m: (e[m]**2).sum()
tot=(e**2).sum()
print("SSE share overshoot=",round(sse(overshoot)/tot,3),
      " undershoot=",round(sse(und)/tot,3)," wrongdir=",round(sse(wrongdir)/tot,3))
# RMSE per category
for nm,m in [("overshoot",overshoot),("undershoot",und),("wrongdir",wrongdir)]:
    print(f"  {nm}: n={m.sum()} rmse_raw={np.sqrt((e[m]**2).mean()):.2f} rmse_flat={np.sqrt((dt[m]**2).mean()):.2f}")
