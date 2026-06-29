"""Adversarial transfer verification of exp144-U2Net x exp119-proj_aug blend.
Run with EXP/exp008/.venv/bin/python. Reproduces diffuse_screen, excl-divergent,
52-well bootstrap, weight-overfit half/half, vs known over-transfer blends."""
import sys; sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H
import numpy as np, pandas as pd

D = H.load(); t = D["target"]; w = D["well"]
assert round(H.rmse(0*t, t), 4) == 15.9099, "persistence sanity failed"
a = D["proj_aug"]; b = D["u2net_ks"]; bl = 0.65*a + 0.35*b
print("blend RMSE:", round(H.rmse(bl, t), 4), "| resid corr:", round(np.corrcoef(a-t, b-t)[0,1], 4))

# diffuse screen
print("diffuse_screen(blend, proj_aug):")
for k, v in H.diffuse_screen(bl, a, t, w).items():
    print("  ", k, round(v, 4) if isinstance(v, float) else v)

# excl-divergent (the thin-tail discriminator)
rb = H.perwell_rmse(a, t, w)
for thr in (20, 15):
    keep = set(rb[rb <= thr].index); m = pd.Series(w).isin(keep).values
    print(f"excl base_rmse>{thr} ({773-len(keep)} wells): gain {H.rmse(bl[m],t[m])-H.rmse(a[m],t[m]):+.4f}")

# 52-well bootstrap vs proven over-transfer blends
wells = np.array(sorted(set(w))); wmap = {x: i for i, x in enumerate(wells)}
widx = np.array([wmap[x] for x in w]); rng = np.random.default_rng(0)
def boot(pred, base, n=2000):
    g = [H.rmse(pred[mm], t[mm]) - H.rmse(base[mm], t[mm])
         for mm in (np.isin(widx, rng.choice(len(wells), 52, replace=False)) for _ in range(n))]
    g = np.array(g); return round(g.mean(), 4), round((g < 0).mean(), 3)
print("52-well bootstrap (mean_gain, P(gain<0)):")
print("  blend vs proj_aug      :", boot(bl, a))
print("  blend(8.258) vs d41 [exp059 success] :", boot(D["blend"], D["d41"]))
print("  proj_aug vs blend [exp094 success]   :", boot(a, D["blend"]))
