"""exp152 decomposition — diagnostic: where does the headline blend's error live?
between(per-well level) vs within(shape). Decompose error of each arm + blend."""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import harness as H

D = H.load(); t = D["target"]; well = D["well"]; group = D["group"]
stack = D["proj_aug"]; u2 = D["u2net_ks"]
def r(p): return H.rmse(p, t)

def bw_error(pred, label):
    """decompose pooled MSE into between (per-well mean err) and within (residual err)."""
    df = pd.DataFrame({"w":well, "e":(pred - t)})
    # per-well mean error = between component (level offset of the prediction)
    mu = df.groupby("w")["e"].transform("mean").values
    between_mse = np.mean(mu**2)          # error explained by per-well mean error
    within_mse = np.mean((df["e"].values - mu)**2)
    tot = np.mean((pred-t)**2)
    print(f"  {label:16s} pooled={np.sqrt(tot):.4f}  between(level)={np.sqrt(between_mse):.4f}"
          f"  within(shape)={np.sqrt(within_mse):.4f}  (frac_between={between_mse/tot:.2%})")
    return between_mse, within_mse

print("=== error decomposition: between(per-well level offset) vs within(shape) ===")
for p,l in [(np.zeros_like(t),"persistence"),(stack,"stack"),(u2,"u2net"),
            (0.65*stack+0.35*u2,"blend.65")]:
    bw_error(p,l)

# Oracle: if we could perfectly fix the per-well level of the blend, what's the floor?
print("\n=== oracle level-correction floor (within-only error) ===")
bl = 0.65*stack+0.35*u2
df = pd.DataFrame({"w":well,"e":bl-t})
mu = df.groupby("w")["e"].transform("mean").values
oracle = bl - mu  # subtract each well's mean error => zero between error
print(f"  blend pooled={r(bl):.4f}  oracle-level-corrected={r(oracle):.4f}")
print(f"  => within-shape floor = {r(oracle):.4f}, between gap = {np.sqrt(r(bl)**2-r(oracle)**2):.4f}")
