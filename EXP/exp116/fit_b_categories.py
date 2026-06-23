import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from scipy.stats import gaussian_kde
from scipy.signal import argrelextrema
import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, "well_features.csv"))
b = df["b_full"].astype(float).values
n = len(b)
print(f"n_rows={n}")
print(f"b_full: min={b.min():.5f} max={b.max():.5f} mean={b.mean():.5f} std={b.std():.5f}")
assert not np.isnan(b).any(), "NaN present in b_full"

# ---- 1. GMM 2-component ----
X = b.reshape(-1, 1)
gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=0, n_init=20)
gmm.fit(X)
means = gmm.means_.flatten()
sds = np.sqrt(gmm.covariances_.flatten())
weights = gmm.weights_.flatten()

# order components so index 0 = negative (low) peak, index 1 = positive (high) peak
order = np.argsort(means)  # ascending -> [neg, pos]
means = means[order]
sds = sds[order]
weights = weights[order]
neg_idx, pos_idx = 0, 1  # after reorder
print("\n--- GMM (ordered: [neg,pos]) ---")
print("means  ", means)
print("sds    ", sds)
print("weights", weights)

# posterior probability of belonging to the POSITIVE (high) peak
# recompute posteriors with reordered components
def gauss(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))

resp_neg = weights[0] * gauss(b, means[0], sds[0])
resp_pos = weights[1] * gauss(b, means[1], sds[1])
post_pos = resp_pos / (resp_neg + resp_pos)

# ---- 2. KDE: verify bimodality, peaks, valley ----
kde = gaussian_kde(b)
grid = np.linspace(b.min(), b.max(), 2000)
dens = kde(grid)
maxima = argrelextrema(dens, np.greater)[0]
minima = argrelextrema(dens, np.less)[0]
peak_x = grid[maxima]
peak_y = dens[maxima]
valley_x = grid[minima]
valley_y = dens[minima]
# keep prominent peaks (relative height)
order_pk = np.argsort(peak_y)[::-1]
top_peaks = peak_x[order_pk][:3]
print("\n--- KDE ---")
print("peaks_x", np.round(peak_x, 4), "heights", np.round(peak_y, 2))
print("valleys_x", np.round(valley_x, 4), "heights", np.round(valley_y, 2))
print("top peaks (by height)", np.round(top_peaks, 4))

# bimodal if >=2 KDE maxima and GMM weights both meaningful and means well-separated
bimodal_kde = len(maxima) >= 2
sep = abs(means[1] - means[0]) / np.mean(sds)
bimodal_gmm = (weights.min() > 0.1) and (sep > 2.0)
bimodal_confirmed = bool(bimodal_kde and bimodal_gmm)
print(f"\nbimodal_kde={bimodal_kde} (n_maxima={len(maxima)}), separation/sd={sep:.2f}, "
      f"min_weight={weights.min():.3f} -> bimodal_confirmed={bimodal_confirmed}")

# valley emptiness: fraction with |b|<0.005
valley_empty_frac = float(np.mean(np.abs(b) < 0.005))
print(f"valley_empty_frac (|b|<0.005) = {valley_empty_frac:.4f}  (count={int(np.sum(np.abs(b)<0.005))})")

# ---- 3. categorize ----
# NOTE on the rule: the two peaks are ~6.7 sd apart, so the GMM posterior is
# SATURATED (jumps ~0 <-> ~1 across the empty valley). A posterior-band edge
# definition (0.15<=post<=0.85) yields ZERO wells -> degenerate. Because the
# valley is empty, "edge" = the AMBIGUOUS / boundary region is best read as the
# INNER FLANK of each peak (wells nearest the empty valley). We therefore define
# edge by b-distance to the valley center, and keep posterior as a reported field.
HI, LO = 0.85, 0.15          # posterior thresholds (reported / still applied)
SD_MULT = 2.5                # others = outer tail beyond +2.5 sd of assigned peak
EDGE_W = 0.015               # |b|<EDGE_W = inner flank near valley = edge
VALLEY = float(valley_x[np.argmin(np.abs(valley_x))]) if len(valley_x) else 0.0

def categorize(bv, pp):
    assigned_pos = pp >= 0.5
    mu = means[1] if assigned_pos else means[0]
    sd = sds[1] if assigned_pos else sds[0]
    # others: extreme OUTER tail of assigned component (priority over edge).
    # "outer" = away from the valley (extreme far side of the peak).
    if assigned_pos:
        outer = bv > mu + SD_MULT * sd
    else:
        outer = bv < mu - SD_MULT * sd
    if outer:
        return "others"
    # edge: ambiguous boundary region = inner flank near the empty valley.
    # Captured either by an unsaturated posterior OR by b-proximity to the valley.
    if (LO <= pp <= HI) or (abs(bv - VALLEY) < EDGE_W):
        return "edge"
    # confident peak membership
    if pp > HI:
        return "high_b_peak"
    return "low_b_peak"

cats = np.array([categorize(b[i], post_pos[i]) for i in range(n)])
from collections import Counter
cnt = Counter(cats)
counts = {k: int(cnt.get(k, 0)) for k in ["high_b_peak", "low_b_peak", "edge", "others"]}
print("\n--- category counts ---")
print(counts)
print("means by category:")
for k in ["high_b_peak", "low_b_peak", "edge", "others"]:
    m = cats == k
    if m.sum():
        print(f"  {k:12s} n={m.sum():4d}  b range=[{b[m].min():.4f},{b[m].max():.4f}] mean={b[m].mean():.4f}")

# ---- 4. save csv ----
out = pd.DataFrame({
    "case": df["case"].values,
    "b_full": b,
    "gmm_post_pos": post_pos,
    "category": cats,
})
csv_path = os.path.join(BASE, "b_categories.csv")
out.to_csv(csv_path, index=False)
print(f"\nsaved {csv_path}")

# dump machine-readable result
result = {
    "means": means.tolist(),
    "sds": sds.tolist(),
    "weights": weights.tolist(),
    "valley_empty_frac": valley_empty_frac,
    "counts": counts,
    "bimodal_confirmed": bimodal_confirmed,
    "kde_peaks": np.round(peak_x, 5).tolist(),
    "kde_valleys": np.round(valley_x, 5).tolist(),
    "separation_over_sd": float(sep),
}
print("\nRESULT_JSON " + json.dumps(result))
