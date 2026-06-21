import numpy as np
import pandas as pd

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
W = pd.read_pickle("EXP/exp104/exp104_well.pkl")

wid = P["wid"]
md_from_ps = P["md_from_ps"]
err_fin = P["err_fin"]

# --- METHOD: recompute per-well first100/last100 from POINTS directly,
#     NOT from W.err_fin_first100/last100 columns (different slicing than analyst). ---
# Build per-well arrays.
order = np.argsort(wid, kind="stable")
wid_s = wid[order]; md_s = md_from_ps[order]; ef_s = err_fin[order]

uniq, starts = np.unique(wid_s, return_index=True)
ends = np.append(starts[1:], len(wid_s))

rows = []
for w, a, b in zip(uniq, starts, ends):
    md = md_s[a:b]; ef = ef_s[a:b]
    n = b - a
    # define first/last 100 ft by md_from_ps thresholds relative to this well's range
    md0 = md.min(); md1 = md.max()
    first_mask = md <= md0 + 100
    last_mask = md >= md1 - 100
    af100 = np.abs(ef[first_mask]).mean() if first_mask.any() else np.nan
    al100 = np.abs(ef[last_mask]).mean() if last_mask.any() else np.nan
    rmse_fin = np.sqrt(np.mean(ef**2))
    rows.append((w, n, af100, al100, rmse_fin))

D = pd.DataFrame(rows, columns=["wid","n","af100","al100","rmse_fin"]).set_index("wid")

# classify: bad-from-PS = |first100|>3ft
bad = D[D["af100"] > 3.0]
print("=== d_bad_from_PS (|err_fin_first100|>3ft), recomputed from points ===")
print("n wells:", len(bad))
print("mean |first100|:", round(bad["af100"].mean(),3))
print("mean |last100| :", round(bad["al100"].mean(),3))
print("mean per-well rmse_fin:", round(bad["rmse_fin"].mean(),3))

# pooled rmse over concatenated eval pts of those wells
badset = set(bad.index)
m = np.array([w in badset for w in wid])
ef_pool = err_fin[m]
print("pooled pts:", m.sum())
print("pooled rmse_fin:", round(np.sqrt(np.mean(ef_pool**2)),3))

# --- CROSS-CHECK using the well-file's own columns (analyst's likely source) ---
print("\n=== cross-check using W.err_fin_first100 column ===")
W2 = W.copy()
badW = W2[W2["err_fin_first100"].abs() > 3.0]
print("n wells:", len(badW))
print("mean |first100|:", round(badW["err_fin_first100"].abs().mean(),3))
print("mean |last100| :", round(badW["err_fin_last100"].abs().mean(),3))
print("mean rmse_fin:", round(badW["rmse_fin"].mean(),3))
mW = np.array([w in set(badW.index) for w in wid])
print("pooled pts:", mW.sum())
print("pooled rmse_fin:", round(np.sqrt(np.mean(err_fin[mW]**2)),3))

# --- skeptic angle: is the TAIL actually bad-from-PS, or is it big-rmse wells? ---
# Take the worst wells by rmse_fin and see how many are "bad from PS".
print("\n=== worst-rmse wells: are the catastrophic ones bad-from-PS? ===")
topN = D.sort_values("rmse_fin", ascending=False).head(15)
print(topN[["n","af100","al100","rmse_fin"]].round(2).to_string())

# Among the 6 bad-from-PS wells, list them
print("\n=== the bad-from-PS wells (points method) ===")
print(bad[["n","af100","al100","rmse_fin"]].round(2).to_string())

# breakaway alternative: wells with big last100 but small first100
print("\n=== late-breakaway wells (|first100|<=3 but |last100|>15) ===")
late = D[(D["af100"]<=3.0) & (D["al100"]>15.0)]
print("n:", len(late), "mean last100:", round(late["al100"].mean(),2) if len(late) else "-",
      "mean rmse_fin:", round(late["rmse_fin"].mean(),2) if len(late) else "-")
