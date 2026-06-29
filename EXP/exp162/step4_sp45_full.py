"""exp162 step4: sp45 full branch honest OOF = projection(0.3*sub1_smoothed + 0.7*sub2).

Faithfully reproduces the public notebook sp45 branch on the 773-well train set, leak-free:
  - sub_1 = base + apply_pp(ridge_stack_OOF, pf_ancc, alpha1/tau85/wpf0.09)  [cell 14], then
            per-well Savitzky-Golay (w=17,p=3) as cells 13/15 apply before the blend
  - sub_2 = PF lik-ensemble + beam + selector tvt (step2, leak-free, no physical override)
  - blend = 0.3*sub_1 + 0.7*sub_2                                            [cell 19]
  - projection = per-well robust deg-4 fit, 0.25*tvt + 0.75*fit              [cell 20]
"""
import numpy as np, time
from scipy.signal import savgol_filter
from sklearn.metrics import root_mean_squared_error as rmse

SCRATCH = "/private/tmp/claude-501/-Users-aokitenju-kaggle-ROGII-Wellbore-Geology-Prediction/3710912a-7b9f-4345-832e-581ea8968a9d/scratchpad"
t0 = time.time()

s1 = np.load(f"{SCRATCH}/sp45_sub1_oof.npz", allow_pickle=True)
id1 = s1["id"].astype(str); well = s1["well"].astype(str)
sub1 = s1["pred"].astype(float); ytrue = s1["ytrue"].astype(float); base = s1["base"].astype(float)

s2 = np.load(f"{SCRATCH}/sp45_sub2_oof.npz", allow_pickle=True)
id2 = s2["id"].astype(str); sub2_raw = s2["pred"].astype(float)
m2 = dict(zip(id2, sub2_raw))

g = np.load(f"{SCRATCH}/geom_cache.npz", allow_pickle=True)
gid = g["id"].astype(str); gZ = g["Z"].astype(float); gMD = g["MD"].astype(float)
Zm = dict(zip(gid, gZ)); MDm = dict(zip(gid, gMD))
wk = g["well_keys"].astype(str)
anchor = dict(zip(wk, g["anchor"].astype(float)))
ps = dict(zip(wk, g["ps"].astype(float))); end = dict(zip(wk, g["end"].astype(float)))

# --- sub_1 per-well Savitzky-Golay (cell 13 sg_smooth defaults w=17,p=3) ---
def sg_smooth_arr(pred, well, sg_w=17, sg_p=3):
    out = pred.copy()
    order = np.argsort(well, kind="stable")
    w_sorted = well[order]
    # contiguous groups
    i = 0; n = len(w_sorted)
    while i < n:
        j = i
        while j < n and w_sorted[j] == w_sorted[i]:
            j += 1
        idx = order[i:j]
        v = pred[idx]; m = len(v); wl = min(sg_w, m)
        if wl % 2 == 0: wl -= 1
        if wl >= sg_p + 2:
            out[idx] = savgol_filter(v, wl, sg_p)
        i = j
    return out

sub1_sm = sg_smooth_arr(sub1, well)
print("sub1 CV (raw)         :", round(rmse(ytrue, sub1), 4), flush=True)
print("sub1 CV (sg-smoothed) :", round(rmse(ytrue, sub1_sm), 4), flush=True)

# --- align sub2 to sub1 id order ---
sub2 = np.array([m2.get(i, np.nan) for i in id1], dtype=float)
miss = int(np.isnan(sub2).sum())
print("sub2 missing ids:", miss, flush=True)
if miss:
    sub2[np.isnan(sub2)] = base[np.isnan(sub2)]
print("sub2 CV               :", round(rmse(ytrue, sub2), 4), flush=True)

# --- blend 0.3*sub1 + 0.7*sub2 (cell 19) ---
blend = 0.3 * sub1_sm + 0.7 * sub2
print("blend(0.3/0.7) CV     :", round(rmse(ytrue, blend), 4), flush=True)

# --- projection (cell 20): per-well robust deg-4 fit of (tvt+Z-anchor) vs normalized MD ---
def robfit(s, y, deg=5):
    if len(s) < deg + 2:
        return y.copy()
    c = np.polyfit(s, y, deg)
    for _ in range(4):
        r = y - np.polyval(c, s)
        sc = np.median(np.abs(r)) * 1.4826 + 1e-6
        c = np.polyfit(s, y, deg, w=1.0 / (1.0 + (r / (2.0 * sc)) ** 2))
    return np.polyval(c, s)

Z_arr = np.array([Zm[i] for i in id1]); MD_arr = np.array([MDm[i] for i in id1])
proj = blend.copy()
order = np.argsort(well, kind="stable"); w_sorted = well[order]
i = 0; n = len(w_sorted); n_ok = 0
while i < n:
    j = i
    while j < n and w_sorted[j] == w_sorted[i]:
        j += 1
    wid = w_sorted[i]; idx = order[i:j]
    a = anchor.get(wid); p = ps.get(wid); e = end.get(wid)
    if a is None or len(idx) < 5:
        i = j; continue
    md = MD_arr[idx]; Z = Z_arr[idx]; tvt = blend[idx]
    s = (md - p) / max(e - p, 1e-6)
    fit = robfit(s, (tvt + Z) - a, 4)
    tvt_fit_full = (a + fit) - Z
    tvt_fit = 0.25 * tvt + 0.75 * tvt_fit_full
    if np.all(np.isfinite(tvt_fit)):
        proj[idx] = tvt_fit; n_ok += 1
    i = j
print(f"projection applied to {n_ok} wells", flush=True)
print("*** sp45 FULL (projection) honest 773-CV =", round(rmse(ytrue, proj), 4), "***", flush=True)

np.savez(f"{SCRATCH}/sp45_full_oof.npz", id=id1, well=well, ytrue=ytrue, base=base,
         sub1=sub1_sm, sub2=sub2, blend=blend, proj=proj)
print("saved sp45_full_oof.npz  %.0fs"%(time.time()-t0), flush=True)
