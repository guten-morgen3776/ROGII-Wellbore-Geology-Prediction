"""
exp153 step3: principled level terms on top of dip formula (12.15).

Variants:
 (A) GR level shift but CONSTRAINED to a local window around dip prediction (smax small),
     and CONFIDENCE-WEIGHTED by mismatch-curve sharpness (sharp valley => trust shift).
 (B) GR correlation-based shift (maximize corr instead of min MSE) with local window.
 (C) Neighbor TVT-level IDW (exp116 lev term) — the clean term that gave +0.68.
 (D) dip + neighbor-level combined, with shrink.

All leak-free. Compare to dip-only 12.15 and persistence 15.91.
"""
import os, glob, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp152")); import harness as H
TRAIN = os.path.join(ROOT, "input/train")

D = H.load()
well = D["well"]; target = D["target"]; md_since = D["md_since"]; dz = D["dz"]; grp = D["group"]
bnd = np.where(well[1:] != well[:-1])[0] + 1
seg_start = np.concatenate([[0], bnd]); seg_end = np.concatenate([bnd, [len(well)]])
slices = {well[s]: (s, e) for s, e in zip(seg_start, seg_end)}
grp_map = {well[s]: grp[s] for s in seg_start}

dipz = np.load(os.path.join(ROOT, "EXP/exp153/dip_cache.npz"), allow_pickle=True)
cases = list(dipz["cases"]); bd = dipz["bd"]; c0 = float(dipz["c"])
bd_map = {cs: bd[i] for i, cs in enumerate(cases)}
dip_pred = np.zeros(len(target))
for case in cases:
    s, e = slices[case]
    dip_pred[s:e] = -c0 * (dz[s:e] - bd_map[case] * md_since[s:e])
print("dip-only", H.rmse(dip_pred, target))

ref = pd.read_csv(os.path.join(ROOT, "EXP/exp116/well_features.csv")).set_index("case")
PSxy = ref[["ps_x", "ps_y"]].values
cidx = {c: i for i, c in enumerate(ref.index.to_numpy())}

def load_well(case):
    df = pd.read_csv(os.path.join(TRAIN, f"{case}__horizontal_well.csv"))
    TI = df["TVT_input"].values; known = ~np.isnan(TI); ev = ~known
    ps = np.where(known)[0][-1]
    return dict(grh=df["GR"].values[ev], tps=df["TVT"].values[ps],
                true_eval_mean=float(np.nanmean(df["TVT"].values[ev])))

def load_tw(case):
    df = pd.read_csv(os.path.join(TRAIN, f"{case}__typewell.csv"))
    t = df["TVT"].values; g = df["GR"].values; m = ~np.isnan(t) & ~np.isnan(g)
    o = np.argsort(t[m]); return t[m][o], g[m][o]

WG = {}; lev_true = {}
for case in cases:
    w = load_well(case); tw_t, tw_g = load_tw(case)
    WG[case] = (w, tw_t, tw_g)
    lev_true[case] = w["true_eval_mean"] - w["tps"]   # neighbor reference level (leak-free as NEIGHBOR)

# ---------- (C) neighbor level IDW ----------
pos = PSxy[[cidx[c] for c in cases]]
tree = cKDTree(pos)
lev = np.array([lev_true[c] for c in cases]); N = len(cases)
def lev_idw(K):
    out = np.empty(N)
    for i in range(N):
        d, nn = tree.query(pos[i], k=K + 1)
        nb = np.array([j for j in nn if j != i][:K])
        dd = np.hypot(*(pos[nb] - pos[i]).T)
        w = 1.0 / np.maximum(dd, 1.0) ** 2; w /= w.sum()
        out[i] = np.sum(w * lev[nb])
    return out

print("\n=== (C) dip + neighbor-level IDW ===")
bestC = (1e9, None)
for K in [8, 16, 30, 50]:
    lv = lev_idw(K)
    lv_map = {cases[i]: lv[i] for i in range(N)}
    for kap in [0.3, 0.5, 0.7, 1.0]:
        pred = dip_pred.copy()
        for case in cases:
            s, e = slices[case]; pred[s:e] += kap * lv_map[case]
        r = H.rmse(pred, target)
        if r < bestC[0]: bestC = (r, (K, kap), lv_map)
        if K in (16,) and kap in (0.5, 1.0): print(f"  K={K} kap={kap}: {r:.4f}")
print("BEST dip+neighbor-level:", bestC[0], bestC[1])
lv_best = bestC[2]

# ---------- (A/B) confidence-weighted GR shift, local window, on top of dip+neighbor-level ----------
def gr_shift(case, T0, smax, ds, mode):
    w, tw_t, tw_g = WG[case]; grh = w["grh"]
    ok = ~np.isnan(grh)
    if ok.sum() < 30: return 0.0, 0.0
    grh = grh[ok]; T0v = T0[ok]
    ss = np.arange(-smax, smax + 1e-9, ds)
    scores = np.full(len(ss), -np.inf)
    for k, s in enumerate(ss):
        gq = np.interp(T0v + s, tw_t, tw_g, left=np.nan, right=np.nan)
        m = ~np.isnan(gq)
        if m.sum() < 30: continue
        a = grh[m]; b = gq[m]
        if mode == "corr":
            sa, sb = a.std(), b.std()
            if sa < 1e-6 or sb < 1e-6: continue
            scores[k] = np.corrcoef(a, b)[0, 1]
        else:  # neg mse on demeaned
            scores[k] = -np.mean(((a - a.mean()) - (b - b.mean())) ** 2)
    if not np.isfinite(scores).any(): return 0.0, 0.0
    kbest = int(np.argmax(scores)); sstar = ss[kbest]
    # confidence = peak prominence relative to median
    fin = scores[np.isfinite(scores)]
    conf = (scores[kbest] - np.median(fin)) / (np.std(fin) + 1e-9)
    return sstar, conf

print("\n=== (A/B) GR shift on top of dip+neighbor-level (local window + confidence gate) ===")
# base = dip + best neighbor level
base = dip_pred.copy()
for case in cases:
    s, e = slices[case]; base[s:e] += bestC[1][1] * lv_best[case]
print("base(dip+lev)", H.rmse(base, target))

for smax in [5.0, 8.0, 12.0]:
    for mode in ["mse", "corr"]:
        sv = {}; cf = {}
        for case in cases:
            s, e = slices[case]
            T0 = WG[case][0]["tps"] + base[s:e]
            v, conf = gr_shift(case, T0, smax, 0.25, mode)
            sv[case] = v; cf[case] = conf
        cfa = np.array([cf[c] for c in cases])
        cthr = np.median(cfa)  # only trust above-median-confidence wells
        for kap in [0.0, 0.15, 0.3, 0.5]:
            for gate in [False, True]:
                pred = base.copy()
                for case in cases:
                    s, e = slices[case]
                    g = (cf[case] > cthr) if gate else True
                    if g: pred[s:e] += kap * sv[case]
                r = H.rmse(pred, target)
                if kap > 0 and (gate or kap in (0.3,)):
                    print(f"  smax={smax} {mode} kap={kap} gate={gate}: {r:.4f}")
