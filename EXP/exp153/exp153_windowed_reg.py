"""
exp153 v2 — EGFDL registration with PERSISTENCE PRIOR / local window.

Naive nearest-GR match catastrophic (level offset). The geosteering reframe is useful
only RELATIVE to persistence: within EGFDL the bit moves slowly, so search GR match
ONLY in a local TVT window around the persistence prior (TVT_PS), and shrink toward 0.

Variants:
  (A) windowed nearest-GR: argmin |ref_gr - g| restricted to |ref_tvt - tvt_prior| < W
  (B) prior_w soft penalty: argmin |ref_gr-g| + lam*|ref_tvt - tvt_prior|
  (C) shrink: pred_delta = alpha * windowed_match_delta  (alpha in [0,1])
  (D) running prior: tvt_prior advances as predicted (causal), so window tracks the bit.

We also need an ANCHOR: align typewell EGFDL TVT datum to the well at PS. Use the
known TVT_PS and the GR at PS to find the offset (register the PS GR to typewell EGFDL,
or simply shift typewell so its EGFDL median TVT aligns). Test anchor-by-PS-GR.

Honest 773 CV, delta space, persistence sanity 15.9099.
"""
import pandas as pd, numpy as np, os, sys
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
TRAIN = f"{ROOT}/input/train"


def load_well(wid):
    hw = pd.read_csv(f"{TRAIN}/{wid}__horizontal_well.csv")
    tw = pd.read_csv(f"{TRAIN}/{wid}__typewell.csv")
    return hw, tw


def ps_info(hw):
    known = hw["TVT_input"].notna().values
    ps = np.where(known)[0][-1]
    return ps, float(hw["TVT_input"].iloc[ps]), float(hw["Z"].iloc[ps])


def build_ref(tw, restrict=True):
    ref = tw[tw["Geology"] == "EGFDL"] if restrict else tw
    ref = ref.dropna(subset=["GR", "TVT"])
    if len(ref) < 5:
        return None, None
    t = ref["TVT"].values.astype(float)
    g = ref["GR"].values.astype(float)
    o = np.argsort(t)
    return t[o], g[o]


def anchor_offset(hw, ref_tvt, ref_gr, ps):
    """Align typewell EGFDL TVT datum to the well using known build-zone GR vs TVT.
    Use all KNOWN rows (TVT_input not nan) that have GR: for each known point we know its
    true TVT and GR; find the constant shift s minimizing sum over known of
    (GR_known - ref_gr(TVT_known + s))^2. Returns s (add to ref_tvt to align to well)."""
    known = hw[hw["TVT_input"].notna()].dropna(subset=["GR"])
    if len(known) < 10:
        return 0.0
    tk = known["TVT_input"].values.astype(float)
    gk = known["GR"].values.astype(float)
    # ref interp
    def cost(s):
        gi = np.interp(tk + s, ref_tvt, ref_gr, left=np.nan, right=np.nan)
        m = np.isfinite(gi)
        if m.sum() < 5:
            return 1e9
        return np.mean((gk[m] - gi[m]) ** 2)
    grid = np.arange(-40, 40.5, 1.0)
    cs = [cost(s) for s in grid]
    return float(grid[int(np.argmin(cs))])


def predict_well(hw, tw, mode="windowed", W=8.0, lam=2.0, alpha=1.0,
                 restrict=True, anchor=False):
    ps, tvt_ps, z_ps = ps_info(hw)
    ref_tvt, ref_gr = build_ref(tw, restrict)
    if ref_tvt is None:
        ez = hw[hw["TVT_input"].isna()]
        return np.zeros(len(ez))
    s = anchor_offset(hw, ref_tvt, ref_gr, ps) if anchor else 0.0
    ref_tvt = ref_tvt + s  # aligned to well frame
    ez = hw[hw["TVT_input"].isna()]
    eg = ez["GR"].values.astype(float)
    pred = np.zeros(len(ez))
    prior = tvt_ps
    for i in range(len(ez)):
        g = eg[i]
        if not np.isfinite(g):
            pred[i] = (prior - tvt_ps)  # carry prior
            continue
        if mode == "windowed":
            m = np.abs(ref_tvt - prior) <= W
            if m.sum() < 2:
                pred[i] = prior - tvt_ps
                continue
            d = np.abs(ref_gr[m] - g)
            j = np.argmin(d)
            t_match = ref_tvt[m][j]
        elif mode == "soft":
            d = np.abs(ref_gr - g) + lam * np.abs(ref_tvt - prior)
            t_match = ref_tvt[np.argmin(d)]
        pred[i] = (t_match - tvt_ps) * alpha
        # causal running prior: shrink update so prior tracks slowly
        prior = tvt_ps + pred[i]
    return pred


def run(mode, **kw):
    D = H.load()
    wids = pd.unique(D["well"]); well = D["well"]; target = D["target"]; n = len(target)
    pred = np.zeros(n); pos = 0
    for wid in wids:
        hw, tw = load_well(wid)
        n_ez = hw["TVT_input"].isna().sum()
        p = predict_well(hw, tw, mode=mode, **kw)
        pred[pos:pos + n_ez] = p
        pos += n_ez
    return pred, target, well, D


if __name__ == "__main__":
    import itertools
    D = H.load(); target = D["target"]; n = len(target)
    print(f"persistence: {H.rmse(np.zeros(n), target):.4f}\n")
    configs = [
        ("windowed", dict(W=5, alpha=1.0, restrict=True, anchor=False)),
        ("windowed", dict(W=10, alpha=1.0, restrict=True, anchor=False)),
        ("windowed", dict(W=5, alpha=0.5, restrict=True, anchor=False)),
        ("windowed", dict(W=10, alpha=0.3, restrict=True, anchor=False)),
        ("windowed", dict(W=8, alpha=1.0, restrict=True, anchor=True)),
        ("soft", dict(lam=3.0, alpha=1.0, restrict=True, anchor=True)),
    ]
    for mode, kw in configs:
        pred, tgt, well, _ = run(mode, **kw)
        r = H.rmse(pred, tgt)
        print(f"{mode:9s} {kw}: CV {r:.4f}")
