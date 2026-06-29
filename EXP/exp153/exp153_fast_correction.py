"""
exp153 v5 — fast vectorized windowed EGFDL gradient correction on a PRIOR.

Prior options: persistence (delta 0) OR exp116 geometric formula (best clean formula).
At each eval point: local typewell EGFDL slope dGR/dTVT around prior TVT; correction
delta_corr = clip((g - g_prior)/slope) * alpha. Non-causal (window around the prior,
not running) so it vectorizes. Tests whether geosteer GR adds ANY clean signal on a
good prior.
"""
import pandas as pd, numpy as np, os, sys
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
TRAIN = f"{ROOT}/input/train"


def load_well(wid):
    return (pd.read_csv(f"{TRAIN}/{wid}__horizontal_well.csv"),
            pd.read_csv(f"{TRAIN}/{wid}__typewell.csv"))


def ps_info(hw):
    known = hw["TVT_input"].notna().values
    ps = np.where(known)[0][-1]
    return ps, float(hw["TVT_input"].iloc[ps]), float(hw["Z"].iloc[ps])


def build_ref(tw):
    ref = tw[tw["Geology"] == "EGFDL"].dropna(subset=["GR", "TVT"])
    if len(ref) < 5:
        return None, None
    t = ref["TVT"].values.astype(float); g = ref["GR"].values.astype(float)
    o = np.argsort(t); return t[o], g[o]


# exp116 prior: TVT = TVT_PS - c*(dZ - b*dN). We'll load per-well b_pred80 + azimuth.
def load_exp116():
    df = pd.read_csv(f"{ROOT}/EXP/exp116/estimation_accuracy.csv")
    return df.set_index("case")


def exp116_prior_delta(hw, row116, c=0.6):
    """delta = -c*(dZ - b*dN). dN = horizontal displacement projected on azimuth."""
    ps, tvt_ps, z_ps = ps_info(hw)
    ez = hw[hw["TVT_input"].isna()]
    dZ = ez["Z"].values - z_ps
    psx = row116["psx"]; psy = row116["psy"]; ux = row116["ux"]; uy = row116["uy"]
    dN = (ez["X"].values - psx) * ux + (ez["Y"].values - psy) * uy
    b = row116["b_pred80"]
    return -c * (dZ - b * dN)


def windowed_gradient_correction(hw, tw, prior_delta, W=10.0, alpha=0.4, clip=5.0, slope_min=0.3):
    ps, tvt_ps, z_ps = ps_info(hw)
    ref_tvt, ref_gr = build_ref(tw)
    ez = hw[hw["TVT_input"].isna()]
    n = len(ez)
    out = prior_delta.copy()
    if ref_tvt is None:
        return out
    eg = ez["GR"].values.astype(float)
    prior_tvt = tvt_ps + prior_delta
    # vectorized: for each point, window mask via searchsorted on sorted ref_tvt
    lo = np.searchsorted(ref_tvt, prior_tvt - W)
    hi = np.searchsorted(ref_tvt, prior_tvt + W)
    g_prior = np.interp(prior_tvt, ref_tvt, ref_gr)
    for i in range(n):
        g = eg[i]
        if not np.isfinite(g) or hi[i] - lo[i] < 3:
            continue
        st = ref_tvt[lo[i]:hi[i]] - prior_tvt[i]
        sg = ref_gr[lo[i]:hi[i]]
        A = np.vstack([st, np.ones(len(st))]).T
        coef = np.linalg.lstsq(A, sg, rcond=None)[0]
        slope = coef[0]
        if abs(slope) < slope_min:
            continue
        corr = np.clip((g - g_prior[i]) / slope, -clip, clip)
        out[i] = prior_delta[i] + alpha * corr
    return out


def run(prior_kind, W, alpha, clip, c=0.6):
    D = H.load(); wids = pd.unique(D["well"]); target = D["target"]; n = len(target)
    df116 = load_exp116() if prior_kind == "exp116" else None
    pred = np.zeros(n); prior_only = np.zeros(n); pos = 0
    for wid in wids:
        hw, tw = load_well(wid)
        n_ez = hw["TVT_input"].isna().sum()
        if prior_kind == "persist":
            pd0 = np.zeros(n_ez)
        else:
            try:
                pd0 = exp116_prior_delta(hw, df116.loc[wid], c=c)
            except Exception:
                pd0 = np.zeros(n_ez)
        prior_only[pos:pos+n_ez] = pd0
        p = windowed_gradient_correction(hw, tw, pd0, W=W, alpha=alpha, clip=clip)
        pred[pos:pos+n_ez] = p; pos += n_ez
    return pred, prior_only, target, D


if __name__ == "__main__":
    D = H.load(); target = D["target"]; n = len(target)
    print("persistence:", round(H.rmse(np.zeros(n), target), 4))
    # exp116 prior alone
    p116, pr116, tgt, _ = run("exp116", W=10, alpha=0.0, clip=5)
    print("exp116 prior alone:", round(H.rmse(pr116, tgt), 4))
    for prior in ["persist", "exp116"]:
        for (W, alpha, clip) in [(10, 0.3, 5), (10, 0.6, 5), (8, 0.4, 4)]:
            pred, pr, tgt, _ = run(prior, W, alpha, clip)
            r = H.rmse(pred, tgt); rb = H.rmse(pr, tgt)
            ds = H.diffuse_screen(pred, pr, tgt, D["well"], Ks=(20,))
            print(f"prior={prior:7s} W{W} a{alpha} clip{clip}: CV {r:.4f}  (prior {rb:.4f}, gain {r-rb:+.4f})  "
                  f"med_pw {ds['median_perwell_delta']:+.3f} excl20 {ds['excl20_gain']:+.3f}")
