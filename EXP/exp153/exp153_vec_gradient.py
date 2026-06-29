"""
exp153 v6 — FULLY VECTORIZED EGFDL gradient correction.

Precompute typewell EGFDL GR(TVT) on a fine grid + local slope dGR/dTVT (smoothed).
Then for all eval points at once:
  g_prior = interp GR at prior TVT
  slope    = interp slope at prior TVT
  corr     = clip((g - g_prior)/slope, +-clip), zero where |slope|<slope_min
  pred     = prior_delta + alpha*corr
Prior = persistence (0) or exp116.  Honest 773 CV, delta space.
"""
import pandas as pd, numpy as np, sys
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
    return float(hw["TVT_input"].iloc[ps]), float(hw["Z"].iloc[ps])


def egfdl_curve(tw, step=0.5, smooth_ft=3.0):
    ref = tw[tw["Geology"] == "EGFDL"].dropna(subset=["GR", "TVT"])
    if len(ref) < 5:
        return None
    t = ref["TVT"].values.astype(float); g = ref["GR"].values.astype(float)
    o = np.argsort(t); t, g = t[o], g[o]
    grid = np.arange(t.min(), t.max() + step, step)
    gi = np.interp(grid, t, g)
    # smooth
    k = max(1, int(round(smooth_ft / step)))
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    gs = np.convolve(gi, ker, mode="same")
    slope = np.gradient(gs, step)
    return grid, gs, slope


def load_exp116():
    return pd.read_csv(f"{ROOT}/EXP/exp116/estimation_accuracy.csv").set_index("case")


def exp116_prior_delta(hw, row, c=0.6):
    tvt_ps, z_ps = ps_info(hw)
    ez = hw[hw["TVT_input"].isna()]
    dZ = ez["Z"].values - z_ps
    dN = (ez["X"].values - row["psx"]) * row["ux"] + (ez["Y"].values - row["psy"]) * row["uy"]
    return -c * (dZ - row["b_pred80"] * dN)


def run(prior_kind="persist", alpha=0.3, clip=5.0, slope_min=0.4, smooth_ft=3.0, c=0.6):
    D = H.load(); wids = pd.unique(D["well"]); target = D["target"]; n = len(target)
    df116 = load_exp116() if prior_kind == "exp116" else None
    pred = np.zeros(n); prior = np.zeros(n); pos = 0
    for wid in wids:
        hw, tw = load_well(wid)
        ez = hw[hw["TVT_input"].isna()]
        n_ez = len(ez)
        tvt_ps, z_ps = ps_info(hw)
        if prior_kind == "persist":
            pd0 = np.zeros(n_ez)
        else:
            try:
                pd0 = exp116_prior_delta(hw, df116.loc[wid], c=c)
            except Exception:
                pd0 = np.zeros(n_ez)
        prior[pos:pos+n_ez] = pd0
        cur = egfdl_curve(tw, smooth_ft=smooth_ft)
        out = pd0.copy()
        if cur is not None:
            grid, gs, slope = cur
            prior_tvt = tvt_ps + pd0
            eg = ez["GR"].values.astype(float)
            g_prior = np.interp(prior_tvt, grid, gs)
            sl = np.interp(prior_tvt, grid, slope)
            inwin = (prior_tvt >= grid[0]) & (prior_tvt <= grid[-1])
            ok = np.isfinite(eg) & (np.abs(sl) >= slope_min) & inwin
            corr = np.zeros(n_ez)
            corr[ok] = np.clip((eg[ok] - g_prior[ok]) / sl[ok], -clip, clip)
            out = pd0 + alpha * corr
        pred[pos:pos+n_ez] = out; pos += n_ez
    return pred, prior, target, D


if __name__ == "__main__":
    D = H.load(); target = D["target"]; n = len(target)
    print("persistence:", round(H.rmse(np.zeros(n), target), 4))
    for prior in ["persist", "exp116"]:
        # prior alone
        _, pr, tgt, _ = run(prior, alpha=0.0)
        print(f"  {prior} prior alone: {H.rmse(pr, tgt):.4f}")
        for alpha in [0.15, 0.3, 0.5]:
            for clip in [3, 5]:
                pred, pr, tgt, _ = run(prior, alpha=alpha, clip=clip, slope_min=0.4)
                r = H.rmse(pred, tgt); rb = H.rmse(pr, tgt)
                ds = H.diffuse_screen(pred, pr, tgt, D["well"], Ks=(20,))
                print(f"  {prior} a{alpha} clip{clip}: CV {r:.4f} (prior {rb:.4f} gain {r-rb:+.4f}) "
                      f"med_pw {ds['median_perwell_delta']:+.3f} excl20 {ds['excl20_gain']:+.3f}")
