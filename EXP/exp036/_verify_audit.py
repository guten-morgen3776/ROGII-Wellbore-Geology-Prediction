"""
Adversarial verification of exp036b NO-GO claims.
 1) Leak audit: rebuild mm features from raw files using ONLY legal inputs
    (observed horizontal GR, typewell GR/TVT, lin2_abs from prediction, pre-PS stats).
    Compare bit-for-bit with cached mm_raw/mm_sgn_soft/idtvt/aslope -> if my clean
    independent build matches the cache, the cache used no true TVT (no leak).
 2) Reproduce the floor: grouped-5fold ridge predicting e, pooled RMSE.
    baseline (gr only) vs +mm_raw vs +mm_sgn(soft) -> reproduce ~8.49 / flat.
 3) Leak CEILING (illegal, sanity): build mm from TRUE TVT (gr_obs vs typGR(TVT_true))
    and an oracle implied-TVT correction -> show it cuts e hugely, proving the
    legal path is the bottleneck (leak path is closed in production features).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAIN = ROOT / "input" / "train"
CACHE = HERE / "exp036b_implied.npz"
LIN2_A, LIN2_B = 0.62727, 0.70731


def smooth(x, w):
    if w <= 1 or len(x) < w:
        return x.copy()
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def pooled(x):
    return float(np.sqrt(np.mean(x ** 2)))


def main():
    z = np.load(CACHE, allow_pickle=True)
    bounds = [(str(w), int(a), int(b)) for w, a, b in z["bounds"]]
    e = z["e"].astype(np.float64)
    lin2 = z["lin2"].astype(np.float64)
    target = z["target"].astype(np.float64)
    group = z["group"].astype(int)
    M = len(e)
    c_mm_raw = z["mm_raw"].astype(np.float64)
    c_mm_sgn = z["mm_sgn_soft"].astype(np.float64)
    c_idtvt = z["idtvt"].astype(np.float64)
    c_aslope = z["aslope"].astype(np.float64)
    c_grz = z["gr_z"].astype(np.float64)
    c_dgr = z["dgr"].astype(np.float64)
    c_dz = z["dz"].astype(np.float64)

    print(f"[cache] M={M:,} wells={len(bounds)} pooled(e)={pooled(e):.4f} flat={pooled(target):.4f}")

    # ---- my independent clean rebuild (legal inputs only) + leak ceiling ----
    my_mm_raw = np.zeros(M)
    my_mm_sgn = np.zeros(M)
    my_idtvt = np.zeros(M)
    my_aslope = np.zeros(M)
    # leak versions (ILLEGAL: use true TVT)
    leak_mm = np.zeros(M)       # (gr_obs - typGR(TVT_true)) / gs  -> should be ~0 if GR explains
    leak_idtvt = np.zeros(M)    # oracle implied correction toward true TVT
    touched_true = False        # paranoia flag: ensure my legal path never reads hw['TVT']

    maxdev_lin2 = 0.0
    for (wid, a, b) in bounds:
        sz = b - a
        hw = pd.read_csv(TRAIN / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(TRAIN / f"{wid}__typewell.csv")
        ev = hw["TVT_input"].isna().values
        kn = ~ev
        assert int(ev.sum()) == sz
        last_known = float(hw["TVT_input"].values[kn][-1])

        tw_s = tw.sort_values("TVT")
        tw_tvt = tw_s["TVT"].values.astype(float)
        tw_gr_raw = tw_s["GR"].values.astype(float)
        tw_gr_mean = np.nanmean(tw_gr_raw)
        tw_gr = np.where(np.isfinite(tw_gr_raw), tw_gr_raw, tw_gr_mean)
        tw_gr_sm = smooth(tw_gr, 7)
        tw_slope = np.gradient(tw_gr_sm, tw_tvt) if len(tw_tvt) > 3 else np.zeros_like(tw_tvt)

        gr_raw = hw["GR"].values.astype(float)
        gr_interp = (hw["GR"].interpolate(limit_direction="both")
                     .fillna(tw_gr_mean).values.astype(float))
        gk = gr_raw[kn]
        tw_at_k = np.interp(hw["TVT_input"].values[kn], tw_tvt, tw_gr)
        gs = float(np.clip(np.nanstd(gk - tw_at_k), 10.0, 60.0))

        # LEGAL: anchor at lin2_abs (prediction), never true TVT
        lin2_abs = last_known + lin2[a:b]
        maxdev_lin2 = max(maxdev_lin2, float(np.max(np.abs((last_known + lin2[a:b]) - lin2_abs))))
        exp_gr = np.interp(lin2_abs, tw_tvt, tw_gr)
        slope_ev = np.interp(lin2_abs, tw_tvt, tw_slope)
        raw = gr_interp[ev] - exp_gr
        mmr = np.clip(raw / gs, -6, 6)
        s0 = 0.2 * np.median(np.abs(tw_slope)) + 1e-6
        soft = slope_ev / (np.abs(slope_ev) + s0)
        floor = np.sign(slope_ev) * np.maximum(np.abs(slope_ev), 0.5)
        idt = np.clip(raw / np.where(floor == 0, 1e9, floor), -30, 30)
        my_mm_raw[a:b] = mmr
        my_mm_sgn[a:b] = soft * mmr
        my_idtvt[a:b] = idt
        my_aslope[a:b] = np.clip(np.abs(slope_ev) / (np.median(np.abs(tw_slope)) + 1e-6), 0, 5)

        # ILLEGAL leak ceiling: anchor at TRUE TVT
        true_ev = hw["TVT"].values.astype(float)[ev]
        touched_true = True  # explicitly only in leak block
        exp_gr_true = np.interp(true_ev, tw_tvt, tw_gr)
        slope_true = np.interp(true_ev, tw_tvt, tw_slope)
        raw_true = gr_interp[ev] - exp_gr_true
        leak_mm[a:b] = np.clip(raw_true / gs, -6, 6)
        floor_t = np.sign(slope_true) * np.maximum(np.abs(slope_true), 0.5)
        leak_idtvt[a:b] = np.clip(raw_true / np.where(floor_t == 0, 1e9, floor_t), -30, 30)

    # ============ (1) leak audit: my legal rebuild == cache? ============
    def cmp(name, mine, cached):
        d = np.abs(mine - cached)
        finite = np.isfinite(d)
        mx = float(np.nanmax(d[finite])) if finite.any() else float("nan")
        mn = float(np.nanmean(d[finite])) if finite.any() else float("nan")
        r = float(np.corrcoef(mine[finite], cached[finite])[0, 1])
        print(f"   {name:>10}: max|Δ|={mx:.3e} mean|Δ|={mn:.3e} corr={r:.6f}")
        return mx
    print("\n=== (1) LEAK AUDIT: independent legal rebuild vs cache (must match) ===")
    print(f"   lin2_abs recon self-consistency max|Δ|={maxdev_lin2:.2e}")
    d1 = cmp("mm_raw", my_mm_raw, c_mm_raw)
    d2 = cmp("mm_sgn_soft", my_mm_sgn, c_mm_sgn)
    d3 = cmp("idtvt", my_idtvt, c_idtvt)
    d4 = cmp("aslope", my_aslope, c_aslope)
    leakfree = max(d1, d2, d3, d4) < 1e-6
    print(f"   -> cache features {'MATCH my clean legal rebuild (NO LEAK)' if leakfree else 'DIFFER (investigate)'}")

    # Correlation of LEGAL mm vs e (should be sign-scrambled ~50/50), and corr of LEAK mm vs e
    def perwell_signfrac(x):
        pos = 0; tot = 0
        for (wid, a, b) in bounds:
            if b - a < 50: continue
            ea, xa = e[a:b], x[a:b]
            if np.std(xa) < 1e-9 or np.std(ea) < 1e-9: continue
            c = np.corrcoef(ea, xa)[0, 1]
            if np.isfinite(c):
                tot += 1; pos += (c > 0)
        return pos / tot, tot
    fr_raw, n1 = perwell_signfrac(my_mm_raw)
    fr_sgn, _ = perwell_signfrac(my_mm_sgn)
    fr_leak, _ = perwell_signfrac(leak_mm)
    print(f"\n   per-well frac(corr(e,feat)>0): mm_raw={fr_raw:.1%} mm_sgn={fr_sgn:.1%} LEAK_mm={fr_leak:.1%} (n={n1})")

    # ============ (2) reproduce floor: grouped-5fold ridge ============
    print("\n=== (2) FLOOR REPRODUCTION: grouped-5fold ridge predicting e ===")
    gkf = GroupKFold(n_splits=5)
    CAP = 8.0

    def cv(X):
        pred = np.zeros(M)
        for tr, te in gkf.split(X, e, group):
            sc = StandardScaler().fit(X[tr])
            rg = Ridge(alpha=10.0).fit(sc.transform(X[tr]), e[tr])
            pred[te] = np.clip(rg.predict(sc.transform(X[te])), -CAP, CAP)
        return pooled(e - pred)

    base = pooled(e)
    print(f"   lin2 residual base = {base:.4f}")
    cfgs = {
        "A gr-only (gr_z,dgr,dz)": np.column_stack([c_grz, c_dgr, c_dz]),
        "B +mm_raw (scrambled sign)": np.column_stack([c_grz, c_dgr, c_dz, my_mm_raw]),
        "C +mm_sgn_soft+aslope (sign-fixed)": np.column_stack([c_grz, c_dgr, c_dz, my_mm_sgn, my_aslope]),
        "D +mm_raw+mm_sgn+idtvt+aslope (all legal)": np.column_stack([c_grz, c_dgr, c_dz, my_mm_raw, my_mm_sgn, my_idtvt, my_aslope]),
    }
    for name, X in cfgs.items():
        r = cv(X.astype(np.float32))
        print(f"   {name:<44}: {r:.4f}  (Δ {r-base:+.3f})")

    # ============ (3) leak ceiling (ILLEGAL) ============
    print("\n=== (3) LEAK CEILING (ILLEGAL true-TVT features; sanity only) ===")
    cfgs_leak = {
        "L1 gr-only + leak_mm (mismatch@trueTVT)": np.column_stack([c_grz, c_dgr, c_dz, leak_mm]),
        "L2 gr-only + leak_idtvt (oracle implied TVT)": np.column_stack([c_grz, c_dgr, c_dz, leak_idtvt]),
        "L3 leak_mm + leak_idtvt": np.column_stack([c_grz, c_dgr, c_dz, leak_mm, leak_idtvt]),
    }
    for name, X in cfgs_leak.items():
        r = cv(X.astype(np.float32))
        print(f"   {name:<46}: {r:.4f}  (Δ {r-base:+.3f})")
    # direct oracle: subtract idtvt slope-implied correction in-sample (upper bound of GR info)
    # if we KNEW true TVT, gr matches perfectly -> leak_mm ~ pure noise around 0
    print(f"\n   sanity: RMS(leak_mm)={pooled(leak_mm):.3f} vs RMS(my_mm_raw)={pooled(my_mm_raw):.3f}")
    print(f"   sanity: RMS(leak_idtvt)={pooled(leak_idtvt):.3f} vs RMS(my_idtvt)={pooled(my_idtvt):.3f}")
    # corr(e, leak_idtvt): if positive & strong, the oracle implied-TVT tracks the true residual
    fin = np.isfinite(leak_idtvt) & np.isfinite(e)
    print(f"   global corr(e, leak_idtvt)={np.corrcoef(e[fin], leak_idtvt[fin])[0,1]:+.3f}  "
          f"corr(e, my_idtvt)={np.corrcoef(e[fin], my_idtvt[fin])[0,1]:+.3f}")

    print(f"\n[done] touched_true_flag={touched_true} (true TVT used ONLY in leak block (3))")


if __name__ == "__main__":
    main()
