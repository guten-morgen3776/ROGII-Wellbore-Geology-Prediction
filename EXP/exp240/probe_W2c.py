"""
exp240 W2c — ★精度の出所を「再学習せず」単一 WARP の内部分解から直接測る。
pred_tvt = last_tvt + cumsum(inc_full), inc_full = ig_gr + ig_geom + ig_tw + inc_baseline。
各成分を cumsum で外した予測の pooled RMSE = その成分の限界価値(leave-one-component-out)。
flat=15.9099 / full=11.3089 を検算。→ 「GR駆動増分を外すと精度がどれだけ失われるか」を ft で答える。
_W2_cache.npz(per-well arrays)+ wells(target_tvt,last_tvt)から。IG 不要=即時。
"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_lib2 as P2


def main():
    c = np.load(os.path.join(HERE, "_W2_cache.npz"), allow_pickle=True)
    ns = c["n"]; wid = c["wid"]
    off = np.concatenate([[0], np.cumsum(ns)])
    def slc(key, i):
        return c[key][off[i]:off[i + 1]].astype(np.float64)

    wells = {w["wid"]: w for w in P2.PL.load_wells()}

    # sanity: reconstruct full pred and check vs 11.3089
    keys_comp = ["ig_gr", "ig_geom", "ig_tw"]
    # accumulate SSE for each variant
    variants = ["flat", "full", "no_gr", "no_geom", "no_tw",
                "baseline_only", "gr_only", "geom_only", "geom_plus_gr"]
    sse = {v: 0.0 for v in variants}
    ntot = 0
    # per-well degradation from removing GR
    per_gr_gain = []   # RMSE_no_gr_well - RMSE_full_well  (positive = GR helped this well)
    per_wid = []
    for i, w_ in enumerate(wid):
        w = wells[w_]
        tvt = w["target_tvt"].astype(np.float64)
        last = float(w["last_tvt"])
        inc_full = slc("inc_full", i)
        ig_gr = slc("ig_gr", i); ig_geom = slc("ig_geom", i); ig_tw = slc("ig_tw", i)
        inc_base = inc_full - ig_gr - ig_geom - ig_tw   # baseline + completeness residual
        cum = np.cumsum
        pred_full = last + cum(inc_full)
        pred_flat = np.full_like(tvt, last)
        pred_no_gr = last + cum(inc_full - ig_gr)
        pred_no_geom = last + cum(inc_full - ig_geom)
        pred_no_tw = last + cum(inc_full - ig_tw)
        pred_base = last + cum(inc_base)
        pred_gr_only = last + cum(inc_base + ig_gr)
        pred_geom_only = last + cum(inc_base + ig_geom)
        pred_geom_gr = last + cum(inc_base + ig_geom + ig_gr)
        for v, p in [("flat", pred_flat), ("full", pred_full), ("no_gr", pred_no_gr),
                     ("no_geom", pred_no_geom), ("no_tw", pred_no_tw),
                     ("baseline_only", pred_base), ("gr_only", pred_gr_only),
                     ("geom_only", pred_geom_only), ("geom_plus_gr", pred_geom_gr)]:
            sse[v] += float(np.sum((tvt - p) ** 2))
        ntot += len(tvt)
        rf = np.sqrt(np.mean((tvt - pred_full) ** 2))
        rng = np.sqrt(np.mean((tvt - pred_no_gr) ** 2))
        per_gr_gain.append(rng - rf); per_wid.append(w_)

    rmse = {v: float(np.sqrt(sse[v] / ntot)) for v in variants}
    per_gr_gain = np.array(per_gr_gain, float)

    out = dict(
        rmse=rmse,
        checks=dict(flat_expect=15.9099, full_expect=11.3089,
                    flat_err=abs(rmse["flat"] - 15.9099),
                    full_err=abs(rmse["full"] - 11.3089)),
        marginal_value_ft=dict(
            gr=rmse["no_gr"] - rmse["full"],       # removing GR raises RMSE by this
            geom=rmse["no_geom"] - rmse["full"],
            tw=rmse["no_tw"] - rmse["full"],
        ),
        buildup_from_baseline=dict(
            baseline_only=rmse["baseline_only"],
            plus_geom=rmse["geom_only"],
            plus_gr=rmse["gr_only"],
            geom_plus_gr=rmse["geom_plus_gr"],
            full=rmse["full"],
        ),
        per_well_gr_gain=dict(
            mean=float(np.mean(per_gr_gain)), median=float(np.median(per_gr_gain)),
            frac_helped=float(np.mean(per_gr_gain > 0)),
            q10=float(np.percentile(per_gr_gain, 10)),
            q90=float(np.percentile(per_gr_gain, 90)),
        ),
        n_points=int(ntot), n_wells=int(len(wid)),
    )
    with open(os.path.join(HERE, "res_W2c.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    # save per-well gr gain for figure
    np.savez(os.path.join(HERE, "_W2c.npz"),
             per_gr_gain=per_gr_gain, wid=np.array(per_wid))


if __name__ == "__main__":
    main()
