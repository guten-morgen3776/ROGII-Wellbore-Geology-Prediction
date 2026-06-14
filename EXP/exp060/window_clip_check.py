"""
exp060 §7.2 diagnostic — how much of the heavy tail is a built-in CROP-WINDOW ceiling?
======================================================================================
The CNN-SDF typewell crop is PS-centered ±(T_H, T_F) rows at 0.5 ft = ±64 ft in typewell-TVT space.
A well whose TRUE eval-zone TVT moves more than ~64 ft away from its PS TVT has its answer OUTSIDE
the image and is UNREACHABLE by any cost volume (PROPOSAL §7.2). PF has no such limit (pos drifts
freely). This counts those wells and the share of error mass they hold, so the wanderHI rows in
quadrant_analysis.py can be attributed to "crop ceiling" vs "match failure".

The cheap check the proposal asks for: fraction of wells with true excursion > window half-width, and
how much of the persistence-SSE (= the heavy tail) lives there.

Usage
-----
    ../exp042/.venv/bin/python window_clip_check.py [--train ../../input/train] [--half_ft 64]
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa: F401
    except Exception:
        plt.rcParams["font.family"] = "sans-serif"
    HAVE_MPL = True
except Exception:
    HAVE_MPL = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(Path(__file__).parent.parent.parent / "input" / "train"))
    ap.add_argument("--half_ft", type=float, default=64.0, help="crop half-window = T_F*0.5 (T_F=128 -> 64 ft)")
    ap.add_argument("--out", default=str(Path(__file__).parent / "out" / "window_clip.png"))
    args = ap.parse_args()

    files = sorted(Path(args.train).glob("*__horizontal_well.csv"))
    if not files:
        raise SystemExit(f"no horizontal wells under {args.train}")

    rows = []
    for f in files:
        df = pd.read_csv(f, usecols=["TVT", "TVT_input"])
        ti = df["TVT_input"].values.astype(float)
        tv = df["TVT"].values.astype(float)
        known = ~np.isnan(ti)
        if not known.any() or known.all():
            continue
        ps = np.flatnonzero(known)[-1]
        tvt_ps = ti[ps]
        ev = np.isnan(ti)
        ev_tvt = tv[ev]
        if len(ev_tvt) == 0 or np.isnan(ev_tvt).all():
            continue
        ev_tvt = ev_tvt[~np.isnan(ev_tvt)]
        excursion = float(np.max(np.abs(ev_tvt - tvt_ps)))       # max |true eval TVT - PS TVT|
        sse_pers = float(np.sum((ev_tvt - tvt_ps) ** 2))          # persistence SSE (the tail mass)
        rows.append({"well": f.name.split("__")[0], "n_eval": len(ev_tvt),
                     "excursion_ft": excursion, "sse_pers": sse_pers})

    d = pd.DataFrame(rows)
    over = d["excursion_ft"] > args.half_ft
    tot_pts, tot_sse = d["n_eval"].sum(), d["sse_pers"].sum()
    print("=" * 64)
    print(f"CROP-WINDOW CEILING CHECK  (half-window = ±{args.half_ft:.0f} ft, T_F*0.5)")
    print(f"  wells total                       : {len(d)}")
    print(f"  wells with excursion > {args.half_ft:.0f} ft        : {int(over.sum())} "
          f"({100*over.mean():.1f}%)")
    print(f"  their share of eval POINTS        : {100*d.loc[over,'n_eval'].sum()/tot_pts:.1f}%")
    print(f"  their share of persistence-SSE    : {100*d.loc[over,'sse_pers'].sum()/tot_sse:.1f}%  "
          f"(= share of the heavy tail structurally unreachable by the crop)")
    print(f"  excursion percentiles (ft)        : "
          f"p50={d['excursion_ft'].median():.1f}  p90={d['excursion_ft'].quantile(.9):.1f}  "
          f"p99={d['excursion_ft'].quantile(.99):.1f}  max={d['excursion_ft'].max():.1f}")
    print("\nINTERPRETATION: if a large share of persistence-SSE sits in >{:.0f}ft wells, much of the\n"
          "wanderHI tail is a CROP ceiling (widen T_H/T_F or use a dynamic crop), NOT a match failure —\n"
          "the cost volume cannot fix it. Cross-check with quadrant_analysis.py wanderHI rows.".format(args.half_ft))

    out_csv = str(Path(args.out).with_suffix(".csv"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    d.sort_values("excursion_ft", ascending=False).to_csv(out_csv, index=False)
    print(f"\nsaved per-well -> {out_csv}")

    if HAVE_MPL:
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        ax[0].hist(np.clip(d["excursion_ft"], 0, 300), bins=60)
        ax[0].axvline(args.half_ft, color="r", ls="--", label=f"crop ±{args.half_ft:.0f}ft")
        ax[0].set_xlabel("真の評価ゾーン TVT excursion |TVT−TVT_PS| (ft)")
        ax[0].set_ylabel("井数"); ax[0].set_title("excursion 分布（クロップ窓 ceiling）")
        ax[0].legend()
        # cumulative SSE share vs excursion
        ds = d.sort_values("excursion_ft")
        ax[1].plot(ds["excursion_ft"], np.cumsum(ds["sse_pers"]) / tot_sse)
        ax[1].axvline(args.half_ft, color="r", ls="--")
        ax[1].set_xlabel("excursion (ft)"); ax[1].set_ylabel("累積 persistence-SSE 比")
        ax[1].set_title("誤差質量はどの excursion に住むか"); ax[1].set_xlim(0, 300)
        fig.tight_layout(); fig.savefig(args.out, dpi=120)
        print(f"saved figure  -> {args.out}")


if __name__ == "__main__":
    main()
