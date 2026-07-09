"""
exp208 B/D — ★決定的: 実PF(numba_grid, exp160 canonical)に per-well レベルoffset を
注入して 773 honest A/B。exp131 が測れなかった「探索デコード内の localization 効果」を
実PFで直接測る。

注入法（faithful）: emission は (gr_v − typewell_GR(τ))/gs。型井GRカーブを Δ だけ上げる
= S["tw_gr"] += Δ。定数shiftなので gs(=残差std) は不変（writeup の term と一致）。

アーム:
  raw   : Δ=0            = 現行PF(baseline, canonical 10.7248 を再現するはず)
  eval  : Δ=Δ_eval(真)   = オラクル。localization headroom(=exp131の盲点)を測る
  known : Δ=Δ_known      = exp131① 全既知ラテラル offset (leak-free)
  heel  : Δ=Δ_heel300    = PS近傍 offset (leak-free, 局所)

  python pf_ab.py --seeds 128        # ~90分 (4 arm × 23分)
  python pf_ab.py --seeds 64 --limit 60   # smoke
"""
import os, sys, time, json, csv
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, pandas as pd  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp160"))
from pf_common import prep_well, list_train_wells, load_well, train_dir  # noqa
import pf_numba  # noqa

ARMS = ["raw", "eval", "known", "heel"]


def incl_deg(df):
    dZ = df.Z.diff(); dXY = np.hypot(df.X.diff(), df.Y.diff())
    return np.degrees(np.arctan2(dXY, -dZ))


def offsets(wid, S):
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    d_eval = float(np.median(S["gr_v"] - np.interp(S["true"], tw_tvt, tw_gr)))
    hw, _ = load_well(wid, train_dir())
    hw["incl"] = incl_deg(hw)
    kn = hw[(hw.incl.values >= 85) & hw.TVT_input.notna() & hw.GR.notna()]
    if len(kn) < 20:
        return d_eval, 0.0, 0.0
    d_known = float(np.median(kn.GR.values - np.interp(kn.TVT_input.values, tw_tvt, tw_gr)))
    md = kn.MD.max()
    sel = kn[kn.MD.values >= md - 300]
    d_heel = float(np.median(sel.GR.values - np.interp(sel.TVT_input.values, tw_tvt, tw_gr))) \
        if len(sel) >= 10 else d_known
    return d_eval, d_known, d_heel


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=128)
    ap.add_argument("--np", dest="npart", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]

    t0 = time.time()
    rows = []
    for i, wid in enumerate(wells):
        S = prep_well(wid)
        if S is None or S["true"] is None:
            continue
        t = S["true"]
        d_eval, d_known, d_heel = offsets(wid, S)
        offd = {"raw": 0.0, "eval": d_eval, "known": d_known, "heel": d_heel}
        rec = dict(wid=wid, n=len(t), d_eval=d_eval, d_known=d_known, d_heel=d_heel,
                   per_sse=float(np.sum((t - S["last_tvt"]) ** 2)))
        for a in ARMS:
            S2 = dict(S); S2["tw_gr"] = S["tw_gr"] + offd[a]
            pred = pf_numba.run_ens(S2, n_seeds=args.seeds, n_particles=args.npart, grid=True)
            rec[a + "_sse"] = float(np.sum((t - pred) ** 2))
        rows.append(rec)
        if (i + 1) % 25 == 0:
            sys.stderr.write(f"{i+1}/{len(wells)} {time.time()-t0:.0f}s\n"); sys.stderr.flush()

    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(HERE, "pf_ab_perwell.csv"), index=False)
    N = D.n.sum()
    pooled = {a: float(np.sqrt(D[a + "_sse"].sum() / N)) for a in ARMS}
    pooled["persist"] = float(np.sqrt(D.per_sse.sum() / N))
    dt = time.time() - t0

    print(f"=== exp208 PF A/B | wells={len(D)} seeds={args.seeds} np={args.npart} | {dt:.0f}s ===")
    print(f"pooled persist : {pooled['persist']:.4f}   (exp001=15.9099 で集計健全)")
    for a in ARMS:
        d = pooled[a] - pooled["raw"]
        tag = "  (baseline; canonical≈10.7248)" if a == "raw" else f"  Δ={d:+.4f} vs raw"
        print(f"pooled {a:6s}: {pooled[a]:.4f}{tag}")
    # per-well 勝敗（oracle）
    win = (D.eval_sse < D.raw_sse).mean()
    print(f"\noracle が raw を改善した井: {100*win:.0f}%  "
          f"mean ΔRMSE(well) {np.mean(np.sqrt(D.eval_sse/D.n) - np.sqrt(D.raw_sse/D.n)):+.3f}")
    json.dump(dict(seeds=args.seeds, npart=args.npart, wells=len(D), n_pts=int(N),
                   pooled=pooled, time_s=dt), open(os.path.join(HERE, "pf_ab.json"), "w"), indent=2)
    print("saved pf_ab_perwell.csv / pf_ab.json")


if __name__ == "__main__":
    main()
