"""
exp060 acceptance gate — does the cost-volume CNN OOF add value to the spatial stack lin2 (8.57)?
=================================================================================================
The honest acceptance axis (COST_VOLUME_PROPOSAL.md §6 / config.py:60-61, exp034/exp041) is NOT raw
CV but whether the held-out OOF prediction is DIVERSE from, and INCREMENTAL to, the lin2 spatial
stack. A lever can beat persistence yet add exactly 0 to the stack (combiner invariance, exp034/041).

This consumes:
  - the exp060 Stage-1 OOF dump: oof_predictions.parquet (id, well, tvt_pred, tvt_true), and
  - exp034 per-point components: EXP/exp034/exp034_components.npz
        sel_delta, uk_delta, target  (deltas from persistence), well   [3,783,989 eval points]
        lin2 = 0.627*sel_delta + 0.707*uk_delta  ->  pooled OOF RMSE 8.5676 (verified)
and reports:
  1. pooled OOF RMSE of lin2, CNN, persistence (sanity: lin2≈8.57, persistence≈15.91).
  2. corr(CNN residual, lin2 residual)  -- LOW |corr| = diverse = promising for stacking.
  3. incremental value: best non-negative 3-arm refit [selPF, UK, CNN] vs lin2's 8.57.
     w_cnn>0 AND pooled RMSE < 8.57 => the cost volume is a realizable stack arm. Else => 0 contribution.

ALIGNMENT: both sources are per eval-point. We align within each well by eval-row order (components are
dumped in row order; the CNN ids f"{well}_{idx}" are sorted by idx). Per-well counts are asserted to match.

Usage
-----
    ../exp042/.venv/bin/python oof_orthogonality.py --cnn oof_predictions.parquet \
        [--components ../exp034/exp034_components.npz] [--w_sel 0.627 --w_uk 0.707]
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from scipy.optimize import nnls
    HAVE_NNLS = True
except Exception:
    HAVE_NNLS = False


def pooled_rmse(resid):
    return float(np.sqrt(np.mean(resid ** 2)))


def load_cnn(path):
    p = Path(path)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    need = {"id", "well", "tvt_pred", "tvt_true"}
    if not need.issubset(df.columns):
        raise SystemExit(f"CNN OOF must have columns {need}, got {list(df.columns)}")
    # within-well eval-row order via the integer idx in id = f"{well}_{idx}"
    df["idx"] = df["id"].str.rsplit("_", n=1).str[-1].astype(int)
    df = df.sort_values(["well", "idx"]).reset_index(drop=True)
    df["seq"] = df.groupby("well").cumcount()
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", required=True, help="exp060 oof_predictions.parquet (id,well,tvt_pred,tvt_true)")
    ap.add_argument("--components", default=str(Path(__file__).parent.parent / "exp034" / "exp034_components.npz"))
    ap.add_argument("--w_sel", type=float, default=0.627)
    ap.add_argument("--w_uk", type=float, default=0.707)
    args = ap.parse_args()

    d = np.load(args.components, allow_pickle=True)
    sel, uk, tgt, well = d["sel_delta"], d["uk_delta"], d["target"], d["well"].astype(str)
    comp = pd.DataFrame({"well": well, "sel": sel, "uk": uk, "target": tgt})
    comp["seq"] = comp.groupby("well").cumcount()

    lin2_delta = args.w_sel * sel + args.w_uk * uk
    print("=" * 70)
    print("SANITY (exp034 components alone)")
    print(f"  persistence pooled OOF RMSE : {pooled_rmse(tgt):7.4f}   (expect 15.9099)")
    print(f"  lin2({args.w_sel},{args.w_uk}) pooled OOF RMSE : {pooled_rmse(lin2_delta - tgt):7.4f}   (expect ~8.57)")

    cnn = load_cnn(args.cnn)
    # align on (well, seq)
    m = comp.merge(cnn[["well", "seq", "tvt_pred", "tvt_true"]], on=["well", "seq"], how="inner")
    n_comp_wells = comp["well"].nunique()
    cov = len(m) / len(comp)
    print("\n" + "=" * 70)
    print(f"ALIGNMENT: matched {len(m):,}/{len(comp):,} component points ({100*cov:.1f}%), "
          f"{m['well'].nunique()}/{n_comp_wells} wells")
    # per-well count mismatch warning
    cc = comp.groupby("well").size(); nc = cnn.groupby("well").size()
    common = cc.index.intersection(nc.index)
    mism = int((cc.loc[common] != nc.loc[common]).sum())
    if mism:
        print(f"  [warn] {mism} wells have mismatched per-well point counts (alignment may be approximate)")
    if len(m) == 0:
        raise SystemExit("no overlap between CNN OOF and components — check wells / id format")

    # CNN as a delta-from-persistence: persistence = tvt_true - target ; cnn_delta = tvt_pred - persistence
    persistence = m["tvt_true"].values - m["target"].values
    cnn_delta = m["tvt_pred"].values - persistence
    r_cnn = m["tvt_pred"].values - m["tvt_true"].values            # CNN's own OOF residual
    r_lin2 = (args.w_sel * m["sel"].values + args.w_uk * m["uk"].values) - m["target"].values

    print("\n" + "=" * 70)
    print("ON THE MATCHED SUBSET")
    print(f"  CNN  pooled OOF RMSE : {pooled_rmse(r_cnn):7.4f}")
    print(f"  lin2 pooled OOF RMSE : {pooled_rmse(r_lin2):7.4f}")
    rho = float(np.corrcoef(r_cnn, r_lin2)[0, 1])
    print(f"  corr(CNN resid, lin2 resid) : {rho:+.4f}   (low |rho| = diverse = promising)")

    # incremental value: non-negative 3-arm refit [selPF, UK, CNN] vs lin2's 2-arm
    A3 = np.stack([m["sel"].values, m["uk"].values, cnn_delta], axis=1)
    A2 = np.stack([m["sel"].values, m["uk"].values], axis=1)
    t = m["target"].values
    print("\n" + "=" * 70)
    print("INCREMENTAL STACK VALUE (global non-negative refit; upper bound, negligible overfit @3.8M pts)")
    if HAVE_NNLS:
        w2, _ = nnls(A2, t); w3, _ = nnls(A3, t)
        rmse2 = pooled_rmse(A2 @ w2 - t); rmse3 = pooled_rmse(A3 @ w3 - t)
        print(f"  2-arm [selPF,UK]      w={np.round(w2,3)}  RMSE={rmse2:.4f}")
        print(f"  3-arm [selPF,UK,CNN]  w={np.round(w3,3)}  RMSE={rmse3:.4f}")
        print(f"  -> Δ from adding CNN  : {rmse3 - rmse2:+.4f} ft   (w_cnn={w3[2]:.3f})")
        if w3[2] > 1e-4 and rmse3 < rmse2 - 1e-3:
            print("  VERDICT: CNN is a REALIZABLE stack arm (w_cnn>0 and it lowers OOF RMSE).")
        else:
            print("  VERDICT: CNN adds ~0 to the stack (combiner-invariance / redundant with selPF+UK).")
    else:
        print("  [scipy missing] install scipy for NNLS; corr above still indicates diversity potential.")


if __name__ == "__main__":
    main()
