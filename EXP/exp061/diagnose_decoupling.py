"""
exp061 — why does val_loss barely change while RMSE jumps a lot? (objective-metric decoupling)
=============================================================================================
val_loss = a SMOOTH pixel quantity over the whole SDF field (MSE+L1+weight, + a big constant aux).
RMSE     = a DISCRETE decode: Viterbi argmin over |sdf| -> typewell row -> TVT -> per-1ft RMSE.
Under GR aliasing the field has MANY near-equal valleys per column, so a tiny (loss-invisible) change
in the field flips the argmin to a valley tens of ft away -> big RMSE jump. This script quantifies it.

Test: take the TRUE SDF (decodes to ~oracle), add small noise at a FIXED level over many seeds.
  - pixel-MSE vs the true field barely moves (small mean, tiny std)  -> "val_loss ~ unchanged"
  - Viterbi RMSE has a LARGE spread across seeds                     -> "RMSE jumps a lot"
Plus: per-column valley-margin / TVT-gap-if-flipped, and how the constant aux dilutes val_loss.

    cd EXP/exp061
    ../exp042/.venv/bin/python diagnose_decoupling.py
"""
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "_build"))
import config as C
C.Config.STAGE = "B"; C.apply_stage(C.Config); C.Config.DEVICE = "cpu"
import importlib, dataset as D, train as TR
importlib.reload(D); importlib.reload(TR)
Cfg = C.Config
viterbi = TR.viterbi_decode_future
remap = TR.map_h_to_original

TRAIN = HERE.parent.parent / "input" / "train"
wells = sorted(TRAIN.glob("*__horizontal_well.csv"))[:12]
ds = D.WellboreSDFDataset(well_files=wells, is_train=False)
samples = [ds[i] for i in range(len(wells))]
print(f"wells: {len(samples)}")


def true_sdf(s):
    t, h = s["t_seg_tvt"].numpy(), s["h_seg_tvt"].numpy()
    return np.clip((h[None, :] - t[:, None]) / 40.0, -3, 3).astype(np.float32)


def well_sse(sdf2d, s):
    cost = np.abs(sdf2d)
    path = viterbi(cost, int(s["anchor_t_idx"]), Cfg.H_H, 0.10)
    predH = s["t_seg_tvt"].numpy()[path].copy()
    predH[:Cfg.H_H] = s["h_seg_tvt"].numpy()[:Cfg.H_H]
    o_len, ps = int(s["orig_len"]), int(s["h_ps"])
    pr = remap(predH, o_len, ps, Cfg.H_S, Cfg.H_H, Cfg.H_F)
    tt = s["orig_tvt"].numpy()[:o_len]
    if ps < o_len - 1:
        ep, et = pr[ps + 1:], tt[ps + 1:]
        return float(np.sum((ep - et) ** 2)), len(et)
    return 0.0, 0


def pooled_rmse(fields):
    sse = n = 0.0
    for f, s in zip(fields, samples):
        a, b = well_sse(f, s); sse += a; n += b
    return float(np.sqrt(sse / n)) if n else float("nan")


# base: true SDF -> ~oracle decode
base_fields = [true_sdf(s) for s in samples]
print(f"\nbase (TRUE SDF) pooled Viterbi RMSE = {pooled_rmse(base_fields):.3f} ft   (= the decode/oracle floor)")

# ---------- (1) fixed-noise multi-seed: loss ~const, RMSE spreads ----------
print("\n" + "=" * 74)
print("(1) add fixed-σ noise to the TRUE field, 10 seeds each: pixel-MSE vs Viterbi RMSE")
print(f"   {'noise σ':>8} {'pixel-MSE mean':>15} {'MSE std':>10} | {'RMSE mean':>10} {'RMSE std':>9} {'RMSE range':>16}")
for sig in [0.0, 0.05, 0.1, 0.2, 0.4]:
    mses, rmses = [], []
    for seed in range(10):
        g = np.random.default_rng(seed)
        fields = [np.clip(f + (sig * g.standard_normal(f.shape)).astype(np.float32), -3, 3) for f in base_fields]
        mse = float(np.mean([(np.mean((f - bf) ** 2)) for f, bf in zip(fields, base_fields)]))
        mses.append(mse); rmses.append(pooled_rmse(fields))
    mses, rmses = np.array(mses), np.array(rmses)
    print(f"   {sig:>8} {mses.mean():>15.4f} {mses.std():>10.5f} | {rmses.mean():>10.3f} {rmses.std():>9.3f} "
          f"  [{rmses.min():.2f},{rmses.max():.2f}]")
print("   -> at a FIXED σ, pixel-MSE std is ~0 (loss unchanged) but RMSE std is large (RMSE jumps).")

# ---------- (2) per-column valley margins: how fragile is the argmin ----------
print("\n" + "=" * 74)
print("(2) per eval-column decode fragility on the TRUE field: gap between best & 2nd-best valley")
margins, tvt_gaps = [], []
for s in samples:
    sdf = true_sdf(s); cost = np.abs(sdf)
    tmask = s["t_mask"].numpy() > 0.5
    t_tvt = s["t_seg_tvt"].numpy()
    for j in range(Cfg.H_H, cost.shape[1]):
        if s["eval_mask"].numpy()[j] < 0.5:
            continue
        col = cost[:, j].copy(); col[~tmask] = 1e9
        order = np.argsort(col)
        i1 = order[0]
        # 2nd-best valley at least 5 rows away (a different basin)
        far = order[np.abs(order - i1) >= 5]
        if len(far) == 0:
            continue
        i2 = far[0]
        margins.append(col[i2] - col[i1])                  # |sdf| cost gap (small = fragile)
        tvt_gaps.append(abs(t_tvt[i1] - t_tvt[i2]))        # ft jump if the decode flips
margins, tvt_gaps = np.array(margins), np.array(tvt_gaps)
near_tie = (margins < 0.05).mean()   # within 0.05 |sdf| units (= 2 ft) of a rival basin
print(f"   eval columns analyzed: {len(margins)}")
print(f"   |sdf|-cost gap to 2nd basin:  median={np.median(margins):.3f}  frac<0.05(near-tie)={100*near_tie:.0f}%")
print(f"   TVT jump IF the decode flips: median={np.median(tvt_gaps):.1f} ft  p90={np.percentile(tvt_gaps,90):.1f} ft  max={tvt_gaps.max():.0f} ft")
print("   -> many near-tie columns, each a 10s-of-ft jump if flipped = RMSE is a step fn of the field.")

# ---------- (3) the aux constant dilutes the reported val_loss ----------
print("\n" + "=" * 74)
print("(3) reported val_loss = hybrid + %.2f*aux + %.2f*chain ; aux is a large STABLE offset" % (Cfg.CV_AUX_W, Cfg.CHAIN_W))
print("   from diagnose_instability: aux≈5.55 (cv≈0.00) -> weighted ≈ %.2f constant; hybrid≈1.1." % (Cfg.CV_AUX_W * 5.55))
print("   So even real changes in the decode-critical zero-crossing band barely move the total number,")
print("   AND the SDF-MSE is dominated by the easy saturated bulk (|sdf|->3), not the zero crossing.")
