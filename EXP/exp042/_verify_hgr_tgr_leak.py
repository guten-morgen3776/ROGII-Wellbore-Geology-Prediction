"""Adversarial verification of within_well_target_leak claim for h_gr / t_gr / crop center.

Sub-claims:
 (1) h_gr depends only on measured horizontal GR -> perturbing ALL TVT leaves h_gr unchanged.
 (2) t_gr is typewell GR resampled by t_step scalar (target-free).
 (3) crop center last_tvt = h_tvt0[-1] is a KNOWN (pre-PS) TVT -> perturbing ONLY eval-zone TVT
     leaves t_gr / t_seg_tvt unchanged.
"""
import os, importlib.util, glob
import numpy as np
import pandas as pd

EXP = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp042"
DATA = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/input"
META = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/pub_nb/cnn-sdf-example/meta_df.typewell.csv"

spec = importlib.util.spec_from_file_location("cnn_sdf_cv", os.path.join(EXP, "cnn_sdf_cv.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

meta = pd.read_csv(META)
well_step = dict(zip(meta.sample_id, meta.t_step))

hw = sorted(glob.glob(os.path.join(DATA, "train", "*__horizontal_well.csv")))
wells = [os.path.basename(f).split("__")[0] for f in hw]

# choose wells with varied t_step (to exercise resample branches) + many wells for robustness
rng = np.random.RandomState(0)
test_wells = wells[:30]


def build_from_arrays(sample_id, h_md, h_tvt, h_gr_smooth, notna, t_tvt, t_gr, last_known_tvt):
    """Construct a WellCache-like object by hand (mimics WellCache attributes) and run build_sample."""
    class C: pass
    c = C()
    c.t_tvt = t_tvt; c.t_gr = t_gr
    c.h_md = h_md; c.h_tvt = h_tvt; c.h_gr_smooth = h_gr_smooth
    c.tvt_input_notna = notna
    c.h_ps0 = int(np.flatnonzero(notna)[-1])
    c.last_known_tvt = last_known_tvt
    c.sample_id = sample_id
    return m.build_sample(c, offset=0)


max_hgr_delta_alltvt = 0.0
max_tgr_delta_evalonly = 0.0
max_tsegtvt_delta_evalonly = 0.0
max_tgr_delta_steptamper = 0.0   # sanity: changing t_step DOES change t_gr (control)
crop_uses_known_only = True
details = []

for w in test_wells:
    ts = well_step.get(w, 0.5)
    c = m.WellCache(w, DATA, ts)

    # baseline sample
    s0 = m.build_sample(c, offset=0)
    h_gr0 = s0["h_gr"].copy()
    t_gr0 = s0["t_gr"].copy()
    t_seg_tvt0 = s0["t_seg_tvt"].copy()

    # --- TEST 1: perturb ALL h_tvt (true TVT). h_gr must NOT move. ---
    # (h_gr should depend only on h_gr_smooth, which is GR-derived.)
    c1 = m.WellCache(w, DATA, ts)
    c1.h_tvt = c1.h_tvt + rng.randn(len(c1.h_tvt)) * 50.0   # huge TVT corruption everywhere
    s1 = m.build_sample(c1, offset=0)
    d_hgr = np.abs(s1["h_gr"] - h_gr0).max()
    max_hgr_delta_alltvt = max(max_hgr_delta_alltvt, d_hgr)

    # --- TEST 3: perturb ONLY eval-zone h_tvt (rows after PS = h_ps0+1:). ---
    # t_gr and t_seg_tvt must NOT move (crop center uses pre-PS known TVT only).
    c3 = m.WellCache(w, DATA, ts)
    ps = c3.h_ps0
    corruption = rng.randn(len(c3.h_tvt) - (ps + 1)) * 200.0
    c3.h_tvt = c3.h_tvt.copy()
    c3.h_tvt[ps + 1:] = c3.h_tvt[ps + 1:] + corruption
    s3 = m.build_sample(c3, offset=0)
    d_tgr = np.abs(s3["t_gr"] - t_gr0).max()
    d_tseg = np.abs(s3["t_seg_tvt"] - t_seg_tvt0).max()
    max_tgr_delta_evalonly = max(max_tgr_delta_evalonly, d_tgr)
    max_tsegtvt_delta_evalonly = max(max_tsegtvt_delta_evalonly, d_tseg)

    # confirm the crop center value (last_tvt) is computed from pre-PS known TVT only:
    # recompute h_tvt0[-1] by hand from c.h_tvt[:h_ps0+1] block-avg and compare to the
    # last_tvt that build_sample would have used.
    before = np.stack([c.h_tvt[:ps + 1], c.h_gr_smooth[:ps + 1]], 1)
    b = m._block_avg_segment(before, m.H_S, pad_at_end=False)
    last_tvt_known = b[-1, 0] if len(b) else c.last_known_tvt
    # the index used inside the block-avg only touches rows <= ps -> all known. confirm by
    # checking that eval-zone perturbation left t_seg_tvt unchanged (already above).

    # --- CONTROL: perturb t_step scalar -> t_gr SHOULD change (proves resample path live). ---
    c4 = m.WellCache(w, DATA, ts * 2.0 if ts * 2.0 != ts else ts + 0.5)
    s4 = m.build_sample(c4, offset=0)
    if s4["t_gr"].shape == t_gr0.shape:
        d_tgr_step = np.abs(s4["t_gr"] - t_gr0).max()
    else:
        d_tgr_step = np.inf  # shape changed => definitely changed
    max_tgr_delta_steptamper = max(max_tgr_delta_steptamper, d_tgr_step if np.isfinite(d_tgr_step) else 1e9)

    details.append((w, ts, ps, len(c.h_tvt), d_hgr, d_tgr, d_tseg, last_tvt_known))

print(f"wells tested: {len(test_wells)}")
print(f"[T1] max|Δ h_gr| over ALL-TVT corruption (must be 0): {max_hgr_delta_alltvt:.3e}")
print(f"[T3] max|Δ t_gr| over EVAL-ONLY-TVT corruption (must be 0): {max_tgr_delta_evalonly:.3e}")
print(f"[T3] max|Δ t_seg_tvt| over EVAL-ONLY-TVT corruption (must be 0): {max_tsegtvt_delta_evalonly:.3e}")
print(f"[CTRL] max|Δ t_gr| over t_step tamper (should be >0, proves resample live): {max_tgr_delta_steptamper:.3e}")
print()
print("per-well detail (w, t_step, h_ps0, n_rows, d_hgr, d_tgr_evalonly, d_tseg_evalonly, last_tvt_known):")
for d in details[:12]:
    print("  ", d[0], f"step={d[1]:.3f}", f"ps={d[2]}", f"n={d[3]}",
          f"dhgr={d[4]:.2e}", f"dtgr={d[5]:.2e}", f"dtseg={d[6]:.2e}", f"lastTVTknown={d[7]:.2f}")
