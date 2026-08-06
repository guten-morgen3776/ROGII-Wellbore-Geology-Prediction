#!/usr/bin/env python3
"""Batched PPU PF motion-prior audit.

The public PF uses one local formation-rate estimate from the last 30 known
rows, then evolves rate as a zero-mean random walk with momentum.  This tests a
source-level alternative: keep multiple prefix-derived rate hypotheses alive in
the particle posterior, optionally mean-reverting each seed to its own rate
prior.  The goal is to improve posterior generation, not to add another gate.
"""
from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("ROGII_ROOT", str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy.spatial import cKDTree

from cv_runner import ART_DIR, FORMATION_COLS, WellStore, md_table
from err_diag import diagnose, diagnose_position_bins
# The deployed families do not use the experimental offset/beam branches. Keep
# the original PF implementation below, but avoid importing their large audit
# dependency graph in the Kaggle runtime.
SEED = 1745
DEV = (
    "cuda"
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (7, 0)
    else "cpu"
)
GRID_STEP = 0.5
MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5


SCALES = (3.0, 5.0, 8.0, 12.0)
OUT_DIR = ART_DIR / "pf_motion_prior"
REPORT = Path(__file__).resolve().parents[1] / "reports" / "pf_motion_prior_20260609.md"


VARIANTS = {
    "raw_zero": {"rates": "raw", "mean_revert": False, "offsets": (), "clip": 0.05},
    "raw_revert": {"rates": "raw", "mean_revert": True, "offsets": (), "clip": 0.05},
    "multi_zero": {"rates": "multi", "mean_revert": False, "offsets": (), "clip": 0.05},
    "multi_revert": {"rates": "multi", "mean_revert": True, "offsets": (), "clip": 0.05},
    "offset_revert": {"rates": "offset", "mean_revert": True, "offsets": (-0.012, -0.006, 0.0, 0.006, 0.012), "clip": 0.05},
    "multi_offset_revert": {"rates": "multi_offset", "mean_revert": True, "offsets": (-0.008, 0.0, 0.008), "clip": 0.05},
    # Coverage probes from endpoint-rate diagnostics.  These are source-level
    # ablations: can a wider formation-rate prior rescue high-dip/long wells
    # without making the PF likelihood pick bad modes?
    "multi_offset_clip08_revert": {"rates": "multi_offset", "mean_revert": True, "offsets": (-0.008, 0.0, 0.008), "clip": 0.08},
    "multi_offset_dense08_revert": {"rates": "multi_offset", "mean_revert": True, "offsets": (-0.016, -0.008, 0.0, 0.008, 0.016), "clip": 0.08},
    "multi_offset_all08_revert": {"rates": "multi_offset_all", "mean_revert": True, "offsets": (-0.008, 0.0, 0.008), "clip": 0.08},
    # Hidden Z is available at inference.  These variants use the future
    # geometry only as a PF motion-rate support, not as a standalone integrated
    # forecast.  Direct geometry extrapolation is known to fail; this checks
    # whether geometry can constrain posterior modes when GR still supplies the
    # likelihood.
    "geom_hybrid_revert": {"rates": "geom_hybrid", "mean_revert": True, "offsets": (-0.004, 0.0, 0.004), "clip": 0.08},
    "geom_dense_revert": {"rates": "geom_dense", "mean_revert": True, "offsets": (-0.006, 0.0, 0.006), "clip": 0.08},
    "zonly_revert": {"rates": "zonly", "mean_revert": True, "offsets": (-0.004, 0.0, 0.004), "clip": 0.08},
    # Global formation surface used only as a PF motion prior.  It supplies
    # dS/dMD hypotheses in F=TVT+Z space; final trajectories still come from
    # the PF transition + hidden GR likelihood.
    "struct_rate_revert": {"rates": "struct", "mean_revert": True, "offsets": (-0.004, 0.0, 0.004), "clip": 0.08},
    "struct_hybrid_revert": {"rates": "struct_hybrid", "mean_revert": True, "offsets": (-0.004, 0.0, 0.004), "clip": 0.08},
    # Observation-model ablations.  These keep the same structural motion
    # prior as the current best source-level PF route, but alter the PF
    # emission likelihood itself.  This is deliberately inside the filter, not
    # a final-stage selector/gate.
    "struct_hybrid_student_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_model": "student",
        "obs_nu": 3.0,
    },
    "struct_hybrid_unique_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_model": "unique",
    },
    "struct_hybrid_grad_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_model": "grad",
        "grad_weight": 0.18,
    },
    "struct_hybrid_student_grad_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_model": "student_grad",
        "obs_nu": 3.0,
        "grad_weight": 0.15,
    },
    # Prefix-calibrated emission models.  These use only the known prefix where
    # TVT and GR are both visible to estimate per-well GR bias/scale/heavy-tail
    # behavior, then apply that calibration inside PF weighting/resampling.
    "struct_hybrid_prefix_gauss_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "prefix_bias": True,
        "prefix_scale": "robust",
    },
    "struct_hybrid_prefix_student_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_model": "student",
        "obs_nu": 3.0,
        "prefix_bias": True,
        "prefix_scale": "robust",
        "prefix_adapt_nu": True,
    },
    "struct_hybrid_prefix_adapt_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_model": "student",
        "obs_nu": 3.0,
        "prefix_bias": True,
        "prefix_scale": "robust",
        "prefix_adapt_nu": True,
        "prefix_adapt_power": True,
        "obs_power": 0.65,
        "resamp_frac": 0.35,
    },
    "struct_hybrid_prefix_temp060_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        # Conservative P2: use prefix only to softly tune observation
        # temperature.  Do not transfer prefix GR bias or scale into hidden
        # rows, because the stronger prefix_* variants already showed that
        # visible-prefix domain bias poisons PF resampling.
        "prefix_adapt_power": True,
        "prefix_power_shrink": 0.35,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
    },
    # Source-level posterior-dynamics ablations.  The PF can collapse onto a
    # wrong GR motif early because scalar GR is repetitive.  These variants
    # change the likelihood / resampling process inside the filter so modes are
    # generated and preserved differently; they are not final-stage gates.
    "struct_hybrid_softobs_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.65,
        "resamp_frac": 0.35,
    },
    "struct_hybrid_softobs_segrel_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.65,
        "resamp_frac": 0.35,
        "segrel": True,
        "segrel_floor": 0.30,
        "segrel_strength": 0.55,
        "segrel_type_weight": 0.45,
    },
    "struct_hybrid_power055_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.55,
    },
    "struct_hybrid_power065_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.65,
    },
    "struct_hybrid_power075_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.75,
    },
    "struct_hybrid_resamp035_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "resamp_frac": 0.35,
    },
    "struct_hybrid_softobs055_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.55,
        "resamp_frac": 0.35,
    },
    "struct_hybrid_softobs060_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
    },
    # Angle-bias source-level probes.  Post-hoc chord shrink showed that the
    # deployed PF family over-generates smooth hidden curvature, but stronger
    # final-stage shrink hurt LB.  These keep the same source family and
    # observation model, then mildly reduce transition roughness inside PF so
    # fewer curved paths are generated in the first place.
    "struct_hybrid_softobs055_rate075_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.55,
        "resamp_frac": 0.35,
        "rate_noise_scale": 0.75,
        "resample_rate_noise_scale": 0.75,
    },
    "struct_hybrid_softobs060_rate075_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
        "rate_noise_scale": 0.75,
        "resample_rate_noise_scale": 0.75,
    },
    "struct_hybrid_softobs060_rate075_starttight_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
        "rate_noise_scale": 0.75,
        "resample_rate_noise_scale": 0.75,
        "early_rate_noise_scale": 0.55,
        "early_rate_frac": 0.25,
        "init_rate_noise_scale": 0.50,
        "init_pos_noise_scale": 0.75,
    },
    "struct_hybrid_softobs060_rate075_offsetfade_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
        "rate_noise_scale": 0.75,
        "resample_rate_noise_scale": 0.75,
        "anchor": "offset_rgt",
        "anchor_weight": 0.035,
        "anchor_fade_frac": 0.18,
        "offset_rgt_candidates": 24,
        "offset_rgt_top_k": 4,
        "offset_rgt_max_stride": 6,
    },
    "struct_hybrid_softobs060_rate075_offsetrate_revert": {
        "rates": "struct_hybrid",
        "schedule": "offset_rgt_mean",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
        "rate_noise_scale": 0.75,
        "resample_rate_noise_scale": 0.75,
        "offset_rgt_candidates": 24,
        "offset_rgt_top_k": 4,
        "offset_rgt_max_stride": 6,
        "offset_rgt_rate_offsets": (-0.004, 0.0, 0.004),
    },
    "struct_hybrid_softobs060_rate075_control_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
        "rate_noise_scale": 0.75,
        "resample_rate_noise_scale": 0.75,
        "control_rate_noise": True,
        "control_noise_floor": 0.70,
        "control_noise_ceiling": 1.20,
        "control_noise_strength": 0.75,
    },
    "struct_hybrid_softobs060_rate060_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
        "rate_noise_scale": 0.60,
        "resample_rate_noise_scale": 0.60,
    },
    "struct_hybrid_softobs060_trans075_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
        "rate_noise_scale": 0.75,
        "pos_noise_scale": 0.75,
        "resample_rate_noise_scale": 0.75,
        "resample_pos_noise_scale": 0.75,
    },
    # Hidden GR phase-shift probes.  Public kernels expose GR lag/lead features,
    # and geosteering/LWD references warn that measurements and trajectory
    # states can be phase-offset.  This tests that mechanism inside the PF
    # observation model instead of as a learned downstream feature.
    "struct_hybrid_softobs060_grlead5_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
        "gr_shift_rows": 5,
    },
    "struct_hybrid_softobs060_grlag5_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
        "gr_shift_rows": -5,
    },
    "struct_hybrid_softobs060_grlead15_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
        "gr_shift_rows": 15,
    },
    "struct_hybrid_softobs060_grlag15_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
        "gr_shift_rows": -15,
    },
    "struct_hybrid_softobs060_window_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
        "obs_window": True,
        "window_offsets": (-12, -4, 4, 12),
        "window_weight": 0.040,
    },
    # Segment-reliability observation model.  Global softobs treats repeated
    # flat GR motifs and high-contrast marker intervals equally.  These variants
    # redistribute likelihood weight inside PF using hidden-segment texture plus
    # typewell dGR/dTVT confidence at each particle's proposed TVT.  This is a
    # source-level emission change, not a post-hoc selector.
    "struct_hybrid_softobs060_segrel_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
        "segrel": True,
        "segrel_floor": 0.30,
        "segrel_strength": 0.55,
        "segrel_type_weight": 0.45,
    },
    "struct_hybrid_softobs060_segrel_strong_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
        "segrel": True,
        "segrel_floor": 0.22,
        "segrel_strength": 0.75,
        "segrel_type_weight": 0.65,
    },
    "struct_hybrid_softobs070_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.70,
        "resamp_frac": 0.35,
    },
    "struct_hybrid_softobs075_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.75,
        "resamp_frac": 0.35,
    },
    # P1 learned/frozen motion prior.  The jump sizes and cut locations are
    # estimated once from the 773 true train F=TVT+Z paths, then frozen as a
    # source-level PF motion schedule.  No OOF residuals or selectors are fit.
    "struct_hybrid_softobs055_empjump_revert": {
        "rates": "struct_hybrid",
        "schedule": "empirical_jump",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.10,
        "obs_power": 0.55,
        "resamp_frac": 0.35,
        "rate_mom": 0.995,
    },
    "struct_hybrid_softobs060_empjump_revert": {
        "rates": "struct_hybrid",
        "schedule": "empirical_jump",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.10,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
        "rate_mom": 0.995,
    },
    "struct_hybrid_softobs_empjump_revert": {
        "rates": "struct_hybrid",
        "schedule": "empirical_jump",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.10,
        "obs_power": 0.65,
        "resamp_frac": 0.35,
        "rate_mom": 0.995,
    },
    # ROI 3 process-model probes: keep the good soft observation model, but
    # make the PF transition itself more tolerant of unmodeled formation-rate
    # changes.  These are source-generation changes, not post-hoc gates.
    "struct_hybrid_softobs_heavyproc_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.65,
        "resamp_frac": 0.35,
        "process_t": True,
        "process_df": 3.0,
        "process_scale": 1.8,
    },
    "struct_hybrid_softobs_mixproc_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.006, -0.004, 0.0, 0.004, 0.006),
        "clip": 0.10,
        "obs_power": 0.65,
        "resamp_frac": 0.35,
        "process_mix": True,
        "process_jump_prob": 0.08,
        "process_jump_scale": 4.0,
    },
    "struct_hybrid_softobs_curvproc_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.008, -0.004, 0.0, 0.004, 0.008),
        "clip": 0.10,
        "obs_power": 0.65,
        "resamp_frac": 0.35,
        "rate_mom": 0.995,
        "process_t": True,
        "process_df": 5.0,
        "process_scale": 1.4,
    },
    # Short-window GR emission.  At each PF step, a particle must explain not
    # only GR(t) but also a few nearby hidden GR samples under its current
    # F-rate.  This targets source-level mode disambiguation in repeated GR
    # intervals without fitting any truth-derived selector.
    "struct_hybrid_window_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_window": True,
        "window_offsets": (-12, -4, 4, 12),
        "window_weight": 0.055,
    },
    "struct_hybrid_window_soft_revert": {
        "rates": "struct_hybrid",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.75,
        "resamp_frac": 0.35,
        "obs_window": True,
        "window_offsets": (-12, -4, 4, 12),
        "window_weight": 0.040,
    },
    "struct_multi_offset_revert": {"rates": "struct_multi_offset", "mean_revert": True, "offsets": (-0.006, 0.0, 0.006), "clip": 0.08},
    "struct6_hybrid_revert": {"rates": "struct6_hybrid", "mean_revert": True, "offsets": (-0.004, 0.0, 0.004), "clip": 0.08},
    "struct6_schedule_revert": {"rates": "struct6_hybrid", "schedule": "struct6_hybrid", "mean_revert": True, "offsets": (-0.004, 0.0, 0.004), "clip": 0.08},
    "struct6_median_schedule_revert": {"rates": "struct6_hybrid", "schedule": "struct6_median", "mean_revert": True, "offsets": (-0.004, 0.0, 0.004), "clip": 0.08},
    "struct6_consensus_schedule_revert": {"rates": "struct6_hybrid", "schedule": "struct6_consensus", "mean_revert": True, "offsets": (-0.004, 0.0, 0.004), "clip": 0.08},
    "struct6_uncertain_schedule_revert": {"rates": "struct6_hybrid", "schedule": "struct6_uncertain", "mean_revert": True, "offsets": (-0.004, 0.0, 0.004), "clip": 0.08},
    "struct6_segment_jump_revert": {"rates": "struct6_hybrid", "schedule": "struct6_segment_jump", "mean_revert": True, "offsets": (-0.004, 0.0, 0.004), "clip": 0.08},
    "struct6_segment_jump_graware_revert": {
        "rates": "struct6_hybrid",
        "schedule": "struct6_segment_jump",
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "gr_missing_aware": True,
    },
    "struct6_schedule_mom995_revert": {"rates": "struct6_hybrid", "schedule": "struct6_hybrid", "mean_revert": True, "offsets": (-0.004, 0.0, 0.004), "clip": 0.08, "rate_mom": 0.995},
    "struct6_schedule_mom990_revert": {"rates": "struct6_hybrid", "schedule": "struct6_hybrid", "mean_revert": True, "offsets": (-0.004, 0.0, 0.004), "clip": 0.08, "rate_mom": 0.990},
    # Same idea as struct_hybrid_revert, but the structural surface contributes
    # a time-varying dS/dMD schedule along hidden XY instead of a single
    # seed-wide constant rate.  Prefix hypotheses remain as constant modes.
    "struct_schedule_revert": {"rates": "struct_hybrid", "schedule": "struct_hybrid", "mean_revert": True, "offsets": (-0.004, 0.0, 0.004), "clip": 0.08},
    "struct_anchor_revert": {
        "rates": "struct_hybrid",
        "schedule": "struct_hybrid",
        "anchor": "struct",
        "anchor_weight": 0.018,
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
    },
    "struct_anchor_tau20k_revert": {
        "rates": "struct_hybrid",
        "schedule": "struct_hybrid",
        "anchor": "struct",
        "anchor_tau_md": 20000.0,
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
    },
    "struct_anchor_tau50k_revert": {
        "rates": "struct_hybrid",
        "schedule": "struct_hybrid",
        "anchor": "struct",
        "anchor_tau_md": 50000.0,
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
    },
    # Startup-only anchor: strong enough to reduce the initial offset, but
    # it fades out quickly so later rows are not over-constrained.
    "struct_hybrid_softobs060_anchorfade_revert": {
        "rates": "struct_hybrid",
        "schedule": "struct_hybrid",
        "anchor": "struct",
        "anchor_weight": 0.10,
        "anchor_fade_frac": 0.20,
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
    },
    # Beam/Viterbi startup prior.  Use the hidden GR-aligned beam path as the
    # early anchor, then fade it out over the first 20% of hidden rows.
    "struct_hybrid_softobs060_beamfade_revert": {
        "rates": "struct_hybrid",
        "schedule": "struct_hybrid",
        "anchor": "beam",
        "anchor_weight": 0.08,
        "anchor_fade_frac": 0.20,
        "mean_revert": True,
        "offsets": (-0.004, 0.0, 0.004),
        "clip": 0.08,
        "obs_power": 0.60,
        "resamp_frac": 0.35,
    },
}


SUBW = 60
KQ = 60
_STRUCT_CLOUD: dict[str, dict[str, object]] | None = None
_TRUE_F_JUMP_STATS: dict[str, tuple[float, ...]] | None = None
_OFFSET_RGT_PACKS = None


def _variant_rate_momentum(spec: dict) -> float:
    return float(spec.get("rate_mom", MOM))


def _variant_noise_scale(spec: dict, key: str) -> float:
    return float(spec.get(key, 1.0))


def _variant_init_noise_scale(spec: dict, key: str) -> float:
    return float(spec.get(key, 1.0))


def _early_fraction_profile(n: int, frac: float, scale: float) -> np.ndarray:
    out = np.ones(max(int(n), 0), dtype=np.float32)
    if n <= 0:
        return out
    k = int(np.floor(float(frac) * float(n)))
    if k <= 0:
        k = 1
    out[: min(k, n)] = np.float32(scale)
    return out


def _control_rate_noise_multiplier(
    z_rate: np.ndarray,
    *,
    floor: float,
    ceiling: float,
    strength: float,
) -> np.ndarray:
    z = np.asarray(z_rate, dtype=np.float32)
    if len(z) == 0:
        return np.ones(0, dtype=np.float32)
    dz = np.zeros_like(z, dtype=np.float32)
    if len(z) > 1:
        dz[1:] = np.abs(np.diff(z))
    finite = dz[np.isfinite(dz)]
    if len(finite) == 0 or float(np.nanmax(finite)) <= 1e-9:
        return np.full(len(z), float(floor), dtype=np.float32)
    scale = float(np.nanquantile(finite, 0.80))
    if scale <= 1e-9:
        scale = float(np.nanmax(finite))
    norm = np.clip(dz / max(scale, 1e-9), 0.0, 1.0)
    mult = float(floor) + float(strength) * norm * (float(ceiling) - float(floor))
    return np.clip(mult, float(floor), float(ceiling)).astype(np.float32)


def _fit_true_f_jump_stats(store: WellStore) -> dict[str, tuple[float, ...]]:
    """Fit global semi-Markov-ish F-rate jump statistics from train truth.

    This is deliberately global and frozen: the deployment kernel can estimate
    the same constants from all public train wells before scoring hidden test
    wells.  The values are used only as PF motion-prior support, never as an
    output-side correction or truth-derived selector.
    """
    jump_early: list[float] = []
    jump_late: list[float] = []
    jump_tail: list[float] = []
    cut_fracs: list[float] = []
    for wid in store.ids():
        w = store.wells[wid]
        hs = int(w.ps_idx)
        n = int(w.n_hidden)
        if n < 60:
            continue
        f = w.tvt.astype(np.float64) + w.z.astype(np.float64)
        md = w.md.astype(np.float64)
        rates: list[float] = []
        ok = True
        for a0, a1 in ((0.0, 0.35), (0.35, 0.65), (0.65, 1.0)):
            a = hs + int(round(a0 * n))
            b = hs + int(round(a1 * n))
            b = min(len(md), max(b, a + 20))
            r = _robust_slope(f[a:b], md[a:b])
            if r is None or not np.isfinite(r):
                ok = False
                break
            rates.append(float(r))
        if not ok or len(rates) != 3:
            continue
        jump_early.append(rates[1] - rates[0])
        jump_late.append(rates[2] - rates[1])
        jump_tail.append(rates[2] - rates[0])
        cut_fracs.extend([0.35, 0.65])

    def offsets(vals: list[float], qs: tuple[float, ...]) -> tuple[float, ...]:
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            return (-0.012, -0.006, 0.006, 0.012)
        raw = np.nanquantile(arr, qs)
        out: list[float] = []
        for x in raw:
            x = float(np.clip(x, -0.035, 0.035))
            if abs(x) < 0.004:
                continue
            # Quantize to stable 0.001 ft/MD increments so tiny dataset drift
            # cannot alter the mode bank.
            x = round(x, 3)
            if not any(abs(x - y) < 1e-9 for y in out):
                out.append(x)
        return tuple(out) if out else (-0.012, 0.012)

    return {
        "cut_fracs": (0.35, 0.50, 0.65),
        "jump_offsets": offsets(jump_early + jump_late, (0.02, 0.05, 0.10, 0.25, 0.75, 0.90, 0.95, 0.98)),
        "tail_offsets": offsets(jump_tail, (0.02, 0.05, 0.10, 0.90, 0.95, 0.98)),
    }


def _true_f_jump_stats() -> dict[str, tuple[float, ...]]:
    global _TRUE_F_JUMP_STATS
    if _TRUE_F_JUMP_STATS is None:
        _TRUE_F_JUMP_STATS = _fit_true_f_jump_stats(WellStore())
    return _TRUE_F_JUMP_STATS


def _robust_slope(y: np.ndarray, md: np.ndarray) -> float | None:
    dy = np.diff(y.astype(float))
    dm = np.diff(md.astype(float))
    ok = np.isfinite(dy) & np.isfinite(dm) & (dm > 0)
    if ok.sum() < 3:
        return None
    vals = dy[ok] / dm[ok]
    vals = vals[np.isfinite(vals)]
    if len(vals) < 3:
        return None
    lo, hi = np.nanquantile(vals, [0.05, 0.95])
    vals = vals[(vals >= lo) & (vals <= hi)]
    if len(vals) == 0:
        return None
    return float(np.nanmedian(vals))


def _robust_rate(tvt: np.ndarray, z: np.ndarray, md: np.ndarray) -> float | None:
    return _robust_slope(tvt.astype(float) + z.astype(float), md.astype(float))


def _init_struct_cloud(store: WellStore) -> None:
    global _STRUCT_CLOUD
    if _STRUCT_CLOUD is not None:
        return
    rows = []
    wells = []
    forms = []
    from cv_runner import DATA_ROOT

    for wid in store.ids():
        p = DATA_ROOT / "train" / f"{wid}__horizontal_well.csv"
        df = pd.read_csv(p, usecols=["X", "Y", *FORMATION_COLS])
        idx = np.linspace(0, len(df) - 1, min(SUBW, len(df))).astype(int)
        xy = df[["X", "Y"]].to_numpy(np.float64)[idx]
        for form in FORMATION_COLS:
            surf = df[form].interpolate(limit_direction="both").to_numpy(np.float64)
            block = np.column_stack([xy[:, 0], xy[:, 1], surf[idx]])
            ok = np.isfinite(block).all(axis=1)
            if ok.any():
                rows.append(block[ok])
                wells.extend([wid] * int(ok.sum()))
                forms.extend([form] * int(ok.sum()))
    cloud = np.vstack(rows)
    well_arr = np.asarray(wells, dtype=object)
    form_arr = np.asarray(forms, dtype=object)
    _STRUCT_CLOUD = {}
    for form in FORMATION_COLS:
        mask = form_arr == form
        c = cloud[mask]
        _STRUCT_CLOUD[form] = {
            "xy": c[:, :2],
            "s": c[:, 2],
            "well": well_arr[mask],
            "tree": cKDTree(c[:, :2]),
        }


def _struct_local_plane_s(xy: np.ndarray, self_well: str, form: str = "ANCC") -> np.ndarray:
    if _STRUCT_CLOUD is None:
        raise RuntimeError("struct cloud not initialized")
    cloud = _STRUCT_CLOUD[form]
    tree: cKDTree = cloud["tree"]  # type: ignore[assignment]
    cloud_xy = np.asarray(cloud["xy"], dtype=np.float64)
    cloud_s = np.asarray(cloud["s"], dtype=np.float64)
    cloud_well = np.asarray(cloud["well"], dtype=object)
    k = min(KQ + SUBW + 5, len(cloud_s))
    _, j = tree.query(np.asarray(xy, dtype=np.float64), k=k, workers=1)
    if j.ndim == 1:
        j = j[:, None]
    out = np.empty(len(xy), dtype=np.float64)
    for i, ji0 in enumerate(j):
        ji = ji0[(cloud_well[ji0] != self_well) & np.isfinite(cloud_s[ji0])][:KQ]
        if len(ji) < 3:
            vals = cloud_s[ji0][np.isfinite(cloud_s[ji0])]
            out[i] = float(np.nanmean(vals)) if len(vals) else np.nan
            continue
        mat = np.column_stack([cloud_xy[ji, 0], cloud_xy[ji, 1], np.ones(len(ji))])
        try:
            coef, *_ = np.linalg.lstsq(mat, cloud_s[ji], rcond=None)
            out[i] = float(coef[0] * xy[i, 0] + coef[1] * xy[i, 1] + coef[2])
        except Exception:
            out[i] = float(np.nanmean(cloud_s[ji]))
    return out


def _interp_finite(vals: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    if np.isfinite(arr).sum() == 0:
        return np.full(len(arr), fallback, dtype=np.float64)
    return (
        pd.Series(arr)
        .interpolate(limit_direction="both")
        .fillna(float(np.nanmedian(arr)))
        .to_numpy(np.float64)
    )


def _path_rates(s: np.ndarray, md: np.ndarray, last_s: float, last_md: float, clip: float) -> np.ndarray:
    """Convert a sampled structural-surface path into per-hidden-row dS/dMD."""
    md = np.asarray(md, dtype=np.float64)
    s = _interp_finite(np.asarray(s, dtype=np.float64), fallback=float(last_s) if np.isfinite(last_s) else 0.0)
    if not np.isfinite(last_s):
        last_s = float(s[0])
    prev_s = np.empty_like(s)
    prev_md = np.empty_like(md)
    prev_s[0] = float(last_s)
    prev_md[0] = float(last_md)
    if len(s) > 1:
        prev_s[1:] = s[:-1]
        prev_md[1:] = md[:-1]
    dm = md - prev_md
    ok = np.isfinite(dm) & (dm > 0)
    rates = np.divide(s - prev_s, dm, out=np.full_like(s, np.nan), where=ok)
    finite = np.isfinite(rates)
    fill = float(np.nanmedian(rates[finite])) if finite.any() else 0.0
    rates = np.where(finite, rates, fill)
    return np.clip(rates, -float(clip), float(clip)).astype(np.float32)


def _anchor_path_from_surface(s: np.ndarray, last_s: float, last_f: float) -> np.ndarray:
    s = _interp_finite(np.asarray(s, dtype=np.float64), fallback=float(last_s) if np.isfinite(last_s) else 0.0)
    if not np.isfinite(last_s):
        last_s = float(s[0])
    return (float(last_f) + (s - float(last_s))).astype(np.float32)


def _anchor_fade_profile(n: int, fade_frac: float) -> np.ndarray:
    """One at the start and linearly decays to zero over the fade window."""
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    frac = float(fade_frac)
    if not np.isfinite(frac) or frac <= 0.0:
        return np.ones(n, dtype=np.float32)
    fade_n = max(1, min(n, int(round(n * frac))))
    prof = np.zeros(n, dtype=np.float32)
    prof[:fade_n] = np.linspace(1.0, 0.0, fade_n, endpoint=True, dtype=np.float32)
    return prof


def _shift_hidden_gr(gr: np.ndarray, hs: int, rows: int) -> np.ndarray:
    """Shift hidden GR observations by a fixed row offset, leaving prefix intact.

    Positive rows use a future hidden GR sample at the current trajectory row
    (lead); negative rows use a past hidden GR sample (lag).  Edge values are
    padded so the hidden segment length is unchanged.
    """
    gr = np.asarray(gr, dtype=np.float64).copy()
    rows = int(rows)
    if rows == 0 or hs >= len(gr):
        return gr
    hidden = gr[hs:].copy()
    n = len(hidden)
    if n == 0:
        return gr
    k = min(abs(rows), max(n - 1, 0))
    if k == 0:
        return gr
    if rows > 0:
        shifted = np.concatenate([hidden[k:], np.repeat(hidden[-1], k)])
    else:
        shifted = np.concatenate([np.repeat(hidden[0], k), hidden[:-k]])
    gr[hs:] = shifted
    return gr


def _struct_rates(w, form: str = "ANCC") -> list[float]:
    n = int(w.n_hidden)
    if n < 5:
        return []
    idx = np.linspace(w.ps_idx, len(w.md) - 1, min(240, n)).astype(int)
    xy = np.column_stack([w.x[idx], w.y[idx]]).astype(np.float64)
    s = _struct_local_plane_s(xy, w.well_id, form=form)
    md = w.md[idx].astype(np.float64)
    rates = []
    spans: list[tuple[int, int]] = [(0, len(idx))]
    for frac0, frac1 in [(0.0, 0.25), (0.0, 0.5), (0.25, 0.75), (0.5, 1.0), (0.75, 1.0)]:
        a = int(frac0 * len(idx))
        b = max(int(frac1 * len(idx)), a + 5)
        b = min(len(idx), b)
        if b - a >= 5:
            spans.append((a, b))
    for a, b in spans:
        r = _robust_slope(s[a:b], md[a:b])
        if r is not None:
            rates.append(r)
    out: list[float] = []
    for r in rates:
        if np.isfinite(r) and not any(abs(r - q) < 1e-6 for q in out):
            out.append(float(r))
    return out


def _struct6_rates(w) -> list[float]:
    out: list[float] = []
    # Use a small, stable subset from each surface.  The six tops are strongly
    # related, so this is a mode-coverage prior rather than six independent
    # predictors.
    for form in FORMATION_COLS:
        for r in _struct_rates(w, form=form)[:3]:
            if np.isfinite(r) and not any(abs(r - q) < 1e-6 for q in out):
                out.append(float(r))
    return out


def _struct_path_rate(w, clip: float, form: str = "ANCC") -> np.ndarray:
    hs = int(w.ps_idx)
    n = int(w.n_hidden)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    s_h, last_s = _struct_surface_path(w, form=form)
    md_h = w.md[hs:].astype(np.float64)
    return _path_rates(s_h, md_h, last_s=last_s, last_md=float(w.md[hs - 1]), clip=clip)


def _struct6_path_rate_stack(w, clip: float) -> np.ndarray:
    rows = []
    n = int(w.n_hidden)
    for form in FORMATION_COLS:
        struct = _struct_path_rate(w, clip, form=form)
        if len(struct) == n:
            rows.append(struct.astype(np.float32))
    return np.vstack(rows).astype(np.float32) if rows else np.zeros((0, n), dtype=np.float32)


def _struct6_consensus_rows(stack: np.ndarray, clip: float) -> np.ndarray:
    stack = np.asarray(stack, dtype=np.float32)
    if stack.ndim != 2 or stack.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float32)
    med = np.nanmedian(stack, axis=0).astype(np.float32)
    rows = [med]
    if stack.shape[0] >= 4:
        ordered = np.sort(stack, axis=0)
        rows.append(np.nanmean(ordered[1:-1], axis=0).astype(np.float32))
    if stack.shape[0] >= 5:
        lo, hi = np.nanquantile(stack, [0.25, 0.75], axis=0)
        # Keep only the central envelope: this preserves structural ambiguity
        # without letting one noisy formation top become a full PF mode.
        rows.extend([lo.astype(np.float32), hi.astype(np.float32)])
    return np.clip(np.vstack(rows), -float(clip), float(clip)).astype(np.float32)


def _struct6_uncertainty_shrunk_rows(stack: np.ndarray, base_rates: np.ndarray, clip: float) -> np.ndarray:
    stack = np.asarray(stack, dtype=np.float32)
    if stack.ndim != 2 or stack.shape[0] == 0 or stack.shape[1] == 0:
        return np.zeros((0, 0), dtype=np.float32)
    med = np.nanmedian(stack, axis=0).astype(np.float32)
    mad = np.nanmedian(np.abs(stack - med[None, :]), axis=0).astype(np.float32)
    # Rate units are ft/MD.  Around 0.006 keeps high-agreement stretches mostly
    # structural while smoothly falling back to prefix rates in noisy stretches.
    conf = np.exp(-mad / 0.006).astype(np.float32)
    rows = [med]
    finite_rates = [float(r) for r in np.asarray(base_rates, dtype=np.float32) if np.isfinite(r)]
    for r in finite_rates[:4]:
        base = np.full(stack.shape[1], float(np.clip(r, -clip, clip)), dtype=np.float32)
        rows.append(conf * med + (1.0 - conf) * base)
    if stack.shape[0] >= 4:
        ordered = np.sort(stack, axis=0)
        trimmed = np.nanmean(ordered[1:-1], axis=0).astype(np.float32)
        rows.append(conf * trimmed + (1.0 - conf) * med)
    return np.clip(np.vstack(rows), -float(clip), float(clip)).astype(np.float32)


def _segment_jump_rows(
    base_rows: np.ndarray,
    clip: float,
    jump_offsets: tuple[float, ...] = (-0.012, -0.006, 0.006, 0.012),
    change_fracs: tuple[float, ...] = (0.35, 0.5, 0.65),
    max_rows: int = 48,
) -> np.ndarray:
    """Add piecewise-rate proposals so PF can represent late formation rolls.

    These rows are motion-prior schedules, not post-hoc corrections.  A row
    keeps the early hidden segment on an existing prefix/structural hypothesis,
    then changes dF/dMD after one or two breakpoints.  That directly targets
    the observed long-horizon error accumulation without using validation truth.
    """
    base = np.asarray(base_rows, dtype=np.float32)
    if base.ndim == 1:
        base = base[None, :]
    if base.ndim != 2 or base.shape[0] == 0 or base.shape[1] == 0:
        return np.zeros((0, 0), dtype=np.float32)
    n = int(base.shape[1])
    cut_idx = sorted({int(round(float(fr) * n)) for fr in change_fracs})
    cut_idx = [c for c in cut_idx if 1 <= c < n]
    rows: list[np.ndarray] = [np.clip(r, -clip, clip).astype(np.float32) for r in base]
    # Prefer central rows first; raw struct surfaces are noisy, so we create
    # jump variants only for a bounded subset to avoid exploding mode count.
    for row in base[: max(1, min(len(base), 12))]:
        for cut in cut_idx:
            for off in jump_offsets:
                r = row.copy()
                r[cut:] = r[cut:] + float(off)
                rows.append(np.clip(r, -clip, clip).astype(np.float32))
        # two-stage "roll then partly relax" modes for long wells.
        if len(cut_idx) >= 2:
            for c0, c1 in [(cut_idx[0], cut_idx[-1]), (cut_idx[0], cut_idx[len(cut_idx) // 2])]:
                if c0 >= c1:
                    continue
                for off in (-0.010, 0.010):
                    r = row.copy()
                    r[c0:c1] = r[c0:c1] + float(off)
                    r[c1:] = r[c1:] + float(off) * 0.5
                    rows.append(np.clip(r, -clip, clip).astype(np.float32))
    out: list[np.ndarray] = []
    for row in rows:
        if not any(np.allclose(row, old, atol=1e-6, rtol=0.0) for old in out):
            out.append(row)
        if len(out) >= max_rows:
            break
    return np.vstack(out).astype(np.float32)


def _empirical_jump_rows(
    base_rows: np.ndarray,
    clip: float,
    *,
    max_rows: int = 64,
) -> np.ndarray:
    """Frozen true-F semi-Markov jump schedule for PF motion support."""
    base = np.asarray(base_rows, dtype=np.float32)
    if base.ndim == 1:
        base = base[None, :]
    if base.ndim != 2 or base.shape[0] == 0 or base.shape[1] == 0:
        return np.zeros((0, 0), dtype=np.float32)
    n = int(base.shape[1])
    stats = _true_f_jump_stats()
    cuts = sorted({int(round(float(fr) * n)) for fr in stats["cut_fracs"]})
    cuts = [c for c in cuts if 1 <= c < n]
    if not cuts:
        return np.clip(base, -float(clip), float(clip)).astype(np.float32)
    jump_offsets = tuple(float(x) for x in stats["jump_offsets"])
    tail_offsets = tuple(float(x) for x in stats["tail_offsets"])
    rows: list[np.ndarray] = [np.clip(r, -clip, clip).astype(np.float32) for r in base]
    for row in base[: max(1, min(len(base), 10))]:
        for cut in cuts:
            for off in jump_offsets:
                r = row.copy()
                r[cut:] += float(off)
                rows.append(np.clip(r, -clip, clip).astype(np.float32))
        # Common train-truth pattern: one late roll whose net tail slope differs
        # from the early segment.  Start it at 35% or 50% so the first rows keep
        # the prefix/structural continuation.
        for cut in cuts[:2]:
            for off in tail_offsets:
                r = row.copy()
                r[cut:] += float(off)
                rows.append(np.clip(r, -clip, clip).astype(np.float32))
        if len(cuts) >= 2:
            c0, c1 = cuts[0], cuts[-1]
            for off in tail_offsets:
                r = row.copy()
                r[c0:c1] += float(off) * 0.75
                r[c1:] += float(off)
                rows.append(np.clip(r, -clip, clip).astype(np.float32))
    out: list[np.ndarray] = []
    for row in rows:
        if not any(np.allclose(row, old, atol=1e-6, rtol=0.0) for old in out):
            out.append(row)
        if len(out) >= max_rows:
            break
    return np.vstack(out).astype(np.float32)


def _gr_emission_weights(raw_gr: np.ndarray, hs: int, min_weight: float = 0.18) -> np.ndarray:
    """Per-hidden-row GR likelihood confidence from the original missing mask.

    Existing PF interpolates GR before scoring.  That is good for continuity,
    but treating long interpolated gaps as equally reliable can over-select a
    wrong posterior mode.  This returns 1 for observed GR and a smaller weight
    for interpolated hidden rows, decreasing with consecutive missing-run size.
    """
    arr = np.asarray(raw_gr, dtype=np.float64)
    n = max(0, len(arr) - int(hs))
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    hidden_missing = ~np.isfinite(arr[int(hs):])
    weights = np.ones(n, dtype=np.float32)
    i = 0
    while i < n:
        if not hidden_missing[i]:
            i += 1
            continue
        j = i
        while j < n and hidden_missing[j]:
            j += 1
        run = j - i
        # A 1-2 row gap is usually harmless interpolation; long gaps are weak
        # evidence.  The floor keeps GR from disappearing entirely.
        w = max(float(min_weight), float(np.exp(-run / 6.0)))
        weights[i:j] = w
        i = j
    return weights


def _smooth_series(values: np.ndarray, window: int = 9) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return arr
    return (
        pd.Series(arr)
        .rolling(window, center=True, min_periods=1)
        .mean()
        .to_numpy(np.float64)
    )


def _safe_gradient(values: np.ndarray, x: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if len(values) <= 1:
        return np.zeros_like(values, dtype=np.float64)
    # np.gradient is sensitive to duplicate coordinates.  MD/TVT are monotone in
    # normal wells, but this keeps odd rows from turning into inf evidence.
    x2 = x.copy()
    for i in range(1, len(x2)):
        if not np.isfinite(x2[i]) or x2[i] <= x2[i - 1]:
            x2[i] = x2[i - 1] + 1e-3
    return np.gradient(values, x2)


def _grid_observation_features(grid: np.ndarray, grid_gr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return dGR/dTVT and a local-information confidence on the typewell grid."""
    smooth = _smooth_series(grid_gr, window=9)
    grad = _safe_gradient(smooth, grid)
    abs_grad = np.abs(grad[np.isfinite(grad)])
    if len(abs_grad) == 0:
        conf = np.ones_like(grid, dtype=np.float32)
    else:
        scale = float(np.nanquantile(abs_grad, 0.75))
        if not np.isfinite(scale) or scale < 1e-6:
            scale = float(np.nanmedian(abs_grad) + 1e-6)
        raw = np.abs(grad) / max(scale, 1e-6)
        # Flat/repetitive GR intervals are weak observations for level.  Keep a
        # floor so the PF still sees GR everywhere, but avoid letting low-texture
        # zones dominate posterior mode selection.
        conf = np.clip(0.30 + 0.55 * raw, 0.30, 1.15).astype(np.float32)
    return grad.astype(np.float32), conf


def _hidden_observation_features(md: np.ndarray, gr: np.ndarray) -> np.ndarray:
    smooth = _smooth_series(gr, window=9)
    return _safe_gradient(smooth, md).astype(np.float32)


def _rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return arr.astype(np.float32)
    return (
        pd.Series(arr)
        .rolling(window, center=True, min_periods=1)
        .std()
        .fillna(0.0)
        .to_numpy(np.float32)
    )


def _hidden_segment_reliability(md: np.ndarray, gr: np.ndarray, hs: int, floor: float, strength: float) -> np.ndarray:
    """Unsupervised hidden-row observability for GR level evidence.

    High-contrast, locally distinctive GR intervals get more likelihood weight;
    flat or repetitive motifs get less.  The output is normalized per well so
    the mean hidden GR strength stays near 1.0.  This makes the variant a
    segment-wise information redistribution rather than another global
    observation-temperature sweep.
    """
    md = np.asarray(md, dtype=np.float64)
    gr = np.asarray(gr, dtype=np.float64)
    h = np.asarray(gr[int(hs):], dtype=np.float64)
    n = len(h)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    grad = np.abs(_hidden_observation_features(md, gr)[int(hs):]).astype(np.float64)
    tex7 = _rolling_std(h, 7).astype(np.float64)
    tex21 = _rolling_std(h, 21).astype(np.float64)
    contrast = 0.55 * tex7 + 0.25 * tex21 + 0.20 * grad
    finite = contrast[np.isfinite(contrast)]
    if len(finite) == 0 or float(np.nanmax(finite) - np.nanmin(finite)) < 1e-9:
        return np.ones(n, dtype=np.float32)
    lo = float(np.nanquantile(finite, 0.20))
    hi = float(np.nanquantile(finite, 0.85))
    if not np.isfinite(hi - lo) or hi <= lo:
        hi = float(np.nanmax(finite))
        lo = float(np.nanmin(finite))
    c = np.clip((contrast - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

    # Cheap alias proxy: a tiny short-window std relative to the surrounding
    # long-window texture is usually a flat/repeated motif, i.e. weak absolute
    # level evidence.  This linear-time proxy replaced an explicit local NCC
    # motif search, which was too slow for full 773-well PF packing.
    long_tex = _rolling_std(h, 61).astype(np.float64)
    novelty = tex7 / (long_tex + 1e-6)
    distinct = np.clip(0.45 + 0.55 * novelty, 0.35, 1.15)
    raw = float(floor) + float(strength) * c * distinct
    raw = np.clip(raw, float(floor), max(1.0, float(floor) + float(strength)))
    m = float(np.nanmean(raw))
    if np.isfinite(m) and m > 1e-6:
        raw = raw / m
    return np.clip(raw, float(floor), 1.75).astype(np.float32)


def _prefix_grad_sigma(
    md: np.ndarray,
    tvt_input: np.ndarray,
    gr: np.ndarray,
    hs: int,
    grid: np.ndarray,
    grid_grad: np.ndarray,
) -> float:
    if hs < 8:
        return 2.0
    md_k = np.asarray(md[:hs], dtype=np.float64)
    tvt_k = np.asarray(tvt_input[:hs], dtype=np.float64)
    gr_k = np.asarray(gr[:hs], dtype=np.float64)
    ok = np.isfinite(md_k) & np.isfinite(tvt_k) & np.isfinite(gr_k)
    if ok.sum() < 8:
        return 2.0
    obs_grad = _hidden_observation_features(md_k[ok], gr_k[ok])
    tvt_rate = _safe_gradient(tvt_k[ok], md_k[ok])
    expected = np.interp(tvt_k[ok], grid, grid_grad) * tvt_rate
    resid = obs_grad - expected
    resid = resid[np.isfinite(resid)]
    if len(resid) < 8:
        return 2.0
    med = float(np.nanmedian(resid))
    mad = float(np.nanmedian(np.abs(resid - med)))
    sigma = 1.4826 * mad
    if not np.isfinite(sigma) or sigma <= 1e-6:
        sigma = float(np.nanstd(resid))
    return float(np.clip(sigma, 0.75, 5.0))


def _prefix_gr_calibration(prefix_gr: np.ndarray, prefix_tvt: np.ndarray, tw_tvt: np.ndarray, tw_gr: np.ndarray) -> dict[str, float]:
    """Estimate per-well GR emission calibration from visible prefix only."""
    obs = np.asarray(prefix_gr, dtype=np.float64)
    tvt = np.asarray(prefix_tvt, dtype=np.float64)
    ok = np.isfinite(obs) & np.isfinite(tvt)
    if ok.sum() < 20:
        return {"bias": 0.0, "sigma": 30.0, "nu": 3.0, "power": 0.65, "tail_ratio": 1.0}
    exp = np.interp(tvt[ok], tw_tvt, tw_gr)
    resid = obs[ok] - exp
    resid = resid[np.isfinite(resid)]
    if len(resid) < 20:
        return {"bias": 0.0, "sigma": 30.0, "nu": 3.0, "power": 0.65, "tail_ratio": 1.0}
    med = float(np.nanmedian(resid))
    centered = resid - med
    mad = float(np.nanmedian(np.abs(centered)))
    robust_sigma = 1.4826 * mad if mad > 1e-8 else float(np.nanstd(centered) + 1e-6)
    sigma = float(np.clip(robust_sigma, 8.0, 80.0))
    q95 = float(np.nanquantile(np.abs(centered), 0.95)) if len(centered) else 3.0 * sigma
    tail_ratio = q95 / max(sigma, 1e-6)
    # Heuristic mapping: heavier prefix tails get smaller nu and softer
    # likelihood.  This is fixed before looking at hidden truth.
    nu = float(np.clip(10.0 / max(tail_ratio - 0.5, 1.0), 2.0, 8.0))
    power = float(np.clip(0.88 - 0.08 * max(tail_ratio - 2.5, 0.0), 0.45, 0.85))
    return {"bias": med, "sigma": sigma, "nu": nu, "power": power, "tail_ratio": float(tail_ratio)}


def _struct_surface_path(w, form: str = "ANCC") -> tuple[np.ndarray, float]:
    hs = int(w.ps_idx)
    n = int(w.n_hidden)
    if n <= 0:
        return np.zeros(0, dtype=np.float32), np.nan
    n_q = min(256, max(16, n))
    hidden_idx = np.linspace(hs, len(w.md) - 1, n_q).astype(int)
    idx = np.unique(np.concatenate([[hs - 1], hidden_idx]))
    xy = np.column_stack([w.x[idx], w.y[idx]]).astype(np.float64)
    s_q = _interp_finite(_struct_local_plane_s(xy, w.well_id, form=form))
    md_q = w.md[idx].astype(np.float64)
    order = np.argsort(md_q)
    md_q = md_q[order]
    s_q = s_q[order]
    md_h = w.md[hs:].astype(np.float64)
    s_h = np.interp(md_h, md_q, s_q).astype(np.float32)
    last_s = float(np.interp(float(w.md[hs - 1]), md_q, s_q))
    return s_h, last_s


def _struct_anchor_path(w, last_f: float) -> np.ndarray:
    s_h, last_s = _struct_surface_path(w)
    return _anchor_path_from_surface(s_h, last_s=last_s, last_f=last_f)


def _offset_rgt_packs(store: WellStore):
    global _OFFSET_RGT_PACKS
    if _OFFSET_RGT_PACKS is None:
        _OFFSET_RGT_PACKS = {wid: _offset_pack(store.wells[wid]) for wid in store.ids()}
    return _OFFSET_RGT_PACKS


def _offset_rgt_anchor_path(w, store: WellStore, spec: dict) -> np.ndarray | None:
    qgr, qxy, qazi, qlk = _query_pack(w)
    packs = _offset_rgt_packs(store)
    candidates = [p for cid, p in packs.items() if cid != str(w.well_id)]
    n_candidates = int(spec.get("offset_rgt_candidates", 24))
    candidates = sorted(candidates, key=lambda c: _offset_candidate_score(qxy, qazi, c))[:n_candidates]
    pred = predict_offset_level_for_query(
        query_gr=qgr,
        query_xy=qxy,
        query_azimuth_deg=qazi,
        query_last_known_tvt=qlk,
        candidates=candidates,
        top_k=int(spec.get("offset_rgt_top_k", 4)),
        max_stride=int(spec.get("offset_rgt_max_stride", 6)),
    )
    if pred is None or not np.isfinite(pred.pred_level_drift):
        return None
    return offset_f_anchor_path(last_tvt=float(w.last_known), z_hidden=w.z[int(w.ps_idx):], pred_level_drift=float(pred.pred_level_drift))


def _offset_rgt_prediction(w, store: WellStore, spec: dict):
    qgr, qxy, qazi, qlk = _query_pack(w)
    packs = _offset_rgt_packs(store)
    candidates = [p for cid, p in packs.items() if cid != str(w.well_id)]
    n_candidates = int(spec.get("offset_rgt_candidates", 24))
    candidates = sorted(candidates, key=lambda c: _offset_candidate_score(qxy, qazi, c))[:n_candidates]
    return predict_offset_level_for_query(
        query_gr=qgr,
        query_xy=qxy,
        query_azimuth_deg=qazi,
        query_last_known_tvt=qlk,
        candidates=candidates,
        top_k=int(spec.get("offset_rgt_top_k", 4)),
        max_stride=int(spec.get("offset_rgt_max_stride", 6)),
    )


def _offset_rgt_rate_rows(w, store: WellStore, spec: dict, clip: float) -> np.ndarray:
    n = int(w.n_hidden)
    if n <= 0:
        return np.zeros((0, 0), dtype=np.float32)
    pred = _offset_rgt_prediction(w, store, spec)
    if pred is None or not np.isfinite(pred.pred_level_drift):
        return np.zeros((0, n), dtype=np.float32)
    hs = int(w.ps_idx)
    base_rate = offset_f_rate_from_mean_drift(
        last_md=float(w.md[hs - 1]),
        last_z=float(w.z[hs - 1]),
        md_hidden=w.md[hs:],
        z_hidden=w.z[hs:],
        pred_level_drift=float(pred.pred_level_drift),
        clip=float(clip),
    )
    rows = []
    for off in tuple(float(x) for x in spec.get("offset_rgt_rate_offsets", (0.0,))):
        rows.append(np.full(n, float(np.clip(base_rate + off, -clip, clip)), dtype=np.float32))
    return np.vstack(rows).astype(np.float32) if rows else np.zeros((0, n), dtype=np.float32)


def _rate_schedule_bank(w, mode: str, base_rates: np.ndarray, offsets: tuple[float, ...], clip: float, store: WellStore | None = None, spec: dict | None = None) -> np.ndarray:
    n = int(w.n_hidden)
    if n <= 0:
        return np.zeros((0, 0), dtype=np.float32)
    rows: list[np.ndarray] = []
    if mode == "struct_hybrid":
        for r in list(base_rates):
            rows.append(np.full(n, float(np.clip(r, -clip, clip)), dtype=np.float32))
        struct = _struct_path_rate(w, clip)
        if len(struct) == n:
            for o in offsets:
                rows.append(np.clip(struct + float(o), -clip, clip).astype(np.float32))
    elif mode == "struct6_hybrid":
        for r in list(base_rates):
            rows.append(np.full(n, float(np.clip(r, -clip, clip)), dtype=np.float32))
        stack = _struct6_path_rate_stack(w, clip)
        for struct in stack:
            rows.append(struct)
    elif mode == "struct6_median":
        for r in list(base_rates):
            rows.append(np.full(n, float(np.clip(r, -clip, clip)), dtype=np.float32))
        stack = _struct6_path_rate_stack(w, clip)
        consensus = _struct6_consensus_rows(stack, clip)
        if len(consensus):
            rows.append(consensus[0])
    elif mode == "struct6_consensus":
        for r in list(base_rates):
            rows.append(np.full(n, float(np.clip(r, -clip, clip)), dtype=np.float32))
        stack = _struct6_path_rate_stack(w, clip)
        for struct in _struct6_consensus_rows(stack, clip):
            rows.append(struct)
    elif mode == "struct6_uncertain":
        for r in list(base_rates):
            rows.append(np.full(n, float(np.clip(r, -clip, clip)), dtype=np.float32))
        stack = _struct6_path_rate_stack(w, clip)
        for struct in _struct6_uncertainty_shrunk_rows(stack, base_rates, clip):
            rows.append(struct)
    elif mode == "struct6_segment_jump":
        central: list[np.ndarray] = []
        for r in list(base_rates)[:3]:
            central.append(np.full(n, float(np.clip(r, -clip, clip)), dtype=np.float32))
        stack = _struct6_path_rate_stack(w, clip)
        consensus = _struct6_consensus_rows(stack, clip)
        for struct in consensus[:4]:
            central.append(struct)
        if not central and len(stack):
            central.extend([row.astype(np.float32) for row in stack[:3]])
        base = np.vstack(central) if central else np.zeros((1, n), dtype=np.float32)
        for struct in _segment_jump_rows(base, clip, max_rows=40):
            rows.append(struct)
    elif mode == "empirical_jump":
        central = []
        for r in list(base_rates)[:4]:
            central.append(np.full(n, float(np.clip(r, -clip, clip)), dtype=np.float32))
        struct = _struct_path_rate(w, clip)
        if len(struct) == n:
            for o in offsets:
                central.append(np.clip(struct + float(o), -clip, clip).astype(np.float32))
        base = np.vstack(central) if central else np.zeros((1, n), dtype=np.float32)
        for row in _empirical_jump_rows(base, clip, max_rows=64):
            rows.append(row)
    elif mode == "offset_rgt_mean":
        for r in list(base_rates):
            rows.append(np.full(n, float(np.clip(r, -clip, clip)), dtype=np.float32))
        struct = _struct_path_rate(w, clip)
        if len(struct) == n:
            for o in offsets:
                rows.append(np.clip(struct + float(o), -clip, clip).astype(np.float32))
        if store is not None and spec is not None:
            for row in _offset_rgt_rate_rows(w, store, spec, clip):
                rows.append(row.astype(np.float32))
    else:
        raise ValueError(mode)
    if not rows:
        rows.append(np.zeros(n, dtype=np.float32))
    out: list[np.ndarray] = []
    for row in rows:
        if not any(np.allclose(row, old, atol=1e-6, rtol=0.0) for old in out):
            out.append(row)
    return np.vstack(out).astype(np.float32)


def _hidden_z_rates(w) -> list[float]:
    hs = int(w.ps_idx)
    n = int(w.n_hidden)
    md = w.md.astype(float)
    z = w.z.astype(float)
    spans: list[tuple[int, int]] = [(hs, len(md))]
    for frac0, frac1 in [(0.0, 0.25), (0.0, 0.5), (0.25, 0.75), (0.5, 1.0), (0.75, 1.0)]:
        a = hs + int(frac0 * n)
        b = hs + max(int(frac1 * n), int(frac0 * n) + 5)
        b = min(len(md), b)
        if b - a >= 5:
            spans.append((a, b))
    for rows in [30, 60, 120, 300]:
        b = min(len(md), hs + rows)
        if b - hs >= 5:
            spans.append((hs, b))

    rates: list[float] = []
    for a, b in spans:
        r = _robust_slope(z[a:b], md[a:b])
        if r is not None:
            rates.append(r)
    out: list[float] = []
    for r in rates:
        if not any(abs(r - q) < 1e-6 for q in out):
            out.append(r)
    return out


def _rate_bank(w, mode: str, offsets: tuple[float, ...], clip: float = 0.05) -> np.ndarray:
    hs = int(w.ps_idx)
    windows = [30, 60, 120, 300, 800, hs]
    rates = []
    for win in windows:
        start = max(0, hs - int(win))
        r = _robust_rate(w.tvt_input[start:hs], w.z[start:hs], w.md[start:hs])
        if r is not None:
            rates.append(r)
    if not rates:
        rates = [0.0]
    raw = rates[0]
    z_rates = _hidden_z_rates(w)
    if mode.startswith("struct6"):
        struct_rates = _struct6_rates(w)
    elif mode.startswith("struct"):
        struct_rates = _struct_rates(w)
    else:
        struct_rates = []
    if mode == "raw":
        bank = [raw]
    elif mode == "multi":
        bank = rates
    elif mode == "offset":
        bank = [raw + o for o in offsets]
    elif mode == "multi_offset":
        bank = []
        for r in rates[:4]:
            bank.extend([r + o for o in offsets])
    elif mode == "multi_offset_all":
        bank = []
        for r in rates:
            bank.extend([r + o for o in offsets])
    elif mode == "geom_hybrid":
        bank = []
        for r in list(rates[:2]) + list(z_rates[:3]):
            bank.extend([r + o for o in offsets])
    elif mode == "geom_dense":
        bank = []
        for r in list(rates[:2]) + list(z_rates[:4]):
            bank.extend([r + o for o in offsets])
    elif mode == "zonly":
        bank = []
        for r in z_rates[:5]:
            bank.extend([r + o for o in offsets])
    elif mode == "struct":
        bank = []
        for r in struct_rates[:5]:
            bank.extend([r + o for o in offsets])
    elif mode == "struct_hybrid":
        bank = []
        for r in list(rates[:2]) + list(struct_rates[:4]):
            bank.extend([r + o for o in offsets])
    elif mode == "struct6_hybrid":
        bank = []
        for r in list(rates[:2]) + list(struct_rates[:8]):
            bank.extend([r + o for o in offsets])
    elif mode == "struct_multi_offset":
        bank = []
        for r in list(rates[:3]) + list(z_rates[:2]) + list(struct_rates[:4]):
            bank.extend([r + o for o in offsets])
    else:
        raise ValueError(mode)
    # Keep physically plausible slopes.  Large values integrate into hundreds
    # of feet and usually mean the prefix is still landing, not a stable hidden
    # formation-rate prior.
    clip = float(clip)
    bank = [float(np.clip(r, -clip, clip)) for r in bank if np.isfinite(r)]
    if not bank:
        bank = [float(np.clip(raw, -clip, clip))]
    # Deduplicate while preserving order.
    out = []
    for r in bank:
        if not any(abs(r - q) < 1e-6 for q in out):
            out.append(r)
    return np.asarray(out, dtype=np.float32)


def pack_well(w, store: WellStore, variant: str) -> dict | None:
    hs = int(w.ps_idx)
    n = int(w.n_hidden)
    if n <= 0:
        return None
    tw = store.load_typewell(w.well_id)
    if tw is None or len(tw) < 3 or not np.isfinite(tw["GR"]).any():
        return None
    tw = tw.sort_values("TVT")
    tw_tvt = tw["TVT"].to_numpy(float)
    tw_gr = tw["GR"].fillna(tw["GR"].mean()).to_numpy(float)
    md = w.md.astype(float)
    z = w.z.astype(float)
    gr = (
        pd.Series(w.gr.astype(float))
        .interpolate(limit_direction="both")
        .fillna(float(np.nanmean(tw_gr)))
        .to_numpy(float)
    )
    ti = w.tvt_input.astype(float)
    last_tvt = float(ti[hs - 1])
    last_z = float(z[hs - 1])
    last_md = float(md[hs - 1])

    spec = VARIANTS[variant]
    tw_at_k = np.interp(ti[:hs], tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(np.nan_to_num(w.gr[:hs].astype(float)) - tw_at_k), 10.0, 60.0))
    gr_cal = _prefix_gr_calibration(w.gr[:hs].astype(float), ti[:hs], tw_tvt, tw_gr)
    gr_bias = float(gr_cal["bias"]) if bool(spec.get("prefix_bias", False)) else 0.0
    if str(spec.get("prefix_scale", "")) == "robust":
        gs = float(gr_cal["sigma"])
    gr_shift_rows = int(spec.get("gr_shift_rows", 0))
    if gr_shift_rows:
        gr = _shift_hidden_gr(gr, hs, gr_shift_rows)
    rates = _rate_bank(w, spec["rates"], tuple(spec["offsets"]), float(spec.get("clip", 0.05)))
    rate_schedule = None
    if "schedule" in spec:
        rate_schedule = _rate_schedule_bank(
            w,
            str(spec["schedule"]),
            rates,
            tuple(spec["offsets"]),
            float(spec.get("clip", 0.05)),
            store=store,
            spec=spec,
        )
        if len(rate_schedule):
            rates = rate_schedule.mean(axis=1).astype(np.float32)
    anchor_path = None
    anchor_weight = 0.0
    anchor_tau_md = 0.0
    anchor_profile = None
    anchor_kind = spec.get("anchor")
    if anchor_kind == "struct":
        anchor_path = _struct_anchor_path(w, last_f=last_tvt + last_z)
        anchor_weight = float(spec.get("anchor_weight", 0.0))
        anchor_tau_md = float(spec.get("anchor_tau_md", 0.0))
        fade_frac = float(spec.get("anchor_fade_frac", 0.0))
        if fade_frac > 0.0:
            anchor_profile = _anchor_fade_profile(n, fade_frac)
    elif anchor_kind == "beam":
        hw = pd.DataFrame({"MD": md, "Z": z, "GR": gr, "TVT_input": ti})
        tvt_beam = PF.run_beam_ensemble(hw, tw_tvt, tw_gr)
        anchor_path = (np.asarray(tvt_beam, dtype=np.float64)[hs:] + z[hs:]).astype(np.float32)
        anchor_weight = float(spec.get("anchor_weight", 0.0))
        anchor_tau_md = float(spec.get("anchor_tau_md", 0.0))
        fade_frac = float(spec.get("anchor_fade_frac", 0.0))
        if fade_frac > 0.0:
            anchor_profile = _anchor_fade_profile(n, fade_frac)
    elif anchor_kind == "offset_rgt":
        anchor_path = _offset_rgt_anchor_path(w, store, spec)
        if anchor_path is not None:
            anchor_weight = float(spec.get("anchor_weight", 0.0))
            anchor_tau_md = float(spec.get("anchor_tau_md", 0.0))
            fade_frac = float(spec.get("anchor_fade_frac", 0.0))
            if fade_frac > 0.0:
                anchor_profile = _anchor_fade_profile(n, fade_frac)
    z_h = z[hs:]
    md_h = md[hs:]
    gr_h = gr[hs:]
    gr_grad_all = _hidden_observation_features(md, gr)
    gr_grad_h = gr_grad_all[hs:]
    gr_weight_h = (
        _gr_emission_weights(w.gr.astype(float), hs)
        if bool(spec.get("gr_missing_aware", False))
        else np.ones(n, dtype=np.float32)
    )
    dm_h = np.empty(n, dtype=float)
    dm_h[0] = md_h[0] - last_md
    if n > 1:
        dm_h[1:] = np.diff(md_h)
    dm_h = np.maximum(dm_h, 1.0)
    prev_z = np.empty(n, dtype=float)
    prev_z[0] = last_z
    if n > 1:
        prev_z[1:] = z_h[:-1]
    z_rate_h = ((z_h - prev_z) / dm_h).astype(np.float32)
    rate_noise_mult_h = np.ones(n, dtype=np.float32)
    if "early_rate_noise_scale" in spec:
        rate_noise_mult_h *= _early_fraction_profile(
            n,
            frac=float(spec.get("early_rate_frac", 0.0)),
            scale=float(spec.get("early_rate_noise_scale", 1.0)),
        )
    if bool(spec.get("control_rate_noise", False)):
        rate_noise_mult_h *= _control_rate_noise_multiplier(
            z_rate_h,
            floor=float(spec.get("control_noise_floor", 0.70)),
            ceiling=float(spec.get("control_noise_ceiling", 1.20)),
            strength=float(spec.get("control_noise_strength", 0.75)),
        )

    gmin = float(tw_tvt[0] - 100.0)
    gmax = float(tw_tvt[-1] + 100.0)
    grid = np.arange(gmin, gmax + GRID_STEP, GRID_STEP)
    grid_gr = np.interp(grid, tw_tvt, tw_gr)
    grid_grad, grid_conf = _grid_observation_features(grid, grid_gr)
    segrel_h = np.ones(n, dtype=np.float32)
    if bool(spec.get("segrel", False)):
        segrel_h = _hidden_segment_reliability(
            md,
            gr,
            hs,
            floor=float(spec.get("segrel_floor", 0.30)),
            strength=float(spec.get("segrel_strength", 0.55)),
        )
        gr_weight_h = (gr_weight_h.astype(np.float32) * segrel_h).astype(np.float32)
    grad_sigma = _prefix_grad_sigma(md, ti, gr, hs, grid, grid_grad)
    obs_model = str(spec.get("obs_model", "gauss"))
    window_offsets = tuple(int(x) for x in spec.get("window_offsets", ()))
    return {
        "wid": w.well_id,
        "n": n,
        "last_tvt": last_tvt,
        "last_Z": last_z,
        "gs": gs,
        "gr_bias": gr_bias,
        "prefix_tail_ratio": float(gr_cal["tail_ratio"]),
        "rates": rates,
        "rate_schedule": rate_schedule,
        "rate_mom": _variant_rate_momentum(spec),
        "rate_noise_scale": _variant_noise_scale(spec, "rate_noise_scale"),
        "pos_noise_scale": _variant_noise_scale(spec, "pos_noise_scale"),
        "resample_rate_noise_scale": _variant_noise_scale(spec, "resample_rate_noise_scale"),
        "resample_pos_noise_scale": _variant_noise_scale(spec, "resample_pos_noise_scale"),
        "init_rate_noise_scale": _variant_init_noise_scale(spec, "init_rate_noise_scale"),
        "init_pos_noise_scale": _variant_init_noise_scale(spec, "init_pos_noise_scale"),
        "anchor_path": anchor_path,
        "anchor_weight": anchor_weight,
        "anchor_tau_md": anchor_tau_md,
        "anchor_profile": anchor_profile,
        "mean_revert": bool(spec["mean_revert"]),
        "obs_model": obs_model,
        "obs_student": obs_model in {"student", "student_grad"},
        "obs_unique": obs_model in {"unique"},
        "obs_grad": obs_model in {"grad", "student_grad"},
        "obs_nu": float(gr_cal["nu"]) if bool(spec.get("prefix_adapt_nu", False)) else float(spec.get("obs_nu", 3.0)),
        "grad_weight": float(spec.get("grad_weight", 0.0)),
        "obs_power": (
            (1.0 - float(spec.get("prefix_power_shrink", 1.0))) * float(spec.get("obs_power", 1.0))
            + float(spec.get("prefix_power_shrink", 1.0)) * float(gr_cal["power"])
            if bool(spec.get("prefix_adapt_power", False))
            else float(spec.get("obs_power", 1.0))
        ),
        "resamp_frac": float(spec.get("resamp_frac", RESAMP)),
        "obs_window": bool(spec.get("obs_window", False)),
        "window_offsets": window_offsets,
        "window_weight": float(spec.get("window_weight", 0.0)),
        "segrel": bool(spec.get("segrel", False)),
        "segrel_type_weight": float(spec.get("segrel_type_weight", 0.0)),
        "z_h": z_h,
        "md_h": md_h,
        "gr_h": gr_h,
        "gr_grad_h": gr_grad_h,
        "gr_weight_h": gr_weight_h,
        "segrel_h": segrel_h,
        "z_rate_h": z_rate_h,
        "rate_noise_mult_h": rate_noise_mult_h,
        "grad_sigma": grad_sigma,
        "dm_h": dm_h,
        "gmin": gmin,
        "gmax": gmax,
        "grid_gr": grid_gr,
        "grid_grad": grid_grad,
        "grid_conf": grid_conf,
        "ti_full": ti.copy(),
        "hs": hs,
    }


@torch.no_grad()
def run_chunk(packs: list[dict], n_seeds: int, n_particles: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    W = len(packs)
    S = int(n_seeds)
    N = int(n_particles)
    Lmax = max(p["n"] for p in packs)
    Gmax = max(len(p["grid_gr"]) for p in packs)
    Rmax = max(len(p["rates"]) for p in packs)
    RSmax = max((p["rate_schedule"].shape[0] if p.get("rate_schedule") is not None else len(p["rates"])) for p in packs)

    z_h = torch.zeros(W, Lmax, device=DEV)
    md_h = torch.zeros(W, Lmax, device=DEV)
    gr_h = torch.zeros(W, Lmax, device=DEV)
    gr_grad_h = torch.zeros(W, Lmax, device=DEV)
    gr_w_h = torch.ones(W, Lmax, device=DEV)
    z_rate_h = torch.zeros(W, Lmax, device=DEV)
    rate_noise_mult_h = torch.ones(W, Lmax, device=DEV)
    dm_h = torch.ones(W, Lmax, device=DEV)
    valid = torch.zeros(W, Lmax, device=DEV)
    grid = torch.zeros(W, Gmax, device=DEV)
    grid_grad = torch.zeros(W, Gmax, device=DEV)
    grid_conf = torch.ones(W, Gmax, device=DEV)
    rates = torch.zeros(W, Rmax, device=DEV)
    rate_schedule = torch.zeros(W, RSmax, Lmax, device=DEV)
    has_schedule = torch.zeros(W, device=DEV, dtype=torch.bool)
    schedule_count = torch.ones(W, device=DEV, dtype=torch.long)
    rate_count = torch.ones(W, device=DEV, dtype=torch.long)
    gmin = torch.zeros(W, device=DEV)
    gmax = torch.zeros(W, device=DEV)
    last_tvt = torch.zeros(W, device=DEV)
    last_z = torch.zeros(W, device=DEV)
    gs = torch.zeros(W, device=DEV)
    gr_bias = torch.zeros(W, device=DEV)
    grad_sigma = torch.full((W,), 2.0, device=DEV)
    obs_student = torch.zeros(W, device=DEV, dtype=torch.bool)
    obs_unique = torch.zeros(W, device=DEV, dtype=torch.bool)
    obs_grad = torch.zeros(W, device=DEV, dtype=torch.bool)
    obs_nu = torch.full((W,), 3.0, device=DEV)
    grad_weight = torch.zeros(W, device=DEV)
    obs_power = torch.ones(W, device=DEV)
    resamp_frac = torch.full((W,), RESAMP, device=DEV)
    obs_window = torch.zeros(W, device=DEV, dtype=torch.bool)
    window_weight = torch.zeros(W, device=DEV)
    segrel = torch.zeros(W, device=DEV, dtype=torch.bool)
    segrel_type_weight = torch.zeros(W, device=DEV)
    process_t = torch.zeros(W, device=DEV, dtype=torch.bool)
    process_mix = torch.zeros(W, device=DEV, dtype=torch.bool)
    process_df = torch.full((W,), 3.0, device=DEV)
    process_scale = torch.ones(W, device=DEV)
    process_jump_prob = torch.zeros(W, device=DEV)
    process_jump_scale = torch.ones(W, device=DEV)
    mean_revert = torch.zeros(W, device=DEV, dtype=torch.bool)
    rate_mom = torch.full((W,), MOM, device=DEV)
    rate_noise_scale = torch.ones(W, device=DEV)
    pos_noise_scale = torch.ones(W, device=DEV)
    resample_rate_noise_scale = torch.ones(W, device=DEV)
    resample_pos_noise_scale = torch.ones(W, device=DEV)
    init_rate_noise_scale = torch.ones(W, device=DEV)
    init_pos_noise_scale = torch.ones(W, device=DEV)
    anchor_path = torch.zeros(W, Lmax, device=DEV)
    anchor_weight = torch.zeros(W, device=DEV)
    anchor_tau_md = torch.zeros(W, device=DEV)
    anchor_profile = torch.ones(W, Lmax, device=DEV)
    has_anchor = torch.zeros(W, device=DEV, dtype=torch.bool)

    for i, p in enumerate(packs):
        n = p["n"]
        g = len(p["grid_gr"])
        r = len(p["rates"])
        sched = p.get("rate_schedule")
        z_h[i, :n] = torch.tensor(p["z_h"], device=DEV)
        md_h[i, :n] = torch.tensor(p["md_h"], device=DEV)
        gr_h[i, :n] = torch.tensor(p["gr_h"], device=DEV)
        gr_grad_h[i, :n] = torch.tensor(p.get("gr_grad_h", np.zeros(n, dtype=np.float32)), device=DEV)
        gr_w_h[i, :n] = torch.tensor(p.get("gr_weight_h", np.ones(n, dtype=np.float32)), device=DEV)
        z_rate_h[i, :n] = torch.tensor(p.get("z_rate_h", np.zeros(n, dtype=np.float32)), device=DEV)
        rate_noise_mult_h[i, :n] = torch.tensor(p.get("rate_noise_mult_h", np.ones(n, dtype=np.float32)), device=DEV)
        dm_h[i, :n] = torch.tensor(p["dm_h"], device=DEV)
        valid[i, :n] = 1.0
        grid[i, :g] = torch.tensor(p["grid_gr"], device=DEV)
        grid[i, g:] = float(p["grid_gr"][-1])
        grid_grad[i, :g] = torch.tensor(p.get("grid_grad", np.zeros(g, dtype=np.float32)), device=DEV)
        grid_grad[i, g:] = float(np.asarray(p.get("grid_grad", np.zeros(g, dtype=np.float32)))[-1])
        grid_conf[i, :g] = torch.tensor(p.get("grid_conf", np.ones(g, dtype=np.float32)), device=DEV)
        grid_conf[i, g:] = float(np.asarray(p.get("grid_conf", np.ones(g, dtype=np.float32)))[-1])
        rates[i, :r] = torch.tensor(p["rates"], device=DEV)
        rates[i, r:] = float(p["rates"][-1])
        rate_count[i] = r
        if sched is not None and len(sched):
            sc = np.asarray(sched, dtype=np.float32)
            nr = sc.shape[0]
            rate_schedule[i, :nr, :n] = torch.tensor(sc[:, :n], device=DEV)
            rate_schedule[i, nr:, :n] = torch.tensor(sc[-1, :n], device=DEV)
            has_schedule[i] = True
            schedule_count[i] = nr
        anc = p.get("anchor_path")
        if anc is not None and len(anc):
            aw = float(p.get("anchor_weight", 0.0))
            tau = float(p.get("anchor_tau_md", 0.0))
            anchor_path[i, :n] = torch.tensor(np.asarray(anc, dtype=np.float32)[:n], device=DEV)
            anchor_weight[i] = aw
            anchor_tau_md[i] = tau
            has_anchor[i] = (aw > 0) or (tau > 0)
        prof = p.get("anchor_profile")
        if prof is not None and len(prof):
            anchor_profile[i, :n] = torch.tensor(np.asarray(prof, dtype=np.float32)[:n], device=DEV)
        gmin[i] = p["gmin"]
        gmax[i] = p["gmax"]
        last_tvt[i] = p["last_tvt"]
        last_z[i] = p["last_Z"]
        gs[i] = p["gs"]
        gr_bias[i] = float(p.get("gr_bias", 0.0))
        grad_sigma[i] = float(p.get("grad_sigma", 2.0))
        obs_student[i] = bool(p.get("obs_student", False))
        obs_unique[i] = bool(p.get("obs_unique", False))
        obs_grad[i] = bool(p.get("obs_grad", False))
        obs_nu[i] = float(p.get("obs_nu", 3.0))
        grad_weight[i] = float(p.get("grad_weight", 0.0))
        obs_power[i] = float(p.get("obs_power", 1.0))
        resamp_frac[i] = float(p.get("resamp_frac", RESAMP))
        obs_window[i] = bool(p.get("obs_window", False))
        window_weight[i] = float(p.get("window_weight", 0.0))
        segrel[i] = bool(p.get("segrel", False))
        segrel_type_weight[i] = float(p.get("segrel_type_weight", 0.0))
        process_t[i] = bool(p.get("process_t", False))
        process_mix[i] = bool(p.get("process_mix", False))
        process_df[i] = float(p.get("process_df", 3.0))
        process_scale[i] = float(p.get("process_scale", 1.0))
        process_jump_prob[i] = float(p.get("process_jump_prob", 0.0))
        process_jump_scale[i] = float(p.get("process_jump_scale", 1.0))
        mean_revert[i] = p["mean_revert"]
        rate_mom[i] = float(p.get("rate_mom", MOM))
        rate_noise_scale[i] = float(p.get("rate_noise_scale", 1.0))
        pos_noise_scale[i] = float(p.get("pos_noise_scale", 1.0))
        resample_rate_noise_scale[i] = float(p.get("resample_rate_noise_scale", 1.0))
        resample_pos_noise_scale[i] = float(p.get("resample_pos_noise_scale", 1.0))
        init_rate_noise_scale[i] = float(p.get("init_rate_noise_scale", 1.0))
        init_pos_noise_scale[i] = float(p.get("init_pos_noise_scale", 1.0))

    Wd = grid.shape[1]
    grid_flat = grid.reshape(-1)
    grid_grad_flat = grid_grad.reshape(-1)
    grid_conf_flat = grid_conf.reshape(-1)
    wbase = (torch.arange(W, device=DEV) * Wd).view(W, 1, 1)

    def interp_fields(tvt_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idxf = (tvt_p - gmin.view(W, 1, 1)) / GRID_STEP
        i0 = idxf.floor().clamp(0, Wd - 2).long()
        frac = (idxf - i0).clamp(0, 1)
        flat0 = (wbase + i0).reshape(-1)
        g0 = grid_flat[flat0].reshape(W, S, N)
        g1 = grid_flat[flat0 + 1].reshape(W, S, N)
        gg0 = grid_grad_flat[flat0].reshape(W, S, N)
        gg1 = grid_grad_flat[flat0 + 1].reshape(W, S, N)
        gc0 = grid_conf_flat[flat0].reshape(W, S, N)
        gc1 = grid_conf_flat[flat0 + 1].reshape(W, S, N)
        return (
            g0 * (1.0 - frac) + g1 * frac,
            gg0 * (1.0 - frac) + gg1 * frac,
            gc0 * (1.0 - frac) + gc1 * frac,
        )

    seed_idx = torch.arange(S, device=DEV).view(1, S)
    mode_idx = torch.remainder(seed_idx, rate_count.view(W, 1)).long()
    rate_mu = torch.gather(rates, 1, mode_idx).view(W, S, 1)
    schedule_mode_idx = torch.remainder(seed_idx, schedule_count.view(W, 1)).long()
    sched_base = rate_schedule.gather(
        1,
        schedule_mode_idx.view(W, S, 1).expand(W, S, Lmax),
    )
    revert_mask = mean_revert.view(W, 1, 1)
    sched_mask = has_schedule.view(W, 1, 1)
    mom_e = rate_mom.view(W, 1, 1).clamp(0.0, 0.9999)
    anchor_mask = has_anchor.view(W, 1, 1)
    anchor_w_const = anchor_weight.view(W, 1, 1).clamp(0.0, 1.0)
    anchor_tau = anchor_tau_md.view(W, 1, 1)
    anchor_profile_e = anchor_profile.view(W, 1, Lmax).clamp(0.0, 1.0)

    init_pos_scale_e = init_pos_noise_scale.view(W, 1, 1).clamp(0.2, 3.0)
    init_rate_scale_e = init_rate_noise_scale.view(W, 1, 1).clamp(0.2, 3.0)
    pos = last_tvt.view(W, 1, 1) + last_z.view(W, 1, 1) + 2.0 * init_pos_scale_e * torch.randn(W, S, N, device=DEV, generator=gen)
    rate = rate_mu + 0.01 * init_rate_scale_e * torch.randn(W, S, N, device=DEV, generator=gen)
    weights = torch.full((W, S, N), 1.0 / N, device=DEV)
    loglik = torch.zeros(W, S, device=DEV)
    res = torch.zeros(W, S, Lmax, device=DEV)
    arange_n = torch.arange(N, device=DEV).float()
    gmin_e = gmin.view(W, 1, 1)
    gmax_e = gmax.view(W, 1, 1)
    gs_e = gs.view(W, 1, 1)
    gr_bias_e = gr_bias.view(W, 1, 1)
    grad_sigma_e = grad_sigma.view(W, 1, 1).clamp_min(0.25)
    obs_student_e = obs_student.view(W, 1, 1)
    obs_unique_e = obs_unique.view(W, 1, 1)
    obs_grad_e = obs_grad.view(W, 1, 1)
    obs_nu_e = obs_nu.view(W, 1, 1).clamp_min(1.5)
    grad_weight_e = grad_weight.view(W, 1, 1).clamp(0.0, 2.0)
    obs_power_e = obs_power.view(W, 1, 1).clamp(0.2, 2.0)
    obs_window_e = obs_window.view(W, 1, 1)
    window_weight_e = window_weight.view(W, 1, 1).clamp(0.0, 1.0)
    segrel_e = segrel.view(W, 1, 1)
    segrel_type_weight_e = segrel_type_weight.view(W, 1, 1).clamp(0.0, 1.0)
    process_t_e = process_t.view(W, 1, 1)
    process_mix_e = process_mix.view(W, 1, 1)
    process_df_e = process_df.view(W, 1, 1).clamp_min(1.5)
    process_scale_e = process_scale.view(W, 1, 1).clamp(0.2, 8.0)
    process_jump_prob_e = process_jump_prob.view(W, 1, 1).clamp(0.0, 0.5)
    process_jump_scale_e = process_jump_scale.view(W, 1, 1).clamp(1.0, 20.0)
    rate_noise_scale_e = rate_noise_scale.view(W, 1, 1).clamp(0.2, 3.0)
    pos_noise_scale_e = pos_noise_scale.view(W, 1, 1).clamp(0.2, 3.0)
    rs_rate_noise_scale_e = resample_rate_noise_scale.view(W, 1, 1).clamp(0.2, 3.0)
    rs_pos_noise_scale_e = resample_pos_noise_scale.view(W, 1, 1).clamp(0.2, 3.0)
    resamp_threshold = (resamp_frac.view(W, 1).clamp(0.05, 0.95) * float(N))
    win_offsets = (-12, -4, 4, 12)

    for t in range(Lmax):
        vt = valid[:, t].view(W, 1, 1)
        z_t = z_h[:, t].view(W, 1, 1)
        md_t = md_h[:, t].view(W, 1, 1)
        gr_t = gr_h[:, t].view(W, 1, 1)
        gr_grad_t = gr_grad_h[:, t].view(W, 1, 1)
        gr_w_t = gr_w_h[:, t].view(W, 1, 1)
        z_rate_t = z_rate_h[:, t].view(W, 1, 1)
        rate_noise_mult_t = rate_noise_mult_h[:, t].view(W, 1, 1).clamp(0.2, 2.0)
        dm_t = dm_h[:, t].view(W, 1, 1)
        rate_mu_t = torch.where(sched_mask, sched_base[:, :, t].view(W, S, 1), rate_mu)
        gaussian_noise = torch.randn(W, S, N, device=DEV, generator=gen)
        if bool(process_t.any()):
            chi = torch.distributions.Chi2(process_df_e.expand(W, S, N)).sample()
            t_noise = gaussian_noise * torch.sqrt(process_df_e / chi.clamp_min(1e-6))
            gaussian_noise = torch.where(process_t_e, t_noise * process_scale_e, gaussian_noise)
        if bool(process_mix.any()):
            jump_mask = torch.rand(W, S, N, device=DEV, generator=gen) < process_jump_prob_e
            jump_noise = torch.randn(W, S, N, device=DEV, generator=gen) * process_jump_scale_e
            gaussian_noise = torch.where(process_mix_e & jump_mask, gaussian_noise + jump_noise, gaussian_noise)
        noise = (VN * rate_noise_scale_e * rate_noise_mult_t) * gaussian_noise
        rate_n_zero = mom_e * rate + noise
        rate_n_revert = mom_e * rate + (1.0 - mom_e) * rate_mu_t + noise
        rate_n = torch.where(revert_mask, rate_n_revert, rate_n_zero)
        pos_n = pos + rate_n * dm_t + (PN * pos_noise_scale_e) * torch.randn(W, S, N, device=DEV, generator=gen)
        anchor_t = anchor_path[:, t].view(W, 1, 1)
        anchor_w_tau = torch.where(anchor_tau > 0, 1.0 - torch.exp(-dm_t / anchor_tau.clamp_min(1.0)), torch.zeros_like(anchor_tau))
        anchor_w = torch.maximum(anchor_w_const, anchor_w_tau).clamp(0.0, 0.25)
        anchor_w = anchor_w * anchor_profile_e[:, :, t].view(W, 1, 1)
        pos_n = torch.where(anchor_mask, (1.0 - anchor_w) * pos_n + anchor_w * anchor_t, pos_n)
        tvt_p = torch.clamp(pos_n - z_t, gmin_e, gmax_e)
        pos_n = tvt_p + z_t
        expected_gr, expected_grad, local_conf = interp_fields(tvt_p)
        d = (gr_t - (expected_gr + gr_bias_e)) / gs_e
        eff_w = gr_w_t
        eff_w = torch.where(obs_unique_e, eff_w * local_conf.clamp(0.25, 1.25), eff_w)
        type_rel = 1.0 + segrel_type_weight_e * (local_conf.clamp(0.25, 1.25) - 1.0)
        eff_w = torch.where(segrel_e, eff_w * type_rel.clamp(0.25, 1.25), eff_w)
        d2 = d * d * eff_w
        lk_gauss = torch.exp(-0.5 * torch.clamp(d2, max=80.0))
        lk_student = torch.pow(1.0 + torch.clamp(d2, max=80.0) / obs_nu_e, -0.5 * (obs_nu_e + 1.0))
        lk = torch.where(obs_student_e, lk_student, lk_gauss).clamp_min(1e-30)
        expected_gr_dmd = expected_grad * (rate_n - z_rate_t)
        gd = (gr_grad_t - expected_gr_dmd) / grad_sigma_e
        lk_grad = torch.exp(-0.5 * grad_weight_e * torch.clamp(gd * gd, max=50.0)).clamp_min(1e-30)
        lk = torch.where(obs_grad_e, lk * lk_grad, lk).clamp_min(1e-30)
        if bool(obs_window.any()):
            win_pen = torch.zeros_like(lk)
            win_count = torch.zeros_like(lk)
            for off in win_offsets:
                j = t + off
                if j < 0 or j >= Lmax:
                    continue
                vj = valid[:, j].view(W, 1, 1)
                dm_j = md_h[:, j].view(W, 1, 1) - md_t
                z_j = z_h[:, j].view(W, 1, 1)
                gr_j = gr_h[:, j].view(W, 1, 1)
                gr_w_j = gr_w_h[:, j].view(W, 1, 1)
                # Approximate the neighboring particle state by carrying the
                # current F-rate over the local MD offset.  This stays inside
                # the PF source model and gives the emission a short trajectory
                # texture instead of a single GR point.
                tvt_j = torch.clamp(pos_n + rate_n * dm_j - z_j, gmin_e, gmax_e)
                exp_j, _, _ = interp_fields(tvt_j)
                dj = (gr_j - (exp_j + gr_bias_e)) / gs_e
                win_pen = win_pen + vj * gr_w_j * torch.clamp(dj * dj, max=80.0)
                win_count = win_count + vj
            lk_window = torch.exp(-0.5 * window_weight_e * win_pen / win_count.clamp_min(1.0)).clamp_min(1e-30)
            lk = torch.where(obs_window_e, lk * lk_window, lk).clamp_min(1e-30)
        lk = torch.pow(lk, obs_power_e).clamp_min(1e-30)
        avg_lk = (weights * lk).sum(-1)
        loglik = loglik + torch.where(valid[:, t].bool().view(W, 1), torch.log(avg_lk.clamp_min(1e-30)), torch.zeros_like(avg_lk))
        weights_n = weights * lk
        ws = weights_n.sum(-1, keepdim=True)
        weights_n = torch.where(ws > 0, weights_n / ws, torch.full_like(weights_n, 1.0 / N))
        n_eff = 1.0 / (weights_n * weights_n).sum(-1)
        do_rs = n_eff < resamp_threshold
        cum = torch.cumsum(weights_n, dim=-1)
        u0 = torch.rand(W, S, 1, device=DEV, generator=gen) / N
        positions = u0 + arange_n.view(1, 1, N) / N
        idx = torch.searchsorted(cum, positions).clamp(0, N - 1)
        pos_rs = torch.gather(pos_n, -1, idx) + (RP * rs_pos_noise_scale_e) * torch.randn(W, S, N, device=DEV, generator=gen)
        rate_rs = torch.gather(rate_n, -1, idx) + (RR * rs_rate_noise_scale_e * rate_noise_mult_t) * torch.randn(W, S, N, device=DEV, generator=gen)
        weights_rs = torch.full_like(weights_n, 1.0 / N)
        rs = (do_rs & valid[:, t].bool().view(W, 1)).view(W, S, 1)
        pos_f = torch.where(rs, pos_rs, pos_n)
        rate_f = torch.where(rs, rate_rs, rate_n)
        weights_f = torch.where(rs, weights_rs, weights_n)
        res[:, :, t] = (weights_f * (pos_f - z_t)).sum(-1)
        pos = torch.where(vt.bool(), pos_f, pos)
        rate = torch.where(vt.bool(), rate_f, rate)
        weights = torch.where(vt.bool(), weights_f, weights)

    return res, loglik


def pf_by_scale_for_wells(packs: list[dict], n_seeds: int, n_particles: int, chunk: int) -> list[dict[str, np.ndarray]]:
    gen = torch.Generator(device=DEV)
    gen.manual_seed(SEED)
    order = sorted(range(len(packs)), key=lambda i: packs[i]["n"])
    out: list[dict[str, np.ndarray] | None] = [None] * len(packs)
    for st in range(0, len(order), chunk):
        ids = order[st: st + chunk]
        sub = [packs[i] for i in ids]
        res, loglik = run_chunk(sub, n_seeds, n_particles, gen)
        finite = torch.isfinite(loglik)
        safe_loglik = torch.where(finite, loglik, torch.full_like(loglik, -1e9))
        all_bad = ~finite.any(dim=1, keepdim=True)
        safe_loglik = torch.where(all_bad, torch.zeros_like(safe_loglik), safe_loglik)
        liks_n = safe_loglik - safe_loglik.max(dim=1, keepdim=True).values
        for j, gi in enumerate(ids):
            p = packs[gi]
            n = p["n"]
            d: dict[str, np.ndarray] = {}
            for scale in SCALES:
                wgt = torch.softmax(liks_n[j] / float(scale), dim=0)
                pred = (wgt.view(-1, 1) * res[j, :, :n]).sum(0).cpu().numpy()
                full = p["ti_full"].copy()
                full[p["hs"]:] = pred
                d[f"pf_scale_{scale:g}"] = full
            mean_pred = res[j, :, :n].mean(0).cpu().numpy()
            full = p["ti_full"].copy()
            full[p["hs"]:] = mean_pred
            d["pf_mean"] = full
            out[gi] = d
    return [x for x in out if x is not None]


def _beam_sel(args):
    wid, md, z, gr, ti, tw_tvt, tw_gr, pf_by_scale, hs, last_tvt, tvt_full = args
    hw = pd.DataFrame({"MD": md, "Z": z, "GR": gr, "TVT_input": ti})
    _, selector_variant = PF.selector_well_code(hw)
    tvt_beam = PF.run_beam_ensemble(hw, tw_tvt, tw_gr)
    tvt_sel = PF.apply_selector_variant(selector_variant, pf_by_scale, tvt_beam, last_tvt)
    return pd.DataFrame(
        {
            "well": wid,
            "row_idx": np.arange(hs, len(md), dtype=np.int32),
            "target": (tvt_full[hs:] - last_tvt).astype(np.float32),
            "selector": (tvt_sel[hs:] - last_tvt).astype(np.float32),
            "pf_scale_3": (pf_by_scale["pf_scale_3"][hs:] - last_tvt).astype(np.float32),
            "pf_scale_5": (pf_by_scale["pf_scale_5"][hs:] - last_tvt).astype(np.float32),
            "pf_scale_8": (pf_by_scale["pf_scale_8"][hs:] - last_tvt).astype(np.float32),
            "pf_scale_12": (pf_by_scale["pf_scale_12"][hs:] - last_tvt).astype(np.float32),
            "pf_mean": (pf_by_scale["pf_mean"][hs:] - last_tvt).astype(np.float32),
        }
    )


def _score(df: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    wells = df["well"].to_numpy()
    target = df["target"].to_numpy(float)
    for col in ["selector", "pf_scale_3", "pf_scale_5", "pf_scale_8", "pf_scale_12", "pf_mean"]:
        pred = df[col].to_numpy(float)
        if not np.isfinite(pred).all():
            row = {"name": f"{label}:{col}", "rmse": np.inf, "level_resid": np.inf, "swing_resid": np.inf, "level_corr": np.nan, "shape_corr": np.nan}
        else:
            row = diagnose(wells, pred, target, name=f"{label}:{col}", verbose=False)
        row["pred_col"] = col
        rows.append(row)
    return pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)


def _position_bins(df: pd.DataFrame, label: str, pred_cols: list[str], *, source: str) -> pd.DataFrame:
    rows = []
    wells = df["well"].to_numpy()
    target = df["target"].to_numpy(float)
    for col in pred_cols:
        if col not in df.columns:
            continue
        pred = df[col].to_numpy(float)
        if not np.isfinite(pred).all():
            continue
        bins = diagnose_position_bins(wells, pred, target, name=f"{label}:{col}", verbose=False)
        bins["name"] = f"{label}:{col}"
        bins["variant"] = label
        bins["pred_col"] = col
        bins["source"] = source
        rows.append(bins)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _blend_with_partner(df: pd.DataFrame, label: str) -> pd.DataFrame:
    path = ART_DIR / "ravaghi_current_artifact_cv" / "aligned_oof.pkl"
    if not path.exists():
        return pd.DataFrame()
    partner = pd.read_pickle(path)
    if "row_idx" not in partner.columns and "id" in partner.columns:
        partner = partner.copy()
        partner["row_idx"] = partner["id"].astype(str).str.rsplit("_", n=1).str[-1].astype(np.int32)
    merged = df.merge(partner[["well", "row_idx", "target", "ridge_pp_sg", "ridge_pp", "ridge_oof"]], on=["well", "row_idx"], suffixes=("", "_partner"))
    if "target_partner" in merged.columns:
        ok = np.abs(merged["target"].to_numpy(float) - merged["target_partner"].to_numpy(float)) < 1e-3
        merged = merged.loc[ok].copy()
    rows = []
    wells = merged["well"].to_numpy()
    target = merged["target"].to_numpy(float)
    for partner_col in ["ridge_pp_sg", "ridge_pp", "ridge_oof"]:
        base = merged[partner_col].to_numpy(float)
        rows.append({**diagnose(wells, base, target, name=f"{label}:partner:{partner_col}", verbose=False), "partner": partner_col, "pred_col": "", "w_pf": 0.0})
        for pred_col in ["selector", "pf_scale_3", "pf_scale_5", "pf_scale_8", "pf_scale_12"]:
            pf = merged[pred_col].to_numpy(float)
            if not np.isfinite(pf).all():
                continue
            for w_pf in (0.25, 0.35, 0.45, 0.55, 0.60, 0.65, 0.70):
                pred = (1.0 - w_pf) * base + w_pf * pf
                rows.append({
                    **diagnose(wells, pred, target, name=f"{label}:{partner_col}+{pred_col}@{w_pf:.2f}", verbose=False),
                    "partner": partner_col,
                    "pred_col": pred_col,
                    "w_pf": float(w_pf),
                })
    return pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)


def _blend_position_bins(df: pd.DataFrame, label: str, blend_summary: pd.DataFrame) -> pd.DataFrame:
    if blend_summary.empty:
        return pd.DataFrame()
    path = ART_DIR / "ravaghi_current_artifact_cv" / "aligned_oof.pkl"
    partner = pd.read_pickle(path)
    if "row_idx" not in partner.columns and "id" in partner.columns:
        partner = partner.copy()
        partner["row_idx"] = partner["id"].astype(str).str.rsplit("_", n=1).str[-1].astype(np.int32)
    merged = df.merge(partner[["well", "row_idx", "target", "ridge_pp_sg", "ridge_pp", "ridge_oof"]], on=["well", "row_idx"], suffixes=("", "_partner"))
    if "target_partner" in merged.columns:
        ok = np.abs(merged["target"].to_numpy(float) - merged["target_partner"].to_numpy(float)) < 1e-3
        merged = merged.loc[ok].copy()
    rows = []
    wells = merged["well"].to_numpy()
    target = merged["target"].to_numpy(float)
    top = blend_summary.head(6)
    for r in top.itertuples(index=False):
        partner_col = str(r.partner)
        pred_col = str(r.pred_col)
        w_pf = float(r.w_pf)
        if not partner_col or not pred_col or pred_col not in merged.columns:
            continue
        pred = (1.0 - w_pf) * merged[partner_col].to_numpy(float) + w_pf * merged[pred_col].to_numpy(float)
        bins = diagnose_position_bins(wells, pred, target, name=str(r.name), verbose=False)
        bins["name"] = str(r.name)
        bins["variant"] = label
        bins["pred_col"] = pred_col
        bins["source"] = "blend"
        bins["partner"] = partner_col
        bins["w_pf"] = w_pf
        rows.append(bins)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_variant(args: argparse.Namespace, variant: str, ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    suffix = "full" if args.sample == 0 else f"sample{args.sample}"
    pred_path = OUT_DIR / f"predictions_{suffix}_{variant}_s{args.seeds}_p{args.particles}.pkl"
    meta_path = OUT_DIR / f"rate_meta_{suffix}_{variant}_s{args.seeds}_p{args.particles}.csv"
    if pred_path.exists() and meta_path.exists() and not args.force:
        print(f"loading cached {pred_path}", flush=True)
        pred = pd.read_pickle(pred_path)
        meta = pd.read_csv(meta_path)
    else:
        store = WellStore()
        t0 = time.time()
        if args.jobs > 1 and len(ids) > 1:
            packs = Parallel(n_jobs=min(args.jobs, len(ids)), backend="threading")(
                delayed(pack_well)(store.wells[wid], store, variant) for wid in ids
            )
        else:
            packs = [pack_well(store.wells[wid], store, variant) for wid in ids]
        packs = [p for p in packs if p is not None]
        meta = pd.DataFrame(
            [
                {
                    "well": p["wid"],
                    "variant": variant,
                    "n_rates": len(p["rates"]),
                    "rate_min": float(np.min(p["rates"])),
                    "rate_max": float(np.max(p["rates"])),
                    "rate_std": float(np.std(p["rates"])),
                    "mean_revert": p["mean_revert"],
                    "rate_clip": float(VARIANTS[variant].get("clip", 0.05)),
                    "rate_mom": float(p.get("rate_mom", MOM)),
                    "rate_noise_scale": float(p.get("rate_noise_scale", 1.0)),
                    "pos_noise_scale": float(p.get("pos_noise_scale", 1.0)),
                    "resample_rate_noise_scale": float(p.get("resample_rate_noise_scale", 1.0)),
                    "resample_pos_noise_scale": float(p.get("resample_pos_noise_scale", 1.0)),
                    "init_rate_noise_scale": float(p.get("init_rate_noise_scale", 1.0)),
                    "init_pos_noise_scale": float(p.get("init_pos_noise_scale", 1.0)),
                    "rate_noise_mult_mean": float(np.mean(p.get("rate_noise_mult_h", np.ones(p["n"], dtype=np.float32)))),
                    "rate_noise_mult_p20": float(np.quantile(p.get("rate_noise_mult_h", np.ones(p["n"], dtype=np.float32)), 0.20)),
                    "rate_noise_mult_p80": float(np.quantile(p.get("rate_noise_mult_h", np.ones(p["n"], dtype=np.float32)), 0.80)),
                    "gr_missing_weight_mean": float(np.mean(p.get("gr_weight_h", np.ones(p["n"], dtype=np.float32)))),
                    "gr_missing_weight_min": float(np.min(p.get("gr_weight_h", np.ones(p["n"], dtype=np.float32)))),
                    "segrel": bool(p.get("segrel", False)),
                    "segrel_mean": float(np.mean(p.get("segrel_h", np.ones(p["n"], dtype=np.float32)))),
                    "segrel_p20": float(np.quantile(p.get("segrel_h", np.ones(p["n"], dtype=np.float32)), 0.20)),
                    "segrel_p80": float(np.quantile(p.get("segrel_h", np.ones(p["n"], dtype=np.float32)), 0.80)),
                    "segrel_type_weight": float(p.get("segrel_type_weight", 0.0)),
                    "gr_bias": float(p.get("gr_bias", 0.0)),
                    "prefix_tail_ratio": float(p.get("prefix_tail_ratio", np.nan)),
                    "obs_power": float(p.get("obs_power", 1.0)),
                    "obs_nu": float(p.get("obs_nu", 3.0)),
                    "resamp_frac": float(p.get("resamp_frac", RESAMP)),
                    "obs_window": bool(p.get("obs_window", False)),
                    "window_weight": float(p.get("window_weight", 0.0)),
                }
                for p in packs
            ]
        )
        print(f"{variant}: packed {len(packs)} wells in {time.time()-t0:.1f}s", flush=True)
        t1 = time.time()
        pbs = pf_by_scale_for_wells(packs, args.seeds, args.particles, args.chunk)
        torch.cuda.synchronize() if DEV == "cuda" else None
        print(f"{variant}: batched PF done in {time.time()-t1:.1f}s", flush=True)
        beam_args = []
        for p, d in zip(packs, pbs):
            w = store.wells[p["wid"]]
            tw = store.load_typewell(p["wid"]).sort_values("TVT")
            tw_tvt = tw["TVT"].to_numpy(float)
            tw_gr = tw["GR"].fillna(tw["GR"].mean()).to_numpy(float)
            beam_args.append((p["wid"], w.md.astype(float), w.z.astype(float), w.gr.astype(float), w.tvt_input.astype(float), tw_tvt, tw_gr, d, p["hs"], p["last_tvt"], w.tvt.astype(float)))
        t2 = time.time()
        parts = Parallel(n_jobs=args.jobs, backend="multiprocessing")(delayed(_beam_sel)(a) for a in beam_args)
        print(f"{variant}: beam+selector done in {time.time()-t2:.1f}s", flush=True)
        pred = pd.concat(parts, ignore_index=True)
        pred.to_pickle(pred_path)
        meta.to_csv(meta_path, index=False)
    summary = _score(pred, variant)
    blend = _blend_with_partner(pred, variant)
    suffix = "full" if args.sample == 0 else f"sample{args.sample}"
    summary.to_csv(OUT_DIR / f"summary_{suffix}_{variant}_s{args.seeds}_p{args.particles}.csv", index=False)
    if not blend.empty:
        blend.to_csv(OUT_DIR / f"blend_summary_{suffix}_{variant}_s{args.seeds}_p{args.particles}.csv", index=False)
    bins = _position_bins(pred, variant, ["selector", "pf_scale_3", "pf_scale_5", "pf_scale_8", "pf_scale_12"], source="standalone")
    blend_bins = _blend_position_bins(pred, variant, blend)
    if not bins.empty or not blend_bins.empty:
        pd.concat([bins, blend_bins], ignore_index=True).to_csv(
            OUT_DIR / f"position_bins_{suffix}_{variant}_s{args.seeds}_p{args.particles}.csv",
            index=False,
        )
    return pred, summary, blend, meta


def _write_report(args: argparse.Namespace, summaries: list[pd.DataFrame], blends: list[pd.DataFrame], metas: list[pd.DataFrame]) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    summary = pd.concat(summaries, ignore_index=True).sort_values("rmse").reset_index(drop=True)
    blend = pd.concat([b for b in blends if not b.empty], ignore_index=True).sort_values("rmse").reset_index(drop=True) if any(not b.empty for b in blends) else pd.DataFrame()
    meta = pd.concat(metas, ignore_index=True) if metas else pd.DataFrame()
    lines = [
        "# PF Motion Prior Audit - 2026-06-09",
        "",
        "Question: does PF need a broader/persistent formation-rate prior rather than the public last-30 zero-reverting rate?",
        "",
        f"- sample: `{args.sample if args.sample else 'full'}`",
        f"- seeds/particles: `{args.seeds}` / `{args.particles}`",
        f"- variants: `{','.join(args.variants)}`",
        f"- device: `{DEV}`",
        "",
        "## Standalone",
        "",
        md_table(summary[["name", "rmse", "level_resid", "swing_resid", "level_corr", "shape_corr"]].head(24), floatfmt=".6f"),
    ]
    if not blend.empty:
        lines += [
            "",
            "## Blend",
            "",
            md_table(blend[["name", "partner", "pred_col", "w_pf", "rmse", "level_resid", "swing_resid", "level_corr", "shape_corr"]].head(24), floatfmt=".6f"),
        ]
    if not meta.empty:
        msum = meta.groupby("variant").agg(n_rates_mean=("n_rates", "mean"), rate_std_mean=("rate_std", "mean"), rate_span_mean=("rate_max", lambda s: np.nan)).reset_index()
        lines += ["", "## Rate Bank", "", md_table(msum, floatfmt=".6f")]
    lines += [
        "",
        "Decision rule: promote only if a motion-prior variant beats raw on the larger sample and improves blend, not merely posterior diversity.",
    ]
    REPORT.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=32)
    ap.add_argument("--particles", type=int, default=300)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--jobs", type=int, default=96)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--variants", nargs="+", default=["raw_zero", "raw_revert", "multi_zero", "multi_revert"], choices=sorted(VARIANTS))
    args = ap.parse_args()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    store = WellStore()
    if any(v.startswith("struct") for v in args.variants):
        print("building structural local-plane cloud for struct-rate prior", flush=True)
        _init_struct_cloud(store)
    ids = store.ids()
    if args.sample > 0:
        rng = np.random.default_rng(SEED)
        ids = list(rng.choice(ids, min(args.sample, len(ids)), replace=False))
    print(
        f"pf_torch_motion_prior | wells={len(ids)} variants={','.join(args.variants)} "
        f"seeds={args.seeds} particles={args.particles} dev={DEV} "
        f"{torch.cuda.get_device_name(0) if DEV == 'cuda' else ''}",
        flush=True,
    )
    summaries: list[pd.DataFrame] = []
    blends: list[pd.DataFrame] = []
    metas: list[pd.DataFrame] = []
    for variant in args.variants:
        _, summary, blend, meta = run_variant(args, variant, ids)
        summaries.append(summary)
        blends.append(blend)
        metas.append(meta)
        print(f"\n=== {variant} standalone ===", flush=True)
        print(summary[["name", "rmse", "level_resid", "swing_resid", "level_corr", "shape_corr"]].head(12).to_string(index=False))
        if not blend.empty:
            print(f"\n=== {variant} blend ===", flush=True)
            print(blend[["name", "partner", "pred_col", "w_pf", "rmse", "level_resid", "swing_resid", "level_corr", "shape_corr"]].head(12).to_string(index=False))
    _write_report(args, summaries, blends, metas)
    print(f"\nwrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
