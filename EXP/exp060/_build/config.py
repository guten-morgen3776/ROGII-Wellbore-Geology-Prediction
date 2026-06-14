
# config.py
import torch

class Config:
    # Paths
    TRAIN_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction/train" 
    TEST_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction/test"
    TYPEWELL_SUFFIX = "__typewell.csv"
    HORIZONTAL_SUFFIX = "__horizontal_well.csv"
    
    # Model Configurations
    BATCH_SIZE = 4
    EPOCHS = 20            # raised cap: log showed model still underfit at 4 (train loss & val both still falling)
    LR = 1e-3
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    N_FOLDS = 4

    # --- Early stopping (added in exp043) ---
    EARLY_STOP = True
    EARLY_STOP_PATIENCE = 5        # stop after this many epochs w/o val-RMSE improvement
    EARLY_STOP_MIN_DELTA = 0.01    # ft; improvements smaller than this don't reset patience
    HISTORY_PATH = "training_history.json"   # per-epoch metrics dumped here for plotting
    
    # GeoSteerNet / Dataset Specifics
    NN_SCALE = 4
    T_H = 128  # Typewell history points
    T_F = 128  # Typewell future points
    H_S = 64 // NN_SCALE   # Horizontal step size = 16
    H_H = 16 * NN_SCALE    # Horizontal history = 64
    H_F = 768 - H_H        # Horizontal future = 704
    H_GR_FILTER = 50       # Savgol filter window for Horizontal GR

    TVT_MIN = 8500.0
    TVT_MAX = 13500.0

    # Training Specifics
    DEFAULT_T_STEP = 0.5
    DEFAULT_H_STEP = 64
    ORIG_PAD_LEN = 16384

    # ============================================================
    # exp044 LOSS levers  (kept; orthogonal to the ranking loss; DEFAULTS = exp044 behavior)
    #   NOTE: exp044's DATA-AUGMENTATION levers (AUG_OFFSET_MAX_BINS / AUG_GR_NOISE_SIGMA[_T] /
    #   AUG_GR_AFFINE) were REMOVED in exp045 — their effectiveness was never shown. The exp043
    #   horizontal flip (dataset.py) is retained as baseline.
    # ============================================================
    # --- base-loss weighting (model.py do_masked_hybrid_loss) ---
    LOSS_MODE = "current"      # {"current","evalzone"}; evalzone adds the column weight below
    LOSS_SHARP_K = 1.0         # exp(-K*target^2); current = 1.0   (sharpen: try 2.0, 4.0)
    LOSS_SHARP_A = 2.0         # 1 + A*exp(...);    current = 2.0   (amplitude: try 3.0, 4.0)
    LOSS_EVAL_BETA = 0.0       # extra weight on scored future columns (needs LOSS_MODE="evalzone"); try 1.0..4.0

    # ============================================================
    # exp045 ★ COLUMN-RANKING LOSS  (added on top of do_masked_hybrid_loss)
    #   Scores the per-column COMPETITION ("which typewell row i wins in column j" = the argmin the
    #   Viterbi decode/metric consume) instead of regressing the SDF field's shadow. Core = per-column
    #   cross-entropy with a narrow-Gaussian soft label on the true zero-crossing row (matched_idx).
    #   RANK_W = 0.0 => the term is NEVER computed => EXACT exp044 parity (smoke-test invariant).
    #   Cannot break GR aliasing (exp031/036/037); acceptance = honest 773-CV OOF residual
    #   orthogonality to the spatial stack (lin2 8.618), NOT raw CV.
    # ============================================================
    RANK_W            = 0.0      # exp060: OFF by default. The exp045 SDF-OUTPUT ranking loss is orthogonal to,
                                 #         and superseded by, the cost-volume aux loss (CV_AUX_W below) which ranks
                                 #         the EXPLICIT match instead of the SDF shadow. Keep 0 so the cost-volume
                                 #         lever is measured against the clean exp043/exp044 baseline.
    RANK_TAU          = 0.2      # softmax temperature on -|sdf|/tau (smaller = harder commit). sdf in /40-ft units
    RANK_USE_SQUARE   = False    # logits = -|sdf|/tau (False, distance form) or -sdf^2/tau (True, sharper valley)
    RANK_LABEL_SIGMA  = 2.0      # rows of the Gaussian soft label on matched_idx (1 row = 0.5 ft -> +-1 ft). <=0 => one-hot CE
    RANK_EVAL_BETA    = 0.0      # extra per-column weight 1+beta on scored future cols (eval_mask). 0 = uniform; try 1..2
    RANK_NEG_FILL     = -1.0e4   # finite fp16/log_softmax-safe fill for padded rows (NEVER -inf)
    # --- optional add-ons (DEFAULT OFF = pure-CE headline; ablation levers) ---
    RANK_MARGIN_W     = 0.0      # weight of the top-k far-decoy hinge (D1). 0 = off. actively suppresses decoys
    RANK_MARGIN       = 0.4      # required |sdf| gap, sdf units (1 = 40 ft); true row must beat decoys by this
    RANK_BAND         = 4        # rows around the true row excluded from the decoy set (its own basin)
    RANK_TOPK         = 8        # number of hardest far decoys in the hinge
    RANK_SA_W         = 0.0      # soft-argmin expected-TVT (ft) Huber calibration (D2). 0 = off (GHOSTS on symmetric aliasing)
    RANK_SA_HUBER     = 8.0      # Huber delta (ft) for the soft-argmin term when RANK_SA_W>0

    # ============================================================
    # exp060 ★ COST-VOLUME FRONT-END  (see EXP/exp060/COST_VOLUME_PROPOSAL.md)
    #   Diagnosis: the plain UNet-SDF asks ONE net to BOTH (1) learn, from ~54 typewells, what makes a
    #   typewell-GR window and a horizontal-GR window MATCH, AND (2) turn matches into a clean trajectory.
    #   (1) does not transfer -> held-out collapses to the conditional mean = flat = persistence. Changing
    #   the LOSS (exp045 rank loss) did not help because there is no explicit match to rank (ranking the
    #   shadow). PF wins with zero learning because it COMPUTES the GR match (a gaussian similarity) and
    #   only hand-tunes the dip dynamics.
    #   Fix: move the match from "learn" to "compute". A shared (Siamese) GR descriptor + explicit cosine
    #   correlation builds a COST VOLUME [B,S,T,W]; concat it to the existing 21ch panel and let the UNet
    #   learn only DISAMBIGUATION (continuity/order/smoothness), which DOES transfer.
    #
    #   ★ BASELINE PARITY (exp043/exp044): set STAGE=None AND CV_ENABLE=False. CV_ENABLE alone is NOT enough
    #     when STAGE is set -- apply_stage() (bottom of file) runs at import and the STAGE preset overrides
    #     CV_ENABLE. STAGE=0 is NOT parity either (it is the in_c=22 MVP). Only STAGE=None leaves the explicit
    #     flags untouched, so STAGE=None + CV_ENABLE=False => in_c=21 => exact baseline.
    #
    #   STAGED PRESETS are selected by STAGE below (COST_VOLUME_PROPOSAL.md §6):
    #     Stage 0 (MVP, "is representation the bottleneck?"):
    #         CV_SCALES=(9,), prior off, aux 0, fine-GR off, loss unchanged.  in_c = 22.
    #         Judgement: if val moves off ~15 at all -> bottleneck = representation -> invest.
    #     Stage 1 (full):  multiscale (3,9,27) + dead-reckoning prior + aux match loss + FINE horizontal GR.
    #         in_c = 21 + 3 + 1 = 25.   The §7.1 "most important hole" (raw fine horizontal GR fed to the
    #         descriptor, down-sampled AFTER the encoder) is wired here via CV_FINE_HORIZ.
    # ============================================================
    CV_ENABLE        = True       # master gate (only honored when STAGE=None; the STAGE preset overrides it).
    CV_SCALES        = (9,)       # parallel descriptor kernel sizes. Stage0=(9,); Stage1=(3,9,27). #channels added = len(CV_SCALES)
    CV_DIM           = 32         # descriptor dim (cosine is taken in this space; weight-shared across typewell/horizontal)
    CV_HIDDEN        = 48         # descriptor stem hidden width
    CV_USE_PRIOR     = False      # dead-reckoning (dip-continuation) prior channel == the PF skeleton. Stage1=True. +1 channel.
    CV_PRIOR_NLAST   = 30         # history columns used to estimate the dip-rate (mirrors PF `ir` = last-30 known points)
    CV_AUX_W         = 0.0        # weight of column_match_ce on the cost-volume match_logits. Stage1=0.3..0.5. 0 = loss unchanged.
    CV_AUX_SIGMA     = 2.0        # rows of the Gaussian soft label on the true zero-crossing row (matched_idx). 1 row = 0.5 ft.
    CV_AUX_FUTURE_ONLY = True     # restrict the aux match loss to scored future columns (eval_mask). Matches §4.4 future_col_mask.
    CV_AUX_NEG_FILL  = -1.0e4     # finite fp16/log_softmax-safe fill for padded typewell rows in the match logits.
    # ★ §7.1 fine-resolution horizontal GR (Stage 1). The panel h_gr is ~16 ft block-averaged, which destroys
    #   exactly the fine wiggles that disambiguate which valley is the real match. With CV_FINE_HORIZ=True the
    #   descriptor instead sees RAW ~1 ft horizontal GR (length W*H_S, column-aligned, leak-free) and the
    #   down-sampling to W columns happens AFTER the encoder (pool descriptors, not pre-blur the waveform).
    CV_FINE_HORIZ      = False    # Stage1=True. feed raw fine horizontal GR to the descriptor; pool after encoding.
    CV_FINE_PAD        = 16384    # fixed fine-horizontal length cap (= ORIG_PAD_LEN); actual length used = W*H_S=12288.

    # --- OOF dump (train.py) for the honest acceptance axis + quadrant verification (§6 Stage 1) ---
    DUMP_OOF         = True       # after CV, reload each fold-best and dump held-out per-point preds + per-well RMSE.
    OOF_PRED_PATH    = "oof_predictions.parquet"  # id,tvt_pred,tvt_true,well,fold  (for lin2-OOF orthogonality)
    OOF_WELL_PATH    = "oof_per_well_rmse.csv"     # well,fold,rmse,n_eval        (for the wander x instability 2x2)

    # --- honest-CV / ablation discipline (train.py) ---
    # ★ exp060: use the CONSERVATIVE 54-typewell grouping for honest CV. Upload EDA/typewell_groups.csv as a
    #   Kaggle dataset and attach it; train.py auto-discovers any 'typewell_groups.csv' under /kaggle/input
    #   (and the repo EDA/ locally), so the exact dataset name does not matter. If none is found, train.py
    #   loudly WARNS and falls back to the round(GR,2) md5 hash (~752 groups = exact-GR-dup only -> well-fold
    #   leakage, ~+0.29 ft optimistic, MEMORY exp059) which would invalidate the OOF acceptance axis.
    #   Set this to an explicit path to force one; None disables auto-discovery (-> optimistic hash).
    USE_TYPEWELL_GROUPS_CSV = "/kaggle/input/rogii-typewell-groups/typewell_groups.csv"  # preferred path; auto-discovered if absent
    ABLATION_FIXED_EPOCHS = None    # int -> disable early stop and train exactly this many epochs (clean baseline-vs-lever delta)
    SEED = 0                        # reproducible weights (worker-seeded)

    # ============================================================
    # exp060 STAGE selector. Set this ONE value; the preset (apply_stage, bottom of file) sets the CV_* flags.
    #   "baseline" = exp043/044 parity (CV off, in_c=21)   0 = MVP (in_c=22)   1 = full Stage 1 (in_c=25)
    #   None = use the explicit CV_* flags above as-is.
    #   ★ Recommended sequence (PROPOSAL §6): run "baseline" and 0 first (cheap gate) BEFORE committing to 1.
    #     STAGE=1 bundles all four sub-levers (multiscale + prior + aux + fine GR); to attribute the gain,
    #     ablate one at a time from the STAGE=1 preset (e.g. set CV_FINE_HORIZ=False, or CV_USE_PRIOR=False).
    # ============================================================
    STAGE = 1

    # ---- derived helper: how many channels the cost-volume front-end adds (0 if disabled) ----
    @classmethod
    def cv_extra_channels(cls):
        if not getattr(cls, "CV_ENABLE", False):
            return 0
        return len(cls.CV_SCALES) + (1 if getattr(cls, "CV_USE_PRIOR", False) else 0)

    @classmethod
    def in_channels(cls):
        return 21 + cls.cv_extra_channels()


# ============================================================
# Apply the STAGE preset (overrides the CV_* flags). Set Config.STAGE = None to keep the explicit flags.
# Done at module import so `from config import Config` already reflects the chosen stage; smoke_test
# overrides individual flags AFTER reload, so per-test settings still win.
# ============================================================
def apply_stage(cfg):
    stage = getattr(cfg, "STAGE", None)
    if stage == "baseline":   # exp043/044 parity: cost volume fully off -> in_c=21
        cfg.CV_ENABLE = False
    elif stage == 0:          # MVP: cheapest representation-bottleneck gate
        cfg.CV_ENABLE, cfg.CV_SCALES, cfg.CV_USE_PRIOR = True, (9,), False
        cfg.CV_AUX_W, cfg.CV_FINE_HORIZ = 0.0, False
    elif stage == 1:          # full Stage 1: multiscale + dead-reckoning prior + aux match loss + fine GR
        cfg.CV_ENABLE, cfg.CV_SCALES, cfg.CV_USE_PRIOR = True, (3, 9, 27), True
        cfg.CV_AUX_W, cfg.CV_FINE_HORIZ = 0.3, True
    # stage is None -> leave the explicit CV_* flags untouched (baseline iff CV_ENABLE=False)
    return cfg

apply_stage(Config)