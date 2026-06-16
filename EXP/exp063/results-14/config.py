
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
    # ⚠ exp063 SAM is ~3-4x heavier per epoch (2 fwd/bwd, fp32 no-AMP) and converges slower per epoch. If SAM
    #   early-stops before converging or risks the 9h Kaggle wall (4 folds), consider raising EARLY_STOP_PATIENCE
    #   (e.g. 7-8) and/or lowering N_FOLDS for a first probe. Defaults left unchanged for an apples-to-apples
    #   USE_SAM on/off comparison; tune after seeing the curves. (audit completeness note)

    # --- Early stopping (added in exp043) ---
    EARLY_STOP = True
    EARLY_STOP_PATIENCE = 8        # stop after this many epochs w/o val-RMSE improvement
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
    #
    #   ★★ exp061 revision (REVISION_PLAN.md) — exp060 Stage0/1 both flatlined at ~15 because the cost
    #   volume used RAW GR-VALUE cosine, and the GR *value* is aliased (exp050: corr(GR value, geology)=+0.06).
    #   The discriminative signal is the GR *change rate* (smoothed gradient). Two refinements:
    #     A) dGR cost volume: separate channels  GR-cosine(CV_USE_VAL) + dGR-cosine(CV_USE_DGR)  = up to [6,T,W]
    #        so the UNet can weight value vs change-rate separately. dGR = grad(gaussian_smooth(GR, sigma~6-8ft)).
    #     B) chain-rule consistency loss (CHAIN_W>0): decode a (differentiable, soft-argmin) trajectory, then
    #        penalize  || norm(GR_tw(TVT(p+d)) - GR_tw(TVT(p)))  -  norm(GR_obs(p+d) - GR_obs(p)) ||  (Huber).
    #        Full-curve integral form (exp050 corr 0.37) not the local tangent (0.24). Uses NO true TVT = leak-free
    #        self-consistency (attacks the generalization wall). Bounded by ~4 GR noise floor / AUC~0.70 aliasing.
    #   in_c (exp061 default "B"/"A") = 21 + 6(cost) + 1(prior) = 28.
    # ============================================================
    CV_ENABLE        = True       # master gate (only honored when STAGE=None; the STAGE preset overrides it).
    CV_SCALES        = (9,)       # parallel descriptor kernel sizes. ablate (9,) vs (3,9,27). #cost channels = len*(modalities)
    CV_DIM           = 32         # descriptor dim (cosine is taken in this space; weight-shared across typewell/horizontal)
    CV_HIDDEN        = 48         # descriptor stem hidden width
    CV_USE_VAL       = True       # ★exp061: include GR-VALUE cosine channels (len(scales)). ablate -> dGR-only when False.
    CV_USE_DGR       = True       # ★exp061: include GR-CHANGE-RATE cosine channels (len(scales)). THE exp061 fix.
    CV_DGR_SMOOTH_SIGMA = 6.0     # ★exp061: gaussian smoothing (ft) BEFORE the gradient (exp050 sweet spot ~6-8ft).
    CV_USE_PRIOR     = False      # dead-reckoning (dip-continuation) prior channel == the PF skeleton. +1 channel.
    CV_PRIOR_NLAST   = 30         # history columns used to estimate the dip-rate (mirrors PF `ir` = last-30 known points)
    CV_AUX_W         = 0.0        # weight of column_match_ce on the cost-volume match_logits. 0 = loss unchanged.
    CV_AUX_SIGMA     = 2.0        # rows of the Gaussian soft label on the true zero-crossing row (matched_idx).
    CV_AUX_FUTURE_ONLY = True     # restrict the aux match loss to scored future columns (eval_mask).
    CV_AUX_NEG_FILL  = -1.0e4     # finite fp16/log_softmax-safe fill for padded typewell rows in the match logits.
    CV_FINE_HORIZ      = False    # feed raw fine horizontal GR (and fine dGR) to the descriptor; pool after encoding.
    CV_FINE_PAD        = 16384    # fixed fine-horizontal length cap; actual length used = W*H_S=12288.

    # --- ★exp061 修正B: chain-rule (full-curve) consistency loss (train via model.forward) ---
    CHAIN_W          = 0.1        # weight. 0 = OFF. ★lowered from 0.3 (see diagnose_instability: chain grad
                                  #   dominated the SDF-MSE grad ~1000x). Tune via {0.05,0.1,0.2}. warmup'd below.
    CHAIN_TAU        = 0.2        # softmax temperature for the differentiable soft-argmin trajectory TVT_soft.
    CHAIN_DELTAS     = (1, 2)     # column steps d (1 col ~16 ft) for the GR change; exp050 effective 16-32 ft. multi-d averaged.
    CHAIN_SMOOTH_SIGMA = 6.0      # gaussian smoothing (ft) applied to BOTH typewell GR curve and observed horizontal GR.
    # ★FIX① normalization: standardize the chain GR curves per-well (zero-mean, unit-std) in the dataset so
    #   ΔGR_pred and ΔGR_obs are in the SAME unit-variance units, then compare them DIRECTLY (Huber). This
    #   replaces the old `dpred / mean|dpred|` self-normalization whose 1e-3 floor exploded the gradient
    #   (up to ~1000-17000x) when the trajectory was flat (= early training / body). See diagnose_instability.py.
    CHAIN_STANDARDIZE = True      # per-well standardize t_gr_chain / h_gr_chain (dataset). Keep True.
    CHAIN_HUBER      = 1.0        # Huber delta in standardized-ΔGR units (~unit std). robust to the ~4 GR noise floor.
    CHAIN_EVAL_ONLY  = True       # supervise only scored future columns.
    CHAIN_NEG_FILL   = -1.0e4     # finite fill for padded typewell rows in the soft-argmin softmax.
    # ★FIX① warmup: ramp the chain weight from 0 over the first N epochs so the (initially flat) trajectory
    #   regime does not get a large chain gradient before the SDF field has formed. train.py sets CHAIN_W_EFF.
    CHAIN_WARMUP_EPOCHS = 5       # epochs to linearly ramp CHAIN_W 0 -> full. 0/1 = no warmup.

    # exp063: the exp061 soft-RMSE/MONITOR surrogate is REMOVED. Selection = best single-epoch hard Viterbi
    #   RMSE (exp043/045 design), per user request.

    # --- ★exp063 SAM (Sharpness-Aware Minimization) — flatter minima for better generalization ---
    #   SAM = 2 forward/backward per step: (1) ascend to the worst weights in an L2 ball of radius RHO,
    #   (2) take the base-optimizer step using the gradient AT that perturbed point. Run in fp32 (no AMP)
    #   for a correct ascent step; BN running-stats are frozen on the 2nd pass (no double update).
    USE_SAM          = True       # False -> plain AdamW + AMP (exp061 behavior).
    SAM_RHO          = 0.05       # neighborhood radius. typical 0.02-0.1. larger = stronger flatness pressure.
    SAM_ADAPTIVE     = False      # ASAM (scale-invariant). try True if weight scales vary a lot.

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
    USE_TYPEWELL_GROUPS_CSV = "/kaggle/input/datasets/taka3776toshi/typewell-groups/typewell_groups.csv"  # preferred path; auto-discovered if absent
    ABLATION_FIXED_EPOCHS = None    # int -> disable early stop and train exactly this many epochs (clean baseline-vs-lever delta)
    SEED = 0                        # reproducible weights (worker-seeded)

    # ============================================================
    # exp061 STAGE selector. Set this ONE value; apply_stage (bottom of file) sets the CV_*/CHAIN_* flags.
    #   "baseline" = exp043/044 parity (CV off, in_c=21)
    #   "A"        = 修正A only: dGR cost (val+dGR 6ch) + prior + aux + fine GR, chain OFF   (in_c=28)
    #   "B"        = 修正A+B: A + chain-rule consistency loss                                (in_c=28)  ← default
    #   None       = use the explicit CV_*/CHAIN_* flags above as-is.
    #   ★ Recommended sequence (REVISION_PLAN §6): "baseline" -> "A" (does change-rate move val off 15?) -> "B".
    #     Ablations from "A": CV_USE_VAL=False (dGR-only), CV_DGR_SMOOTH_SIGMA sweep {4,6,8,12}, CV_SCALES.
    # ============================================================
    STAGE = "B"

    # ---- derived helper: how many channels the cost-volume front-end adds (0 if disabled) ----
    @classmethod
    def cv_extra_channels(cls):
        if not getattr(cls, "CV_ENABLE", False):
            return 0
        n_modal = (1 if getattr(cls, "CV_USE_VAL", True) else 0) + (1 if getattr(cls, "CV_USE_DGR", False) else 0)
        return len(cls.CV_SCALES) * n_modal + (1 if getattr(cls, "CV_USE_PRIOR", False) else 0)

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
    elif stage in ("A", "B"):  # exp061: dGR cost (val+dGR 6ch) + prior + aux + fine GR
        cfg.CV_ENABLE, cfg.CV_SCALES = True, (3, 9, 27)
        cfg.CV_USE_VAL, cfg.CV_USE_DGR, cfg.CV_USE_PRIOR = True, True, True
        cfg.CV_AUX_W, cfg.CV_FINE_HORIZ = 0.3, True
        cfg.CHAIN_W = 0.1 if stage == "B" else 0.0   # B adds the chain-rule consistency loss (lowered + warmup'd)
    # stage is None -> leave the explicit CV_*/CHAIN_* flags untouched (baseline iff CV_ENABLE=False)
    return cfg

apply_stage(Config)
