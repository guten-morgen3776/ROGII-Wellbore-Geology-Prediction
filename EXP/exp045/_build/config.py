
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
    RANK_W            = 0.2      # master gate. 0.0 = exact exp044 parity. headline run = 0.2; ablate {0,0.1,0.2,1.0}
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

    # --- honest-CV / ablation discipline (train.py) ---
    USE_TYPEWELL_GROUPS_CSV = None  # path to 54-group CSV (cols: well|case , group|typewell_group). None -> current round(GR,2) md5 hash (less conservative)
    ABLATION_FIXED_EPOCHS = None    # int -> disable early stop and train exactly this many epochs (clean baseline-vs-lever delta)
    SEED = 0                        # reproducible weights (worker-seeded)