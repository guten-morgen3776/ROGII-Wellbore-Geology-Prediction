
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
    # exp044 levers  (ALL train-only; DEFAULTS REPRODUCE CURRENT BEHAVIOR)
    # ============================================================
    # --- loss weighting (model.py do_masked_hybrid_loss) ---
    LOSS_MODE = "current"      # {"current","evalzone"}; evalzone adds the column weight below
    LOSS_SHARP_K = 1.0         # exp(-K*target^2); current = 1.0   (sharpen: try 2.0, 4.0)
    LOSS_SHARP_A = 2.0         # 1 + A*exp(...);    current = 2.0   (amplitude: try 3.0, 4.0)
    LOSS_EVAL_BETA = 0.0       # extra weight on scored future columns (needs LOSS_MODE="evalzone"); try 1.0..4.0

    # --- augmentation (dataset.py, applied only when is_train=True) ---
    AUG_OFFSET_MAX_BINS = 0    # PS-jitter max bins, NEGATIVE direction only (leak-safe). 0=off; try 1,2,3 (= -16,-32,-48 ft)
    AUG_GR_NOISE_SIGMA = 0.0   # horizontal RAW-GR noise sigma as fraction of per-well GR std. 0=off; try 0.05..0.15
    AUG_GR_NOISE_SIGMA_T = 0.0 # typewell RAW-GR noise sigma (no savgol -> survives fully, keep small). 0=off; try 0.02..0.05
    AUG_GR_AFFINE = 0.0        # NOT WIRED: pure GR gain/bias is an exact no-op under InstanceNorm2d(17) (model.py),
                               #            which removes per-channel scale+mean. Kept here only to document the analysis.

    # --- honest-CV / ablation discipline (train.py) ---
    USE_TYPEWELL_GROUPS_CSV = None  # path to 54-group CSV (cols: well|case , group|typewell_group). None -> current round(GR,2) md5 hash (less conservative)
    ABLATION_FIXED_EPOCHS = None    # int -> disable early stop and train exactly this many epochs (clean baseline-vs-lever delta)
    SEED = 0                        # reproducible weights + augmentation (worker-seeded)