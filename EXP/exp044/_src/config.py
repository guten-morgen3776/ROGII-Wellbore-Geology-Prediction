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
