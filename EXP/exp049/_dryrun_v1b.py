"""Local plumbing dry-run of exp049_v1b_cv on a small subset (NOT an adoption decision).
Overrides Kaggle paths/config and runs 1 fold, few epochs, 60 wells."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp049_v1b_cv as M

REPO = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
M.DATA_DIR = f"{REPO}/input"
M.TYPEWELL_GROUPS_CSV = f"{REPO}/EDA/typewell_groups.csv"
M.META_CSV = f"{REPO}/pub_nb/cnn-sdf-example/meta_df.typewell.csv"
M.OUT_DIR = f"{REPO}/EXP/exp049/out_v1b_dry"
M.DEV_SUBSET = 60
M.N_SPLITS = 4
M.FOLDS_TO_RUN = [0]
M.EPOCHS = 8
M.EVAL_EVERY = 2
M.EARLY_STOP_PATIENCE = 99
M.TIME_BUDGET_SEC_PER_FOLD = 99999
M.NUM_WORKERS = 0

M.main()
