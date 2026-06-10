"""ローカル plumbing 検証(CPU, 少数井)。Kaggle 実行前のバグ捕捉用。本番では使わない。"""
import os, glob, numpy as np, pandas as pd, torch
import cnn_sdf_cv as M

REPO = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
M.DATA_DIR = f"{REPO}/input"
M.TYPEWELL_GROUPS_CSV = f"{REPO}/EDA/typewell_groups.csv"
M.META_CSV = f"{REPO}/pub_nb/cnn-sdf-example/meta_df.typewell.csv"
M.SEGFORMER_LOCAL_DIR = ""        # random init
M.OUT_DIR = f"{REPO}/EXP/exp042/_test_out"
M.DEVICE = "cpu"
M.BATCH_SIZE = 4
M.NUM_WORKERS = 0
M.AMP_DTYPE = torch.float32
os.makedirs(M.OUT_DIR, exist_ok=True)

g = pd.read_csv(M.TYPEWELL_GROUPS_CSV); w2g = dict(zip(g.case, g.typewell_group))
meta = pd.read_csv(M.META_CSV); well_step = dict(zip(meta.sample_id, meta.t_step))

print("===== TEST 1: GroupKFold disjointness (full 773) =====")
from sklearn.model_selection import GroupKFold
hw = sorted(glob.glob(f"{M.DATA_DIR}/train/*__horizontal_well.csv"))
wells = np.array([os.path.basename(f).split("__")[0] for f in hw])
groups = np.array([w2g[w] for w in wells])
gkf = GroupKFold(n_splits=5)
ok = True
for k, (tr, va) in enumerate(gkf.split(wells, groups=groups)):
    gtr, gva = set(groups[tr]), set(groups[va])
    overlap = gtr & gva
    print(f"  fold {k}: train {len(tr)} wells / val {len(va)} wells / "
          f"val groups {len(gva)} / group-overlap {len(overlap)}")
    if overlap:
        ok = False
print("  GROUP DISJOINT:", "OK" if ok else "*** LEAK ***")

print("\n===== TEST 2: build_sample shapes + leak-free history =====")
c = M.WellCache(wells[0], M.DATA_DIR, well_step.get(wells[0], 0.5))
s = M.build_sample(c, 0)
print("  t_gr", s["t_gr"].shape, "h_gr", s["h_gr"].shape,
      "history", s["history"].shape, "sdf", s["sdf"].shape)
hist = s["history"][0]
print("  history nonzero in known cols [0:H_H):", (hist[:, :M.H_H] != 0).any(),
      "| nonzero in eval cols [H_H:]:", (hist[:, M.H_H:] != 0).any(),
      "(eval側 False = リークフリー)")

print("\n===== TEST 3: predict_well_per_ft alignment (random net, 1 well) =====")
net = M.GeoSteerNet(segformer_dir="").to("cpu")
r = M.predict_well_per_ft(net, c)
h = pd.read_csv(f"{M.DATA_DIR}/train/{wells[0]}__horizontal_well.csv")
true_eval = h["TVT"].values[r["row_idx"]]
print("  n eval rows:", len(r["row_idx"]),
      "| true_tvt matches df:", np.allclose(true_eval, r["true_tvt"]),
      "| pred len ok:", len(r["pred_tvt"]) == len(r["row_idx"]))
print("  row_idx all in NaN(TVT_input) region:",
      bool(h["TVT_input"].isna().values[r["row_idx"]].all()))
print("  persist_tvt const = last known:", np.allclose(r["persist_tvt"], r["persist_tvt"][0]))

print("\n===== TEST 4: micro training (fold 0 on 16 wells, 1 epoch) =====")
# 4群×4井で小フォルド
sub = []
for grp in pd.Series(groups).value_counts().index[:4]:
    sub += list(wells[groups == grp][:4])
sub = sub[:16]
sgroups = np.array([w2g[w] for w in sub])
M.EPOCHS = 1; M.EVAL_EVERY = 1; M.TIME_BUDGET_SEC_PER_FOLD = 600; M.TRAIN_OFFSETS = [0]
sub = np.array(sub)
gkf2 = GroupKFold(n_splits=2)
tr, va = next(iter(gkf2.split(sub, groups=sgroups)))
oof, best = M.train_one_fold(0, sub[tr].tolist(), sub[va].tolist(), well_step, M.DATA_DIR, "")
oof["typewell_group"] = oof["well"].map(w2g)
oof.to_parquet(f"{M.OUT_DIR}/oof_fold0.parquet", index=False)
print("  oof rows:", len(oof), "cols:", list(oof.columns),
      "| wells:", oof.well.nunique(), "| best val rmse:", round(best, 2))

print("\n===== TEST 5: aggregate on the test oof =====")
import aggregate_cv as A
A.OUT_DIR = M.OUT_DIR
A.main()
print("\nALL PLUMBING TESTS DONE")
