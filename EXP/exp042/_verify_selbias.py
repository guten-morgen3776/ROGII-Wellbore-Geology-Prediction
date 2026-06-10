"""Adversarial verification of best-by-val selection bias.

Train a small fold with EVAL_EVERY=1, record the full per-epoch val RMSE
trajectory, then quantify:
  - best-by-val (what the script reports)  = min over evaluated epochs
  - last-epoch  (honest, no epoch oracle)
  - plateau std of val RMSE
  - expected E[min of K] deflation
This tests whether the claimed bias is material.
"""
import os, glob, sys, numpy as np, pandas as pd, torch
import cnn_sdf_cv as M
from sklearn.model_selection import GroupKFold

REPO = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
M.DATA_DIR = f"{REPO}/input"
M.TYPEWELL_GROUPS_CSV = f"{REPO}/EDA/typewell_groups.csv"
M.META_CSV = f"{REPO}/pub_nb/cnn-sdf-example/meta_df.typewell.csv"
M.SEGFORMER_LOCAL_DIR = ""        # random init (self-contained); plateau behavior is what matters
M.OUT_DIR = f"{REPO}/EXP/exp042/_verify_out"
# Use MPS if available for speed
M.DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
M.BATCH_SIZE = 16
M.NUM_WORKERS = 0
M.AMP_DTYPE = torch.float32
os.makedirs(M.OUT_DIR, exist_ok=True)

N_GROUPS = int(sys.argv[1]) if len(sys.argv) > 1 else 8     # how many typewell groups to use
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 60

g = pd.read_csv(M.TYPEWELL_GROUPS_CSV); w2g = dict(zip(g.case, g.typewell_group))
meta = pd.read_csv(M.META_CSV); well_step = dict(zip(meta.sample_id, meta.t_step))

hw = sorted(glob.glob(f"{M.DATA_DIR}/train/*__horizontal_well.csv"))
wells_all = np.array([os.path.basename(f).split("__")[0] for f in hw])
groups_all = np.array([w2g[w] for w in wells_all])

# pick the N_GROUPS most populous groups, build a 2-way GroupKFold sub-fold
top_groups = pd.Series(groups_all).value_counts().index[:N_GROUPS].tolist()
mask = np.isin(groups_all, top_groups)
wells = wells_all[mask]
groups = groups_all[mask]
print(f"DEVICE={M.DEVICE}  using {len(wells)} wells in {len(set(groups))} groups")

gkf = GroupKFold(n_splits=2)
tr, va = next(iter(gkf.split(wells, groups=groups)))
train_ids, val_ids = wells[tr].tolist(), wells[va].tolist()
print(f"train wells={len(train_ids)}  val wells={len(val_ids)}  "
      f"group-overlap={len(set(groups[tr]) & set(groups[va]))}")

M.set_seed(M.SEED)
train_caches = [M.WellCache(w, M.DATA_DIR, well_step.get(w, 0.5)) for w in train_ids]
val_caches = [M.WellCache(w, M.DATA_DIR, well_step.get(w, 0.5)) for w in val_ids]

train_ds = M.SDFDataset(train_caches, [0])
train_dl = torch.utils.data.DataLoader(train_ds, batch_size=M.BATCH_SIZE, shuffle=True,
                                        num_workers=0, drop_last=True)

net = M.GeoSteerNet(segformer_dir="").to(M.DEVICE)
opt = torch.optim.Adam(net.parameters(), lr=M.LR)

val_traj = []
for epoch in range(EPOCHS):
    net.train()
    losses = []
    for batch in train_dl:
        out = net(batch)
        loss = out["sdf_loss"]
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    vr, vp = M.pooled_rmse_over_wells(net, val_caches)
    val_traj.append(vr)
    print(f"  ep{epoch:03d} train_loss={np.mean(losses):.4f} val_rmse={vr:.4f} (persist={vp:.3f})", flush=True)

val_traj = np.array(val_traj)
np.save(f"{M.OUT_DIR}/val_traj_g{N_GROUPS}_e{EPOCHS}.npy", val_traj)

# ---- analysis: simulate the script's EVAL_EVERY=5 sampling ----
print("\n===== ANALYSIS =====")
print(f"full per-epoch trajectory (n={len(val_traj)}): min={val_traj.min():.4f} "
      f"last={val_traj[-1]:.4f} mean(last20)={val_traj[-20:].mean():.4f}")

# the script evaluates at epoch 0,5,10,... and EPOCHS-1
eval_idx = sorted(set(list(range(0, EPOCHS, 5)) + [EPOCHS - 1]))
sampled = val_traj[eval_idx]
best_by_val = sampled.min()
last_epoch = val_traj[-1]
print(f"script-sampled eval epochs (EVAL_EVERY=5, K={len(sampled)}): "
      f"best-by-val={best_by_val:.4f}  last-epoch={last_epoch:.4f}  "
      f"selection_gap={last_epoch - best_by_val:+.4f} ft")

# plateau std: use the tail half (post-convergence)
tail = val_traj[len(val_traj)//2:]
print(f"plateau (tail half, n={len(tail)}): mean={tail.mean():.4f} std={tail.std():.4f} "
      f"range={tail.max()-tail.min():.4f}")
print(f"plateau min={tail.min():.4f} vs plateau mean={tail.mean():.4f}  "
      f"deflation_from_min={tail.mean()-tail.min():+.4f} ft")
