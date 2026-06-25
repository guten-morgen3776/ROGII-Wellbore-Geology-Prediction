"""ROGII TCN — exp129 (leak-free RevIN + pooled-OOF aggregation).

Base = pub_nb/rogii-tcn-training.py (TCN v3). This file changes ONLY two things,
leaving model/features/hyperparameters/loss/schedule/windowing untouched:

  (1) CORRECT RevIN (leak fix).
      v3 normalized the target with statistics computed over the EVAL rows of the
      TRUE TVT (`revin.normalize(tgt, ev_mask)`). The eval-zone mean IS the level
      offset we must predict (persistence), so denormalize() added the answer back
      — predicting 0 in normalized space already recovered the per-well true mean.
      That is (a) a leak that makes val/OOF optimistic and (b) impossible to
      reproduce at inference (test eval TVT is unknown).
      exp129 computes per-well RevIN stats from the KNOWN zone only:
          known_resid = TVT_input[known] - last_tvt
          rv_mean = mean(known_resid),  rv_std = sqrt(var(known_resid)+eps)
      These are available at inference for any well (verified: TVT_input == TVT on
      known rows, max diff 0.0), so train and inference use identical statistics.
      NOTE: the known zone spans the build curve, so rv_std is large (~hundreds ft)
      — that is the honest scale; the illusory v3 gain came from the leak.

  (2) CORRECT aggregation (official pooled RMSE).
      v3 reported mean-of-per-fold-RMSE. The official metric pools ALL eval points.
      exp129 concatenates every fold's OOF (preds, tgts) and computes ONE pooled
      RMSE over all wells. RMSE is computed in residual space (TVT - last_tvt); the
      per-well last_tvt cancels, so residual-space RMSE == TVT-space RMSE.

Everything else is identical to v3.
"""
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                'torch', '--index-url', 'https://download.pytorch.org/whl/cu121'],
               check=False)

import json, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

TRAIN_DIR  = Path('/kaggle/input/competitions/rogii-wellbore-geology-prediction/train')
OUT_DIR    = Path('/kaggle/working')

# ── Hyperparameters ───────────────────────────────────────────────────────────
C_IN       = 5      # GR, ANCC, Z, TVT_input(filled), TVT_mask + MD encoding below
C_HID      = 64
KERNEL     = 7
DILATIONS  = [1, 2, 4, 8, 16, 32, 64, 128]
N_EPOCHS   = 50
LR         = 5e-4
WEIGHT_DECAY = 1e-2
N_FOLDS    = 5
BATCH_WELLS = 8     # wells per batch (padded)
WIN_LEN    = 2000   # sliding window length for training
WIN_STRIDE = 200    # stride between windows (10% overlap gives ~30 windows/well)
DROPOUT    = 0.1
PATIENCE   = 8      # early stopping patience

def list_wells():
    return sorted({f.name.replace('__horizontal_well.csv','')
                   for f in TRAIN_DIR.glob('*__horizontal_well.csv')})

# ── RevIN: Reversible Instance Normalization (per-well) ───────────────────────
class RevIN(nn.Module):
    """Denormalize predictions using per-well location/scale derived ONLY from
    data observable at inference time (the known zone). Stats are computed in
    prepare_well() and injected per-batch via set_stats() — NO target statistics
    are used (exp129 leak fix)."""
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.mean = self.std = None

    def set_stats(self, mean, std):
        # mean, std: (B, 1) tensors — per-well known-zone statistics
        self.mean = mean
        self.std = std

    def normalize(self, x):
        # x: (B, L) targets
        return (x - self.mean) / self.std

    def denormalize(self, x):
        return x * self.std + self.mean

revin = RevIN()

# ── Non-causal symmetric TCN block ────────────────────────────────────────────
class SymmConv(nn.Module):
    """Non-causal dilated conv with symmetric padding — 2x context vs causal."""
    def __init__(self, c, k, d):
        super().__init__()
        self.pad  = ((k-1)*d) // 2   # symmetric: (k-1)*d // 2 each side
        self.conv = nn.Conv1d(c, c, k, dilation=d, padding=self.pad)
        self.norm = nn.LayerNorm(c)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x):
        # Trim to exact input length (symmetric padding may add 1 extra if (k-1)*d is odd)
        h = self.conv(x)
        if h.shape[-1] != x.shape[-1]:
            h = h[..., :x.shape[-1]]
        return self.drop(self.act(self.norm(h.transpose(1,2)).transpose(1,2)))

class TCNBlock(nn.Module):
    """WaveNet-style gated activation + residual + skip."""
    def __init__(self, c, k, d):
        super().__init__()
        self.conv_f = SymmConv(c, k, d)  # tanh branch (filter)
        self.conv_g = SymmConv(c, k, d)  # sigmoid branch (gate)
        self.res    = nn.Conv1d(c, c, 1) # residual projection
        self.skip   = nn.Conv1d(c, c, 1) # skip projection

    def forward(self, x):
        h = torch.tanh(self.conv_f(x)) * torch.sigmoid(self.conv_g(x))  # gated
        skip = self.skip(h)
        return self.res(h) + x, skip  # residual + skip

class TCNModel(nn.Module):
    def __init__(self):
        super().__init__()
        # C_IN = 5: GR, ANCC, Z, TVT_filled, TVT_mask
        # + 2 MD sinusoidal positional encodings → total input = 7
        self.proj   = nn.Conv1d(C_IN + 2, C_HID, 1)  # +2 for MD pos enc
        self.blocks = nn.ModuleList([TCNBlock(C_HID, KERNEL, d) for d in DILATIONS])
        self.head   = nn.Sequential(
            nn.LayerNorm(C_HID),
            nn.Linear(C_HID, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x: (B, C_IN+2, L)
        h = self.proj(x)
        skip_sum = torch.zeros_like(h)
        for block in self.blocks:
            h, skip = block(h)
            skip_sum = skip_sum + skip
        # Global skip connection (WaveNet style)
        out = F.gelu(skip_sum)
        # Head over channel dim, then squeeze
        out = self.head(out.transpose(1, 2)).squeeze(-1)  # (B, L)
        return out

# ── Dataset: sliding windows for training, full sequence for val ──────────────
def prepare_well(wid):
    """Load and preprocess one well. Returns dict with all needed arrays."""
    hw = pd.read_csv(TRAIN_DIR / f'{wid}__horizontal_well.csv')
    if 'TVT' not in hw.columns or hw['TVT'].isna().all():
        return None
    ev_mask = hw['TVT_input'].isna().values  # True = eval row
    if ev_mask.sum() == 0:
        return None

    kn_rows = hw[~ev_mask]
    last_tvt = float(kn_rows['TVT_input'].iloc[-1])
    L = len(hw)

    # Signals: GR, ANCC, Z — normalize per-well
    sig_df = hw[['GR', 'ANCC', 'Z']].interpolate(limit_direction='both').fillna(0.)
    sigs = sig_df.values.astype(np.float32)
    for c in range(3):
        mu, sd = sigs[:,c].mean(), sigs[:,c].std() + 1e-6
        sigs[:,c] = (sigs[:,c] - mu) / sd
    sigs = np.nan_to_num(sigs, 0.)

    # TVT_input as 4th channel: fill NaN→0, normalized
    tvt_in = hw['TVT_input'].values.astype(np.float32)
    tvt_filled = np.where(np.isnan(tvt_in), 0., tvt_in)
    tvt_mu = np.nanmean(tvt_in); tvt_sd = np.nanstd(tvt_in) + 1e-6
    tvt_filled = (tvt_filled - tvt_mu) / tvt_sd

    # 5th channel: anchor mask (1 = known TVT, 0 = unknown)
    tvt_mask = (~np.isnan(tvt_in)).astype(np.float32)

    # MD sinusoidal positional encoding (2 channels, 2 frequencies)
    md = np.arange(L, dtype=np.float32) / max(L-1, 1)  # normalize 0→1
    md_sin = np.sin(md * 2 * np.pi)
    md_cos = np.cos(md * 2 * np.pi)

    # Stack all 7 channels: (7, L)
    X = np.stack([sigs[:,0], sigs[:,1], sigs[:,2],
                  tvt_filled, tvt_mask, md_sin, md_cos], axis=0).astype(np.float32)

    # Targets: TVT residual from last anchor
    targets = (hw['TVT'].values - last_tvt).astype(np.float32)
    targets = np.clip(targets, -300., 300.)
    targets[~ev_mask] = 0.   # zero non-eval rows (masked in loss)

    # ── exp129 leak-free RevIN stats (KNOWN zone only, reproducible at inference) ──
    # known_resid = TVT_input[known] - last_tvt. TVT_input == TVT on known rows
    # (verified, max diff 0.0), so identical to what inference would compute.
    known_resid = (tvt_in[~ev_mask] - last_tvt).astype(np.float32)
    if known_resid.size > 0:
        rv_mean = float(known_resid.mean())
        rv_std  = float(np.sqrt(known_resid.var() + 1e-6))
    else:
        rv_mean, rv_std = 0.0, 1.0

    return {
        'X': X,                          # (7, L)
        'targets': targets,              # (L,)
        'ev_mask': ev_mask.astype(np.float32),  # (L,)
        'wid': wid,
        'last_tvt': last_tvt,
        'rv_mean': rv_mean,              # per-well known-zone location
        'rv_std': rv_std                 # per-well known-zone scale
    }

class TCNTrainDataset(Dataset):
    """Sliding windows over eval regions for training."""
    def __init__(self, well_data, win_len=WIN_LEN, stride=WIN_STRIDE):
        self.windows = []
        for d in well_data:
            L = d['X'].shape[1]
            if L < win_len:
                # Short well — use full sequence
                self.windows.append((d['X'], d['targets'], d['ev_mask'], d['wid'],
                                     d['rv_mean'], d['rv_std']))
                continue
            # Slide windows
            for start in range(0, L - win_len + 1, stride):
                end = start + win_len
                xw = d['X'][:, start:end]
                tw = d['targets'][start:end]
                mw = d['ev_mask'][start:end]
                if mw.sum() > 5:  # only windows with some eval rows
                    self.windows.append((xw, tw, mw, d['wid'], d['rv_mean'], d['rv_std']))

    def __len__(self): return len(self.windows)
    def __getitem__(self, idx):
        x, t, m, wid, rvm, rvs = self.windows[idx]
        return torch.from_numpy(x), torch.from_numpy(t), torch.from_numpy(m), wid, rvm, rvs

class TCNValDataset(Dataset):
    """Full sequences for validation."""
    def __init__(self, well_data):
        self.items = [(d['X'], d['targets'], d['ev_mask'], d['wid'], d['rv_mean'], d['rv_std'])
                      for d in well_data]
    def __len__(self): return len(self.items)
    def __getitem__(self, idx):
        x, t, m, wid, rvm, rvs = self.items[idx]
        return torch.from_numpy(x), torch.from_numpy(t), torch.from_numpy(m), wid, rvm, rvs

def collate_pad(batch):
    xs, ts, ms, wids, rvms, rvss = zip(*batch)
    L = max(x.shape[1] for x in xs)
    C = xs[0].shape[0]
    xp = torch.zeros(len(xs), C, L)
    tp = torch.zeros(len(xs), L)
    mp = torch.zeros(len(xs), L)
    for i, (x, t, m) in enumerate(zip(xs, ts, ms)):
        l = x.shape[1]
        xp[i,:,:l] = x; tp[i,:l] = t; mp[i,:l] = m
    rvmp = torch.tensor(rvms, dtype=torch.float32).unsqueeze(1)  # (B,1)
    rvsp = torch.tensor(rvss, dtype=torch.float32).unsqueeze(1)  # (B,1)
    return xp, tp, mp, wids, rvmp, rvsp

# ── Main ──────────────────────────────────────────────────────────────────────
print('=== ROGII TCN exp129 (leak-free RevIN + pooled-OOF aggregation) ===', flush=True)
t0 = time.time()

# GPU setup
device = torch.device('cpu')
try:
    if torch.cuda.is_available():
        _t = torch.zeros(2, 7, 100).cuda()
        _m = torch.nn.Conv1d(7, 4, 3, padding=1).cuda()
        _ = _m(_t); del _t, _m
        device = torch.device('cuda')
        print(f'GPU: {torch.cuda.get_device_name(0)}', flush=True)
except Exception as _e:
    print(f'GPU not usable ({_e}), CPU', flush=True)

# Load all wells
print('Loading wells...', flush=True)
all_wells = list_wells()
well_data = []
skipped = 0
for wi, wid in enumerate(all_wells):
    d = prepare_well(wid)
    if d is None: skipped += 1; continue
    well_data.append(d)
    if (wi+1) % 100 == 0:
        print(f'  {wi+1}/{len(all_wells)} loaded', flush=True)
print(f'Loaded {len(well_data)} wells ({skipped} skipped)', flush=True)

# Quick smoke checks
m_test = TCNModel().to(device)
x_test = torch.zeros(2, C_IN+2, 200).to(device)
with torch.no_grad(): out = m_test(x_test)
assert out.shape == (2, 200), f"Wrong output shape: {out.shape}"
del m_test
print('Smoke PASSED', flush=True)

# GroupKFold by well
unique_wells = [d['wid'] for d in well_data]
w2i = {w: i for i, w in enumerate(unique_wells)}
g_arr = np.arange(len(well_data))
cv = GroupKFold(n_splits=N_FOLDS)

fold_oofs = []
oof_preds_all, oof_tgts_all = [], []   # exp129: accumulate ALL folds for pooled RMSE
for fold, (tr_idx, va_idx) in enumerate(cv.split(g_arr, g_arr, g_arr)):
    print(f'\nFold {fold+1}/{N_FOLDS}', flush=True)

    tr_data = [well_data[i] for i in tr_idx]
    va_data = [well_data[i] for i in va_idx]

    tr_ds = TCNTrainDataset(tr_data)
    va_ds = TCNValDataset(va_data)
    print(f'  Train: {len(tr_ds)} windows | Val: {len(va_ds)} wells', flush=True)

    tr_loader = DataLoader(tr_ds, batch_size=BATCH_WELLS, shuffle=True,
                           collate_fn=collate_pad, num_workers=4,
                           pin_memory=(device.type=='cuda'))
    va_loader = DataLoader(va_ds, batch_size=BATCH_WELLS, shuffle=False,
                           collate_fn=collate_pad, num_workers=4)

    model = TCNModel().to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=N_EPOCHS*len(tr_loader),
        pct_start=0.1, anneal_strategy='cos')
    loss_fn = nn.HuberLoss(delta=2.0)

    best_val, patience_count = float('inf'), 0
    for epoch in range(N_EPOCHS):
        model.train(); tr_loss = 0.
        for x, tgt, mask, _, rvm, rvs in tr_loader:
            x, tgt, mask = x.to(device), tgt.to(device), mask.to(device)
            rvm, rvs = rvm.to(device), rvs.to(device)
            opt.zero_grad()
            # RevIN: normalize targets per sample using KNOWN-zone stats (leak-free)
            revin.set_stats(rvm, rvs)
            tgt_norm = revin.normalize(tgt)
            pred_norm = model(x)
            loss = loss_fn(pred_norm * mask, tgt_norm * mask) * (mask.numel() / (mask.sum() + 1e-6))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tr_loss += float(loss)

        if (epoch+1) % 5 == 0 or epoch == 0:
            model.eval(); va_rmses = []
            with torch.no_grad():
                for x, tgt, mask, _, rvm, rvs in va_loader:
                    x, tgt, mask = x.to(device), tgt.to(device), mask.to(device)
                    rvm, rvs = rvm.to(device), rvs.to(device)
                    revin.set_stats(rvm, rvs)
                    pred_norm = model(x)
                    pred_real = revin.denormalize(pred_norm)
                    mse = ((pred_real-tgt)**2*mask).sum()/(mask.sum()+1e-6)
                    va_rmses.append(float(mse)**0.5)
            va_rmse = float(np.mean(va_rmses))
            print(f'  Epoch {epoch+1:2d}: loss={tr_loss/len(tr_loader):.4f}  val_RMSE≈{va_rmse:.4f}', flush=True)
            if va_rmse < best_val:
                best_val = va_rmse
                patience_count = 0
                torch.save(model.state_dict(), str(OUT_DIR / f'tcn_fold{fold}_best.pt'))
            else:
                patience_count += 1
                if patience_count >= PATIENCE:
                    print(f'  Early stopping at epoch {epoch+1}', flush=True)
                    break

    # Load best model for OOF
    model.load_state_dict(torch.load(str(OUT_DIR / f'tcn_fold{fold}_best.pt'), map_location=device))
    model.eval()
    fold_preds, fold_tgts = [], []
    with torch.no_grad():
        for x, tgt, mask, _, rvm, rvs in va_loader:
            x, tgt, mask = x.to(device), tgt.to(device), mask.to(device)
            rvm, rvs = rvm.to(device), rvs.to(device)
            revin.set_stats(rvm, rvs)
            pred_norm = model(x)
            pred_real = revin.denormalize(pred_norm).cpu().numpy()
            tgt_np    = tgt.cpu().numpy()
            mask_np   = mask.cpu().numpy().astype(bool)
            for b in range(pred_real.shape[0]):
                fold_preds.extend(pred_real[b][mask_np[b]])
                fold_tgts.extend(tgt_np[b][mask_np[b]])

    # Save final fold model
    torch.save(model.state_dict(), str(OUT_DIR / f'tcn_fold{fold}.pt'))
    fold_rmse = float(np.sqrt(np.mean((np.array(fold_preds)-np.array(fold_tgts))**2)))
    fold_oofs.append(fold_rmse)
    oof_preds_all.extend(fold_preds)   # exp129: feed the global pool
    oof_tgts_all.extend(fold_tgts)
    print(f'Fold {fold+1} OOF RMSE: {fold_rmse:.4f} (best val: {best_val:.4f})', flush=True)

# ── exp129 CORRECT aggregation: one pooled RMSE over ALL eval points ──────────
oof_preds_all = np.array(oof_preds_all); oof_tgts_all = np.array(oof_tgts_all)
pooled_oof    = float(np.sqrt(np.mean((oof_preds_all - oof_tgts_all)**2)))
mean_fold_oof = float(np.mean(fold_oofs))   # kept for reference only (NOT the metric)
print(f'\nTCN exp129 POOLED OOF RMSE (official metric): {pooled_oof:.4f}  '
      f'[over {oof_preds_all.size} eval points]', flush=True)
print(f'(reference) mean-of-fold OOF RMSE: {mean_fold_oof:.4f}', flush=True)
json.dump({'pooled_oof': pooled_oof, 'mean_fold_oof': mean_fold_oof,
           'fold_oofs': fold_oofs, 'n_folds': N_FOLDS, 'n_eval_points': int(oof_preds_all.size),
           'c_in': C_IN+2, 'c_hid': C_HID, 'kernel': KERNEL, 'dilations': DILATIONS,
           'win_len': WIN_LEN, 'win_stride': WIN_STRIDE,
           'revin': 'known_zone_stats_leakfree',
           'features': 'GR+ANCC+Z+TVT+mask+MDsin+MDcos'},
          open(str(OUT_DIR / 'tcn_config.json'), 'w'))
print(f'Total time: {time.time()-t0:.1f}s', flush=True)
print('TCN exp129 training complete.', flush=True)
