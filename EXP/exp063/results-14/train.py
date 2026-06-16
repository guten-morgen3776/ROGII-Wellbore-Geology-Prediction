
# train.py
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from config import Config
from dataset import WellboreSDFDataset
from model import GeoSteerNet
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import GroupKFold
import hashlib
import json

def _set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def _seed_worker(worker_id):
    import random
    s = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(s); random.seed(s)


def viterbi_decode_future(cost_matrix, anchor_t_idx, H_H, transition_penalty=0.10):
    """
    Finds the optimal path specifically in the evaluation (future) zone,
    forcing the sequence to start exactly from the known anchor position
    at index H_H - 1.
    """
    T, H = cost_matrix.shape
    dp = np.full((T, H), 1e9, dtype=np.float32)
    pointers = np.zeros((T, H), dtype=np.int32)
    
    # Force anchor starting state at H_H - 1
    dp[anchor_t_idx, H_H - 1] = cost_matrix[anchor_t_idx, H_H - 1]
    
    t_idx = np.arange(T)
    abs_diff = np.abs(t_idx[:, None] - t_idx[None, :])
    
    # Forward Pass starting from history boundary
    for h in range(H_H, H):
        prev_dp = dp[:, h-1]
        
        # trans_costs[i, j] = prev_dp[j] + penalty * |i - j|
        trans_costs = prev_dp[None, :] + transition_penalty * abs_diff
        
        # Best previous state index j for each current state i
        min_costs_idx = np.argmin(trans_costs, axis=1)
        
        dp[:, h] = cost_matrix[:, h] + trans_costs[t_idx, min_costs_idx]
        pointers[:, h] = min_costs_idx
        
    # Backward Pass starting from end of horizontal segment
    path = np.zeros(H, dtype=np.int32)
    path[:H_H] = anchor_t_idx  # Safe fallback for history indexes
    
    path[-1] = np.argmin(dp[:, -1])
    for h in range(H-1, H_H - 1, -1):
        path[h-1] = pointers[path[h], h]
        
    return path

def map_h_to_original(pred_tvt_H, o_len, h_ps, H_S, H_H, H_F):
    centers, vals = [], []
    
    # History mapping
    for k in range(H_H):
        h_idx = H_H - 1 - k
        val = pred_tvt_H[h_idx]
        center_i = h_ps - k * H_S - (H_S - 1) / 2.0
        centers.append(center_i)
        vals.append(val)
        
    # Future mapping
    for k in range(H_F):
        h_idx = H_H + k
        val = pred_tvt_H[h_idx]
        center_i = h_ps + 1 + k * H_S + (H_S - 1) / 2.0
        centers.append(center_i)
        vals.append(val)
        
    centers = np.array(centers)
    vals = np.array(vals)
    
    sort_idx = np.argsort(centers)
    centers = centers[sort_idx]
    vals = vals[sort_idx]
    
    orig_indices = np.arange(o_len)
    return np.interp(orig_indices, centers, vals)

# =====================================================================================
# ★exp063 SAM (Sharpness-Aware Minimization)  — davda54-style; flatter minima, better generalization.
#   Step = 2 forward/backward: first_step climbs to w+ε(w) (worst point in an L2 ball of radius rho),
#   second_step restores w and applies the base optimizer using the gradient computed AT w+ε(w).
# =====================================================================================
class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0, f"Invalid rho {rho}"
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups      # share -> LR schedulers work on SAM
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)                                       # climb to w + e(w)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]                  # restore w
        self.base_optimizer.step()                               # sharpness-aware update at w
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def _grad_norm(self):
        dev = self.param_groups[0]["params"][0].device
        return torch.norm(torch.stack([
            ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(dev)
            for group in self.param_groups for p in group["params"] if p.grad is not None
        ]), p=2)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


def _bn_running_stats(model, enable):
    """Freeze/unfreeze BatchNorm running-stat updates (SAM's 2nd pass must not double-update BN)."""
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            if enable:
                if hasattr(m, "_bak_momentum"):
                    m.momentum = m._bak_momentum
            else:
                m._bak_momentum = m.momentum
                m.momentum = 0.0


def _set_dropout(model, train_mode):
    """exp063 SAM-dropout fix: make Dropout deterministic across SAM's TWO forward passes. Otherwise pass1
    (which defines the ascent e(w)) and pass2 (which provides the update gradient) use DIFFERENT random masks
    -> the update is taken at w+e(w) for a different sub-network than e(w) was computed for (variance, partial
    SAM defeat). Putting Dropout in eval (identity) for both passes makes the two passes consistent."""
    for m in model.modules():
        if isinstance(m, torch.nn.modules.dropout._DropoutNd):
            m.train(train_mode)


def train_one_epoch(model, dataloader, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    use_sam = isinstance(optimizer, SAM)
    for batch in tqdm(dataloader, desc="Training"):
        if use_sam:
            # ★SAM: fp32 (no AMP) so the ascent gradient is exact. Two forward/backward passes.
            _set_dropout(model, train_mode=False)               # deterministic dropout -> consistent 2 passes
            _bn_running_stats(model, enable=True)
            loss = model(batch)["sdf_loss"]                      # pass 1 @ w  (updates BN stats)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.first_step(zero_grad=True)                 # -> w + e(w)
            _bn_running_stats(model, enable=False)               # freeze BN on pass 2
            model(batch)["sdf_loss"].backward()                 # pass 2 @ w+e(w) (same dropout = none)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.second_step(zero_grad=True)               # restore w, base step
            _bn_running_stats(model, enable=True)
            _set_dropout(model, train_mode=True)                 # restore dropout for the next iter
            total_loss += loss.item()
        else:
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                loss = model(batch)["sdf_loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
    return total_loss / len(dataloader)

@torch.no_grad()
def evaluate_model(model, dataloader, device):
    model.eval()
    total_se = 0.0
    total_points = 0
    total_loss = 0.0

    for batch in tqdm(dataloader, desc="Evaluating"):
        with torch.amp.autocast('cuda'):
            output = model(batch)
            sdf = output["sdf"]
            loss = output["sdf_loss"]

        total_loss += loss.item()

        B = sdf.size(0)
        sdf_np = sdf.squeeze(1).cpu().numpy()
        t_seg_tvt = batch["t_seg_tvt"].numpy()
        h_seg_tvt = batch["h_seg_tvt"].numpy()
        orig_tvt = batch["orig_tvt"].numpy()
        orig_len = batch["orig_len"].numpy()
        h_ps = batch["h_ps"].numpy()
        anchor_t_idx = batch["anchor_t_idx"].numpy()

        for b in range(B):
            cost_mat = np.abs(sdf_np[b])
            best_t_idx = viterbi_decode_future(
                cost_mat, anchor_t_idx=int(anchor_t_idx[b]), H_H=Config.H_H, transition_penalty=0.10)
            pred_tvt_H = t_seg_tvt[b][best_t_idx]
            pred_tvt_H_eval = pred_tvt_H.copy()
            pred_tvt_H_eval[:Config.H_H] = h_seg_tvt[b][:Config.H_H]
            o_len = int(orig_len[b]); ps = int(h_ps[b])
            pred_resampled = map_h_to_original(pred_tvt_H_eval, o_len, ps, Config.H_S, Config.H_H, Config.H_F)
            true_tvt = orig_tvt[b][:o_len]
            if ps < o_len - 1:
                eval_pred = pred_resampled[ps + 1:]; eval_true = true_tvt[ps + 1:]
                total_se += np.sum((eval_pred - eval_true)**2)
                total_points += len(eval_true)

    val_loss = total_loss / len(dataloader)
    val_rmse = np.sqrt(total_se / total_points) if total_points > 0 else 0.0
    return val_loss, val_rmse


def get_typewell_hash(well_file, train_dir):
    well_name = well_file.name.split("__")[0]
    typewell_file = train_dir / f"{well_name}{Config.TYPEWELL_SUFFIX}"
    if typewell_file.exists():
        try:
            df = pd.read_csv(typewell_file)
            rounded_gr = np.round(df["GR"].values, 2).tobytes()
            return hashlib.md5(rounded_gr).hexdigest()
        except Exception:
            return well_name
    return well_name


def _resolve_groups_csv(configured):
    """Locate the conservative 54-group typewell CSV from an EXTERNAL source (not embedded in the NB).

    Order: (1) the configured path if it exists; (2) any 'typewell_groups.csv' attached under
    /kaggle/input (so the Kaggle dataset can be named anything); (3) the repo EDA/ dir for local runs.
    Returns the resolved path or None (caller then warns + falls back to the optimistic GR hash).
    """
    import glob
    cands = []
    if configured:
        cands.append(configured)
    cands += sorted(glob.glob("/kaggle/input/**/typewell_groups.csv", recursive=True))
    try:  # repo EDA/ for local runs (_build -> exp060 -> EXP -> repo-root -> EDA)
        cands.append(str(Path(__file__).resolve().parents[3] / "EDA" / "typewell_groups.csv"))
    except Exception:
        pass
    cands += ["EDA/typewell_groups.csv", "../EDA/typewell_groups.csv",
              "../../EDA/typewell_groups.csv", "../../../EDA/typewell_groups.csv"]
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None

@torch.no_grad()
def dump_oof_predictions(well_files, typewell_groups, gkf, device):
    """exp060: reload each fold-best ckpt, predict its HELD-OUT wells, and dump per-1ft OOF.

    Writes:
      OOF_PRED_PATH (parquet): id, well, fold, tvt_pred, tvt_true   (eval-zone rows only)
      OOF_WELL_PATH (csv):     well, fold, rmse, n_eval

    Why: the honest acceptance axis is NOT raw CV but OOF-residual orthogonality to the spatial
    stack (lin2 8.618, exp034/041), and the §6 Stage-1 verification needs per-well RMSE joined with
    the wander x PF-instability 2x2. Both need held-out per-point predictions, produced here.
    """
    point_rows, well_rows = [], []
    for fold, (_tr, val_idx) in enumerate(gkf.split(well_files, groups=typewell_groups)):
        ckpt = f"fold_{fold}_best.pth"
        if not Path(ckpt).exists():
            print(f"[oof] missing {ckpt}, skip fold {fold}"); continue
        model = GeoSteerNet().to(device)
        model.output_type = ["inference"]
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        val_files = [well_files[i] for i in val_idx]
        ds = WellboreSDFDataset(well_files=val_files, is_train=False)
        loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
        for batch in tqdm(loader, desc=f"OOF fold {fold}"):
            with torch.amp.autocast('cuda', enabled=(str(device).startswith('cuda'))):
                sdf = model(batch)["sdf"]
            sdf_np = sdf.squeeze(1).float().cpu().numpy()
            ids = batch["id"]
            t_seg_tvt = batch["t_seg_tvt"].numpy(); h_seg_tvt = batch["h_seg_tvt"].numpy()
            orig_tvt = batch["orig_tvt"].numpy(); orig_len = batch["orig_len"].numpy()
            h_ps = batch["h_ps"].numpy(); anchor = batch["anchor_t_idx"].numpy()
            for b in range(sdf_np.shape[0]):
                best = viterbi_decode_future(np.abs(sdf_np[b]), int(anchor[b]), Config.H_H, 0.10)
                pred_H = t_seg_tvt[b][best].copy()
                pred_H[:Config.H_H] = h_seg_tvt[b][:Config.H_H]
                o_len = int(orig_len[b]); ps = int(h_ps[b])
                pred_orig = map_h_to_original(pred_H, o_len, ps, Config.H_S, Config.H_H, Config.H_F)
                if ps >= o_len - 1:
                    continue
                ep = pred_orig[ps + 1:]; et = orig_tvt[b][:o_len][ps + 1:]
                well = ids[b]
                idxs = np.arange(ps + 1, o_len)
                for j, p, t in zip(idxs, ep, et):
                    point_rows.append((f"{well}_{int(j)}", well, fold, float(p), float(t)))
                rmse = float(np.sqrt(np.mean((ep - et) ** 2))) if len(et) else float('nan')
                well_rows.append((well, fold, rmse, int(len(et))))

    pdf = pd.DataFrame(point_rows, columns=["id", "well", "fold", "tvt_pred", "tvt_true"])
    wdf = pd.DataFrame(well_rows, columns=["well", "fold", "rmse", "n_eval"])
    try:
        pdf.to_parquet(Config.OOF_PRED_PATH, index=False)
        ppath = Config.OOF_PRED_PATH
    except Exception as e:                          # no pyarrow -> csv fallback
        ppath = Config.OOF_PRED_PATH.rsplit(".", 1)[0] + ".csv"
        pdf.to_csv(ppath, index=False)
        print(f"[oof] parquet failed ({e}); wrote {ppath}")
    wdf.to_csv(Config.OOF_WELL_PATH, index=False)
    if len(pdf):
        pooled = float(np.sqrt(np.mean((pdf["tvt_pred"] - pdf["tvt_true"]) ** 2)))
        print(f"[oof] pooled per-1ft OOF RMSE = {pooled:.4f} ft over {len(pdf)} eval points, "
              f"{len(wdf)} wells -> {ppath} / {Config.OOF_WELL_PATH}")
    return pdf, wdf


def run_training():
    train_dir = Path(Config.TRAIN_DIR)
    well_files = sorted(list(train_dir.glob(f"*{Config.HORIZONTAL_SUFFIX}")))
    if not well_files:
        print("No data found in", Config.TRAIN_DIR)
        return

    # exp044: reproducibility + fixed-epoch ablation mode
    _set_seed(Config.SEED)
    n_epochs = int(Config.ABLATION_FIXED_EPOCHS) if Config.ABLATION_FIXED_EPOCHS else Config.EPOCHS
    do_early_stop = Config.EARLY_STOP and not Config.ABLATION_FIXED_EPOCHS

    # exp061: loud config banner so the active arm is never ambiguous.
    print(f"[exp063] STAGE={Config.STAGE!r}  in_channels={Config.in_channels()}  CV_ENABLE={Config.CV_ENABLE}  "
          f"scales={tuple(Config.CV_SCALES)}  use_val={getattr(Config,'CV_USE_VAL',True)}  "
          f"use_dgr={getattr(Config,'CV_USE_DGR',False)}  dgr_sigma={getattr(Config,'CV_DGR_SMOOTH_SIGMA',None)}  "
          f"prior={Config.CV_USE_PRIOR}  aux_w={Config.CV_AUX_W}  fine_horiz={Config.CV_FINE_HORIZ}")
    print(f"[exp063] chain_w={getattr(Config,'CHAIN_W',0.0)} (warmup {getattr(Config,'CHAIN_WARMUP_EPOCHS',0)}ep, "
          f"standardize={getattr(Config,'CHAIN_STANDARDIZE',True)})  selection=best single-epoch hard RMSE")
    print(f"[exp063] USE_SAM={getattr(Config,'USE_SAM',False)}  rho={getattr(Config,'SAM_RHO',None)}  "
          f"adaptive={getattr(Config,'SAM_ADAPTIVE',False)}  "
          f"{'(fp32, 2 fwd/bwd per step)' if getattr(Config,'USE_SAM',False) else '(AMP AdamW)'}")
    if Config.in_channels() == 21:
        print("[exp063] -> BASELINE (cost volume OFF) = exp043/044 parity arm")

    # exp044: honest CV grouping. Read the conservative 54-typewell-group CSV from an EXTERNAL location
    # (a Kaggle dataset / the repo EDA dir) -- resolved by _resolve_groups_csv. Fall back, loudly, to the
    # round(GR,2) md5 hash (groups only exact-GR duplicates -> optimistic) only if no CSV is found.
    _groups_csv = _resolve_groups_csv(Config.USE_TYPEWELL_GROUPS_CSV)
    if _groups_csv:
        _g = pd.read_csv(_groups_csv)
        _wcol = "well" if "well" in _g.columns else ("case" if "case" in _g.columns else _g.columns[0])
        _gcol = "group" if "group" in _g.columns else ("typewell_group" if "typewell_group" in _g.columns else _g.columns[-1])
        _gmap = dict(zip(_g[_wcol], _g[_gcol]))
        typewell_groups = [_gmap.get(f.name.split("__")[0], f.name.split("__")[0]) for f in well_files]
        print(f"CV grouping: 54-group CSV ({_groups_csv}) -> {len(set(typewell_groups))} groups")
    else:
        typewell_groups = [get_typewell_hash(f, train_dir) for f in well_files]
        print("[exp060][WARN] No typewell_groups.csv found (configured path + /kaggle/input + repo EDA all missing). "
              "Falling back to round(GR,2) md5 hash -> OPTIMISTIC CV; OOF acceptance vs lin2 will be biased. "
              "Attach EDA/typewell_groups.csv as a Kaggle dataset for honest CV.")
        print(f"CV grouping: round(GR,2) md5 hash -> {len(set(typewell_groups))} groups (optimistic)")
    gkf = GroupKFold(n_splits=Config.N_FOLDS)

    overall_val_loss = []
    history = {}   # fold(str) -> list of per-epoch metric dicts

    for fold, (train_idx, val_idx) in enumerate(gkf.split(well_files, groups=typewell_groups)):
        print(f"\n{'='*20} Fold {fold} {'='*20}")
        train_files = [well_files[i] for i in train_idx]
        val_files = [well_files[i] for i in val_idx]

        train_ds = WellboreSDFDataset(well_files=train_files, is_train=True)
        val_ds = WellboreSDFDataset(well_files=val_files, is_train=False)

        _gen = torch.Generator(); _gen.manual_seed(Config.SEED + fold)
        train_loader = DataLoader(train_ds, batch_size=Config.BATCH_SIZE, shuffle=True,
                                  num_workers=4, pin_memory=True,
                                  worker_init_fn=_seed_worker, generator=_gen)
        val_loader = DataLoader(val_ds, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

        model = GeoSteerNet().to(Config.DEVICE)
        # ★exp063: SAM wraps AdamW (2 fwd/bwd, flatter minima) when USE_SAM, else plain AdamW.
        if getattr(Config, "USE_SAM", False):
            optimizer = SAM(model.parameters(), torch.optim.AdamW,
                            rho=float(getattr(Config, "SAM_RHO", 0.05)),
                            adaptive=bool(getattr(Config, "SAM_ADAPTIVE", False)),
                            lr=Config.LR, weight_decay=1e-4)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=Config.LR, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=n_epochs)
        scaler = torch.amp.GradScaler('cuda')

        best_rmse = float('inf')         # ★exp063: select on best single-epoch hard Viterbi RMSE (soft-RMSE removed)
        best_epoch = -1
        epochs_no_improve = 0
        fold_hist = []

        for epoch in range(1, n_epochs + 1):
            # ★FIX① chain-weight warmup: ramp CHAIN_W 0 -> full over CHAIN_WARMUP_EPOCHS (model reads CHAIN_W_EFF)
            _warm = int(getattr(Config, "CHAIN_WARMUP_EPOCHS", 0) or 0)
            Config.CHAIN_W_EFF = Config.CHAIN_W * (min(1.0, epoch / _warm) if _warm > 1 else 1.0)

            loss = train_one_epoch(model, train_loader, optimizer, scaler, Config.DEVICE)
            val_loss, val_rmse = evaluate_model(model, val_loader, Config.DEVICE)
            scheduler.step()
            cur_lr = optimizer.param_groups[0]["lr"]

            is_best  = val_rmse < best_rmse
            improved = val_rmse < best_rmse - Config.EARLY_STOP_MIN_DELTA
            status = ""
            if is_best:
                best_rmse = val_rmse
                best_epoch = epoch
                torch.save(model.state_dict(), f"fold_{fold}_best.pth")
                status = " (Best RMSE Saved!)"
            epochs_no_improve = 0 if improved else (epochs_no_improve + 1)

            fold_hist.append({
                "fold": int(fold), "epoch": int(epoch),
                "train_loss": float(loss),
                "val_sdf_loss": float(val_loss),
                "val_rmse": float(val_rmse),
                "chain_w_eff": float(getattr(Config, "CHAIN_W_EFF", Config.CHAIN_W)),
                "lr": float(cur_lr),
                "is_best": bool(is_best),
                "epochs_no_improve": int(epochs_no_improve),
            })

            print(f"Epoch {epoch:02d} | LR: {cur_lr:.2e} | Train Loss: {loss:.4f} | "
                  f"Val Loss (SDF): {val_loss:.4f} | Val RMSE (ft): {val_rmse:.2f}{status}")

            if do_early_stop and epochs_no_improve >= Config.EARLY_STOP_PATIENCE:
                print(f"  >> Early stop @ epoch {epoch}: no val-RMSE gain > "
                      f"{Config.EARLY_STOP_MIN_DELTA} ft for {Config.EARLY_STOP_PATIENCE} epochs. "
                      f"Best = {best_rmse:.2f} @ ep{best_epoch}")
                break

        history[str(fold)] = fold_hist
        overall_val_loss.append(best_rmse)
        print(f"Fold {fold} Best Val RMSE: {best_rmse:.2f} (epoch {best_epoch}, trained {len(fold_hist)} epochs)")

        # dump incrementally: a crash mid-CV still leaves a usable history for plotting
        with open(Config.HISTORY_PATH, "w") as f:
            json.dump(history, f, indent=2)

    print(f"\n{'='*20} Final Results {'='*20}")
    print(f"Average CV RMSE (ft): {np.mean(overall_val_loss):.2f}  [best-epoch, brittle]")
    for k, v in enumerate(overall_val_loss):
        print(f"  Fold {k}: {v:.2f}")
    # exp044: tail-mean over the last <=3 epochs — robust vs the brittle best-epoch RMSE
    tail_rmse = []
    print("Per-fold tail-mean (last<=3 epochs):")
    for k in range(len(overall_val_loss)):
        recs = history.get(str(k), [])
        if recs:
            t = recs[-3:]
            tr_ = float(np.mean([r["val_rmse"] for r in t]))
            ts_ = float(np.mean([r["val_sdf_loss"] for r in t]))
            tail_rmse.append(tr_)
            print(f"  Fold {k}: tail-RMSE {tr_:.2f} | tail-SDFloss {ts_:.4f}")
    if tail_rmse:
        print(f"Average tail-mean CV RMSE (ft): {np.mean(tail_rmse):.2f}")

    with open(Config.HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Saved per-epoch history -> {Config.HISTORY_PATH}")

    # exp060: dump held-out OOF (per-1ft preds + per-well RMSE) for the honest acceptance axis
    # (OOF-residual orthogonality to lin2) and the §6 Stage-1 quadrant verification.
    if getattr(Config, "DUMP_OOF", False):
        print(f"\n{'='*20} OOF dump {'='*20}")
        dump_oof_predictions(well_files, typewell_groups, gkf, Config.DEVICE)


if __name__ == "__main__":
    run_training()
