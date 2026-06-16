# infer.py
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from dataset import WellboreSDFDataset, resample_horizontal_by_step, resample_typewell_by_step, get_crop_index_and_pad_1d
from model import GeoSteerNet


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
    """
    Maps the padded H-bins back to their exact original indices
    relative to the anchor split point (h_ps).
    """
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


def run_inference():
    test_dir = Path(Config.TEST_DIR)
    well_files = sorted(list(test_dir.glob(f"*{Config.HORIZONTAL_SUFFIX}")))
    if not well_files:
        print("No test data found.")
        return

    models = []
    for fold in range(Config.N_FOLDS):
        model_path = f"fold_{fold}_best.pth"
        if not Path(model_path).exists():
            continue
        model = GeoSteerNet().to(Config.DEVICE)
        model.output_type = ["inference"] # We need SDF only
        model.load_state_dict(torch.load(model_path, map_location=Config.DEVICE))
        model.eval()
        models.append(model)
        print(f"Loaded {model_path}")

    if not models:
        print("No models loaded. Exiting.")
        return
    print(f"Loaded {len(models)} models for ensemble.\n")

    submission_data = []

    for well_file in tqdm(well_files, desc="Inference"):
        well_name = well_file.name.split("__")[0]
        df = pd.read_csv(well_file)

        typewell_path = well_file.parent / f"{well_name}{Config.TYPEWELL_SUFFIX}"
        if not typewell_path.exists():
            print(f"Typewell missing for {well_name}. Skipping.")
            continue

        dataset = WellboreSDFDataset(well_files=[well_file], is_train=False)
        loader = DataLoader(dataset, batch_size=1, shuffle=False)

        # We assume batch size 1 exactly for inference loops
        for batch in loader:
            with torch.no_grad():
                fold_sdfs = []
                for model in models:
                    with torch.amp.autocast('cuda'):
                        output = model(batch)
                    # output["sdf"] shape: [B, 1, T, H]
                    fold_sdfs.append(output["sdf"].cpu().numpy())

                # Average SDF natively across folds
                avg_sdf = np.mean(fold_sdfs, axis=0) # [1, 1, T, H]
                avg_sdf = avg_sdf[0, 0] # [T, H]

                # Map typewell indices
                h = df
                t = pd.read_csv(typewell_path)
                t_tvt, t_feat = resample_typewell_by_step(t, target_step=0.5)
                h_tvt0, h_tvt1, h_feat0, h_feat1 = resample_horizontal_by_step(h, target_step=dataset.H_S, offset=0)

                last_tvt = h_tvt0[-1] if len(h_tvt0) > 0 else t_tvt[len(t_tvt)//2]
                last_idx = np.abs(t_tvt - last_tvt).argmin()
                j0, j1, pad_left, pad_right = get_crop_index_and_pad_1d(
                    len(t_tvt), last_idx+1, history=Config.T_H, future=Config.T_F)
                
                t_seg_tvt = np.pad(t_tvt[j0:j1], (pad_left, pad_right), mode="edge")

                # FIXED Derive sequence path using anchor-constrained Viterbi decoding
                anchor_t_idx = Config.T_H - 1
                best_t_idx = viterbi_decode_future(
                    np.abs(avg_sdf), 
                    anchor_t_idx=anchor_t_idx, 
                    H_H=Config.H_H, 
                    transition_penalty=0.10
                )

                # Pred TVT per H step
                pred_tvt_H = t_seg_tvt[best_t_idx]

                # FIXED Overwrite history portion with known resampled true history values
                h_seg_tvt = batch["h_seg_tvt"].numpy()[0]
                pred_tvt_H_eval = pred_tvt_H.copy()
                pred_tvt_H_eval[:Config.H_H] = h_seg_tvt[:Config.H_H]

                # Project H prediction space back to original sequence length
                if "TVT_input" in df.columns and df["TVT_input"].notna().sum() > 0:
                    h_ps = int(np.flatnonzero(df["TVT_input"].notna().values)[-1])
                else: 
                    h_ps = len(df) // 2

                # FIXED Exact coordinate mapping (prevents coordinate shifting)
                pred_resampled = map_h_to_original(
                    pred_tvt_H_eval, 
                    o_len=len(df), 
                    h_ps=h_ps, 
                    H_S=dataset.H_S, 
                    H_H=Config.H_H, 
                    H_F=Config.H_F
                )

                # Overwrite NaN indices
                final_tvt = df["TVT_input"].values.copy().astype(np.float64)
                if "TVT_input" not in df.columns:
                    final_tvt = np.full(len(df), np.nan)

                # Use model predictions for NaN
                for idx in range(len(df)):
                    if np.isnan(final_tvt[idx]):
                        final_tvt[idx] = pred_resampled[idx]

                # Only submit evaluation zone rows
                for idx in range(len(df)):
                    if np.isnan(df.iloc[idx]["TVT_input"] if "TVT_input" in df.columns else np.nan):
                        submission_data.append({
                            "id": f"{well_name}_{idx}",
                            "tvt": float(final_tvt[idx])
                        })

    sub_df = pd.DataFrame(submission_data)
    sub_df.to_csv("submission.csv", index=False)
    print(sub_df)
    print(f"\nDone: {len(sub_df)} rows")
    print("Submission saved to submission.csv")


if __name__ == "__main__":
    run_inference()
