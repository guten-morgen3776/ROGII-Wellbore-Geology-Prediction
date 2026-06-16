"""
exp064 — デコーダ + 採点ハーネス（学習なし、SDFキャッシュ上で動く）

- viterbi_decode_future / map_h_to_original : infer.py からの厳密移植（Gate A 再現用）
- beam_decode_future                        : PF風ビーム（Step2 で実装, 別ファイル beam.py を import）
- score_all(decode_fn, **kw)                : cache/ の全(or 指定)井を decode → per-well/pooled RMSE

採点は dump_oof_predictions と同一手順:
    pred_H = t_seg_tvt[best]; pred_H[:H_H] = h_seg_tvt[:H_H]
    pred_orig = map_h_to_original(...)
    ep = pred_orig[ps+1:]; et = orig_tvt[ps+1:]; rmse = sqrt(mean((ep-et)^2))

実行(Gate A):
    EXP/exp008/.venv/bin/python decode.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
SNAP = REPO / "EXP/exp063/results-14"
CACHE = REPO / "EXP/exp064/cache"
sys.path.insert(0, str(SNAP))
from config import Config  # noqa: E402

H_H = Config.H_H      # 64
H_F = Config.H_F      # 704
H_S = Config.H_S      # 16
T_H = Config.T_H      # 128


# ----------------------------------------------------------------------------------
# 現行デコーダ（infer.py 厳密移植）— Gate A 用
# ----------------------------------------------------------------------------------
def viterbi_decode_future(cost_matrix, anchor_t_idx, H_H, transition_penalty=0.10):
    T, H = cost_matrix.shape
    dp = np.full((T, H), 1e9, dtype=np.float32)
    pointers = np.zeros((T, H), dtype=np.int32)
    dp[anchor_t_idx, H_H - 1] = cost_matrix[anchor_t_idx, H_H - 1]
    t_idx = np.arange(T)
    abs_diff = np.abs(t_idx[:, None] - t_idx[None, :])
    for h in range(H_H, H):
        prev_dp = dp[:, h - 1]
        trans_costs = prev_dp[None, :] + transition_penalty * abs_diff
        min_costs_idx = np.argmin(trans_costs, axis=1)
        dp[:, h] = cost_matrix[:, h] + trans_costs[t_idx, min_costs_idx]
        pointers[:, h] = min_costs_idx
    path = np.zeros(H, dtype=np.int32)
    path[:H_H] = anchor_t_idx
    path[-1] = np.argmin(dp[:, -1])
    for h in range(H - 1, H_H - 1, -1):
        path[h - 1] = pointers[path[h], h]
    return path


def map_h_to_original(pred_tvt_H, o_len, h_ps, H_S, H_H, H_F):
    centers, vals = [], []
    for k in range(H_H):
        h_idx = H_H - 1 - k
        centers.append(h_ps - k * H_S - (H_S - 1) / 2.0)
        vals.append(pred_tvt_H[h_idx])
    for k in range(H_F):
        h_idx = H_H + k
        centers.append(h_ps + 1 + k * H_S + (H_S - 1) / 2.0)
        vals.append(pred_tvt_H[h_idx])
    centers = np.array(centers)
    vals = np.array(vals)
    sort_idx = np.argsort(centers)
    centers = centers[sort_idx]
    vals = vals[sort_idx]
    return np.interp(np.arange(o_len), centers, vals)


# ----------------------------------------------------------------------------------
# 採点ハーネス
# ----------------------------------------------------------------------------------
def _decode_one(npz, decode_fn, want_path=False, **kw):
    """1井 decode → 元系列の予測TVT + 採点入力。decode_fn は path[H](型井index, float可) を返す。
    weighted-mean 等で直接 TVT を返すデコーダは戻り値に 'pred_tvt_H' を含めてもよい(後で対応)。"""
    sdf = npz["sdf"].astype(np.float32)
    cost = np.abs(sdf)
    anchor = int(npz["anchor_t_idx"])
    t_seg_tvt = npz["t_seg_tvt"]
    h_seg_tvt = npz["h_seg_tvt"]

    out = decode_fn(cost, anchor, H_H, npz=npz, **kw)
    # decode_fn は (a) path[H] (int/float型井index) か (b) ("tvt", pred_tvt_H[H]) を返す
    if isinstance(out, tuple) and out and out[0] == "tvt":
        pred_H = out[1].astype(np.float64).copy()
    else:
        path = out
        # float index 可 → t_seg_tvt を線形補間でサンプル（weighted-mean の連続index対応）
        pred_H = np.interp(np.asarray(path, dtype=np.float64),
                           np.arange(len(t_seg_tvt)), t_seg_tvt)
    pred_H[:H_H] = h_seg_tvt[:H_H]
    o_len = len(npz["orig_tvt"])
    ps = int(npz["h_ps"])
    pred_orig = map_h_to_original(pred_H, o_len, ps, H_S, H_H, H_F)
    return pred_orig, ps, o_len, npz["orig_tvt"]


def score_all(decode_fn, wells=None, verbose=False, **kw):
    files = sorted(CACHE.glob("*.npz")) if wells is None else [CACHE / f"{w}.npz" for w in wells]
    rows, all_pred, all_true, all_pers = [], [], [], []
    for f in files:
        if not f.exists():
            continue
        npz = np.load(f)
        pred_orig, ps, o_len, orig_tvt = _decode_one(npz, decode_fn, **kw)
        if ps >= o_len - 1:
            continue
        ep = pred_orig[ps + 1:]
        et = orig_tvt[ps + 1:]
        pers = np.full_like(et, orig_tvt[ps])
        rmse = float(np.sqrt(np.mean((ep - et) ** 2))) if len(et) else float("nan")
        rmse_pers = float(np.sqrt(np.mean((pers - et) ** 2))) if len(et) else float("nan")
        rows.append((f.stem, int(npz["fold"]), rmse, rmse_pers, len(et)))
        all_pred.append(ep)
        all_true.append(et)
        all_pers.append(pers)
    df = pd.DataFrame(rows, columns=["well", "fold", "rmse", "rmse_pers", "n_eval"])
    P = np.concatenate(all_pred)
    Tt = np.concatenate(all_true)
    Pe = np.concatenate(all_pers)
    pooled = float(np.sqrt(np.mean((P - Tt) ** 2)))
    pooled_pers = float(np.sqrt(np.mean((Pe - Tt) ** 2)))
    return df, pooled, pooled_pers


def load_all(wells=None):
    """cache の npz を全てメモリ展開（sweep 高速化: 以後 IO 無しで decode を反復）。"""
    files = sorted(CACHE.glob("*.npz")) if wells is None else [CACHE / f"{w}.npz" for w in wells]
    data = []
    for f in files:
        if not f.exists():
            continue
        z = np.load(f)
        d = {k: z[k] for k in z.files}
        d["__well__"] = f.stem
        data.append(d)
    return data


def score_preloaded(decode_fn, data, **kw):
    rows, all_pred, all_true, all_pers = [], [], [], []
    for npz in data:
        pred_orig, ps, o_len, orig_tvt = _decode_one(npz, decode_fn, **kw)
        if ps >= o_len - 1:
            continue
        ep = pred_orig[ps + 1:]
        et = orig_tvt[ps + 1:]
        pers = np.full_like(et, orig_tvt[ps])
        rmse = float(np.sqrt(np.mean((ep - et) ** 2))) if len(et) else float("nan")
        rmse_pers = float(np.sqrt(np.mean((pers - et) ** 2))) if len(et) else float("nan")
        rows.append((npz["__well__"], int(npz["fold"]), rmse, rmse_pers, len(et)))
        all_pred.append(ep)
        all_true.append(et)
        all_pers.append(pers)
    df = pd.DataFrame(rows, columns=["well", "fold", "rmse", "rmse_pers", "n_eval"])
    P = np.concatenate(all_pred)
    Tt = np.concatenate(all_true)
    Pe = np.concatenate(all_pers)
    return df, float(np.sqrt(np.mean((P - Tt) ** 2))), float(np.sqrt(np.mean((Pe - Tt) ** 2)))


def gate_a():
    """現行 Viterbi で cache をデコード → results-14 OOF と照合。"""
    df, pooled, pooled_pers = score_all(
        lambda cost, anchor, hh, npz=None: viterbi_decode_future(cost, anchor, hh, 0.10))
    print(f"[GateA] n_wells={len(df)}  viterbi pooled={pooled:.4f}  persistence pooled={pooled_pers:.4f}")
    print(f"[GateA] per-fold mean RMSE: "
          + "  ".join(f"f{k}={g.rmse.mean():.3f}" for k, g in df.groupby('fold')))

    ref_path = SNAP / "oof_per_well_rmse.csv"
    if ref_path.exists():
        ref = pd.read_csv(ref_path)[["well", "rmse"]].rename(columns={"rmse": "rmse_ref"})
        m = df.merge(ref, on="well", how="inner")
        if len(m):
            corr = m["rmse"].corr(m["rmse_ref"])
            mad = (m["rmse"] - m["rmse_ref"]).abs().mean()
            print(f"[GateA] vs results-14 OOF ({len(m)} wells): per-well corr={corr:.5f}  mean|Δrmse|={mad:.4f}")
    df.to_csv(REPO / "EXP/exp064/out_gate_a.csv", index=False)
    return df, pooled, pooled_pers


if __name__ == "__main__":
    (REPO / "EXP/exp064/out").mkdir(exist_ok=True)
    gate_a()
