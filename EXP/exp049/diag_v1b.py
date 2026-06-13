"""Diagnose v1b 'val >> persistence' symptom: is it (1) cost volume not generalizing
(aliasing wall), (2) Viterbi drift (fixable tp), or (3) a train/val bug?

Trains a real held-out fold locally and decomposes val error:
  - persistence (anchor)
  - per-column ARGMIN val RMSE (decode-free; reflects the cost volume directly)
  - Viterbi val RMSE over tp sweep (does strong tp -> persistence?)
  - TRAIN vs VAL per-column hit@2 (the generalization gap OF THE COST VOLUME itself)
Decisive reads:
  * val hit@2 low (~argmin val RMSE high) -> cost volume does NOT generalize = WALL.
  * val hit@2 high but Viterbi >> argmin -> decode/tp drift (fixable).
  * tp=large -> ~persistence -> the volume is ~flat on val (no signal beyond persistence).
"""
import os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp049_v1b_cv as M

REPO = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
M.DATA_DIR = f"{REPO}/input"
M.TYPEWELL_GROUPS_CSV = f"{REPO}/EDA/typewell_groups.csv"
M.NUM_WORKERS = 0
DEVICE = M.DEVICE

import pandas as pd
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader

EPOCHS = 60
EVAL_EVERY = 15
N_SUBSET = 200
TPS = [0.05, 0.1, 0.3, 1.0, 3.0]


def predict_argmin_per_ft(net, c):
    """Decode-free per-1ft via per-column argmin of the cost volume (no Viterbi)."""
    s = M.build_sample(c, 0)
    batch = {k: torch.from_numpy(s[k])[None].to(DEVICE) for k in ["t_gr", "h_gr", "t_mask", "h_mask"]}
    net.eval()
    with torch.no_grad():
        cost, _ = net(batch, DEVICE, with_loss=False)
    cost = cost[0].float().cpu().numpy()
    t_valid = s["t_mask"] > 0.5
    cost = np.where(t_valid[:, None], cost, 1e7)
    col_layer = cost.argmin(0)                      # (H,)
    t_seg_tvt = s["t_seg_tvt"]; col_pred_tvt = t_seg_tvt[col_layer]
    h_m1 = s["h_m1"]; valid_k = np.where(h_m1 > 0.5)[0]
    if len(valid_k) == 0:
        return None
    col_center_row = valid_k * M.H_S + (M.H_S - 1) / 2.0
    col_tvt = col_pred_tvt[M.H_H + valid_k]
    n_after = s["n_after"]; row_pos = np.arange(n_after)
    pred_per_row = np.interp(row_pos, col_center_row, col_tvt)
    eval_rows = np.arange(c.h_ps0 + 1, len(c.h_md)); m = min(len(eval_rows), n_after)
    true = c.h_tvt[eval_rows[:m]]; pred = pred_per_row[:m]
    persist = np.full(m, c.last_known_tvt)
    return pred, true, persist


def pooled_argmin(net, caches):
    sc, sp = [], []
    for c in caches:
        r = predict_argmin_per_ft(net, c)
        if r is None:
            continue
        pred, true, per = r
        sc.append((pred - true) ** 2); sp.append((per - true) ** 2)
    return (float(np.sqrt(np.mean(np.concatenate(sc)))) if sc else np.nan,
            float(np.sqrt(np.mean(np.concatenate(sp)))) if sp else np.nan)


def hit_rate(net, caches, band=2):
    """per-column (future, close-GT) argmin within +/-band of matched_idx."""
    hit, tot = 0, 0
    net.eval()
    for c in caches:
        s = M.build_sample(c, 0)
        batch = {k: torch.from_numpy(s[k])[None].to(DEVICE) for k in ["t_gr", "h_gr", "t_mask", "h_mask"]}
        with torch.no_grad():
            cost, _ = net(batch, DEVICE, with_loss=False)
        cost = cost[0].float().cpu().numpy()
        t_valid = s["t_mask"] > 0.5
        cost = np.where(t_valid[:, None], cost, 1e7)
        argrow = cost.argmin(0)
        mi = s["matched_idx"]; mm = s["matched_mask"]
        H = cost.shape[1]
        for j in range(M.H_H, H):
            if mm[j] > 0.5:
                tot += 1
                if abs(int(argrow[j]) - int(mi[j])) <= band:
                    hit += 1
    return (hit / tot) if tot else np.nan, tot


def topk_hit_rate(net, caches, ks=(1, 3, 5, 10), band=2, nms=5):
    """Is matched_idx within +/-band of ANY of the top-k cost VALLEYS (greedy NMS)?
    Tests whether the true row is PRESERVED among preserved valleys (v2 premise),
    even if the global argmin misses it."""
    kmax = max(ks)
    counts = {k: 0 for k in ks}
    tot = 0
    net.eval()
    for c in caches:
        s = M.build_sample(c, 0)
        batch = {k_: torch.from_numpy(s[k_])[None].to(DEVICE) for k_ in ["t_gr", "h_gr", "t_mask", "h_mask"]}
        with torch.no_grad():
            cost, _ = net(batch, DEVICE, with_loss=False)
        cost = cost[0].float().cpu().numpy()
        t_valid = s["t_mask"] > 0.5
        cost = np.where(t_valid[:, None], cost, 1e18)
        mi = s["matched_idx"]; mm = s["matched_mask"]; H = cost.shape[1]; T = cost.shape[0]
        for j in range(M.H_H, H):
            if mm[j] <= 0.5:
                continue
            tot += 1
            col = cost[:, j].copy()
            picks = []
            for _ in range(kmax):
                r = int(np.argmin(col))
                picks.append(r)
                lo, hi = max(0, r - nms), min(T, r + nms + 1)
                col[lo:hi] = 1e18
            true = int(mi[j])
            for k in ks:
                if any(abs(p - true) <= band for p in picks[:k]):
                    counts[k] += 1
    return {k: (counts[k] / tot if tot else np.nan) for k in ks}, tot


def main():
    g = pd.read_csv(M.TYPEWELL_GROUPS_CSV)
    w2g = dict(zip(g.case, g.typewell_group))
    import glob
    allw = [os.path.basename(f).split("__")[0]
            for f in sorted(glob.glob(f"{M.DATA_DIR}/train/*__horizontal_well.csv"))]
    rng = np.random.RandomState(0)
    sub = [allw[i] for i in rng.permutation(len(allw))[:N_SUBSET]]
    groups = np.array([w2g[w] for w in sub]); sub = np.array(sub)
    tr, va = next(iter(GroupKFold(5).split(sub, groups=groups)))
    train_ids, val_ids = sub[tr].tolist(), sub[va].tolist()
    print(f"train={len(train_ids)} val={len(val_ids)} (held-out groups) device={DEVICE}", flush=True)

    train_caches = [M.WellCache(w, M.DATA_DIR) for w in train_ids]
    val_caches = [M.WellCache(w, M.DATA_DIR) for w in val_ids]
    dl = DataLoader(M.SDFDataset(train_caches), batch_size=32, shuffle=True, num_workers=0, drop_last=True)

    net = M.BiEncoder().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    t0 = time.time()
    for ep in range(EPOCHS):
        net.train(); ls = []
        for batch in dl:
            _, loss = net(batch, DEVICE, with_loss=True)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); ls.append(loss.item())
        sched.step()
        if ep % EVAL_EVERY == 0 or ep == EPOCHS - 1:
            tr_hit, _ = hit_rate(net, train_caches[:40])
            va_hit, _ = hit_rate(net, val_caches)
            arg_v, per = pooled_argmin(net, val_caches)
            vit = {}
            for tp in TPS:
                vr, _ = M.pooled_rmse_over_wells(net, val_caches, tp=tp)
                vit[tp] = vr
            vit_s = "  ".join(f"tp{tp}:{vit[tp]:.2f}" for tp in TPS)
            print(f"ep{ep:3d} InfoNCE{np.mean(ls):.3f} | persist{per:.2f} | "
                  f"argmin_val{arg_v:.2f} | Viterbi[{vit_s}] | "
                  f"hit@2 train{tr_hit*100:.0f}% val{va_hit*100:.0f}% | {time.time()-t0:.0f}s", flush=True)
    # ★decisive: is the true row PRESERVED among top-k valleys on val? (v2 premise)
    tk_tr, _ = topk_hit_rate(net, train_caches[:40])
    tk_va, ntot = topk_hit_rate(net, val_caches)
    print(f"\n=== top-k valley hit@2 (true row preserved among k deepest valleys) ===")
    print(f"  TRAIN: " + "  ".join(f"top{k}:{tk_tr[k]*100:.0f}%" for k in tk_tr))
    print(f"  VAL  : " + "  ".join(f"top{k}:{tk_va[k]*100:.0f}%" for k in tk_va) + f"   (n={ntot})")
    print(f"  chance(top1,±2 over ~256 valid rows) ~= {5/256*100:.1f}%", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
