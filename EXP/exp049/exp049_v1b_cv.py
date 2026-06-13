"""
exp049 v1b — bi-encoder + column-InfoNCE  HONEST 773-well CV  (★Kaggle 実行用)

The construct (idea.md / README §0): replace the CNN-SDF 2D-coupled field with a
FACTORIZED bi-encoder — f(i) from typewell-GR only, g(j) from horizontal-GR only —
cost volume C(i,j) = -<f(i),g(j)>/tau, trained with per-column InfoNCE (matched_idx
teacher), decoded LEAK-FREE with anchored Viterbi (idea.md Step 5). v1a (overfit) PASSED:
the factorization fits train to the oracle floor (0.16 ft / hit@2 100%) — README §10.
This is v1b: the REAL test = honest 773-CV OOF, judged NOT on raw CV but on residual
ORTHOGONALITY to the existing spatial stack (lin2 8.618 / gated 8.396) — exp034/041
combiner-invariance. This run produces the GR-only Viterbi MAP OOF (no spatial prior yet;
that is v2). Aliasing wall (exp031/036/037) means it will NOT beat the spatial tier alone;
value = a decorrelated stack-diversity arm + calibrated multi-hypothesis.

Self-contained; based on exp042/cnn_sdf_cv.py (proven honest harness, persistence pooled
== 15.9099 sanity) with ONLY model/loss/decode swapped to the bi-encoder.

────────────────────────────────────────────────────────────────────────
Leak control (unchanged from exp042 cnn_sdf_cv):
 (1) typewell偽装重複 -> typewell-group GroupKFold (54群, EDA/typewell_groups.csv).
 (2) history(既知軌跡)チャンネルは未使用(bi-encoderはGR2本のみ)。decode anchor=PS既知層のみ。
 (3) per-1ft 競技準拠メトリック(ダウンサンプル列予測を1ft評価行へ写像, pooled RMSE)。
 ※ InfoNCE teacher (matched_idx) は SDF target と同格(訓練のみ;val decodeはcostのみ使用)。
────────────────────────────────────────────────────────────────────────
Run (Kaggle GPU):
  python exp049_v1b_cv.py            # CONFIG の FOLDS_TO_RUN を回す
  # 全fold後に aggregate_cv.py 相当 / orthogonality.py で対 lin2 直交性を測る。
出力: OUT_DIR/oof_fold{k}.parquet (well,row_idx,eval_pos,true_tvt,pred_tvt,persist_tvt,typewell_group)
      OUT_DIR/model_fold{k}.pth, foldlog_fold{k}.csv, cv_console.log
"""

import os, glob, time, math
import numpy as np
import pandas as pd

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from scipy.signal import savgol_filter
from sklearn.model_selection import GroupKFold


# ════════════════════════════════════════════════════════════════════════
# CONFIG  ★パスは環境に合わせて
# ════════════════════════════════════════════════════════════════════════
# Kaggle 競技データ(train/ がある場所)
DATA_DIR = "/kaggle/input/rogii-wellbore-geology-prediction"
# 型井グループ対応表(EDA/typewell_groups.csv を dataset 化; 列 case,split,typewell_group)
TYPEWELL_GROUPS_CSV = "/kaggle/input/rogii-aux/typewell_groups.csv"
# ※ META_CSV(meta_df の t_step)は不要になった: t_step は各 typewell の native TVT step を
#   data から直接推定する(infer_t_step, 全773で meta と一致確認済)。Add するデータセットは
#   コンペデータ + typewell_groups.csv の2つだけでよい。
OUT_DIR = "/kaggle/working"

# CV / 学習
N_SPLITS = 5
FOLDS_TO_RUN = [0, 1, 2, 3, 4]    # 1セッションに入らなければ分割可
SEED = 42
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 80
EVAL_EVERY = 5
EARLY_STOP_PATIENCE = 6           # 評価回数(=EVAL_EVERY*6 epoch)改善無で停止
TIME_BUDGET_SEC_PER_FOLD = 7200
NUM_WORKERS = 2

# bi-encoder
EMB_DIM = 64
ENC_CH = 96
TAU = 0.1
LABEL_SIGMA = 2.0                 # rows; 1 row = 0.5 ft -> ±1 ft soft label

# Viterbi decode (idea.md Step 5; anchored, leak-free)
TRANSITION_PENALTY = 0.10         # per typewell-row; v1a best tp ~0.05-0.2 on NLL cost
# Informational per-fold report of val RMSE at alternative tps (does NOT change saved OOF,
# which uses TRANSITION_PENALTY). Reveals decode-tp sensitivity in one Kaggle run.
TP_SWEEP_REPORT = [0.03, 0.05, 0.10, 0.20, 0.50, 1.0]

# Local dry-run: set DEV_SUBSET to an int (e.g. 40) to test plumbing on a small subset
# (採否判断は必ず DEV_SUBSET=None の 773 フルで — CLAUDE.md)。
DEV_SUBSET = None
# ════════════════════════════════════════════════════════════════════════


# ---- 定数(exp042 cnn_sdf_cv と同一)----
H_GR_FILTER = 50
NN_SCALE = 4
T_H = 128
T_F = 128
H_H = 16 * NN_SCALE       # 64
H_F = 768 - H_H           # 704
H_STEP = 48
H_S = H_STEP // NN_SCALE  # 12
HISTORY_CUTOFF = H_H
ANCHOR_FALLBACK = T_H - 1

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


# ════════════════════════════════════════════════════════════════════════
# bi-encoder model (FACTORIZED: f sees typewell only, g sees horizontal only)
#   = v1a biencoder_overfit.py の model、cost_and_loss を inference でも使えるよう拡張
# ════════════════════════════════════════════════════════════════════════
class Branch1D(nn.Module):
    """1D dilated-conv encoder over ONE branch's own axis (within-branch context, RF~31).
    Safe for aliasing preservation (README §0/§10): never sees the other axis."""
    def __init__(self, D=EMB_DIM, ch=ENC_CH, kernel=3, dilations=(1, 2, 4, 8)):
        super().__init__()
        layers, c_in = [], 1
        for d in dilations:
            layers += [nn.Conv1d(c_in, ch, kernel, padding=d * (kernel - 1) // 2, dilation=d),
                       nn.GELU()]
            c_in = ch
        self.body = nn.Sequential(*layers)
        self.proj = nn.Conv1d(ch, D, 1)

    def forward(self, x):                 # x: (B,N) GR
        h = self.body(x.unsqueeze(1))     # (B,ch,N)
        h = self.proj(h).transpose(1, 2)  # (B,N,D)
        return F.normalize(h, dim=-1)     # cosine


class BiEncoder(nn.Module):
    def __init__(self, D=EMB_DIM, ch=ENC_CH, tau=TAU, label_sigma=LABEL_SIGMA):
        super().__init__()
        self.f = Branch1D(D, ch)   # typewell branch
        self.g = Branch1D(D, ch)   # horizontal branch
        self.tau = tau
        self.label_sigma = label_sigma

    @staticmethod
    def _znorm(gr, mask):
        m = mask > 0.5
        cnt = m.sum(1, keepdim=True).clamp_min(1.0)
        mu = (gr * m).sum(1, keepdim=True) / cnt
        var = (((gr - mu) ** 2) * m).sum(1, keepdim=True) / cnt
        return (gr - mu) / var.clamp_min(1e-6).sqrt()

    def forward(self, batch, device, with_loss=True):
        t_gr = batch["t_gr"].to(device).float()
        h_gr = batch["h_gr"].to(device).float()
        t_mask = batch["t_mask"].to(device).float()
        h_mask = batch["h_mask"].to(device).float()

        f = self.f(self._znorm(t_gr, t_mask))                  # (B,T,D)
        g = self.g(self._znorm(h_gr, h_mask))                  # (B,H,D)
        sim = torch.einsum("btd,bhd->bth", f, g) / self.tau    # (B,T,H)

        B, T, H = sim.shape
        row_valid = (t_mask > 0.5)
        NEG = -1.0e4
        logits = sim.masked_fill(~row_valid[:, :, None], NEG)
        logp = F.log_softmax(logits, dim=1)                    # over rows i
        cost = -logp                                            # (B,T,H) >=0 lower=better

        loss = None
        if with_loss:
            matched_idx = batch["matched_idx"].to(device)      # (B,H)
            matched_mask = batch["matched_mask"].to(device).float()
            rows = torch.arange(T, device=device).float()
            center = matched_idx.clamp(0, T - 1).float()
            d2 = (rows[None, :, None] - center[:, None, :]) ** 2
            q = torch.exp(-d2 / (2 * self.label_sigma ** 2))
            q = q.masked_fill(~row_valid[:, :, None], 0.0)
            q = q / q.sum(1, keepdim=True).clamp_min(1e-8)
            ce = -(q * logp).sum(1)                            # (B,H)
            loss = (ce * matched_mask).sum() / matched_mask.sum().clamp_min(1.0)
        return cost, loss


# ════════════════════════════════════════════════════════════════════════
# anchored Viterbi (idea.md Step 5; copied from exp045/_build/infer.py)
# ════════════════════════════════════════════════════════════════════════
def viterbi_decode_future(cost_matrix, anchor_t_idx, H_H_, transition_penalty):
    """Chain-CRF MAP over the eval (future) zone, FORCED to start at the known anchor
    (anchor_t_idx, H_H-1). cost_matrix (T,H) lower=better. Returns path (H,) of rows."""
    T, H = cost_matrix.shape
    dp = np.full((T, H), 1e9, dtype=np.float32)
    pointers = np.zeros((T, H), dtype=np.int32)
    dp[anchor_t_idx, H_H_ - 1] = cost_matrix[anchor_t_idx, H_H_ - 1]
    t_idx = np.arange(T)
    abs_diff = np.abs(t_idx[:, None] - t_idx[None, :])
    for h in range(H_H_, H):
        prev_dp = dp[:, h - 1]
        trans = prev_dp[None, :] + transition_penalty * abs_diff   # (T,T)
        best = np.argmin(trans, axis=1)
        dp[:, h] = cost_matrix[:, h] + trans[t_idx, best]
        pointers[:, h] = best
    path = np.zeros(H, dtype=np.int32)
    path[:H_H_] = anchor_t_idx
    path[-1] = int(np.argmin(dp[:, -1]))
    for h in range(H - 1, H_H_ - 1, -1):
        path[h - 1] = pointers[path[h], h]
    return path


# ════════════════════════════════════════════════════════════════════════
# データ前処理 (exp042 cnn_sdf_cv 忠実 + matched/anchor を追加 export)
# ════════════════════════════════════════════════════════════════════════
def resample_typewell(t_tvt, t_gr, step, target_step=0.5):
    ratio = step / target_step
    if np.isclose(ratio, 1.0):
        return t_tvt, t_gr
    if ratio < 1.0:
        g = int(round(1 / ratio)); n = len(t_tvt); pad = (-n) % g
        if pad:
            t_tvt = np.pad(t_tvt, (0, pad), mode="edge"); t_gr = np.pad(t_gr, (0, pad), mode="edge")
        return t_tvt.reshape(-1, g).mean(1), t_gr.reshape(-1, g).mean(1)
    up = int(round(ratio)); old = np.arange(len(t_tvt))
    new = np.linspace(0, len(t_tvt) - 1, (len(t_tvt) - 1) * up + 1)
    return np.interp(new, old, t_tvt), np.interp(new, old, t_gr)


def _block_avg_segment(seg, target_step, pad_at_end):
    n = len(seg); pad = (-n) % target_step
    if pad_at_end:
        if pad < target_step // 2:
            seg = np.pad(seg, ((0, pad), (0, 0)), mode="edge")
        else:
            seg = seg[:-(target_step - pad)] if (target_step - pad) > 0 else seg
    else:
        if pad < target_step // 2:
            seg = np.pad(seg, ((pad, 0), (0, 0)), mode="edge")
        else:
            seg = seg[(target_step - pad):]
    if len(seg) < target_step:
        return np.zeros((0, seg.shape[1]))
    return seg.reshape(len(seg) // target_step, target_step, -1).mean(1)


def get_crop(n, center, history, future):
    raw0, raw1 = center - history, center + future
    i0, i1 = max(raw0, 0), min(raw1, n)
    return i0, i1, max(0, -raw0), max(0, raw1 - n)


def infer_t_step(t_tvt):
    """型井の native TVT step を data から直接推定(= meta_df の t_step と全773で一致確認済)。
    META_CSV を不要にする。"""
    d = np.abs(np.diff(t_tvt)); d = d[np.isfinite(d) & (d > 0)]
    return float(np.median(d)) if len(d) else 0.5


class WellCache:
    def __init__(self, sample_id, data_dir, t_step=None):
        t = pd.read_csv(os.path.join(data_dir, "train", f"{sample_id}__typewell.csv"))
        t_tvt = t["TVT"].values.astype(float)
        t_gr = t["GR"].astype(float); t_gr = t_gr.fillna(t_gr.mean()).values
        if t_step is None:
            t_step = infer_t_step(t_tvt)   # data から推定(META_CSV 不要)
        self.t_tvt, self.t_gr = resample_typewell(t_tvt, t_gr, step=t_step, target_step=0.5)
        h = pd.read_csv(os.path.join(data_dir, "train", f"{sample_id}__horizontal_well.csv"))
        gr = h["GR"].interpolate().bfill().ffill().values.astype(float)
        self.h_md = h["MD"].values.astype(float)
        self.h_tvt = h["TVT"].values.astype(float)
        self.h_gr_smooth = savgol_filter(gr, H_GR_FILTER, 2)
        notna = h["TVT_input"].notna().values
        self.h_ps0 = int(np.flatnonzero(notna)[-1])
        self.last_known_tvt = float(h["TVT_input"].values[self.h_ps0])
        self.sample_id = sample_id


def build_sample(c: WellCache, offset=0):
    h_ps = int(np.clip(c.h_ps0 + offset, 5, len(c.h_md) - 2))
    before = np.stack([c.h_tvt[:h_ps + 1], c.h_gr_smooth[:h_ps + 1]], 1)
    after = np.stack([c.h_tvt[h_ps + 1:], c.h_gr_smooth[h_ps + 1:]], 1)
    n_after = len(after)
    b = _block_avg_segment(before, H_S, pad_at_end=False)
    a = _block_avg_segment(after, H_S, pad_at_end=True)
    h_tvt0, h_gr0 = b[:, 0], b[:, 1]
    h_tvt1, h_gr1 = a[:, 0], a[:, 1]

    last_tvt = h_tvt0[-1] if len(h_tvt0) else c.last_known_tvt
    last_idx = int(np.abs(c.t_tvt - last_tvt).argmin())
    j0, j1, pl, pr = get_crop(len(c.t_tvt), last_idx + 1, T_H, T_F)
    t_seg_tvt = np.pad(c.t_tvt[j0:j1], (pl, pr))
    t_seg_gr = np.pad(c.t_gr[j0:j1], (pl, pr))
    t_seg_mask = np.pad(np.ones(j1 - j0), (pl, pr))

    j0, j1, pl, pr = get_crop(len(h_tvt0), len(h_tvt0), H_H, 0)
    h_tvt0c = np.pad(h_tvt0[j0:j1], (pl, pr)); h_gr0c = np.pad(h_gr0[j0:j1], (pl, pr))
    h_m0 = np.pad(np.ones(j1 - j0), (pl, pr))
    j0, j1, pl, pr = get_crop(len(h_tvt1), 0, 0, H_F)
    h_tvt1c = np.pad(h_tvt1[j0:j1], (pl, pr)); h_gr1c = np.pad(h_gr1[j0:j1], (pl, pr))
    h_m1 = np.pad(np.ones(j1 - j0), (pl, pr))

    h_seg_tvt = np.concatenate([h_tvt0c, h_tvt1c])
    h_seg_gr = np.concatenate([h_gr0c, h_gr1c])
    h_seg_mask = np.concatenate([h_m0, h_m1])

    # InfoNCE teacher: matched typewell row per column (+ close-match mask)
    diff = np.abs(t_seg_tvt[:, None] - h_seg_tvt[None, :])
    matched = diff.argmin(0).astype(np.int64)
    matched_mask = ((diff.min(0) < 1.0).astype(np.float32)) * h_seg_mask

    # anchor row = valid typewell row closest to last known TVT (PS layer)
    vr = np.where(t_seg_mask > 0.5)[0]
    if len(vr):
        anchor_t_idx = int(vr[np.argmin(np.abs(t_seg_tvt[vr] - c.last_known_tvt))])
    else:
        anchor_t_idx = ANCHOR_FALLBACK

    return {
        "t_gr": t_seg_gr.astype(np.float32), "h_gr": h_seg_gr.astype(np.float32),
        "t_mask": t_seg_mask.astype(np.float32), "h_mask": h_seg_mask.astype(np.float32),
        "matched_idx": matched, "matched_mask": matched_mask.astype(np.float32),
        "t_seg_tvt": t_seg_tvt.astype(np.float32),
        "h_seg_tvt": h_seg_tvt.astype(np.float32),
        "h_m1": h_m1.astype(np.float32), "n_after": n_after, "h_ps": h_ps,
        "anchor_t_idx": anchor_t_idx,
    }


class SDFDataset(Dataset):
    def __init__(self, caches, offsets=(0,)):
        self.items = [(c, o) for c in caches for o in offsets]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        c, o = self.items[idx]
        s = build_sample(c, o)
        return {
            "t_gr": torch.from_numpy(s["t_gr"]), "h_gr": torch.from_numpy(s["h_gr"]),
            "t_mask": torch.from_numpy(s["t_mask"]), "h_mask": torch.from_numpy(s["h_mask"]),
            "matched_idx": torch.from_numpy(s["matched_idx"]),
            "matched_mask": torch.from_numpy(s["matched_mask"]),
        }


# ════════════════════════════════════════════════════════════════════════
# per-1ft 競技準拠メトリック (exp042 写像 + Viterbi decode)
# ════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def predict_well_per_ft(net, c: WellCache, tp=None):
    if tp is None:
        tp = TRANSITION_PENALTY
    s = build_sample(c, offset=0)
    batch = {k: torch.from_numpy(s[k])[None].to(DEVICE)
             for k in ["t_gr", "h_gr", "t_mask", "h_mask"]}
    net.eval()
    cost, _ = net(batch, DEVICE, with_loss=False)
    cost = cost[0].float().cpu().numpy()           # (T,H), invalid rows already large
    # defensive: force invalid typewell rows to large finite so Viterbi avoids them
    t_valid = s["t_mask"] > 0.5
    cost = np.where(t_valid[:, None], cost, 1e7).astype(np.float32)

    path = viterbi_decode_future(cost, int(s["anchor_t_idx"]), H_H, tp)
    t_seg_tvt = s["t_seg_tvt"]
    col_pred_tvt = t_seg_tvt[path]                  # (H,)

    h_m1 = s["h_m1"]
    valid_k = np.where(h_m1 > 0.5)[0]
    if len(valid_k) == 0:
        return None
    col_center_row = valid_k * H_S + (H_S - 1) / 2.0
    col_tvt = col_pred_tvt[H_H + valid_k]

    n_after = s["n_after"]
    row_pos = np.arange(n_after)
    pred_per_row = np.interp(row_pos, col_center_row, col_tvt)

    eval_rows = np.arange(c.h_ps0 + 1, len(c.h_md))
    m = min(len(eval_rows), n_after)
    eval_rows = eval_rows[:m]
    true_tvt = c.h_tvt[eval_rows]
    pred_tvt = pred_per_row[:m]
    persist = np.full(m, c.last_known_tvt)
    eval_pos = np.arange(m)
    return dict(row_idx=eval_rows, true_tvt=true_tvt, pred_tvt=pred_tvt,
                persist_tvt=persist, eval_pos=eval_pos)


def pooled_rmse_over_wells(net, caches, tp=None):
    sq_cnn, sq_per = [], []
    for c in caches:
        r = predict_well_per_ft(net, c, tp=tp)
        if r is None:
            continue
        sq_cnn.append((r["pred_tvt"] - r["true_tvt"]) ** 2)
        sq_per.append((r["persist_tvt"] - r["true_tvt"]) ** 2)
    if not sq_cnn:
        return np.nan, np.nan
    return (float(np.sqrt(np.mean(np.concatenate(sq_cnn)))),
            float(np.sqrt(np.mean(np.concatenate(sq_per)))))


# ════════════════════════════════════════════════════════════════════════
# 学習(1 fold)
# ════════════════════════════════════════════════════════════════════════
def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_fold(fold, train_ids, val_ids, data_dir):
    t0 = time.time()
    print(f"\n===== FOLD {fold}: train={len(train_ids)} val={len(val_ids)} =====", flush=True)
    train_caches = [WellCache(w, data_dir) for w in train_ids]   # t_step は data から推定
    val_caches = [WellCache(w, data_dir) for w in val_ids]

    train_dl = DataLoader(SDFDataset(train_caches), batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, drop_last=True,
                          pin_memory=(DEVICE == "cuda"))

    net = BiEncoder().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best_rmse, best_path = math.inf, os.path.join(OUT_DIR, f"model_fold{fold}.pth")
    log_rows, since_improve = [], 0

    for epoch in range(EPOCHS):
        net.train(); losses = []
        for batch in train_dl:
            _, loss = net(batch, DEVICE, with_loss=True)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); losses.append(loss.item())
        sched.step()
        train_loss = float(np.mean(losses)) if losses else np.nan

        elapsed = time.time() - t0
        over_budget = elapsed > TIME_BUDGET_SEC_PER_FOLD
        if (epoch % EVAL_EVERY == 0) or (epoch == EPOCHS - 1) or over_budget:
            val_rmse, val_per = pooled_rmse_over_wells(net, val_caches)
            log_rows.append(dict(epoch=epoch, train_loss=train_loss,
                                 val_per1ft_rmse=val_rmse, persist_rmse=val_per,
                                 elapsed_sec=round(elapsed)))
            star = ""
            if val_rmse < best_rmse - 1e-4:
                best_rmse = val_rmse; since_improve = 0
                torch.save(net.state_dict(), best_path); star = " *best*"
            else:
                since_improve += 1
            print(f"  [f{fold} ep{epoch:03d}] InfoNCE {train_loss:.4f} "
                  f"val_per1ft {val_rmse:.3f} (persist {val_per:.3f}) {elapsed:.0f}s{star}",
                  flush=True)
            if since_improve >= EARLY_STOP_PATIENCE:
                print(f"  [f{fold}] early stop (no improve x{EARLY_STOP_PATIENCE})", flush=True)
                break
        if over_budget:
            print(f"  [f{fold}] TIME_BUDGET reached ({elapsed:.0f}s)", flush=True)
            break

    pd.DataFrame(log_rows).to_csv(os.path.join(OUT_DIR, f"foldlog_fold{fold}.csv"), index=False)

    net.load_state_dict(torch.load(best_path, map_location=DEVICE))

    # informational: decode-tp sensitivity on this fold's val (saved OOF still uses TRANSITION_PENALTY)
    if TP_SWEEP_REPORT:
        msg = []
        for tp in TP_SWEEP_REPORT:
            vr, vp = pooled_rmse_over_wells(net, val_caches, tp=tp)
            msg.append(f"tp={tp}:{vr:.3f}")
        print(f"  [f{fold}] val tp-sweep -> {'  '.join(msg)} (persist {vp:.3f})", flush=True)

    rows = []
    for c, w in zip(val_caches, val_ids):
        r = predict_well_per_ft(net, c)
        if r is None:
            print(f"  WARN: well {w} produced no eval rows", flush=True); continue
        rows.append(pd.DataFrame(dict(
            well=w, fold=fold, row_idx=r["row_idx"], eval_pos=r["eval_pos"],
            true_tvt=r["true_tvt"], pred_tvt=r["pred_tvt"], persist_tvt=r["persist_tvt"])))
    return pd.concat(rows, ignore_index=True), best_rmse


# ════════════════════════════════════════════════════════════════════════
# main
# ════════════════════════════════════════════════════════════════════════
def resolve_paths():
    """Make DATA_DIR / TYPEWELL_GROUPS_CSV robust to varying Kaggle mounts."""
    global DATA_DIR, TYPEWELL_GROUPS_CSV
    if not os.path.isdir(os.path.join(DATA_DIR, "train")):
        cands = ["/kaggle/input/rogii-wellbore-geology-prediction",
                 "/kaggle/input/competitions/rogii-wellbore-geology-prediction"]
        cands += [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/train", recursive=True)]
        for c in cands:
            if os.path.isdir(os.path.join(c, "train")):
                DATA_DIR = c; break
    if not os.path.isfile(TYPEWELL_GROUPS_CSV):
        hits = glob.glob("/kaggle/input/**/typewell_groups.csv", recursive=True)
        if hits:
            TYPEWELL_GROUPS_CSV = hits[0]
    print(f"DATA_DIR={DATA_DIR}\nGROUPS={TYPEWELL_GROUPS_CSV}", flush=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    set_seed(SEED)
    print(f"DEVICE={DEVICE} torch={torch.__version__}", flush=True)
    resolve_paths()

    hw = sorted(glob.glob(os.path.join(DATA_DIR, "train", "*__horizontal_well.csv")))
    train_wells = [os.path.basename(f).split("__")[0] for f in hw]
    print(f"train wells found: {len(train_wells)}", flush=True)

    g = pd.read_csv(TYPEWELL_GROUPS_CSV)
    gcol = "typewell_group" if "typewell_group" in g.columns else "group"
    ccol = "case" if "case" in g.columns else "well"
    w2g = dict(zip(g[ccol], g[gcol]))
    missing = [w for w in train_wells if w not in w2g]
    if missing:
        raise RuntimeError(f"{len(missing)} wells not in groups csv (e.g. {missing[:3]})")

    # t_step は各 typewell の native TVT step を data から推定する(WellCache内)。META_CSV 不要。

    if DEV_SUBSET:
        # stratified-ish small subset for plumbing dry-run only
        rng = np.random.RandomState(0)
        idx = rng.permutation(len(train_wells))[:DEV_SUBSET]
        train_wells = [train_wells[i] for i in idx]
        print(f"[DEV] subset -> {len(train_wells)} wells", flush=True)

    wells = np.array(train_wells)
    groups = np.array([w2g[w] for w in train_wells])
    print(f"typewell groups: {len(set(groups))}", flush=True)

    gkf = GroupKFold(n_splits=N_SPLITS)
    folds = list(gkf.split(wells, groups=groups, y=None))

    for fold, (tr, va) in enumerate(folds):
        if fold not in FOLDS_TO_RUN:
            continue
        oof, best = train_one_fold(fold, wells[tr].tolist(), wells[va].tolist(), DATA_DIR)
        oof["typewell_group"] = oof["well"].map(w2g)
        out = os.path.join(OUT_DIR, f"oof_fold{fold}.parquet")
        oof.to_parquet(out, index=False)
        cnn = float(np.sqrt(np.mean((oof.pred_tvt - oof.true_tvt) ** 2)))
        per = float(np.sqrt(np.mean((oof.persist_tvt - oof.true_tvt) ** 2)))
        print(f"  FOLD {fold} OOF saved: {out}  per-1ft pooled RMSE bi-encoder={cnn:.3f} "
              f"persist={per:.3f}  ({len(oof)} rows)", flush=True)

    # if all folds present, print combined honest CV + persistence sanity (==15.9099 on 773)
    parts = [pd.read_parquet(os.path.join(OUT_DIR, f"oof_fold{k}.parquet"))
             for k in range(N_SPLITS) if os.path.isfile(os.path.join(OUT_DIR, f"oof_fold{k}.parquet"))]
    if len(parts) == N_SPLITS:
        allo = pd.concat(parts, ignore_index=True)
        cnn = float(np.sqrt(np.mean((allo.pred_tvt - allo.true_tvt) ** 2)))
        per = float(np.sqrt(np.mean((allo.persist_tvt - allo.true_tvt) ** 2)))
        print(f"\n=== HONEST 773-CV (pooled per-1ft) ===")
        print(f"  bi-encoder Viterbi MAP : {cnn:.4f}")
        print(f"  persistence (sanity)   : {per:.4f}  (must be 15.9099 on full 773)")
        print(f"  rows: {len(allo)}", flush=True)
        allo.to_parquet(os.path.join(OUT_DIR, "oof_all.parquet"), index=False)
    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
