"""
exp042 — CNN-SDF の honest 773-well CV(リークフリー学習&検証) ★Kaggle 実行用

公開NB pub_nb/cnn-sdf-example.ipynb の CNN-SDF アプローチ(型井GR×水平GR の 2D相関
パネルから SDF を画像回帰)を、**773 train 井で honest CV**するための自己完結スクリプト。
提供済みチェックポイント(00007913.pth)は使わず、各 fold を**ゼロから学習**して OOF を作る。

────────────────────────────────────────────────────────────────────────
★リーク対策(このコンペ固有の3点を全て封じている)
────────────────────────────────────────────────────────────────────────
 (1) 型井の偽装重複 → **typewell-group GroupKFold**。
     776ケースは実質54群のユニーク型井(深度窓+データムシフトで偽装重複,
     docs/typewell_duplication.md)。同一型井が train/val に跨ると、本モデルは型井GRを
     直接入力に使うため激しくリークする。EDA/typewell_groups.csv の typewell_group(54群)
     を groups にして GroupKFold で分離する(share_id=69 より保守的)。

 (2) history(既知トラジェクトリ)チャンネルの評価点リーク → **col >= H_H を 0 に**。
     NB の load_one_sample は history を真の全TVTから描いて col>H_H+1 を 0 にする=最初の
     評価列 H_H に真の TVT(テスト時に無い情報)を入力として与えてしまう。本CVでは
     history[:, H_H:]=0(=PS手前の既知列だけ残す)に統一し、train/val 一貫させる。

 (3) per-1ft 競技準拠メトリック → ダウンサンプル列の予測を元の 1ft 評価行へ写像。
     本モデルは水平GRを ~12ft ブロック平均した列で見る。評価は各評価行(TVT_input=NaN,
     1ft)に予測を割り当てて pooled RMSE を取る(列単位 RMSE はブロック内分散が消え楽観的)。

 ※ そのほか: 各 fold の標準化/学習統計は train fold のみから(BatchNorm の running stats は
   モデルの一部=train fold で学習)。global なデータ依存スケールは使っていない(GR は生、
   heatmap/sdf は定数 /40)。typewell の t_step だけ meta から使う(target を含まない)。

────────────────────────────────────────────────────────────────────────
実行(Kaggle, GPU 推奨)
────────────────────────────────────────────────────────────────────────
  # 1セッションで入る範囲の fold を回す(下の CONFIG: FOLDS_TO_RUN)。各 fold ごとに
  # oof_fold{k}.parquet と model_fold{k}.pth を OUT_DIR に保存。5fold をゼロ学習すると
  # 1セッション(<=9h)に収まらないことがあるので、FOLDS_TO_RUN を分けて複数セッション可。
  python cnn_sdf_cv.py
  # 全 fold 完了後に aggregate_cv.py で pooled honest CV を集計。

出力:
  OUT_DIR/oof_fold{k}.parquet  … 各評価行の per-1ft 予測(well,row_idx,true,pred,persist,...)
  OUT_DIR/model_fold{k}.pth    … その fold の best モデル(val per-1ft RMSE 最小)
  OUT_DIR/foldlog_fold{k}.csv  … epoch ごとの train_loss / val per-1ft RMSE
  OUT_DIR/cv_console.log にも主要数値を print
"""

import os
import glob
import time
import math
import numpy as np
import pandas as pd

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from scipy.signal import savgol_filter
import cv2

from sklearn.model_selection import GroupKFold
from transformers import SegformerModel, SegformerConfig


# ════════════════════════════════════════════════════════════════════════
# CONFIG  ★パスは環境に合わせて書き換えてください(末尾の解説/README も参照)
# ════════════════════════════════════════════════════════════════════════
# 競技データ(train/ がある場所)。Kaggle は通常どちらか:
#   /kaggle/input/rogii-wellbore-geology-prediction
#   /kaggle/input/competitions/rogii-wellbore-geology-prediction
DATA_DIR = "/kaggle/input/rogii-wellbore-geology-prediction"

# 型井グループ対応表(EDA/typewell_groups.csv を Kaggle dataset 化してパス指定)
#   列: case, split, typewell_group
TYPEWELL_GROUPS_CSV = "/kaggle/input/rogii-aux/typewell_groups.csv"

# meta_df(typewell の t_step 等。hengck23 の rogii-cnn-mtp-demo dataset に同梱)
META_CSV = "/kaggle/input/hengck23-rogii-cnn-mtp-demo/meta_df.typewell.csv"

# SegFormer(MiT-B0)の ImageNet 事前学習重み。HuggingFace の nvidia/mit-b0 を
# Kaggle dataset 化してそのフォルダを指定すると warm-start(収束が速く CV も安定)。
#   空文字 "" にすると config からのランダム初期化(完全自己完結だが収束は遅い)。
SEGFORMER_LOCAL_DIR = "/kaggle/input/nvidia-mit-b0"

OUT_DIR = "/kaggle/working"

# CV / 学習設定
N_SPLITS = 5
FOLDS_TO_RUN = [0, 1, 2, 3, 4]    # 1セッションに入らなければ [0,1] と [2,3,4] 等に分割
SEED = 42
BATCH_SIZE = 32
LR = 1e-3
EPOCHS = 200                       # best-val でチェックポイント。TIME_BUDGET で打ち切り
EVAL_EVERY = 5                     # 何 epoch ごとに val per-1ft RMSE を測るか
TIME_BUDGET_SEC_PER_FOLD = 8200    # 1 fold の壁時計上限(Kaggle 9h を割らないよう余裕)
TRAIN_OFFSETS = [0]                # PS シフト augmentation(例 list(range(-8,9,4)))。val は [0]
NUM_WORKERS = 2
AMP_DTYPE = torch.bfloat16         # GPU が bf16 非対応なら torch.float16 に
# ════════════════════════════════════════════════════════════════════════


# ---- 定数(NB と同一)----
H_GR_FILTER = 50
NN_SCALE = 4
T_H = 128
T_F = 128
H_H = 16 * NN_SCALE       # 64
H_F = 768 - H_H           # 704
H_STEP = 48               # NB make_batch と同じ。H_S = H_STEP/NN_SCALE = 12
H_S = H_STEP // NN_SCALE  # 12
HISTORY_CUTOFF = H_H      # ★リークフリー: PS 手前の既知列のみ history に残す(NB は H_H+1)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ════════════════════════════════════════════════════════════════════════
# モデル: GeoSteerNet(cnn_sdf_core.py から忠実コピー / 検証済 bit 一致)
# ════════════════════════════════════════════════════════════════════════
class GeoSteerNet(nn.Module):
    def __init__(self, segformer_dir=""):
        super().__init__()
        self.output_type = ["inference", "loss"]
        self.D = nn.Parameter(torch.zeros(1))

        if segformer_dir:
            self.backbone = SegformerModel.from_pretrained(
                segformer_dir, num_channels=3, ignore_mismatched_sizes=True)
        else:
            self.backbone = SegformerModel(SegformerConfig(num_channels=3))

        self.proj = nn.ModuleList([
            nn.Conv2d(32, 128, 1), nn.Conv2d(64, 128, 1),
            nn.Conv2d(160, 128, 1), nn.Conv2d(256, 128, 1),
        ])
        self.fuse = nn.Conv2d(128 * 4, 128, 1)
        self.fuse1 = nn.Conv2d(1, 128, 1)
        self.fuse2 = nn.Conv2d(1, 128, 1)
        self.head = nn.Sequential(
            nn.Conv2d(128, 128, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1),
        )

    def forward(self, batch):
        device = self.D.device
        t_gr = batch["t_gr"].to(device)
        h_gr = batch["h_gr"].to(device)
        history = batch["history"].to(device)
        t_mask = batch["t_mask"].to(device)
        h_mask = batch["h_mask"].to(device)

        B, T = t_gr.shape
        B, H = h_gr.shape
        t_gr1 = t_gr.reshape(B, 1, T, 1).expand(B, 1, T, H)
        h_gr1 = h_gr.reshape(B, 1, 1, H).expand(B, 1, T, H)
        image = torch.concat([t_gr1, h_gr1, history], dim=1)

        out = self.backbone(pixel_values=image, output_hidden_states=True)
        feature = out.hidden_states
        fH, fW = feature[0].shape[-2:]
        assert len(feature) == 4

        pooled = []
        for i in range(4):
            f = self.proj[i](feature[i])
            if f.shape[3] != fW:
                f = F.interpolate(f, size=(fH, fW), mode="bilinear", align_corners=False)
            pooled.append(f)
        pooled = torch.cat(pooled, dim=1)
        pooled = self.fuse(pooled) + self.fuse1(
            F.interpolate(history, size=(fH, fW), mode="bilinear", align_corners=False))
        sdf = torch.tanh(self.head(pooled)) * 3

        output = {}
        if "loss" in self.output_type:
            target = batch["sdf"].to(device)
            mask = t_mask[:, None, :, None] * h_mask[:, None, None, :]
            output["sdf_loss"] = (F.mse_loss(sdf, target, reduction="none") * mask).sum() / mask.sum()
        if "inference" in self.output_type:
            output["sdf"] = sdf
        return output


# ════════════════════════════════════════════════════════════════════════
# データ前処理(NB 忠実 + リークフリー history + per-1ft 写像用の行情報)
# ════════════════════════════════════════════════════════════════════════
def resample_typewell(t_tvt, t_gr, step, target_step=0.5):
    ratio = step / target_step
    if np.isclose(ratio, 1.0):
        return t_tvt, t_gr
    if ratio < 1.0:
        g = int(round(1 / ratio))
        n = len(t_tvt)
        pad = (-n) % g
        if pad:
            t_tvt = np.pad(t_tvt, (0, pad), mode="edge")
            t_gr = np.pad(t_gr, (0, pad), mode="edge")
        return t_tvt.reshape(-1, g).mean(1), t_gr.reshape(-1, g).mean(1)
    up = int(round(ratio))
    old = np.arange(len(t_tvt))
    new = np.linspace(0, len(t_tvt) - 1, (len(t_tvt) - 1) * up + 1)
    return np.interp(new, old, t_tvt), np.interp(new, old, t_gr)


def _block_avg_segment(seg, target_step, pad_at_end):
    """seg: (n, C) 配列を target_step 点ごとに平均。NB と同じ pad/truncate 規則。
    pad_at_end=True (after 用): 端を後ろに pad/truncate。False (before 用): 前に。"""
    n = len(seg)
    pad = (-n) % target_step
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


class WellCache:
    """1 well の offset 非依存な前処理結果をキャッシュ(CSV 再読込/savgol/型井resample を回避)。"""
    def __init__(self, sample_id, data_dir, t_step):
        t = pd.read_csv(os.path.join(data_dir, "train", f"{sample_id}__typewell.csv"))
        t_tvt = t["TVT"].values.astype(float)
        t_gr = t["GR"].astype(float)
        t_gr = t_gr.fillna(t_gr.mean()).values  # 防御的(NB は生だが NaN 伝播回避)
        self.t_tvt, self.t_gr = resample_typewell(t_tvt, t_gr, step=t_step, target_step=0.5)

        h = pd.read_csv(os.path.join(data_dir, "train", f"{sample_id}__horizontal_well.csv"))
        gr = h["GR"].interpolate().bfill().ffill().values.astype(float)
        self.h_md = h["MD"].values.astype(float)
        self.h_tvt = h["TVT"].values.astype(float)          # 真の TVT(target;入力には使わない)
        self.h_gr_smooth = savgol_filter(gr, H_GR_FILTER, 2)
        notna = h["TVT_input"].notna().values
        self.tvt_input_notna = notna
        self.h_ps0 = int(np.flatnonzero(notna)[-1])         # PS 行(最後の既知)
        self.last_known_tvt = float(h["TVT_input"].values[self.h_ps0])
        self.sample_id = sample_id


def build_sample(c: WellCache, offset=0):
    """WellCache + offset から学習/推論 1 サンプルを構築。
    返り値に val メトリック用の補助(t_seg_tvt, n_after, h_ps)も含む。"""
    h_ps = int(np.clip(c.h_ps0 + offset, 5, len(c.h_md) - 2))

    # 水平を PS で分けて block-average(TVT, GR_smooth の2列)
    before = np.stack([c.h_tvt[:h_ps + 1], c.h_gr_smooth[:h_ps + 1]], 1)
    after = np.stack([c.h_tvt[h_ps + 1:], c.h_gr_smooth[h_ps + 1:]], 1)
    n_after = len(after)  # 元の評価行数(1ft)
    b = _block_avg_segment(before, H_S, pad_at_end=False)
    a = _block_avg_segment(after, H_S, pad_at_end=True)
    h_tvt0, h_gr0 = b[:, 0], b[:, 1]
    h_tvt1, h_gr1 = a[:, 0], a[:, 1]

    # 型井 crop(PS 時点 TVT に最も近い深度中心 ± T_H/T_F)
    last_tvt = h_tvt0[-1] if len(h_tvt0) else c.last_known_tvt
    last_idx = int(np.abs(c.t_tvt - last_tvt).argmin())
    j0, j1, pl, pr = get_crop(len(c.t_tvt), last_idx + 1, T_H, T_F)
    t_seg_tvt = np.pad(c.t_tvt[j0:j1], (pl, pr))
    t_seg_gr = np.pad(c.t_gr[j0:j1], (pl, pr))
    t_seg_mask = np.pad(np.ones(j1 - j0), (pl, pr))

    # 水平 crop: 既知 H_H + 評価 H_F
    j0, j1, pl, pr = get_crop(len(h_tvt0), len(h_tvt0), H_H, 0)
    h_tvt0c = np.pad(h_tvt0[j0:j1], (pl, pr)); h_gr0c = np.pad(h_gr0[j0:j1], (pl, pr))
    h_m0 = np.pad(np.ones(j1 - j0), (pl, pr))
    j0, j1, pl, pr = get_crop(len(h_tvt1), 0, 0, H_F)
    h_tvt1c = np.pad(h_tvt1[j0:j1], (pl, pr)); h_gr1c = np.pad(h_gr1[j0:j1], (pl, pr))
    h_m1 = np.pad(np.ones(j1 - j0), (pl, pr))

    h_seg_tvt = np.concatenate([h_tvt0c, h_tvt1c])
    h_seg_gr = np.concatenate([h_gr0c, h_gr1c])
    h_seg_mask = np.concatenate([h_m0, h_m1])

    # SDF ターゲット(学習の教師信号。val 入力には使わない)
    sdf = np.clip((h_seg_tvt[None, :] - t_seg_tvt[:, None]) / 40, -3, 3)

    # history: 既知トラジェクトリを matched から描き、★col>=H_H を 0(リークフリー)
    diff = np.abs(t_seg_tvt[:, None] - h_seg_tvt[None, :])
    matched = diff.argmin(0)
    matched_mask = ((diff.min(0) < 1).astype(np.float32)) * h_seg_mask
    Hn, Tn = len(h_seg_gr), len(t_seg_gr)
    label = np.zeros((Tn, Hn))
    for i in range(Hn - 1):
        if matched_mask[i] == 0 or matched_mask[i + 1] == 0:
            continue
        cv2.line(label, (i, matched[i]), (i + 1, matched[i + 1]), 1, 6, cv2.LINE_AA)
    history = label.copy()
    history[:, HISTORY_CUTOFF:] = 0   # ★PS手前の既知列のみ(評価点リーク無し)

    return {
        "t_gr": t_seg_gr.astype(np.float32), "h_gr": h_seg_gr.astype(np.float32),
        "history": history[None].astype(np.float32), "sdf": sdf[None].astype(np.float32),
        "t_mask": t_seg_mask.astype(np.float32), "h_mask": h_seg_mask.astype(np.float32),
        "t_seg_tvt": t_seg_tvt.astype(np.float32),
        "h_m1": h_m1.astype(np.float32),  # 評価列の有効マスク(per-1ft 写像用)
        "n_after": n_after, "h_ps": h_ps,
    }


class SDFDataset(Dataset):
    def __init__(self, caches, offsets):
        self.items = [(c, o) for c in caches for o in offsets]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        c, o = self.items[idx]
        s = build_sample(c, o)
        return {
            "t_gr": torch.from_numpy(s["t_gr"]), "h_gr": torch.from_numpy(s["h_gr"]),
            "history": torch.from_numpy(s["history"]), "sdf": torch.from_numpy(s["sdf"]),
            "t_mask": torch.from_numpy(s["t_mask"]), "h_mask": torch.from_numpy(s["h_mask"]),
        }


# ════════════════════════════════════════════════════════════════════════
# per-1ft 競技準拠メトリック
# ════════════════════════════════════════════════════════════════════════
def predict_well_per_ft(net, c: WellCache):
    """val well を推論し、元の 1ft 評価行ごとの予測 TVT を返す。
    返り値: dict(row_idx, true_tvt, pred_tvt, persist_tvt, eval_pos)"""
    s = build_sample(c, offset=0)
    batch = {k: torch.from_numpy(s[k])[None].to(DEVICE)
             for k in ["t_gr", "h_gr", "t_mask", "h_mask"]}
    batch["history"] = torch.from_numpy(s["history"])[None].to(DEVICE)
    batch["sdf"] = torch.from_numpy(s["sdf"])[None].to(DEVICE)
    net.eval()
    with torch.no_grad():
        sdf_pred = net(batch)["sdf"][0, 0].float().cpu().numpy()  # (T,H)

    t_seg_tvt = s["t_seg_tvt"]
    t_valid = s["t_mask"] > 0.5
    # 各評価列(H_H..)の予測層位 TVT = argmin_i |SDF| (有効型井行のみ)
    big = np.where(t_valid[:, None], np.abs(sdf_pred), np.inf)
    col_layer = big.argmin(0)                 # (H,)
    col_pred_tvt = t_seg_tvt[col_layer]        # (H,)

    # 評価列(future)の有効列インデックス k=0..(n_cols-1)
    h_m1 = s["h_m1"]
    valid_k = np.where(h_m1 > 0.5)[0]
    if len(valid_k) == 0:
        return None
    # 各評価列 k の「元 after 行」中心位置(0-based, 1ft)
    col_center_row = valid_k * H_S + (H_S - 1) / 2.0
    col_tvt = col_pred_tvt[H_H + valid_k]      # 画像 col index = H_H + k

    # 元の評価行(TVT_input=NaN)に線形補間で割り当て(範囲外は端を保持=flat 外挿)
    n_after = s["n_after"]
    row_pos = np.arange(n_after)
    pred_per_row = np.interp(row_pos, col_center_row, col_tvt)

    # 評価行 = PS の次行以降(build_sample の after=rows[h_ps0+1:] と厳密一致)。
    # 競技の評価ゾーン(TVT_input=NaN)は既知が連続なので rows[h_ps0+1:] に一致する。
    eval_rows = np.arange(c.h_ps0 + 1, len(c.h_md))
    m = min(len(eval_rows), n_after)
    eval_rows = eval_rows[:m]
    true_tvt = c.h_tvt[eval_rows]
    pred_tvt = pred_per_row[:m]
    persist = np.full(m, c.last_known_tvt)     # persistence ベースライン
    eval_pos = np.arange(m)                    # PS からの距離(行)
    return dict(row_idx=eval_rows, true_tvt=true_tvt, pred_tvt=pred_tvt,
                persist_tvt=persist, eval_pos=eval_pos)


def pooled_rmse_over_wells(net, caches):
    """val caches 全体の per-1ft pooled RMSE(CNN と persistence)。"""
    sq_cnn, sq_per = [], []
    for c in caches:
        r = predict_well_per_ft(net, c)
        if r is None:
            continue
        sq_cnn.append((r["pred_tvt"] - r["true_tvt"]) ** 2)
        sq_per.append((r["persist_tvt"] - r["true_tvt"]) ** 2)
    if not sq_cnn:
        return np.nan, np.nan
    cnn = float(np.sqrt(np.mean(np.concatenate(sq_cnn))))
    per = float(np.sqrt(np.mean(np.concatenate(sq_per))))
    return cnn, per


# ════════════════════════════════════════════════════════════════════════
# 学習(1 fold)
# ════════════════════════════════════════════════════════════════════════
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_fold(fold, train_ids, val_ids, well_step, data_dir, segformer_dir):
    t0 = time.time()
    print(f"\n===== FOLD {fold}: train wells={len(train_ids)} val wells={len(val_ids)} =====", flush=True)

    print("  building well caches (CSV read + resample, once per well)...", flush=True)
    train_caches = [WellCache(w, data_dir, well_step[w]) for w in train_ids]
    val_caches = [WellCache(w, data_dir, well_step[w]) for w in val_ids]

    train_ds = SDFDataset(train_caches, TRAIN_OFFSETS)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, drop_last=True, pin_memory=(DEVICE == "cuda"))

    net = GeoSteerNet(segformer_dir=segformer_dir).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=LR)

    best_rmse = math.inf
    best_path = os.path.join(OUT_DIR, f"model_fold{fold}.pth")
    log_rows = []

    for epoch in range(EPOCHS):
        net.train()
        losses = []
        for batch in train_dl:
            with torch.autocast(device_type=DEVICE if DEVICE == "cuda" else "cpu",
                                dtype=AMP_DTYPE, enabled=(DEVICE == "cuda")):
                out = net(batch)
                loss = out["sdf_loss"]
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        train_loss = float(np.mean(losses)) if losses else np.nan

        do_eval = (epoch % EVAL_EVERY == 0) or (epoch == EPOCHS - 1)
        elapsed = time.time() - t0
        over_budget = elapsed > TIME_BUDGET_SEC_PER_FOLD
        if do_eval or over_budget:
            val_rmse, val_per = pooled_rmse_over_wells(net, val_caches)
            log_rows.append(dict(epoch=epoch, train_loss=train_loss,
                                 val_per1ft_rmse=val_rmse, persist_rmse=val_per,
                                 elapsed_sec=round(elapsed)))
            star = ""
            if val_rmse < best_rmse:
                best_rmse = val_rmse
                torch.save(net.state_dict(), best_path)
                star = " *best*"
            print(f"  [f{fold} ep{epoch:03d}] train_loss={train_loss:.4f} "
                  f"val_per1ft_RMSE={val_rmse:.3f}ft (persist={val_per:.3f}) "
                  f"{elapsed:.0f}s{star}", flush=True)
        if over_budget:
            print(f"  [f{fold}] TIME_BUDGET reached ({elapsed:.0f}s) — stop.", flush=True)
            break

    pd.DataFrame(log_rows).to_csv(os.path.join(OUT_DIR, f"foldlog_fold{fold}.csv"), index=False)

    # best モデルで OOF(per-1ft)を出力
    net.load_state_dict(torch.load(best_path, map_location=DEVICE))
    rows = []
    for c, w in zip(val_caches, val_ids):
        r = predict_well_per_ft(net, c)
        if r is None:
            print(f"  WARN: well {w} produced no eval rows", flush=True)
            continue
        rows.append(pd.DataFrame(dict(
            well=w, fold=fold, row_idx=r["row_idx"], eval_pos=r["eval_pos"],
            true_tvt=r["true_tvt"], pred_tvt=r["pred_tvt"], persist_tvt=r["persist_tvt"])))
    oof = pd.concat(rows, ignore_index=True)
    return oof, best_rmse


# ════════════════════════════════════════════════════════════════════════
# main
# ════════════════════════════════════════════════════════════════════════
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    set_seed(SEED)
    print(f"DEVICE={DEVICE} torch={torch.__version__}", flush=True)

    # train 井一覧
    hw = sorted(glob.glob(os.path.join(DATA_DIR, "train", "*__horizontal_well.csv")))
    train_wells = [os.path.basename(f).split("__")[0] for f in hw]
    print(f"train wells found: {len(train_wells)}", flush=True)

    # 型井グループ(リークフリー)
    g = pd.read_csv(TYPEWELL_GROUPS_CSV)
    w2g = dict(zip(g.case, g.typewell_group))
    missing = [w for w in train_wells if w not in w2g]
    if missing:
        raise RuntimeError(f"{len(missing)} wells not in typewell_groups.csv (e.g. {missing[:3]})")
    groups = np.array([w2g[w] for w in train_wells])
    print(f"typewell groups: {len(set(groups))}", flush=True)

    # meta(t_step)
    meta = pd.read_csv(META_CSV)
    well_step = dict(zip(meta.sample_id, meta.t_step))
    for w in train_wells:
        well_step.setdefault(w, 0.5)

    segformer_dir = SEGFORMER_LOCAL_DIR if SEGFORMER_LOCAL_DIR and os.path.isdir(SEGFORMER_LOCAL_DIR) else ""
    if not segformer_dir:
        print("WARN: SEGFORMER_LOCAL_DIR 未設定/不在 → backbone をランダム初期化(収束遅め)", flush=True)

    wells = np.array(train_wells)
    gkf = GroupKFold(n_splits=N_SPLITS)
    folds = list(gkf.split(wells, groups=groups, y=None))

    for fold, (tr, va) in enumerate(folds):
        if fold not in FOLDS_TO_RUN:
            continue
        train_ids = wells[tr].tolist()
        val_ids = wells[va].tolist()
        oof, best = train_one_fold(fold, train_ids, val_ids, well_step, DATA_DIR, segformer_dir)
        oof["typewell_group"] = oof["well"].map(w2g)
        out = os.path.join(OUT_DIR, f"oof_fold{fold}.parquet")
        oof.to_parquet(out, index=False)
        cnn = float(np.sqrt(np.mean((oof.pred_tvt - oof.true_tvt) ** 2)))
        per = float(np.sqrt(np.mean((oof.persist_tvt - oof.true_tvt) ** 2)))
        print(f"  FOLD {fold} OOF saved: {out}  per-1ft pooled RMSE CNN={cnn:.3f} "
              f"persist={per:.3f}  ({len(oof)} eval rows)", flush=True)

    print("\nDone. Run aggregate_cv.py after all folds to get the honest 773 CV.", flush=True)


if __name__ == "__main__":
    main()
