"""
exp042 — CNN-SDF geosteering (移植コア)

pub_nb/cnn-sdf-example.ipynb の「モデル定義」と「データ前処理」を、ローカルで動く
.py に忠実移植したもの。元ノートブックの計算式・定数・前処理はそのまま保持し、
変更したのは以下のみ:

  1. 入力/モデルのパスを Kaggle 固定パスから「ローカル repo / Kaggle」両対応に
  2. SegFormer バックボーンを `from_pretrained`(要ネット DL)ではなく
     `SegformerConfig` から構築(=DL 不要・完全オフライン)。学習済み重みは
     チェックポイント load_state_dict で全て上書きされるので初期重みは無関係。
  3. 可視化(show_result)は plt.show ではなく PNG 保存に変更(別ファイル run_inference.py)

このモジュールは「ライブラリ」。実際に走らせるのは run_inference.py / make_figures.py。

--- アプローチ要点(詳細は EXPLAINER.md)---
地質ステアリングを「型井GR × 水平坑井GR の 2D 相関パネル画像から、SDF(符号付き
距離関数)を画像回帰する」問題に再定式化する。
  - 画像 (T,H)=(256,768) の各セル (i,j) = (型井深度 i, 水平位置 j)
  - 入力 3ch = [型井GR を横展開, 水平GR を縦展開, history(既知トラジェクトリ)]
  - ターゲット SDF[i,j] = (水平TVT[j] - 型井TVT[i]) / 40, clip(-3,3)
  - 推論: argmin_i |SDF[i,j]| が「水平位置 j がいる型井深度」= 予測層位
"""

import os
import glob
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import cv2

import torch
from torch import nn
import torch.nn.functional as F
from transformers import SegformerModel, SegformerConfig


# =====================================================================
# パス解決(ローカル repo / Kaggle 両対応)
# =====================================================================
def find_paths():
    """(data_dir, model_dir, meta_csv) を返す。data_dir 配下に train/ がある前提。"""
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))  # EXP/exp042 -> repo root

    local_data = os.path.join(repo, "input")
    local_model = os.path.join(repo, "pub_nb", "cnn-sdf-example")

    kaggle_data = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
    kaggle_model = "/kaggle/input/datasets/hengck23/hengck23-rogii-cnn-mtp-demo"

    if os.path.isdir(os.path.join(local_data, "train")):
        data_dir, model_dir = local_data, local_model
    elif os.path.isdir(os.path.join(kaggle_data, "train")):
        data_dir, model_dir = kaggle_data, kaggle_model
    else:
        # 最後の手段: sample_submission.csv を探す
        hits = glob.glob("/kaggle/input/**/train", recursive=True)
        data_dir = os.path.dirname(hits[0]) if hits else local_data
        model_dir = kaggle_model

    meta_csv = os.path.join(model_dir, "meta_df.typewell.csv")
    return data_dir, model_dir, meta_csv


DATA_DIR, MODEL_DIR, META_CSV = find_paths()
if not os.path.isfile(META_CSV):
    raise FileNotFoundError(
        f"meta_df.typewell.csv が見つかりません: {META_CSV}\n"
        "MODEL_DIR(学習済みモデル + meta_df の場所)を確認してください "
        "(ローカルは pub_nb/cnn-sdf-example/, Kaggle は hengck23 の rogii-cnn-mtp-demo dataset)。"
    )
META_DF = pd.read_csv(META_CSV)


def _check_transformers_version():
    """チェックポイントは transformers 4.x の SegFormer キー命名で保存されている。
    5.x はバックボーンを全面リネームし strict load が失敗する(missing/unexpected 各192キー)。
    早期に分かりやすいエラーを出すためのガード。"""
    import transformers
    if not transformers.__version__.startswith("4."):
        raise RuntimeError(
            f"transformers {transformers.__version__} を検出。チェックポイント 00007913.pth は "
            "transformers 4.x の SegFormer state_dict キー命名で保存されており、5.x 以降では "
            "strict load が失敗します(missing/unexpected 各192キー)。\n"
            "`pip install transformers==4.49.0`(requirements.txt 参照)を使ってください。"
        )


# =====================================================================
# モデル: GeoSteerNet  (SegFormer backbone + SDF回帰ヘッド)
#   ノートブック cell-1 を忠実移植
# =====================================================================
class GeoSteerNet(nn.Module):
    def __init__(self, K=3, backbone_pretrained=False):
        super().__init__()
        self.output_type = ["inference", "loss"]
        self.D = nn.Parameter(torch.zeros(1))

        self.K = K  # num path (MTP拡張用。このデモのヘッドは1ch出力で未使用)

        if backbone_pretrained:
            # 要ネット接続(HuggingFace Hub から mit-b0 を DL)
            self.backbone = SegformerModel.from_pretrained(
                "nvidia/mit-b0", num_channels=3, ignore_mismatched_sizes=True,
            )
        else:
            # config から構築 = DL 不要。SegformerConfig() の既定が mit-b0 相当。
            # 学習済み重みは load_state_dict で全て上書きされるので初期値は無関係。
            cfg = SegformerConfig(num_channels=3)
            self.backbone = SegformerModel(cfg)

        # MiT-B0 hidden sizes = [32, 64, 160, 256]
        self.proj = nn.ModuleList([
            nn.Conv2d(32,  128, kernel_size=1),
            nn.Conv2d(64,  128, kernel_size=1),
            nn.Conv2d(160, 128, kernel_size=1),
            nn.Conv2d(256, 128, kernel_size=1),
        ])

        self.fuse  = nn.Conv2d(128 * 4, 128, kernel_size=1)
        self.fuse1 = nn.Conv2d(1, 128, kernel_size=1)
        self.fuse2 = nn.Conv2d(1, 128, kernel_size=1)

        self.head = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 1, kernel_size=1),
        )

    def forward(self, batch):
        device = self.D.device
        t_gr = batch["t_gr"].to(device)
        h_gr = batch["h_gr"].to(device)
        history = batch["history"].to(device)
        t_mask = batch["t_mask"].to(device)
        h_mask = batch["h_mask"].to(device)

        # --- 1D GR を 2D 画像に展開して 3ch を作る ---
        B, T = t_gr.shape
        B, H = h_gr.shape
        t_gr1 = t_gr.reshape(B, 1, T, 1).expand(B, 1, T, H)   # 型井GR を横方向に複製
        h_gr1 = h_gr.reshape(B, 1, 1, H).expand(B, 1, T, H)   # 水平GR を縦方向に複製

        image = torch.concat([t_gr1, h_gr1, history], dim=1)  # (B,3,T,H)

        out = self.backbone(pixel_values=image, output_hidden_states=True)
        feature = out.hidden_states
        fH, fW = feature[0].shape[-2:]  # 1/4 scale
        assert len(feature) == 4

        pooled = []
        for i in range(4):
            f = self.proj[i](feature[i])
            if f.shape[3] != fW:
                f = F.interpolate(f, size=(fH, fW), mode="bilinear", align_corners=False)
            pooled.append(f)
        pooled = torch.cat(pooled, dim=1)

        pooled = (
            self.fuse(pooled)
            + self.fuse1(F.interpolate(history, size=(fH, fW), mode="bilinear", align_corners=False))
        )

        sdf = self.head(pooled)
        sdf = torch.tanh(sdf) * 3  # limit to +/- 3

        output = {}
        if "loss" in self.output_type:
            target = batch["sdf"].to(device)
            mask = t_mask[:, None, :, None] * h_mask[:, None, None, :]
            output["sdf_loss"] = do_masked_mse_loss(sdf, target, mask)

        if "inference" in self.output_type:
            output["sdf"] = sdf

        return output


def do_masked_mse_loss(predict, target, mask):
    mse = F.mse_loss(predict, target, reduction="none")
    return (mse * mask).sum() / mask.sum()


# =====================================================================
# データ前処理  (ノートブック cell-3 を忠実移植)
# =====================================================================
H_GR_FILTER = 50
NN_SCALE = 4
# crop_size
T_H = 128   # 型井: マッチ深度から手前 history (0.5ft刻み)
T_F = 128   # 型井: マッチ深度から先 future
H_H = 16 * NN_SCALE   # = 64  水平: PS 手前 history (1/4 unet スケール)
H_F = 768 - H_H       # = 704 水平: PS 先 future


def resample_typewell_by_step(t, step, target_step=0.5):
    """型井を target_step=0.5ft 刻みにリサンプル(粗→平均, 細→補間)。"""
    t_tvt = t["TVT"].values
    t_gr = t["GR"].values
    ratio = step / target_step

    if np.isclose(ratio, 1.0):
        pass
    else:
        if ratio < 1.0:
            # step が細かい: 平均ダウンサンプル
            group_size = int(round(1 / ratio))
            n = len(t)
            pad_len = (-n) % group_size
            if pad_len > 0:
                t_tvt = np.pad(t_tvt, (0, pad_len), mode="edge")
                t_gr = np.pad(t_gr, (0, pad_len), mode="edge")
            t_tvt = t_tvt.reshape(-1, group_size).mean(axis=1)
            t_gr = t_gr.reshape(-1, group_size).mean(axis=1)
        else:
            # step が粗い: 線形補間アップサンプル
            up_factor = int(round(ratio))
            old_idx = np.arange(len(t))
            new_idx = np.linspace(0, len(t) - 1, (len(t) - 1) * up_factor + 1)
            t_tvt = np.interp(new_idx, old_idx, t_tvt)
            t_gr = np.interp(new_idx, old_idx, t_gr)

    return t_tvt, t_gr


def resample_horizontal_by_step(h, target_step=32, offset=0):
    """水平坑井を PS で前後に分け、target_step 点ずつ平均してダウンサンプル。"""
    h_gr_filled = h["GR"].interpolate().bfill().ffill().values
    h_gr_smooth = savgol_filter(h_gr_filled, H_GR_FILTER, 2)
    h["GR_smooth"] = h_gr_smooth

    # PS 点(TVT_input が存在する最後の行)
    h_ps = int(np.flatnonzero(h["TVT_input"].notna().values)[-1]) + offset
    col = ["X", "Y", "Z", "TVT", "GR_smooth"]
    before = h[col].iloc[:h_ps + 1].values
    after = h[col].iloc[h_ps + 1:].values

    pad_before = (-len(before)) % target_step
    if pad_before < target_step // 2:
        before = np.pad(before, ((pad_before, 0), (0, 0)), mode="edge")
    else:
        before = before[(target_step - pad_before):]

    pad_after = (-len(after)) % target_step
    if pad_after < target_step // 2:
        after = np.pad(after, ((0, pad_after), (0, 0)), mode="edge")
    else:
        after = after[:-(target_step - pad_after)]

    before = before.reshape(len(before) // target_step, target_step, -1).mean(axis=1)
    after = after.reshape(len(after) // target_step, target_step, -1).mean(axis=1)

    h_tvt0 = before[:, 3]
    h_tvt1 = after[:, 3]
    h_gr0 = before[:, 4]
    h_gr1 = after[:, 4]
    return h_tvt0, h_tvt1, h_gr0, h_gr1


def get_crop_index_and_pad_1d(n, center, history, future):
    raw_i0 = center - history
    raw_i1 = center + future
    i0 = max(raw_i0, 0)
    i1 = min(raw_i1, n)
    pad_left = max(0, -raw_i0)
    pad_right = max(0, raw_i1 - n)
    return i0, i1, pad_left, pad_right


def load_one_sample(sample_id, offset=0, h_step=64, data_dir=None):
    """1 well を読み込んで学習/推論用の dict を作る(ノートブック load_one_sample 移植)。"""
    if data_dir is None:
        data_dir = DATA_DIR

    meta = META_DF[META_DF["sample_id"] == sample_id].iloc[0]
    H_S = h_step // NN_SCALE

    # --- 型井 ---
    t = pd.read_csv(os.path.join(data_dir, "train", f"{sample_id}__typewell.csv"))
    t_tvt, t_gr = resample_typewell_by_step(t, step=meta["t_step"], target_step=0.5)

    # --- 水平坑井 ---
    h = pd.read_csv(os.path.join(data_dir, "train", f"{sample_id}__horizontal_well.csv"))
    h_tvt0, h_tvt1, h_gr0, h_gr1 = resample_horizontal_by_step(h, target_step=H_S, offset=0)

    # --- 型井 crop: PS 時点の TVT に最も近い型井深度を中心に ±(T_H,T_F) ---
    last_tvt = h_tvt0[-1]
    last_idx = np.abs(t_tvt - last_tvt).argmin()

    j0, j1, pad_left, pad_right = get_crop_index_and_pad_1d(
        len(t_tvt), last_idx + 1, history=T_H, future=T_F)
    t_seg_mask = np.pad(np.ones((j1 - j0)), (pad_left, pad_right))
    t_seg_tvt = np.pad(t_tvt[j0:j1], (pad_left, pad_right))
    t_seg_gr = np.pad(t_gr[j0:j1], (pad_left, pad_right))

    # --- 水平 crop: PS 手前 H_H + PS 先 H_F ---
    j0, j1, pad_left, pad_right = get_crop_index_and_pad_1d(
        len(h_tvt0), len(h_tvt0), history=H_H, future=0)
    h_seg_mask0 = np.pad(np.ones((j1 - j0)), (pad_left, pad_right))
    h_seg_tvt0 = np.pad(h_tvt0[j0:j1], (pad_left, pad_right))
    h_seg_gr0 = np.pad(h_gr0[j0:j1], (pad_left, pad_right))

    j0, j1, pad_left, pad_right = get_crop_index_and_pad_1d(
        len(h_tvt1), 0, history=0, future=H_F)
    h_seg_mask1 = np.pad(np.ones((j1 - j0)), (pad_left, pad_right))
    h_seg_tvt1 = np.pad(h_tvt1[j0:j1], (pad_left, pad_right))
    h_seg_gr1 = np.pad(h_gr1[j0:j1], (pad_left, pad_right))

    h_seg_mask = np.concatenate([h_seg_mask0, h_seg_mask1])
    h_seg_tvt = np.concatenate([h_seg_tvt0, h_seg_tvt1])
    h_seg_gr = np.concatenate([h_seg_gr0, h_seg_gr1])

    # --- 2D パネル: GR 差ヒートマップ・SDF ターゲット ---
    heatmap = (h_seg_gr[None, :] - t_seg_gr[:, None]) / 40
    heatmap_mask = (h_seg_mask[None, :] * t_seg_mask[:, None])
    sdf = (h_seg_tvt[None, :] - t_seg_tvt[:, None]) / 40
    sdf = np.clip(sdf, -3, 3)

    # --- 正解トラジェクトリ(各水平列 j で TVT が最も近い型井深度 i)を曲線で描画 ---
    diff = np.abs(t_seg_tvt[:, None] - h_seg_tvt[None, :])
    matched = diff.argmin(0)
    matched_mask = (diff.min(0) < 1).astype(np.float32)
    matched_mask = matched_mask * h_seg_mask

    H = len(h_seg_gr)
    T = len(t_seg_gr)
    label = np.zeros((T, H))
    for i in range(H - 1):
        if matched_mask[i] == 0:
            continue
        if matched_mask[i + 1] == 0:
            continue
        cv2.line(label, (i, matched[i]), (i + 1, matched[i + 1]), 1, 6, cv2.LINE_AA)

    # history = label の既知部(PS 手前 H_H 列)だけ残す
    history = label.copy()
    history[:, H_H + 1:] = 0
    target = matched

    return {
        "id": (sample_id, offset),
        "t_gr": t_seg_gr,
        "h_gr": h_seg_gr,
        "history": history,
        "label": label,
        "target": target,
        "h_mask": h_seg_mask,
        "t_mask": t_seg_mask,
        "sdf": sdf,
        # 解説/可視化/ft-RMSE 用に生の中間量も返す(モデル入力には使わない)
        "heatmap": heatmap,
        "heatmap_mask": heatmap_mask,
        "_t_seg_tvt": t_seg_tvt,
        "_h_seg_tvt": h_seg_tvt,
    }


def make_batch(batch_id, h_step=48, data_dir=None, verbose=True):
    """複数 well を読み込んで torch バッチに(ノートブック make_batch 移植, step=48)。"""
    tensor_key = ["t_gr", "h_gr", "history", "label", "target", "h_mask", "t_mask", "sdf"]
    batch = {"id": []}
    for k in tensor_key:
        batch[k] = []

    extra = {"heatmap": [], "heatmap_mask": []}

    for b, sample_id in enumerate(batch_id):
        offset = 0
        if verbose:
            print("\r", b, sample_id, offset, end="", flush=True)
        try:
            r = load_one_sample(sample_id, offset, h_step, data_dir=data_dir)
        except Exception as e:
            if verbose:
                print(f"\nFailed sample_id={sample_id}, offset={offset}: {e}")
            continue
        batch["id"].append(r["id"])
        for k in tensor_key:
            batch[k].append(r[k])
        for k in extra:
            extra[k].append(r[k])

    for k in tensor_key:
        batch[k] = torch.from_numpy(np.stack(batch[k])).float()
    batch["history"] = batch["history"][:, None]
    batch["label"] = batch["label"][:, None]
    batch["sdf"] = batch["sdf"][:, None]
    if verbose:
        print()
    return batch


def load_net(checkpoint=None, device="cpu", backbone_pretrained=False):
    """GeoSteerNet を構築してチェックポイントを load。"""
    _check_transformers_version()
    if checkpoint is None:
        checkpoint = os.path.join(MODEL_DIR, "00007913.pth")
    net = GeoSteerNet(backbone_pretrained=backbone_pretrained)
    state = torch.load(checkpoint, map_location=torch.device("cpu"))
    msg = net.load_state_dict(state, strict=True)
    net.eval()
    net.to(device)
    return net, msg
