"""
exp042 — CNN-SDF 推論ランナー(ローカル実行用)

pub_nb/cnn-sdf-example.ipynb の cell-5/cell-6(チェックポイント load → 推論 →
可視化)を .py 化したもの。違いは可視化を plt.show ではなく PNG 保存にした点と、
モデルの当たり具合の「目安」として「トラジェクトリ RMSE(ft)」を出す点。

★この RMSE は honest CV ではない(採否判断には使わないこと):
  - サブセット(例: 20井)+ 学習途中 checkpoint(00007913)で測った参考値。
    部分集合は楽観化しやすい(リポジトリの「773フルで測れ」鉄則 / exp012 の罠を参照)。
  - さらに水平GRは ~12ft ブロック平均された列で測っており、コンペの 1ft 点ではない。
    ブロック内分散が消えるため、真の per-1ft RMSE より楽観的に出る。
  - history チャンネルが PS 列(H_H)に正解を与えるため、採点は H_H を除いた col>H_H で行う。

使い方:
  .venv/bin/python run_inference.py                 # VALID 先頭20井をパネル可視化
  .venv/bin/python run_inference.py --split train   # TRAIN 20井
  .venv/bin/python run_inference.py --n 40          # VALID 先頭40井(20井ごとにパネル)
  .venv/bin/python run_inference.py --cache fcfcc902  # 1井の中間量を .npz に保存(図用)

出力: out/ 配下に panel_*.png(可視化) と metrics をログ表示。
"""

import os
import argparse
import numpy as np
import torch
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cnn_sdf_core as C
from cnn_sdf_core import H_H
from well_ids import VALID_ID, TRAIN_ID

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT_DIR, exist_ok=True)

# 採点開始列。history(モデル入力)は col 0..H_H を「既知」として正解を描くため
# (cnn_sdf_core.load_one_sample の history[:,H_H+1:]=0)、PS 列 H_H にはヒントが入る。
# モデルの真の予測力を測るため H_H は採点から除外し col > H_H から採点する。
# (history 構築側は notebook 忠実=学習時と同一に保ち、こちらの指標側だけ厳密化)
EVAL_START = H_H + 1


def recover_trajectory_tvt(sdf_b, t_seg_tvt, t_mask):
    """SDF 場 (T,H) から予測 TVT トラジェクトリ (H,) を復元。

    各水平列 j で argmin_i |SDF[i,j]| (有効な型井行のみ) を取り、その型井深度の
    TVT を返す。これがモデルの「水平位置 j がいる層位」の予測。
    """
    valid_rows = t_mask > 0.5
    big = np.where(valid_rows[:, None], np.abs(sdf_b), np.inf)  # 無効行を除外
    y = big.argmin(0)  # (H,) 型井インデックス
    pred_tvt = t_seg_tvt[y]
    return y, pred_tvt


def eval_trajectory_rmse(batch, sdf):
    """評価ゾーン(PS 以降, future 列)でのトラジェクトリ RMSE(ft)を pooled で計算。

    GT は h_seg_tvt(水平の真の TVT)。予測は recover_trajectory_tvt。
    有効列 = h_mask>0.5 かつ 列 index >= EVAL_START(=PS の次の列以降, H_H はヒント混入のため除外)。
    """
    B = sdf.shape[0]
    sq_err = []
    per_well = []
    for b in range(B):
        sdf_b = sdf[b]
        t_seg_tvt = batch["_t_seg_tvt"][b]
        h_seg_tvt = batch["_h_seg_tvt"][b]
        t_mask = batch["t_mask"][b].numpy()
        h_mask = batch["h_mask"][b].numpy()
        _, pred_tvt = recover_trajectory_tvt(sdf_b, t_seg_tvt, t_mask)
        H = sdf_b.shape[1]
        col = np.arange(H)
        sel = (h_mask > 0.5) & (col >= EVAL_START)
        if sel.sum() == 0:
            per_well.append(np.nan)
            continue
        err = pred_tvt[sel] - h_seg_tvt[sel]
        sq_err.append(err ** 2)
        per_well.append(float(np.sqrt(np.mean(err ** 2))))
    pooled = float(np.sqrt(np.mean(np.concatenate(sq_err)))) if sq_err else np.nan
    return pooled, per_well


def build_batch_with_raw(ids, h_step=48):
    """make_batch に加えて、RMSE 計算用の生 TVT 配列(_t_seg_tvt,_h_seg_tvt)を付ける。"""
    samples = []
    valid_ids = []
    for sid in ids:
        try:
            samples.append(C.load_one_sample(sid, 0, h_step))
            valid_ids.append(sid)
        except Exception as e:
            print(f"  skip {sid}: {e}")
    tensor_key = ["t_gr", "h_gr", "history", "label", "target", "h_mask", "t_mask", "sdf"]
    batch = {"id": [(s["id"][0], 0) for s in samples]}
    for k in tensor_key:
        batch[k] = torch.from_numpy(np.stack([s[k] for s in samples])).float()
    batch["history"] = batch["history"][:, None]
    batch["label"] = batch["label"][:, None]
    batch["sdf"] = batch["sdf"][:, None]
    # ft-RMSE / 可視化用の生 TVT(モデル入力には渡さない)
    batch["_t_seg_tvt"] = [s["_t_seg_tvt"] for s in samples]
    batch["_h_seg_tvt"] = [s["_h_seg_tvt"] for s in samples]
    return batch, valid_ids


def render_panel(batch, sdf, ids, title, save_path, ncol=4):
    """ノートブック show_result の忠実移植(plt.show → savefig)。

    各セル: SDF を TWILIGHT_SHIFTED でカラーマップ → ゼロ等高線を白、GT label を赤、
    PS 列を暗くし、マスク外を黒。20井を 4列×5行で並べる。
    """
    label = batch["label"].numpy()[:, 0]
    h_mask = batch["h_mask"].numpy()[:, None, :, None]
    t_mask = batch["t_mask"].numpy()[:, :, None, None]
    B = sdf.shape[0]

    images = []
    for b in range(B):
        src = ((sdf[b] + 3) / 6 * 255).astype(np.uint8)
        m = cv2.applyColorMap(src, cv2.COLORMAP_TWILIGHT_SHIFTED) / 255
        m = m[..., ::-1].copy()  # BGR->RGB for matplotlib
        m[np.abs(sdf[b]) < 0.05] = [1, 1, 1]        # ゼロ等高線(予測トラジェクトリ)= 白
        m[label[b] > 0.5] = [1, 0, 0]                # 正解トラジェクトリ = 赤
        m = m * h_mask[b] * t_mask[b]                # マスク外 = 黒
        m[:, H_H] *= 0.5                             # PS 列を暗く
        m = np.pad(m, ((0, 1), (0, 1), (0, 0)), constant_values=1)
        images.append(m)

    # pad to multiple of ncol
    while len(images) % ncol != 0:
        images.append(np.ones_like(images[0]))
    rows = [np.hstack(images[i:i + ncol]) for i in range(0, len(images), ncol)]
    combined = np.vstack(rows)

    nrow = len(rows)
    fig, ax = plt.subplots(1, 1, figsize=(6 * ncol, 2.2 * nrow))
    ax.imshow(combined)
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {save_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["valid", "train"], default="valid")
    ap.add_argument("--n", type=int, default=20, help="評価する井数")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cache", default=None, help="この well の中間量を .npz に保存(図用)")
    args = ap.parse_args()

    net, msg = C.load_net(device=args.device)
    print("load:", msg)
    print("DATA_DIR :", C.DATA_DIR)
    print("MODEL_DIR:", C.MODEL_DIR)

    if args.cache:
        cache_one(net, args.cache, args.device)
        return

    ids_all = VALID_ID if args.split == "valid" else TRAIN_ID
    ids_all = ids_all[:args.n]

    all_sq = []
    for start in range(0, len(ids_all), 20):
        ids = ids_all[start:start + 20]
        batch, vids = build_batch_with_raw(ids)
        with torch.no_grad():
            out = net(batch)
        sdf = out["sdf"][:, 0].float().numpy()
        loss = float(out["sdf_loss"])
        pooled_rmse, per_well = eval_trajectory_rmse(batch, sdf)
        print(f"\n[{args.split} {start}:{start+len(ids)}] "
              f"sdf_loss={loss:.4f}  traj_RMSE(eval-zone)={pooled_rmse:.2f} ft  (n_wells={len(vids)})")
        save = os.path.join(OUT_DIR, f"panel_{args.split}_{start:03d}.png")
        title = (f"CNN-SDF predictions [{args.split} {start}:{start+len(ids)}]  "
                 f"sdf_loss={loss:.4f}  traj_RMSE={pooled_rmse:.2f}ft\n"
                 "white=predicted trajectory(SDF zero), red=ground truth, dark col=PS")
        render_panel(batch, sdf, vids, title, save)
        # accumulate
        for b in range(sdf.shape[0]):
            t_seg = batch["_t_seg_tvt"][b]; h_seg = batch["_h_seg_tvt"][b]
            t_mask = batch["t_mask"][b].numpy(); h_mask = batch["h_mask"][b].numpy()
            _, pred = recover_trajectory_tvt(sdf[b], t_seg, t_mask)
            col = np.arange(sdf.shape[2]); sel = (h_mask > 0.5) & (col >= EVAL_START)
            if sel.sum():
                all_sq.append((pred[sel] - h_seg[sel]) ** 2)
    if all_sq:
        overall = float(np.sqrt(np.mean(np.concatenate(all_sq))))
        print(f"\n=== OVERALL eval-zone trajectory RMSE ({args.split}, {len(ids_all)} wells): "
              f"{overall:.2f} ft ===")


def cache_one(net, sample_id, device):
    """1 well の中間量(GR パネル, SDF target, 予測 SDF, トラジェクトリ等)を .npz に保存。"""
    s = C.load_one_sample(sample_id, 0, 48)
    batch = {
        "t_gr": torch.from_numpy(s["t_gr"][None]).float(),
        "h_gr": torch.from_numpy(s["h_gr"][None]).float(),
        "history": torch.from_numpy(s["history"][None, None]).float(),
        "sdf": torch.from_numpy(s["sdf"][None, None]).float(),
        "h_mask": torch.from_numpy(s["h_mask"][None]).float(),
        "t_mask": torch.from_numpy(s["t_mask"][None]).float(),
    }
    with torch.no_grad():
        out = net(batch)
    sdf_pred = out["sdf"][0, 0].float().numpy()
    _, pred_tvt = recover_trajectory_tvt(sdf_pred, s["_t_seg_tvt"], s["t_mask"])
    path = os.path.join(OUT_DIR, f"cache_{sample_id}.npz")
    np.savez(
        path,
        sample_id=sample_id,
        t_gr=s["t_gr"], h_gr=s["h_gr"],
        history=s["history"], label=s["label"], sdf_target=s["sdf"],
        heatmap=s["heatmap"], heatmap_mask=s["heatmap_mask"],
        t_mask=s["t_mask"], h_mask=s["h_mask"],
        t_seg_tvt=s["_t_seg_tvt"], h_seg_tvt=s["_h_seg_tvt"],
        target=s["target"],
        sdf_pred=sdf_pred, pred_tvt=pred_tvt,
        H_H=H_H,
    )
    print(f"  cached {path}")


if __name__ == "__main__":
    main()
