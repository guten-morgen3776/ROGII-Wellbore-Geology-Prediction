"""
exp064 Step 0 — SDF 場キャッシュ生成（ローカル, 学習なし）

[dump_oof_predictions](../exp063/results-14/train.py) の forward 部を流用し、
各井を hold-out fold のモデルで forward → SDF 場 + デコード入力メタを cache/ に保存する。
これにより重い CNN forward は1回だけで済み、デコーダ（decode.py）を秒で反復できる。

honest 性: GroupKFold(4).split は決定的なので val-fold/井を完全再現する
（results-14 の OOF と同一の割り当て）。

実行:
    EXP/exp008/.venv/bin/python gen_sdf_cache.py            # 773井フル
    SMOKE=8 EXP/exp008/.venv/bin/python gen_sdf_cache.py    # fold0先頭8井のみ(動作確認)

注意: results-14/ は実行時のコード+config+重みのスナップショット。これを sys.path 先頭に
置くことで in_channels(=28, STAGE='B') が weights と一致する。CPU fp32 で forward する
（Kaggle は cuda+autocast fp16 だったので SDF は ~1e-3 レベルで微差 → Gate A は厳密一致でなく
 pooled 近傍 + per-well corr~1 で検証する）。
"""
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader

REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
SNAP = REPO / "EXP/exp063/results-14"           # snapshot: code + config + fold_*_best.pth
CACHE = REPO / "EXP/exp064/cache"
GROUPS_CSV = REPO / "EDA/typewell_groups.csv"

# dataset.py は cv2.line で「label/history」訓練ターゲット画像を描くだけ（推論 forward は label/history を
# 一切消費しない: forward は history_mask 等を別途計算する）。キャッシュするメタも label 非依存。
# → opencv 未導入の共有 venv を汚さず no-op stub で回避（SDF・メタはビット同一）。
if "cv2" not in sys.modules:
    try:
        import cv2  # noqa: F401
    except ModuleNotFoundError:
        _cv2 = types.ModuleType("cv2")
        _cv2.LINE_AA = 16
        _cv2.line = lambda *a, **k: None
        sys.modules["cv2"] = _cv2

# ★ snapshot を最優先 import（_build ではなく、weights と一致する config/model/dataset）
sys.path.insert(0, str(SNAP))
from config import Config            # noqa: E402
from dataset import WellboreSDFDataset  # noqa: E402
from model import GeoSteerNet        # noqa: E402

# --- ローカル上書き（CLAUDE.md: パスは環境差吸収 / 学習でなく推論なので CPU fp32）---
Config.TRAIN_DIR = str(REPO / "input/train")
DEVICE = "cpu"
Config.DEVICE = DEVICE

SMOKE = int(os.environ.get("SMOKE", "0"))


def load_groups(well_files):
    """train.py run_training と同じロジックで 54-typewell-group を well_files 順に割り当てる。"""
    g = pd.read_csv(GROUPS_CSV)
    wcol = "well" if "well" in g.columns else ("case" if "case" in g.columns else g.columns[0])
    gcol = "group" if "group" in g.columns else ("typewell_group" if "typewell_group" in g.columns else g.columns[-1])
    gmap = dict(zip(g[wcol], g[gcol]))
    return [gmap.get(f.name.split("__")[0], f.name.split("__")[0]) for f in well_files]


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    train_dir = Path(Config.TRAIN_DIR)
    well_files = sorted(train_dir.glob(f"*{Config.HORIZONTAL_SUFFIX}"))
    print(f"[gen] wells={len(well_files)} in {train_dir}")
    if not well_files:
        print("[gen] no wells found — abort"); return

    groups = load_groups(well_files)
    print(f"[gen] groups={len(set(groups))}  in_channels={Config.in_channels()}  STAGE={Config.STAGE!r}  device={DEVICE}")

    gkf = GroupKFold(n_splits=Config.N_FOLDS)
    manifest = []
    t0 = time.time()

    for fold, (_tr, val_idx) in enumerate(gkf.split(well_files, groups=groups)):
        ckpt = SNAP / f"fold_{fold}_best.pth"
        if not ckpt.exists():
            print(f"[gen] missing {ckpt} — skip fold {fold}"); continue
        model = GeoSteerNet().to(DEVICE)
        model.output_type = ["inference"]
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        model.eval()

        val_files = [well_files[i] for i in val_idx]
        if SMOKE:
            if fold != 0:
                continue
            val_files = val_files[:SMOKE]
        ds = WellboreSDFDataset(well_files=val_files, is_train=False)
        loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)

        n_done = 0
        for batch in loader:
            with torch.no_grad():
                sdf = model(batch)["sdf"]              # [B,1,T,H] fp32
            sdf_np = sdf.squeeze(1).float().cpu().numpy()   # [B,T,H]
            B = sdf_np.shape[0]
            for b in range(B):
                well = batch["id"][b]
                ol = int(batch["orig_len"][b])
                np.savez_compressed(
                    CACHE / f"{well}.npz",
                    sdf=sdf_np[b].astype(np.float16),                              # [T,H]
                    t_seg_tvt=batch["t_seg_tvt"][b].numpy().astype(np.float32),    # [T]
                    h_seg_tvt=batch["h_seg_tvt"][b].numpy().astype(np.float32),    # [H]
                    history_mask=batch["history_mask"][b].numpy().astype(np.float32),
                    eval_mask=batch["eval_mask"][b].numpy().astype(np.float32),
                    h_tvt_pred=batch["h_tvt_pred"][b].numpy().astype(np.float32),  # 初期rate源
                    t_mask=batch["t_mask"][b].numpy().astype(np.float32),          # [T] 有効型井行
                    orig_tvt=batch["orig_tvt"][b].numpy()[:ol].astype(np.float32), # [orig_len] 真TVT
                    h_ps=np.int64(int(batch["h_ps"][b])),
                    anchor_t_idx=np.int64(int(batch["anchor_t_idx"][b])),
                    fold=np.int64(fold),
                )
                manifest.append((well, fold, ol))
                n_done += 1
        print(f"[gen] fold {fold}: cached {n_done} wells  (elapsed {time.time()-t0:.0f}s)")

    mf = pd.DataFrame(manifest, columns=["well", "fold", "orig_len"])
    mf.to_csv(CACHE / "manifest.csv", index=False)
    print(f"[gen] done: {len(mf)} wells cached -> {CACHE}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
