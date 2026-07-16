#!/usr/bin/env python3
"""exp242: 出荷 booster(fold1..5)から feature importance を後付け抽出。

yiyu の full249 には models/fold{1..5}.txt しか無く importance CSV は同梱されて
いないため、5 fold の booster から gain / split importance を取り出して平均する。

出力:
  artifacts/full/feature_importance.csv   … feature, gain_mean, gain_std, split_mean, split_std, gain_rank, split_rank
  exp242_feature_importance_gain.png      … 上位30の gain 横棒
  exp242_feature_importance_split.png     … 上位30の split 横棒
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    # py3.12 で壊れている環境向けフォールバック(同梱 ipaexg.ttf を直接登録)
    import glob
    from matplotlib import font_manager

    for _p in glob.glob("**/ipaexg.ttf", recursive=True):
        try:
            font_manager.fontManager.addfont(_p)
            matplotlib.rcParams["font.family"] = "IPAexGothic"
            break
        except Exception:
            pass

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "yiyu_" / "full249" / "models"
ART = REPO / "EXP" / "exp242" / "artifacts" / "full"
OUT_PNG = REPO / "EXP" / "exp242"
N_FOLDS = 5
TOPN = 30


def main() -> None:
    gains, splits, names = [], [], None
    for k in range(1, N_FOLDS + 1):
        b = lgb.Booster(model_file=str(MODELS / f"fold{k}.txt"))
        fn = b.feature_name()
        if names is None:
            names = fn
        else:
            assert names == fn, f"feature order mismatch at fold{k}"
        gains.append(b.feature_importance(importance_type="gain"))
        splits.append(b.feature_importance(importance_type="split"))
        print(f"fold{k}: {len(fn)} features loaded", flush=True)

    G = np.array(gains, float)   # (5, n_feat)
    S = np.array(splits, float)
    # gain は fold ごとに合計スケールが違う(木本数/データ量差)ので割合正規化してから平均
    Gn = G / G.sum(axis=1, keepdims=True)
    Sn = S / S.sum(axis=1, keepdims=True)

    df = pd.DataFrame({
        "feature": names,
        "gain_mean": Gn.mean(0),
        "gain_std": Gn.std(0),
        "split_mean": Sn.mean(0),
        "split_std": Sn.std(0),
        "gain_raw_mean": G.mean(0),
        "split_raw_mean": S.mean(0),
    })
    df["gain_pct"] = 100 * df["gain_mean"]
    df["split_pct"] = 100 * df["split_mean"]
    df = df.sort_values("gain_mean", ascending=False).reset_index(drop=True)
    df["gain_rank"] = np.arange(1, len(df) + 1)
    df["split_rank"] = df["split_mean"].rank(ascending=False, method="min").astype(int)

    df.to_csv(ART / "feature_importance.csv", index=False)
    print(f"\nsaved {ART / 'feature_importance.csv'}  ({len(df)} features)", flush=True)

    print("\n=== Top 25 by gain (fold平均, 寄与割合%) ===", flush=True)
    with pd.option_context("display.max_rows", 30, "display.width", 120):
        print(df.head(25)[["gain_rank", "feature", "gain_pct", "split_pct", "split_rank"]].to_string(index=False),
              flush=True)

    cum = df["gain_mean"].cumsum()
    for thr in (0.5, 0.8, 0.9, 0.95):
        n = int((cum <= thr).sum()) + 1
        print(f"  gain の {int(thr*100)}% を占めるのは上位 {n} / {len(df)} 特徴", flush=True)

    # --- plots ---
    for col, pct_col, title, fname, color in [
        ("gain_mean", "gain_pct", "Gain importance (寄与量, fold平均正規化)",
         "exp242_feature_importance_gain.png", "#2b8cbe"),
        ("split_mean", "split_pct", "Split importance (分岐回数, fold平均正規化)",
         "exp242_feature_importance_split.png", "#e6550d"),
    ]:
        top = df.sort_values(col, ascending=False).head(TOPN).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, 10))
        ax.barh(top["feature"], top[pct_col], color=color)
        ax.set_xlabel("寄与割合 (%)")
        ax.set_title(f"full249 LightGBM — {title}\n上位{TOPN} / 249特徴 (fold1-5 出荷booster)")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT_PNG / fname, dpi=120)
        plt.close(fig)
        print(f"saved {OUT_PNG / fname}", flush=True)


if __name__ == "__main__":
    main()
