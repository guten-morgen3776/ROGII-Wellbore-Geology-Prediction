"""exp285 / STEP 0b — CNN-SDF の**生マップ**から点ごとのスカラー特徴を抽出する。

exp284 の run_matrix.py は sdf/seg マップを復号したあと捨てている。しかしマップには
「この点の推定がどれだけ確信を持てるか」という、**予測値からは復元できない量**が入っている:

  sdf_absmin  … min_t |sdf[t,h]|          零交差の近さ。大きい = どの行も零でない = 不確か
  sdf_sharp   … 零交差まわりの |sdf| の傾き。大きい = 位置が鋭く決まる
  seg_peak    … max_t seg[t,h]            セグメンテーションの確信度
  seg_ent     … 列方向 seg の正規化エントロピー。大きい = 多峰/曖昧
  seg_n_peak  … seg > 0.5*peak の連結成分数。>1 = 多峰(ゴースト)
  path_gap_T  … |argmin 行 − viterbi 行|  復号どうしの行単位不一致
  ver_gap_T   … |v3.1 argmin 行 − v3.51 argmin 行| ★2版でしか作れない不一致

★ [[exp283]] の教訓「木が自力で作れない量ほど特徴として価値がある」に直接該当する
  (どれも T 方向の集約で、411列のどれからも復元できない)。

honest 性: すべて「その井を train に含まない fold の ckpt」の forward 出力だけから作る。
真値(TVT)は一切参照しない。exp284 と同じ経路・同じ fold(exp276/foldmap_geo.json と 773/773 一致)。

H グリッド(520列)→ 原サンプル(可変長)への写像は exp284 と同じ `map_h_to_original` を使うが、
★スカラー特徴には**アンカー節点を入れない**(アンカーは TVT の値であって confidence ではない)。

出力: artifacts/sdf_map_features.parquet  (3,783,989行 × 特徴列、canonical 行順)
      artifacts/sdf_map_meta.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parents[1]
E284 = REPO / "EXP" / "exp284"
os.environ.setdefault("ROGII_COMP_DIR", str(REPO / "input"))
os.environ.setdefault("ROGII_SPLIT_CSV", str(REPO / "wody_wody" / "geo_kmeans_5fold.csv"))
sys.path.insert(0, str(E284 / "port"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from config.cnn_sdf_config import Config  # noqa: E402
from src.dataset import WellboreSDFDataset  # noqa: E402
from src.model import GeoSteerNet  # noqa: E402
from src.train import map_h_to_original, viterbi_decode_future  # noqa: E402

WEIGHTS = {
    "v31": REPO / "wody_wody" / "kaggle_infer_v3.1" / "weights",
    "v351": REPO / "wody_wody" / "kaggle_infer_v3.51" / "weights",
}

FEAT_COLS = [
    "sdfmap_absmin", "sdfmap_sharp", "sdfmap_seg_peak", "sdfmap_seg_ent",
    "sdfmap_seg_npeak", "sdfmap_path_gap_t", "sdfmap_ver_gap_t",
    "sdfmap_absmin_v31", "sdfmap_absmin_v351", "sdfmap_seg_peak_spread",
]


def column_features(sdf: np.ndarray, seg: np.ndarray) -> dict[str, np.ndarray]:
    """(T,H) マップ → H 本の列ごとスカラー。すべて T 方向の集約。"""
    a = np.abs(sdf)                                   # (T, H)
    t_star = np.argmin(a, axis=0)                     # (H,)
    h_idx = np.arange(a.shape[1])
    absmin = a[t_star, h_idx]

    # 零交差の鋭さ = t* の左右 ±3 行での |sdf| の平均上昇量
    T = a.shape[0]
    lo = np.clip(t_star - 3, 0, T - 1)
    hi = np.clip(t_star + 3, 0, T - 1)
    sharp = 0.5 * ((a[lo, h_idx] - absmin) + (a[hi, h_idx] - absmin))

    peak = seg.max(axis=0)
    p = seg / (seg.sum(axis=0, keepdims=True) + 1e-9)
    ent = -(p * np.log(p + 1e-9)).sum(axis=0) / np.log(T)      # 0..1

    above = seg > (0.5 * peak[None, :] + 1e-9)
    # 列ごとの連結成分数 = 立ち上がりの本数
    npeak = (above.astype(np.int8)[1:] > above.astype(np.int8)[:-1]).sum(axis=0) + above[0].astype(np.int64)

    return {"absmin": absmin.astype(np.float32), "sharp": sharp.astype(np.float32),
            "seg_peak": peak.astype(np.float32), "seg_ent": ent.astype(np.float32),
            "seg_npeak": npeak.astype(np.float32), "t_star": t_star.astype(np.float32)}


def to_original(vals_H: np.ndarray, o_len: int, h_ps: int, h_s: int) -> np.ndarray:
    """H グリッドのスカラー列 → 原サンプル。★アンカー節点は入れない。"""
    return map_h_to_original(
        vals_H.astype(np.float64), o_len=o_len, h_ps=h_ps, H_S=h_s,
        H_H=Config.H_H, H_F=Config.H_F, anchor_tvt=None,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=Config.DEVICE)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="artifacts/sdf_map_features.parquet")
    args = ap.parse_args()

    device = args.device
    torch.manual_seed(Config.SEED)
    print(f"device={device} torch={torch.__version__}")

    fold_of = json.loads((E284 / "artifacts" / "folds.json").read_text())["fold_of"]
    # ★fold ゲート: exp276 の foldmap と 773/773 一致していることを実行時に確認
    fm276 = json.loads((REPO / "EXP" / "exp276" / "foldmap_geo.json").read_text())["fold_of"]
    assert set(fm276) == set(fold_of), "well 集合が exp276 foldmap と不一致"
    mism = [w for w in fold_of if int(fm276[w]) != int(fold_of[w])]
    assert not mism, f"★fold 不一致 {len(mism)}井 → SDF 特徴が評価foldを見る危険。中止"
    print(f"[gate] fold: exp284 == exp276/foldmap_geo.json  773/773 一致")

    train_dir = Path(Config.TRAIN_DIR)
    well_files = sorted(train_dir.glob(f"*{Config.HORIZONTAL_SUFFIX}"))
    if args.limit:
        well_files = well_files[: args.limit]

    models: dict[str, dict[int, GeoSteerNet]] = {}
    for ver, wdir in WEIGHTS.items():
        models[ver] = {}
        for f in range(Config.N_FOLDS):
            m = GeoSteerNet().to(device)
            m.output_type = ["inference"]
            inc = m.load_state_dict(
                torch.load(wdir / f"fold_{f}_best.pth", map_location=device, weights_only=True),
                strict=True)
            assert not inc.missing_keys and not inc.unexpected_keys
            m.eval()
            models[ver][f] = m
        print(f"  loaded {ver}: 5 folds")

    chunks: list[pd.DataFrame] = []
    wells_out: list[str] = []
    t0 = time.time()
    for wi, wf in enumerate(well_files):
        wid = wf.name.split("__")[0]
        f = fold_of[wid]
        df = pd.read_csv(wf, usecols=["TVT_input"])
        o_len = len(df)
        eval_mask = df["TVT_input"].isna().values

        sample = WellboreSDFDataset(well_files=[wf], is_train=False)[0]
        batch = {k: (v.unsqueeze(0).to(device) if torch.is_tensor(v) else v)
                 for k, v in sample.items()}
        h_ps, h_s = int(sample["h_ps"]), int(sample["h_s"])
        anchor_t_idx = int(sample["anchor_t_idx"])

        raw = {}
        for ver in ("v31", "v351"):
            with torch.no_grad():
                out = models[ver][f](batch)
            raw[ver] = (out["sdf"][0, 0].float().cpu().numpy(),
                        out["seg"][0, 0].float().cpu().numpy())
        sdf_a = 0.5 * (raw["v31"][0] + raw["v351"][0])
        seg_a = 0.5 * (raw["v31"][1] + raw["v351"][1])

        fa = column_features(sdf_a, seg_a)
        f31 = column_features(*raw["v31"])
        f351 = column_features(*raw["v351"])

        # 復号どうしの行単位不一致(平均マップ上、vit_best 設定)
        vit_t = viterbi_decode_future(np.abs(sdf_a).astype(np.float32),
                                      anchor_t_idx=anchor_t_idx, H_H=Config.H_H,
                                      transition_penalty=0.05).astype(np.float32)
        path_gap = np.abs(fa["t_star"] - vit_t)
        ver_gap = np.abs(f31["t_star"] - f351["t_star"])

        cols_H = {
            "sdfmap_absmin": fa["absmin"], "sdfmap_sharp": fa["sharp"],
            "sdfmap_seg_peak": fa["seg_peak"], "sdfmap_seg_ent": fa["seg_ent"],
            "sdfmap_seg_npeak": fa["seg_npeak"], "sdfmap_path_gap_t": path_gap,
            "sdfmap_ver_gap_t": ver_gap,
            "sdfmap_absmin_v31": f31["absmin"], "sdfmap_absmin_v351": f351["absmin"],
            "sdfmap_seg_peak_spread": np.abs(f31["seg_peak"] - f351["seg_peak"]),
        }
        rec = {c: to_original(v, o_len, h_ps, h_s)[eval_mask].astype(np.float32)
               for c, v in cols_H.items()}
        chunks.append(pd.DataFrame(rec))
        wells_out.append(wid)

        if (wi + 1) % 50 == 0 or wi == len(well_files) - 1:
            el = time.time() - t0
            print(f"  [{wi+1}/{len(well_files)}] {el/(wi+1):.2f}s/well "
                  f"eta {(len(well_files)-wi-1)*el/(wi+1)/60:.1f}min", flush=True)

    feat = pd.concat(chunks, ignore_index=True)
    assert list(feat.columns) == FEAT_COLS, f"列順が想定外: {list(feat.columns)}"
    out = EXP_DIR / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    feat.to_parquet(out, index=False)

    meta = {"n_rows": int(len(feat)), "n_wells": len(wells_out), "cols": FEAT_COLS,
            "source": "wody v3.1 + v3.51, fold=exp284/artifacts/folds.json (==exp276 foldmap_geo)",
            "anchor_knot": False, "elapsed_min": (time.time() - t0) / 60,
            "describe": json.loads(feat.describe().to_json())}
    (EXP_DIR / "artifacts" / "sdf_map_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nwrote {out}  rows={len(feat):,}  cols={len(FEAT_COLS)}")
    print(feat.describe().T[["mean", "std", "min", "max"]].to_string())
    print(f"elapsed {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
