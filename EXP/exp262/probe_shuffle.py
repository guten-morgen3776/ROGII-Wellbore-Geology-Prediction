#!/usr/bin/env python3
"""exp262 leak probe: shuffled-target test.

v4 の学習を「target を井単位でシャッフルした状態」で回し、CV が persistence 相当まで
劣化するかを見る。劣化しなければ = 特徴のどこかに valid 井の答えが入っている(リーク)。

モード:
  control      : 通常 target（対照）
  shuffle_full : 井 w の target 系列を、別の井 d の target 系列を長さ n_w に
                 線形リサンプルしたもので丸ごと置換（井間の対応を完全破壊）
  shuffle_level: y' = y - mean_w(y) + mean_d(y)（井レベルだけ入れ替え、井内 shape は保持）
                 → 井レベル情報のリークだけを狙い撃ちする

参照点:
  - RMS(target)              = その部分集合での persistence RMSE（predict 0）
  - RMS(shuffled target)     = shuffle 後の persistence RMSE
リークが無ければ shuffle 版の CV RMSE ≒ RMS(shuffled target)（僅かに下回る程度）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_modelb as T  # noqa: E402

OUT = HERE / "artifacts" / "leak_audit"


def make_shuffle(wells: np.ndarray, y: np.ndarray, mode: str, seed: int):
    """井単位シャッフル。wells は行順（井はブロックで連続している前提を検証する）。"""
    # 井のブロック境界
    uw, first = np.unique(wells, return_index=True)
    order = np.argsort(first)
    uw = uw[order]
    starts = np.sort(first)
    ends = np.r_[starts[1:], len(wells)]
    for s, e, w in zip(starts, ends, uw):
        if not (wells[s:e] == w).all():
            raise RuntimeError(f"well {w} is not a contiguous block")
    nW = len(uw)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(nW)
    # 固定点を潰す（自分自身の target を貰ってしまう井を作らない）
    for i in range(nW):
        if perm[i] == i:
            j = (i + 1) % nW
            perm[i], perm[j] = perm[j], perm[i]
    assert not (perm == np.arange(nW)).any(), "fixed point remains"

    ys = np.empty_like(y)
    for i in range(nW):
        d = perm[i]
        s, e = starts[i], ends[i]
        ds, de = starts[d], ends[d]
        src = y[ds:de].astype(np.float64)
        n, m = e - s, de - ds
        if mode == "shuffle_full":
            if m == 1:
                ys[s:e] = src[0]
            else:
                xi = np.linspace(0.0, 1.0, n) if n > 1 else np.array([0.5])
                xs = np.linspace(0.0, 1.0, m)
                ys[s:e] = np.interp(xi, xs, src)
        elif mode == "shuffle_level":
            ys[s:e] = y[s:e] - y[s:e].mean() + src.mean()
        else:
            raise ValueError(mode)
    return ys.astype(np.float32), perm, uw, starts, ends


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["control", "shuffle_full", "shuffle_level",
                                       "pc_broken_folds", "pc_level_leak"], required=True)
    ap.add_argument("--wells", type=int, default=250)
    ap.add_argument("--n-estimators", type=int, default=800)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--early-stopping", type=int, default=100)
    ap.add_argument("--shuffle-seed", type=int, default=20260721)
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    tag = args.tag or f"probe_{args.mode}_w{args.wells}"
    argv = [
        "--features", "v4",
        "--wells", str(args.wells),
        "--n-estimators", str(args.n_estimators),
        "--learning-rate", str(args.learning_rate),
        "--early-stopping", str(args.early_stopping),
        "--n-jobs", str(args.n_jobs),
        "--log-period", "200",
        "--out-root", str(OUT / "probe_runs"),
        "--tag", tag,
    ]
    a = T.parse_args(argv)
    t0 = time.time()

    # ★sidecar は 773井フルなので、先頭 N 井のブロック長に切り詰める。
    #   切り詰めの正しさは build_matrix 内の anchor 整合ゲート
    #   (sg_base_d vs public_lgb_base_d max|Δ| <= 1e-3) が独立に担保する。
    import pyarrow.dataset as _ds
    _w = _ds.dataset(str(a.xy), format="parquet").to_table(columns=["well"])
    _w = _w.column("well").to_numpy(zero_copy_only=False).astype(str)
    _, _fi = np.unique(_w, return_index=True)
    _keep = set(_w[np.sort(_fi)][: a.wells])
    ROW_HI = int(np.max(np.nonzero(np.isin(_w, list(_keep)))[0])) + 1
    del _w
    print(f"[probe] sidecar truncation ROW_HI={ROW_HI}", flush=True)
    _orig_read = T.read_sidecar

    def _read_trunc(path, *, prefix=None):
        s = _orig_read(path, prefix=prefix)
        return s.iloc[:ROW_HI].reset_index(drop=True) if len(s) > ROW_HI else s

    T.read_sidecar = _read_trunc

    work, feats, meta = T.build_matrix(a)
    T.check_features(feats)
    print(f"[features] TOTAL={len(feats)}", flush=True)

    wells = work["well"].astype(str).to_numpy()
    y0 = work["target"].to_numpy(np.float32).copy()
    rms_orig = float(np.sqrt(np.mean(y0.astype(np.float64) ** 2)))
    info = {"mode": args.mode, "n_wells": int(len(np.unique(wells))), "n_rows": int(len(y0)),
            "n_features": len(feats), "rms_target_original": rms_orig}

    if args.mode == "control":
        info["rms_target_used"] = rms_orig
    elif args.mode == "pc_broken_folds":
        # ★陽性対照1: shuffle_full と同じ target のまま、fold 分割だけを壊す
        #   (井ではなくランダムな行グループで GroupKFold する → 同じ井が train/valid 両方に入る)
        #   → 「シャッフル済み target を train 側から丸暗記できる」ので大きな gain が出るはず。
        #     出れば shuffled-target test に検出力があることの証明になる。
        ys = make_shuffle(wells, y0, "shuffle_full", args.shuffle_seed)[0]
        work["target"] = ys
        rng = np.random.default_rng(999)
        work["well"] = rng.integers(0, 1000, len(y0)).astype(str)
        info["rms_target_used"] = float(np.sqrt(np.mean(ys.astype(np.float64) ** 2)))
        info["note"] = "positive control: row-random groups (folds deliberately broken)"
        print("[pc] folds broken: groups = random row ids (井ではない)", flush=True)
    elif args.mode == "pc_level_leak":
        # ★陽性対照2: 通常 target のまま「井平均 target」列を1本注入する
        #   (yiyu の surface-prior 自井leak と同型の level リーク)
        wm = (np.bincount(np.unique(wells, return_inverse=True)[1], weights=y0.astype(np.float64))
              / np.bincount(np.unique(wells, return_inverse=True)[1]))
        work["pc_injected_wellmean"] = wm[np.unique(wells, return_inverse=True)[1]].astype(np.float32)
        feats = feats + ["pc_injected_wellmean"]
        info["rms_target_used"] = rms_orig
        info["note"] = "positive control: injected per-well mean target (level leak)"
        print("[pc] injected pc_injected_wellmean (level leak)", flush=True)
    else:
        ys, perm, uw, starts, ends = make_shuffle(wells, y0, args.mode, args.shuffle_seed)
        work["target"] = ys
        info["rms_target_used"] = float(np.sqrt(np.mean(ys.astype(np.float64) ** 2)))
        info["corr_shuffled_vs_original"] = float(np.corrcoef(y0, ys)[0, 1])
        info["shuffle_seed"] = args.shuffle_seed
        print(f"[shuffle] mode={args.mode} rms {rms_orig:.4f} -> {info['rms_target_used']:.4f} "
              f"corr={info['corr_shuffled_vs_original']:.6f}", flush=True)

    out_dir = Path(a.out_root) / tag
    holder = [work]
    del work
    res = T.train(holder, feats, a, out_dir)
    info["pooled"] = res["pooled"]
    info["folds"] = res["folds"]
    info["top_features"] = res["top_features"][:15]
    info["elapsed_s"] = round(time.time() - t0, 1)
    info["cmd_args"] = vars(args)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"probe_{args.mode}.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"\n[RESULT] mode={args.mode} cv_rmse={res['pooled']['rmse']:.6f} "
          f"persistence(rms target)={info['rms_target_used']:.6f} "
          f"gain={info['rms_target_used'] - res['pooled']['rmse']:.6f} "
          f"({info['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
