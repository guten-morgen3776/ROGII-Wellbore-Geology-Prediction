#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp282 STEP1 — geo_v5na(411列)の冗長スキャン。

exp276 geo_v5na の学習行列を**そのまま**再構成し(base249 + sidecar 5本 + cross 63)、
列どうしの冗長性を3つの基準で機械的に検出する。

  (1) 完全一致       : max|Δ| == 0 を **全 3,783,989 行**で検算(部分標本の見かけ一致を排除)
  (2) 単調同値       : Spearman |ρ_s| == 1.0 (アフィン/単調変換 = 木にとって同一の分割軸)
  (3) 高相関クラスタ : Pearson と Spearman の **両方** が閾値超え(重テールで膨らむ Pearson 単独を信じない)

出力 redundancy_report.json は make_drops.py が読んで drops/*.txt を生成する。

★行列の作り方は EXP/exp276/train_modelb.py build_matrix と同一(sidecar prefix・cross の
  列順・anchor_label=exp249)。cross は exp276/build_cross_features.py の add_cross_features を
  import して使う(trainer の inline 実装と bit 一致がゲート済み)。

使い方:
  EXP/exp008/.venv/bin/python scan_redundancy.py                # 既定(row stride 4)
  EXP/exp008/.venv/bin/python scan_redundancy.py --stride 16    # 速い下見
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
E276 = REPO / "EXP" / "exp276"
E242 = REPO / "EXP" / "exp242" / "artifacts" / "full"
SIDE = E276 / "artifacts" / "sidecars"
ANCH = E276 / "artifacts" / "anchors"
IMP = E276 / "artifacts" / "modelb" / "geo_v5na" / "feature_importances.csv"

ANCHOR_LABEL = "exp249"


def _load_cross_lib():
    spec = importlib.util.spec_from_file_location("bcf", E276 / "build_cross_features.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_sidecar_cols(path: Path, prefix: str = "") -> list[str]:
    import pyarrow.parquet as pq
    return [prefix + c for c in pq.ParquetFile(path).schema.names if c != "__index_level_0__"]


def build_matrix(stride: int, verbose: bool = True) -> tuple[pd.DataFrame, list[str], dict]:
    """geo_v5na と同一の 411列を stride 間引きで組み立てる。"""
    t0 = time.time()
    base_features = json.loads((E242 / "features.json").read_text())
    df = pd.read_parquet(E242 / "Xy.parquet", columns=base_features)
    n_full = len(df)
    df = df.iloc[::stride].reset_index(drop=True)
    if verbose:
        print(f"[base] {n_full:,} -> {len(df):,} rows (stride={stride}), {len(base_features)} cols "
              f"({time.time()-t0:.0f}s)", flush=True)
    parts = [df]
    block: dict[str, list[str]] = {"base249": list(base_features)}

    def add(path: Path, prefix: str, key: str) -> None:
        d = pd.read_parquet(path)
        d = d[[c for c in d.columns if c != "__index_level_0__"]]
        d.columns = [prefix + c for c in d.columns]
        assert len(d) == n_full, f"row mismatch {path.name}: {len(d)} vs {n_full}"
        d = d.iloc[::stride].reset_index(drop=True)
        for c in d.columns:
            d[c] = np.nan_to_num(d[c].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        parts.append(d)
        block[key] = list(d.columns)
        if verbose:
            print(f"[side] {path.name} -> {len(d.columns)} cols (prefix={prefix!r})", flush=True)

    add(SIDE / "exp249_sg_path_features.parquet", "", "sg")
    add(SIDE / "exp249_member_path_features.parquet", "", "member")
    add(SIDE / "warp_sg_path_features.parquet", "warp_", "warp_sg")
    add(SIDE / "hmm_sg_path_features.parquet", "hmm_", "hmm_sg")
    add(SIDE / "sdf_sg_path_features.parquet", "sdf_", "sdf_sg")

    work = pd.concat([p.reset_index(drop=True) for p in parts], axis=1)
    del parts, df
    gc.collect()

    # cross が要求する atom 列(trainer は anchor を別途 load するが、sidecar の *_base_d と
    # 恒等一致することが exp276 の実行時ゲート max|Δ|=0 で保証されている)
    work["public_lgb_base_d"] = work["sg_base_d"].to_numpy(np.float32)
    work["warp_base_d"] = work["warp_sg_base_d"].to_numpy(np.float32)
    work["hmm_base_d"] = work["hmm_sg_base_d"].to_numpy(np.float32)
    work["sdf_base_d"] = work["sdf_sg_base_d"].to_numpy(np.float32)

    m = _load_cross_lib()
    cross = m.add_cross_features(work, with_hmm=True, with_sdf=True,
                                 anchor_label=ANCHOR_LABEL, verbose=verbose)
    block["cross"] = list(cross)
    block["arm_base_raw"] = ["hmm_base_d", "sdf_base_d"]

    feats = list(dict.fromkeys(
        base_features + block["sg"] + block["member"] + block["warp_sg"]
        + block["hmm_sg"] + block["sdf_sg"] + cross + ["hmm_base_d", "sdf_base_d"]))
    ref = json.loads((E276 / "artifacts" / "modelb" / "geo_v5na" / "features.json").read_text())
    assert feats == ref, (
        f"列集合/順序が geo_v5na と不一致: n={len(feats)} vs {len(ref)}; "
        f"only-ours={[c for c in feats if c not in ref][:5]} only-ref={[c for c in ref if c not in feats][:5]}")
    print(f"[gate] 列名・順序が geo_v5na/features.json と完全一致 ({len(feats)}列) OK", flush=True)
    return work, feats, block


def exact_dupe_full_rows(pairs: list[tuple[str, str]]) -> dict[str, float]:
    """候補ペアだけ **全行** で max|Δ| を検算する(部分標本の見かけ一致を排除)。"""
    if not pairs:
        return {}
    need = sorted({c for p in pairs for c in p})
    src: dict[str, np.ndarray] = {}
    base_features = set(json.loads((E242 / "features.json").read_text()))
    want_base = [c for c in need if c in base_features]
    if want_base:
        d = pd.read_parquet(E242 / "Xy.parquet", columns=want_base)
        for c in want_base:
            src[c] = d[c].to_numpy(np.float64)
        del d
    side_map = [
        (SIDE / "exp249_sg_path_features.parquet", ""),
        (SIDE / "exp249_member_path_features.parquet", ""),
        (SIDE / "warp_sg_path_features.parquet", "warp_"),
        (SIDE / "hmm_sg_path_features.parquet", "hmm_"),
        (SIDE / "sdf_sg_path_features.parquet", "sdf_"),
    ]
    import pyarrow.parquet as pq
    for path, pre in side_map:
        avail = {pre + c: c for c in pq.ParquetFile(path).schema.names}
        want = [c for c in need if c in avail and c not in src]
        if not want:
            continue
        d = pd.read_parquet(path, columns=[avail[c] for c in want])
        for c in want:
            v = d[avail[c]].to_numpy(np.float32)
            src[c] = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        del d
        gc.collect()
    # cross / arm_base_raw 系は atom から再計算(全行)
    missing = [c for c in need if c not in src]
    if missing:
        work, feats, _ = build_matrix(stride=1, verbose=False)
        for c in missing:
            src[c] = work[c].to_numpy(np.float64)
        del work
        gc.collect()
    out = {}
    for a, b in pairs:
        out[f"{a}|{b}"] = float(np.max(np.abs(src[a] - src[b])))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--stride", type=int, default=4, help="相関計算の行間引き(既定4=946k行)")
    p.add_argument("--thresholds", default="0.99,0.995,0.999")
    p.add_argument("--work-threshold", type=float, default=0.995,
                   help="drop リスト生成に使う閾値(Pearson と Spearman の両方)")
    p.add_argument("--out", type=Path, default=EXP_DIR / "redundancy_report.json")
    p.add_argument("--no-full-verify", action="store_true")
    a = p.parse_args(argv)

    work, feats, block = build_matrix(a.stride)
    n = len(work)

    print(f"\n[corr] {len(feats)}列 × {n:,}行 の Pearson / Spearman を計算…", flush=True)
    t0 = time.time()
    X = np.empty((len(feats), n), dtype=np.float32)
    for i, c in enumerate(feats):
        v = work[c].to_numpy(np.float32)
        X[i] = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    del work
    gc.collect()

    # ★float64 で正規化する。float32 の丸めだと「完全一致の2列」の ρ が 0.99998 程度まで
    #   落ち、閾値 0.99999 のスクリーニングが既知の完全一致ペアを取りこぼす(実測)。
    def corr_of(M: np.ndarray) -> np.ndarray:
        M = M.astype(np.float64, copy=True)
        M -= M.mean(axis=1, keepdims=True)
        sd = np.sqrt((M * M).sum(axis=1))
        sd[sd == 0] = 1.0
        M /= sd[:, None]
        C = M @ M.T
        del M
        gc.collect()
        np.clip(C, -1.0, 1.0, out=C)
        return C

    # 定数列(分散ゼロ)は先に拾う(X を消す前)
    const = [feats[i] for i in range(len(feats)) if float(X[i].std()) == 0.0]
    Cp = corr_of(X)
    print(f"[corr] Pearson done ({time.time()-t0:.0f}s)", flush=True)
    R = np.empty_like(X)
    for i in range(len(feats)):
        R[i] = np.argsort(np.argsort(X[i], kind="stable"), kind="stable").astype(np.float32)
    del X
    gc.collect()
    Cs = corr_of(R)
    del R
    gc.collect()
    print(f"[corr] Spearman done ({time.time()-t0:.0f}s)", flush=True)

    imp = pd.read_csv(IMP)
    gain = dict(zip(imp["feature"], imp["gain_pct"]))
    split = dict(zip(imp["feature"], imp["split"]))

    ths = [float(s) for s in a.thresholds.split(",")]
    idx = {c: i for i, c in enumerate(feats)}
    blk_of = {c: k for k, cols in block.items() for c in cols}

    report: dict = {
        "exp": "exp282", "step": "STEP1 redundancy scan",
        "source": "exp276 geo_v5na 411列(build_matrix 再構成, features.json 完全一致ゲート済)",
        "n_rows_corr": int(n), "stride": int(a.stride), "n_cols": len(feats),
        "block_counts": {k: len(v) for k, v in block.items()},
        "constant_cols": const,
        "unused_split0": sorted([c for c in feats if split.get(c, 0) == 0]),
        "thresholds": {},
    }

    def components(th: float) -> list[list[str]]:
        M = (np.abs(Cp) >= th) & (np.abs(Cs) >= th)
        np.fill_diagonal(M, False)
        seen, comps = set(), []
        for i, c in enumerate(feats):
            if c in seen or not M[i].any():
                continue
            stack, comp = [i], []
            while stack:
                j = stack.pop()
                if feats[j] in seen:
                    continue
                seen.add(feats[j])
                comp.append(feats[j])
                stack += list(np.nonzero(M[j])[0])
            comps.append(sorted(comp))
        return sorted(comps, key=len, reverse=True)

    for th in ths:
        comps = components(th)
        report["thresholds"][f"{th}"] = {
            "n_components": len(comps),
            "n_redundant_cols": int(sum(len(c) - 1 for c in comps)),
            "components": [
                {"cols": c, "n": len(c),
                 "blocks": sorted({blk_of.get(x, "?") for x in c}),
                 "gain_pct": round(sum(gain.get(x, 0.0) for x in c), 4),
                 "keep": max(c, key=lambda x: (gain.get(x, 0.0), split.get(x, 0), -len(x)))}
                for c in comps
            ],
        }
        print(f"[th={th}] 成分{len(comps)}個 / 冗長候補 {sum(len(c)-1 for c in comps)}列", flush=True)

    # ---- 完全一致 / 単調同値の候補を全行で検算
    # ★スクリーニングは緩く(|ρ|>=0.9999 のどちらか)。判定の真値は全行 max|Δ| の方に置く。
    SCREEN = 0.9999
    cand = [(feats[i], feats[j])
            for i in range(len(feats)) for j in range(i + 1, len(feats))
            if abs(Cs[i, j]) >= SCREEN or abs(Cp[i, j]) >= SCREEN]
    print(f"\n[exact] 候補 {len(cand)}ペア(|ρp| or |ρs| >= {SCREEN})を全行で検算…", flush=True)
    verified = {} if a.no_full_verify else exact_dupe_full_rows(cand)

    def classify(rp: float, rs: float, d: float | None) -> str:
        if d is not None and d == 0.0:
            return "exact_duplicate"          # 値が完全に同一
        if d is not None and d < 1e-5:
            return "near_exact"               # float32 誤差レベル
        if abs(rs) >= 0.999999:
            return "monotone_identical"       # 順位が同一 = 木にとって同じ分割軸
        if abs(rp) >= SCREEN and abs(rs) < 0.99:
            return "pearson_artifact"         # ★重テール外れ値が作る見かけ相関。冗長でない
        return "near_duplicate"

    report["exact_candidates"] = []
    for p in cand:
        rp, rs = float(Cp[idx[p[0]], idx[p[1]]]), float(Cs[idx[p[0]], idx[p[1]]])
        d = verified.get(f"{p[0]}|{p[1]}")
        report["exact_candidates"].append(
            {"a": p[0], "b": p[1], "pearson": rp, "spearman": rs,
             "max_abs_diff_full_rows": d, "verdict": classify(rp, rs, d),
             "blocks": [blk_of.get(p[0], "?"), blk_of.get(p[1], "?")]})
    import collections as _c
    tally = _c.Counter(d["verdict"] for d in report["exact_candidates"])
    print(f"[exact] 判定内訳: {dict(tally)}", flush=True)
    for d in sorted(report["exact_candidates"], key=lambda x: x["verdict"]):
        dd = d["max_abs_diff_full_rows"]
        print(f"  {d['verdict']:18s} ρp={d['pearson']:.6f} ρs={d['spearman']:+.6f} "
              f"max|Δ|={'n/a' if dd is None else f'{dd:.6g}':>10s}  {d['a']}  ~  {d['b']}", flush=True)

    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[out] {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
