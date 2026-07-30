#!/usr/bin/env python3
"""exp288 — yiyu arm D の `cons_*` 族を我々の4経路(sg / warp_sg / hmm_sg / sdf_sg)で作る.

定義の出所(1行ずつ突き合わせた):
  yiyu_/ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729/code/a2_deploy/a2_deploy.py:137-162

D のスロット対応:
  paths[:,0] full249 → sg_prop_d      (exp249 anchor の sg pass)
  paths[:,1] WARP    → warp_sg_prop_d
  paths[:,2] HMM     → hmm_sg_prop_d
  paths[:,3] STRIDE  → sdf_sg_prop_d  (我々の4本目は SDF)
  whs = slot 1..3

★D の 15列のうち **4列は v5na の既存列と完全同一**なので足さない([[exp282]] の dup 効果回避)。
  「重複だと思っていたが違った」を防ぐため、この4列も**実際に生成して既存列と max|Δ| を取り**、
  閾値超過で異常終了する。

この module は train_cons.py から import して使う(単体実行すると重複検定だけを行う)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 4経路(D の slot 順)
PATH_COLS = ("sg_prop_d", "warp_sg_prop_d", "hmm_sg_prop_d", "sdf_sg_prop_d")

# 新規に足す 11列
NEW_MEDIAN_SIGN = [
    "cons_whs_median",
    "cons_all_median",
    "cons_sign_positive_count",
    "cons_sign_agree",
]
NEW_MEAN_STD_RANGE = [
    "cons_whs_mean",
    "cons_whs_std",
    "cons_whs_range",
    "cons_all_std",
    "cons_all_range",
    "cons_whs_minus_sgbase",
    "cons_all_minus_sgbase",
]
NEW_ALL = NEW_MEAN_STD_RANGE + NEW_MEDIAN_SIGN   # 7 + 4 = 11

# 重複検定: (D 由来の式, v5na の既存列名)
DUP_CHECKS = (
    ("cons_all_mean", "blend_quad_sg_d"),
    ("cons_warp_minus_hmm", "warp_sg_minus_hmm_sg"),
    ("cons_warp_minus_sdf", "warp_sg_minus_sdf_sg"),
    ("cons_hmm_minus_sdf", "hmm_sg_minus_sdf_sg"),
)
DUP_TOL = 1e-4   # float32 で保持された列同士なので厳密 0 は要求しない


def _paths(work: pd.DataFrame) -> np.ndarray:
    missing = [c for c in PATH_COLS if c not in work.columns]
    if missing:
        raise RuntimeError(f"[cons] 経路列が無い: {missing}")
    return np.column_stack([work[c].to_numpy(np.float32) for c in PATH_COLS])


def dup_values(paths: np.ndarray) -> dict:
    """D の 15列のうち「既存と重複」と判断した4列を、D の式どおりに再計算する."""
    return {
        "cons_all_mean": paths.mean(axis=1),
        "cons_warp_minus_hmm": paths[:, 1] - paths[:, 2],
        "cons_warp_minus_sdf": paths[:, 1] - paths[:, 3],
        "cons_hmm_minus_sdf": paths[:, 2] - paths[:, 3],
    }


def verify_duplicates(work: pd.DataFrame, *, tol: float = DUP_TOL, verbose: bool = True) -> dict:
    """★除外した4列が本当に既存列と一致するかを数値で確認する(ゲート2)."""
    paths = _paths(work)
    dv = dup_values(paths)
    out = {}
    for new_name, old_name in DUP_CHECKS:
        if old_name not in work.columns:
            raise RuntimeError(f"[cons:dup] 既存列 {old_name} が無い(v5na 前提が崩れている)")
        d = float(np.nanmax(np.abs(dv[new_name] - work[old_name].to_numpy(np.float32))))
        out[f"{new_name}__vs__{old_name}"] = d
        if verbose:
            print(f"[cons:dup] {new_name:24s} vs {old_name:24s} max|Δ|={d:.3e} "
                  f"{'DUP(除外)' if d <= tol else '★NOT DUP'}", flush=True)
        if d > tol:
            raise RuntimeError(
                f"[cons:dup] {new_name} は {old_name} と一致しない (max|Δ|={d:.3e} > {tol}). "
                "重複という前提が誤り → この列も追加候補に入れ直すこと")
    return out


def add_cons_features(work: pd.DataFrame, which: str = "full") -> list[str]:
    """`cons_*` を work に追加して列名リストを返す。which = full / msign / msr / none."""
    if which == "none":
        print("[cons] variant=none → 列を追加しない(再現ゲート用)", flush=True)
        return []

    paths = _paths(work)
    whs = paths[:, 1:]                       # D と同じく slot 1..3
    whs_median = np.median(whs, axis=1)
    all_median = np.median(paths, axis=1)
    sg = paths[:, 0]

    vals = {
        # --- mean / std / range / minus (7列)
        "cons_whs_mean": whs.mean(axis=1),
        "cons_whs_std": whs.std(axis=1),
        "cons_whs_range": whs.max(axis=1) - whs.min(axis=1),
        "cons_all_std": paths.std(axis=1),
        "cons_all_range": paths.max(axis=1) - paths.min(axis=1),
        # ★D は minus 系に **median** を使う(mean ではない)。a2_deploy.py:155-156 に忠実。
        "cons_whs_minus_sgbase": whs_median - sg,
        "cons_all_minus_sgbase": all_median - sg,
        # --- median / 符号 (4列)
        "cons_whs_median": whs_median,
        "cons_all_median": all_median,
        "cons_sign_positive_count": (paths > 0).sum(axis=1),
        "cons_sign_agree": (np.abs(np.sign(paths).sum(axis=1)) == 4).astype(np.float32),
    }

    want = {"full": NEW_ALL, "msign": NEW_MEDIAN_SIGN, "msr": NEW_MEAN_STD_RANGE}[which]
    cols = []
    for name in want:
        work[name] = np.asarray(vals[name], dtype=np.float32)
        cols.append(name)
    print(f"[cons] variant={which} added {len(cols)} cols: {cols}", flush=True)
    return cols


REF_AGG_COL = "blend_quad_sg_d"   # 既存の「同じ4経路の平均」= 正しい参照


def leak_check(work: pd.DataFrame, cols: list[str], target: np.ndarray,
               *, margin: float = 0.02, verbose: bool = True) -> dict:
    """ゲート3: 追加列の target 相関が **既存の同型集約列を超えていない**ことを確認する.

    ★閾値の設定を2回間違えたので、正しい理屈を残しておく:
      (誤1)「|ρ| < 0.8」… 追加列は 4本の honest OOF 経路予測の集約なので target と 0.87 相関するのは当然。
      (誤2)「入力経路の max |ρ| を超えたら異常」… **これも誤り**。複数の推定値を平均/中央値に
            すればノイズが減るので、集約は個々の入力より target と強く相関する。それがアンサンブルの原理。
      (正) 参照すべきは **同じ4経路の平均である既存列 `blend_quad_sg_d`**(既に v5na に入っている)。
           median は mean と同程度の相関になるはずで、そこを大きく超えるなら
           「4経路以外の情報が混入した」疑いになる。
    """
    def rho(v):
        v = np.asarray(v, np.float64)
        if np.nanstd(v) < 1e-12:
            return 0.0
        return float(np.corrcoef(v, target)[0, 1])

    if REF_AGG_COL not in work.columns:
        raise RuntimeError(f"[cons:leak] 参照列 {REF_AGG_COL} が無い(v5na 前提が崩れている)")
    inp = {c: rho(work[c].to_numpy(np.float64)) for c in PATH_COLS}
    ref = rho(work[REF_AGG_COL].to_numpy(np.float64))
    out = {c: rho(work[c].to_numpy(np.float64)) for c in cols}
    if verbose:
        for c, r in inp.items():
            print(f"[cons:leak] (input) rho(target, {c:26s}) = {r:+.4f}", flush=True)
        print(f"[cons:leak]  (ref)  rho(target, {REF_AGG_COL:26s}) = {ref:+.4f}  ← 既存の同型集約", flush=True)
        for c, r in sorted(out.items(), key=lambda x: -abs(x[1])):
            print(f"[cons:leak]  (new)  rho(target, {c:26s}) = {r:+.4f}", flush=True)
        print(f"[cons:leak] ref={abs(ref):.4f}  max_new={max(abs(r) for r in out.values()):.4f}  "
              f"margin={margin}", flush=True)
    bad = {c: r for c, r in out.items() if abs(r) > abs(ref) + margin}
    if bad:
        raise RuntimeError(
            f"[cons:leak] 集約列の target 相関が既存の同型集約 {REF_AGG_COL}({abs(ref):.4f}) "
            f"+ {margin} を超えた: {bad}. 4経路以外の情報が混入した疑い")
    return {"input": inp, "ref": {REF_AGG_COL: ref}, "new": out}


def self_check() -> bool:
    """合成データで式の健全性を確認する(実データ不要)."""
    rng = np.random.default_rng(0)
    n = 1000
    df = pd.DataFrame({c: rng.normal(size=n).astype(np.float32) for c in PATH_COLS})
    cols = add_cons_features(df, "full")
    ok = len(cols) == 11
    p = np.column_stack([df[c].to_numpy(np.float64) for c in PATH_COLS])
    ok &= np.allclose(df["cons_all_median"], np.median(p, axis=1), atol=1e-5)
    ok &= np.allclose(df["cons_whs_median"], np.median(p[:, 1:], axis=1), atol=1e-5)
    ok &= np.allclose(df["cons_sign_positive_count"], (p > 0).sum(axis=1))
    ok &= np.allclose(df["cons_sign_agree"], (np.abs(np.sign(p).sum(axis=1)) == 4).astype(float))
    # range >= std*0 かつ非負、median は min..max の間
    ok &= bool((df["cons_all_range"] >= 0).all() and (df["cons_all_std"] >= 0).all())
    ok &= bool(((df["cons_all_median"] >= p.min(axis=1) - 1e-5)
                & (df["cons_all_median"] <= p.max(axis=1) + 1e-5)).all())
    # msign / msr の分割が full の分割になっているか
    ok &= set(NEW_MEDIAN_SIGN) | set(NEW_MEAN_STD_RANGE) == set(NEW_ALL)
    ok &= not (set(NEW_MEDIAN_SIGN) & set(NEW_MEAN_STD_RANGE))
    print(f"[cons:self_check] {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if self_check() else 1)
