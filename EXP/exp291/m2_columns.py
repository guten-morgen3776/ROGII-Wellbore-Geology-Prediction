#!/usr/bin/env python3
"""exp291 — exp289 ModelB(upf10, 421列)に M2 を **露出量を変えて** 足す列定義.

★設計の要(README §2): GBDT の「露出」を減らすのは列の**スケール**ではなく
  **どの層の情報を出すか**。木は葉の値を目的変数から自由に決めるので、
  `0.5*(m2 - anchor)` のように特徴を縮めても出力の動きは縮まない。
  実際に露出を切れるのは
     (a) 生レベル `m2_base_d` を出さない
     (b) 符号(方向)を出さない = |差分| だけにする
  の2つだけ。よってラダーは「符号なし7列 → 符号つき7列 → 両方14列 → 生1列 → 生+14列」。

  ★`abs7` と `sgn7` は **列数が同じ 7 で、違うのは方向情報の有無だけ**
  (= 列数という交絡因子を固定した対照。[[feedback-subset-comparison-needs-independent-axis]])。

★penta stack 5列は入れない: [exp283 §11-3](../exp283/README.md) のとおり
  `src_stack_penta_*` は「m2 を足した」と「死列(pf/beam/sc)を外した」が同時に起きる
  交絡列で、修理ぶん −0.0252 が M2 の帰属に混ざる。exp291 は交絡ゼロで測る。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

E = Path(__file__).resolve().parent
REPO = E.parent.parent
E283 = REPO / "EXP" / "exp283"

M2_OOF = E283 / "artifacts" / "m2_oof.npy"
M2_OOF_FOLDOUT = E283 / "artifacts" / "m2_oof_foldout.npy"
M2_RMSE_GATE = {"loo": 9.3354, "foldout": 9.8692}     # exp283 §11-7 の実測値
ANCHOR_LABEL = "exp249"                                # v5na の弱アンカー(exp276 train_modelb)

# ---------------------------------------------------------------- 列の3層
RAW1 = ["m2_base_d"]

SGN7 = [
    "m2_minus_sg_prop",
    "m2_minus_memb_best",
    "m2_minus_memb_mean",
    f"m2_base_minus_{ANCHOR_LABEL}_base",
    "warp_base_minus_m2_base",
    "hmm_base_minus_m2_base",
    "sdf_base_minus_m2_base",
]
ABS7 = ["abs_" + c for c in SGN7]
DIFF14 = SGN7 + ABS7

VARIANTS = {
    "none":    [],                  # 再現ゲート(= exp289 upf10)
    "abs7":    ABS7,                # ★最小露出: 符号なし = 方向を出さない
    "sgn7":    SGN7,                # 同じ列数で方向だけ出す(abs7 の対照)
    "diff14":  DIFF14,              # 加算性の検定
    "raw1":    RAW1,                # 生レベル1列だけ
    "raw15":   RAW1 + DIFF14,       # 生 + 差分(≈ exp283 v6arm から penta5 を除いた版)
}
BASE_COLS = 421                                        # exp289 upf10
EXPECT_COLS = {k: BASE_COLS + len(v) for k, v in VARIANTS.items()}

# work 側に必要な既存列(exp276 train_modelb が作る。v5na では feature ではないものも含む)
NEEDED = ["sg_prop_d", "memb_prop_best_d", "memb_prop_mean_d",
          "public_lgb_base_d", "warp_base_d", "hmm_base_d", "sdf_base_d"]


def load_m2(mode: str = "loo", target: np.ndarray | None = None) -> np.ndarray:
    """M2 予測(drift 空間)を読み、再現ゲート(RMSE)を通す."""
    p = M2_OOF if mode == "loo" else M2_OOF_FOLDOUT
    m2 = np.load(p).astype(np.float64)
    if target is not None:
        r = float(np.sqrt(np.mean((m2 - np.asarray(target, np.float64)) ** 2)))
        want = M2_RMSE_GATE[mode]
        print(f"[gate:m2] mode={mode} RMSE = {r:.4f} (期待 {want})", flush=True)
        if abs(r - want) > 5e-4:
            raise SystemExit(f"M2 再現ゲート失敗: {r:.4f} != {want}(行順が違う可能性)")
    return m2


def build_m2_cross(work: pd.DataFrame, m2: np.ndarray) -> pd.DataFrame:
    """[exp283/train_modelb.py](../exp283/train_modelb.py) の `add_cross_m2` の (a)+(b) を
    **同じ式・同じ列名で** 再実装する(penta stack (c) は入れない。docstring 参照)."""
    miss = [c for c in NEEDED if c not in work.columns]
    if miss:
        raise RuntimeError(f"work に必要列が無い: {miss}")
    f = lambda c: work[c].to_numpy(np.float32)  # noqa: E731
    m2f = np.asarray(m2, dtype=np.float32)
    sg, mb, mm = f("sg_prop_d"), f("memb_prop_best_d"), f("memb_prop_mean_d")
    base, warp, hmm, sdf = f("public_lgb_base_d"), f("warp_base_d"), f("hmm_base_d"), f("sdf_base_d")

    raw = {
        "m2_minus_sg_prop": m2f - sg,
        "m2_minus_memb_best": m2f - mb,
        "m2_minus_memb_mean": m2f - mm,
        f"m2_base_minus_{ANCHOR_LABEL}_base": m2f - base,
        "warp_base_minus_m2_base": warp - m2f,
        "hmm_base_minus_m2_base": hmm - m2f,
        "sdf_base_minus_m2_base": sdf - m2f,
    }
    out = {"m2_base_d": m2f}
    for k, v in raw.items():
        out[k] = v.astype(np.float32)
        out["abs_" + k] = np.abs(v).astype(np.float32)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 検定
def collision_check(work: pd.DataFrame, cols: list[str]) -> None:
    """★列名の自己衝突検定(exp276 で実害があった箇所)."""
    dup = [c for c in cols if c in work.columns]
    if dup:
        raise SystemExit(f"列名衝突: {dup} は既に work にある")


def dup_value_check(work: pd.DataFrame, new: pd.DataFrame, tol: float = 1e-4) -> dict:
    """追加列が既存列と数値的に重複していないか([[exp282]] の dup 効果回避).

    421列すべてと総当たりすると重いので 1/20 間引きで見る(値が同一なら間引いても同一)。
    """
    sub = slice(None, None, 20)
    info: dict = {}
    ex = {c: work[c].to_numpy(np.float32)[sub] for c in work.columns
          if c not in ("well", "id") and work[c].dtype.kind == "f"}
    for c in new.columns:
        v = new[c].to_numpy(np.float32)[sub]
        best, bestc = np.inf, ""
        for k, u in ex.items():
            d = float(np.max(np.abs(v - u)))
            if d < best:
                best, bestc = d, k
        info[c] = {"nearest": bestc, "max_abs_delta": best}
        if best <= tol:
            print(f"[dup] ★{c} ≡ {bestc} (max|Δ|={best:.2e})", flush=True)
    n_dup = sum(1 for v in info.values() if v["max_abs_delta"] <= tol)
    print(f"[dup] 追加列 {len(new.columns)} 中 重複 {n_dup} 件", flush=True)
    return info


def leak_check(new: pd.DataFrame, target: np.ndarray, thr: float = 0.98) -> dict:
    """追加列と target の相関(しきい値の考え方は exp289/upf_columns.leak_check と同じ)."""
    t = np.asarray(target, dtype=np.float64)
    info = {}
    for c in new.columns:
        v = new[c].to_numpy(np.float64)
        info[c] = 0.0 if v.std() == 0 else float(np.corrcoef(v, t)[0, 1])
    mx = max(abs(v) for v in info.values())
    top = max(info, key=lambda k: abs(info[k]))
    print(f"[leak] 追加列の max|ρ| = {mx:.4f} ({top})  しきい値 {thr}", flush=True)
    if mx >= thr:
        raise SystemExit(f"リーク検定: {top} |ρ|={mx:.3f} >= {thr}")
    return info


def add_columns(work: pd.DataFrame, variant: str, m2_mode: str = "loo") -> tuple[list[str], dict]:
    """work に variant 分の M2 列を追加する(UPF10 は呼び出し側が先に足しておくこと)."""
    cols = VARIANTS[variant]
    if not cols:
        return [], {}
    collision_check(work, cols)
    target = work["target"].to_numpy(np.float64)
    m2 = load_m2(m2_mode, target)
    allnew = build_m2_cross(work, m2)
    new = allnew[list(cols)]

    gates = {"m2_mode": m2_mode,
             "dup": dup_value_check(work, new),
             "leak": leak_check(new, target)}
    for c in cols:
        work[c] = new[c].to_numpy(np.float32)
    print(f"[add] variant={variant} 追加 {len(cols)}列 → work 合計 {len(work.columns)}列", flush=True)
    return list(cols), gates


if __name__ == "__main__":
    print("exp291 variants(base = exp289 upf10 = 421列):")
    for k, v in VARIANTS.items():
        print(f"  {k:8s} +{len(v):2d}列 → {EXPECT_COLS[k]}")
    y = np.load(REPO / "EXP/exp280/artifacts/y.npy").astype(np.float64)
    for mode in ("loo", "foldout"):
        load_m2(mode, y)
