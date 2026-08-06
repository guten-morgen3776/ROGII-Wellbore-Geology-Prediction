#!/usr/bin/env python3
"""exp289 — geo_v5na(411列)に足す 17列を作る.

17列の内訳(README §1 解釈A):
  nested UPF 10 … Kaggle GPU が出した 4ファミリ path から組み立て(build_upf_features.build_upf10)
  生 path 4     … 我々の4アームの raw OOF(sg pass 前)
  差分 3        … path_{warp,hmm,stride}_minus_full249

★UPF の outer 割当 = **own-fold-out**(行の属する fold を donor cloud から除いた outer を使う)。
  yiyu strict は「outer k の train 行も fold k 除外版を使う」= outer ごとに特徴行列が変わるため
  5回学習が必要になる。本 exp は **val 行の意味論は strict と同一**、train 行だけ
  「自分の fold 除外版」を使う **宣言済み近似(SOFT)** を採る。
  根拠: [UPF_LEAK_AUDIT.md](UPF_LEAK_AUDIT.md) §3 — donor 集合を変えても cloud の情報量は不変
  (cached/strict 差は ANCC −0.21ft・EGFDL +2.71ft で符号すら不安定)。
  なお yiyu の canonical 334 は **除外なしの cached** なので、本 exp の方が厳しい。

train_upf.py から import して使う(単体実行すると 17列を作って検定だけ行う)。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import build_upf_features as BUF

E = Path(__file__).resolve().parent
REPO = E.parent.parent
FOLDMAP = REPO / "EXP" / "exp276" / "foldmap_geo.json"

UPF_PATH_COL = ["upf_path_d"]
UPF_STATS_COLS = [c for c in BUF.FEATURES if c != "upf_path_d"]          # 9列(井ごとの定数)
UPF10_COLS = list(BUF.FEATURES)                                          # 10列

PATH_COLS = ["path_full249_d", "path_warp_d", "path_hmm_d", "path_stride_d"]
DIFF_COLS = ["path_warp_minus_full249", "path_hmm_minus_full249", "path_stride_minus_full249"]
PATH7_COLS = PATH_COLS + DIFF_COLS                                        # 7列
FULL17_COLS = UPF10_COLS + PATH7_COLS                                     # 17列(yiyu 指摘の literal)

# ★実測(2026-07-31)で判明: 生 path のうち 3本は v5na の *_base_d と実質同一
#   path_warp_d   ≡ warp_base_d (max|Δ| 9.4e-4)
#   path_hmm_d    ≡ hmm_base_d  (max|Δ| 4.7e-4)
#   path_stride_d ≡ sdf_base_d  (max|Δ| 0.0)
#   path_full249_d は v5na のアンカーが exp249(7.5221)なので **新規**(full249 は 7.9543)
DUP_PATHS = ["path_warp_d", "path_hmm_d", "path_stride_d"]
PATH4_COLS = [c for c in PATH7_COLS if c not in DUP_PATHS]                # 4列(dup 除去)
FULL14_COLS = [c for c in FULL17_COLS if c not in DUP_PATHS]              # 14列(dup 除去)

VARIANTS = {
    "none":      [],
    "upf_path":  UPF_PATH_COL,
    "upf_stats": UPF_STATS_COLS,
    "upf10":     UPF10_COLS,
    "path7":     PATH7_COLS,
    "path4":     PATH4_COLS,
    "full17":    FULL17_COLS,
    "full14":    FULL14_COLS,
}
EXPECT_COLS = {k: 411 + len(v) for k, v in VARIANTS.items()}

# 生 path と v5na の既存列(sg pass 後)の対応 — 重複していないことを数値で確認する
DUP_CHECKS = (
    ("path_full249_d", "sg_prop_d"),
    ("path_warp_d", "warp_sg_prop_d"),
    ("path_hmm_d", "hmm_sg_prop_d"),
    ("path_stride_d", "sdf_sg_prop_d"),
    ("path_full249_d", "sg_base_d"),
    ("path_warp_d", "warp_base_d"),    # ★v5na の *_base_d は raw アームそのもの(実測で判明)
    ("path_hmm_d", "hmm_base_d"),
    ("path_stride_d", "sdf_base_d"),
)
DUP_TOL = 1e-4


# ------------------------------------------------------------------ 生 path 4本
def _raw_arms(target: np.ndarray) -> dict[str, np.ndarray]:
    """4アームの raw OOF を drift 空間で返す(exp287/blend.py:171-181 と同一の変換)."""
    t = np.asarray(target, dtype=np.float64)
    z270 = np.load(REPO / "EXP/exp270/artifacts/main/oof_geo.npz", allow_pickle=True)
    wo = np.load(REPO / "EXP/exp271/oof_raw_geo.npz")
    hm = np.load(REPO / "EXP/exp223/cv773_hmm.npz")
    z264 = np.load(REPO / "EXP/exp264/arm264_canonical.npz")
    return {
        "path_full249_d": z270["oof"].astype(np.float64),
        "path_warp_d": wo["pred"].astype(np.float64) - (wo["true"].astype(np.float64) - t),
        "path_hmm_d": hm["hmm"].astype(np.float64) - (hm["true"].astype(np.float64) - t),
        "path_stride_d": z264["exp264_argmin"].astype(np.float64),
    }


def build_path7(target: np.ndarray) -> pd.DataFrame:
    arms = _raw_arms(target)
    out = {k: arms[k].astype(np.float32) for k in PATH_COLS}
    f = arms["path_full249_d"]
    for src, dst in (("path_warp_d", "path_warp_minus_full249"),
                     ("path_hmm_d", "path_hmm_minus_full249"),
                     ("path_stride_d", "path_stride_minus_full249")):
        out[dst] = (arms[src] - f).astype(np.float32)
    return pd.DataFrame(out)[PATH7_COLS]


# ------------------------------------------------------------------ UPF10(own-fold-out)
def build_upf10_ownfold(well: np.ndarray, base_pred: np.ndarray, pf_ancc: np.ndarray,
                        paths_dir: Path | None = None) -> pd.DataFrame:
    """行の属する fold を donor から除いた outer の値で UPF10 を埋める."""
    fold_of = json.loads(FOLDMAP.read_text())["fold_of"]
    well = np.asarray(well).astype(str)
    row_fold = np.fromiter((fold_of[w] for w in well), dtype=np.int64, count=len(well))

    out = pd.DataFrame(np.zeros((len(well), len(BUF.FEATURES)), np.float32),
                       columns=BUF.FEATURES)
    for outer in range(5):
        m = row_fold == outer
        if not m.any():
            continue
        src = BUF.load_paths(outer, paths_dir or BUF.PATHS_DIR)
        blk = BUF.build_upf10(src[:, m], well[m], np.asarray(base_pred)[m], np.asarray(pf_ancc)[m])
        out.loc[m, :] = blk.to_numpy()
        del src
    if not np.isfinite(out.to_numpy()).all():
        raise RuntimeError("UPF10(own-fold-out)に非有限値")
    return out


# ------------------------------------------------------------------ 検定
def verify_duplicates(work: pd.DataFrame, new: pd.DataFrame) -> dict:
    """生 path が v5na の既存列と同一でないことを数値で確認する([[exp282]] の dup 効果回避)."""
    info = {}
    for cand, existing in DUP_CHECKS:
        if cand not in new.columns or existing not in work.columns:
            info[f"{cand}|{existing}"] = "skip"
            continue
        d = float(np.max(np.abs(new[cand].to_numpy(np.float64)
                                - work[existing].to_numpy(np.float64))))
        info[f"{cand}|{existing}"] = d
        tag = "★DUPLICATE" if d <= DUP_TOL else "distinct"
        print(f"[dup] {cand:26s} vs {existing:20s} max|Δ| = {d:12.6f}  {tag}", flush=True)
    return info


def leak_check(new: pd.DataFrame, target: np.ndarray, work: pd.DataFrame | None = None,
               thr: float = 0.98) -> dict:
    """追加列と target の相関.

    ★しきい値の考え方(2026-07-31 修正): 追加列は「予測」なので target と強く相関して当然。
    RMSE 9.05 / target sd 15.83 の予測なら ρ ≈ sqrt(1−(9.05/15.83)²) = 0.82 になる。
    実際 v5na の既存列 `sdf_base_d`(RMSE 8.08)は ρ ≈ 0.86 で、旧しきい値 0.8 だと
    **既存の 411列自身が引っかかる**。よって
      - 絶対しきい値は「ほぼ target そのもの」を捕まえる 0.98 に置く
      - 併せて **既存 411列の max|ρ| を参照値として出す**(それを超えたら異常)
    """
    t = np.asarray(target, dtype=np.float64)
    info = {}
    for c in new.columns:
        v = new[c].to_numpy(np.float64)
        info[c] = 0.0 if v.std() == 0 else float(np.corrcoef(v, t)[0, 1])

    ref = None
    if work is not None:
        sub = slice(None, None, 10)          # 1/10 間引きで既存列の参照値を作る
        ts = t[sub]
        best, bestc = 0.0, ""
        for c in work.columns:
            if c in new.columns or c in ("target", "well", "id"):
                continue
            v = work[c].to_numpy(np.float64)[sub]
            if not np.isfinite(v).all() or v.std() == 0:
                continue
            r = abs(float(np.corrcoef(v, ts)[0, 1]))
            if r > best:
                best, bestc = r, c
        ref = {"max_abs_rho_existing": best, "col": bestc}
        print(f"[leak] 既存列の参照 max|ρ| = {best:.4f} ({bestc})", flush=True)

    mx = max(abs(v) for v in info.values())
    top = max(info, key=lambda k: abs(info[k]))
    print(f"[leak] 追加列の max|ρ| = {mx:.4f} ({top})  しきい値 {thr}", flush=True)
    for c, r in sorted(info.items(), key=lambda kv: -abs(kv[1]))[:5]:
        print(f"        {c:30s} ρ = {r:+.4f}", flush=True)
    if mx >= thr:
        raise SystemExit(f"リーク検定: {top} と target の |ρ|={mx:.3f} >= {thr}")
    if ref and mx > ref["max_abs_rho_existing"] + 0.02:
        print(f"  ⚠ 追加列が既存 411列の最大 ρ({ref['max_abs_rho_existing']:.4f})を上回っている", flush=True)
    return {"added": info, "existing_ref": ref}


def add_columns(work: pd.DataFrame, variant: str, paths_dir: Path | None = None) -> tuple[list[str], dict]:
    """★dup 列は variant 定義で明示的に含める/外す。ゲートは報告のみで止めない
    (yiyu 指摘の literal 17 を測ること自体が目的なので、dup 込みの版も回す)。"""
    """work に variant 分の列を追加し、追加した列名と検定結果を返す."""
    cols = VARIANTS[variant]
    if not cols:
        return [], {}
    target = work["target"].to_numpy(np.float64)
    gates: dict = {}

    need_upf = any(c in UPF10_COLS for c in cols)
    need_path = any(c in PATH7_COLS for c in cols)

    parts = []
    if need_upf:
        if "pf_ancc_d" not in work.columns:
            raise RuntimeError("pf_ancc_d が work に無い(upf_level_vs_pf_ancc が作れない)")
        base = BUF.load_base_pred()
        upf = build_upf10_ownfold(work["well"].astype(str).to_numpy(),
                                  base, work["pf_ancc_d"].to_numpy(np.float64), paths_dir)
        parts.append(upf)
    if need_path:
        p7 = build_path7(target)
        gates["dup"] = verify_duplicates(work, p7)
        parts.append(p7)

    new = pd.concat(parts, axis=1)[list(cols)]
    gates["leak"] = leak_check(new, target, work)
    for c in cols:
        work[c] = new[c].to_numpy(np.float32)
    print(f"[add] variant={variant} 追加列={len(cols)}  → 合計 {len(work.columns)} 列(work)", flush=True)
    return list(cols), gates


if __name__ == "__main__":
    print("variants:")
    for k, v in VARIANTS.items():
        print(f"  {k:10s} +{len(v):2d}列 → {EXPECT_COLS[k]}")
    y = np.load(REPO / "EXP/exp280/artifacts/y.npy").astype(np.float64)
    p7 = build_path7(y)
    print("\n生 path 7列 standalone RMSE(drift 空間):")
    for c in PATH_COLS:
        print(f"  {c:22s} {float(np.sqrt(((p7[c].to_numpy(np.float64) - y) ** 2).mean())):.4f}")
