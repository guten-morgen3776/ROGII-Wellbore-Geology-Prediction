#!/usr/bin/env python3
"""exp262 Step1 ⑦c — cross feature builder (WARP sg pass ＋ HMM sg pass の両建て).

正 (ground truth) とした数式:
  yiyu_/rogii-modelb-v3-pairgate-warp35-v001.py L828-876 `add_cross_features`
  （base_cross 17列）
  ＋ exp262 の新規 HMM 系は train_modelb.py `add_cross_hmm`（21列）を正とする。

★本ファイルは train_modelb.py の inline 実装（add_cross_warp / add_cross_hmm）と
  **列名・生成順・値が完全一致**するように書かれている。学習側は cross を inline で
  計算するため、本ファイルの出力は「監査用の実体化アーティファクト」であり、
  同時に inline 実装の相互検証ゲート（--verify-against-trainer）でもある。

生成する列グループ (`cross_features_meta*.json` で機械可読に出力):
  base_cross    17列  yiyu add_cross_features と bit 一致
  hmm_symmetric  9列  base_cross の warp_sg を hmm_sg に置換した同型列
  dual_origin    4列  ★★ warp_sg − hmm_sg 系（二原点不一致 = 本 exp の主役）
  tri_stack      6列  sg/warp_sg/hmm_sg の三者ブレンド＋11本 stack 統計
  hmm_raw        2列  hmm_base − anchor / sg_prop − hmm_base
  ------------------------------------------------------------------
  variant=v4        38列 (= 17 + 21)   ★本命
  variant=v3base    17列 (base_cross のみ)          ★v4 の対照
  variant=v2repro   17列 (anchor_label=full249)     ★再現ゲート
  variant=ablation   1列 (sg_prop_minus_{anchor}_base のみ) ★設計書§5

★変更履歴（本タスクでの修正点。いずれも train_modelb.py との整合のため）:
  1. anchor_label をテンプレート化した。旧版は "exp249" をハードコードしていたため
     v2repro（anchor_label=full249）で列名が食い違っていた。
  2. `hmm_base_d_raw` を既定で **出さない** ようにした（--emit-hmm-base-raw で復活）。
     旧版はこれを hmm_raw に含めて 39列としていたが、train_modelb.py は
     `hmm_base_d` を base 側の特徴として別途足すため、**重複列**になり
     `check_features` の duplicate 検出に引っかかる。既定 38列が正。
  3. hmm 系の生成順を trainer に合わせた（旧: sym→dual→raw→tri / 新: sym→dual→tri→raw）。
     LightGBM は列順で tie-break・colsample のサンプルが変わるため順序も合わせる。
  4. S11 stack の要素順を trainer と同一にした（集合は同じなので nan* 統計値は不変だが、
     float32 の累積順が変わりうるため）。

入出力:
  入力  : --frame <parquet/npz>            … 必要列を持つ行列（行順は Xy.parquet 順）
          もしくは --from-sidecars         … sidecar/anchor/Xy から自動組み立て
  出力  : <out>/cross_features_<variant>.parquet   (float32, 生成列のみ)
          <out>/cross_features_meta_<variant>.json (列→グループ、数式、入力列、行数、統計)

ライブラリとしての使い方:
  from build_cross_features import add_cross_features
  cols = add_cross_features(work, with_hmm=True, anchor_label="exp249")
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
ART = EXP_DIR / "artifacts"
FULL249_DIR = REPO / "EXP" / "exp242" / "artifacts" / "full"

# ---------------------------------------------------------------- 入力列契約

BASE_REQUIRED = [
    "sg_prop_d",
    "warp_sg_prop_d",
    "memb_prop_best_d",
    "memb_prop_mean_d",
    "public_lgb_base_d",
    "warp_base_d",
    "pf_ancc_d",
    "beam_mean_d",
    "sc_ens_d",
]
HMM_REQUIRED = ["hmm_sg_prop_d", "hmm_base_d"]
SDF_REQUIRED = ["sdf_sg_prop_d", "sdf_base_d"]   # ★exp269 ⑦d

# trainer と同じく pf/beam/sc は「無ければ anchor で代替」する soft 列
SOFT_SOURCE_COLS = ("pf_ancc_d", "beam_mean_d", "sc_ens_d")

# 列テンプレート → (グループ, 数式)。`{a}` は anchor_label、`{sg}` は blend035 の中置語。
FORMULA_TEMPLATES: dict[str, tuple[str, str]] = {
    # ---- base_cross (yiyu add_cross_features, 17列) ----
    "warp_sg_minus_sg_prop": ("base_cross", "warp_sg - sg"),
    "abs_warp_sg_minus_sg_prop": ("base_cross", "|warp_sg - sg|"),
    "warp_sg_minus_memb_best": ("base_cross", "warp_sg - memb_best"),
    "abs_warp_sg_minus_memb_best": ("base_cross", "|warp_sg - memb_best|"),
    "warp_sg_minus_memb_mean": ("base_cross", "warp_sg - memb_mean"),
    "abs_warp_sg_minus_memb_mean": ("base_cross", "|warp_sg - memb_mean|"),
    "warp_sg_minus_{a}_base": ("base_cross", "warp_sg - anchor"),
    "abs_warp_sg_minus_{a}_base": ("base_cross", "|warp_sg - anchor|"),
    "warp_sg_minus_warp_base": ("base_cross", "warp_sg - warp_base"),
    "sg_prop_minus_{a}_base": ("base_cross", "sg - anchor   [唯一の warp 非依存列]"),
    "blend035_{sg}_warpsg_d": ("base_cross", "0.65*sg + 0.35*warp_sg"),
    "blend035_minus_{a}_base": ("base_cross", "blend035 - anchor"),
    "blend035_minus_memb_best": ("base_cross", "blend035 - memb_best"),
    "abs_blend035_minus_sg_prop": ("base_cross", "|blend035 - sg|"),
    "src_stack_warp_sg_std": ("base_cross", "nanstd(S9, axis=0)"),
    "src_stack_warp_sg_range": ("base_cross", "nanmax(S9) - nanmin(S9)"),
    "src_stack_warp_sg_mean": ("base_cross", "nanmean(S9)"),
    # ---- hmm_symmetric (9列) ----
    "hmm_sg_minus_sg_prop": ("hmm_symmetric", "hmm_sg - sg"),
    "abs_hmm_sg_minus_sg_prop": ("hmm_symmetric", "|hmm_sg - sg|"),
    "hmm_sg_minus_memb_best": ("hmm_symmetric", "hmm_sg - memb_best"),
    "abs_hmm_sg_minus_memb_best": ("hmm_symmetric", "|hmm_sg - memb_best|"),
    "hmm_sg_minus_memb_mean": ("hmm_symmetric", "hmm_sg - memb_mean"),
    "abs_hmm_sg_minus_memb_mean": ("hmm_symmetric", "|hmm_sg - memb_mean|"),
    "hmm_sg_minus_{a}_base": ("hmm_symmetric", "hmm_sg - anchor"),
    "abs_hmm_sg_minus_{a}_base": ("hmm_symmetric", "|hmm_sg - anchor|"),
    "hmm_sg_minus_hmm_base": ("hmm_symmetric", "hmm_sg - hmm_base"),
    # ---- dual_origin (4列) ★★最重要 ----
    "warp_sg_minus_hmm_sg": ("dual_origin", "warp_sg - hmm_sg"),
    "abs_warp_sg_minus_hmm_sg": ("dual_origin", "|warp_sg - hmm_sg|"),
    "warp_base_minus_hmm_base": ("dual_origin", "warp_base - hmm_base"),
    "abs_warp_base_minus_hmm_base": ("dual_origin", "|warp_base - hmm_base|"),
    # ---- tri_stack (6列) ----
    "blend_tri_sg_d": ("tri_stack", "(sg + warp_sg + hmm_sg) / 3"),
    "blend_tri_minus_{a}_base": ("tri_stack", "blend_tri - anchor"),
    "abs_blend_tri_minus_sg_prop": ("tri_stack", "|blend_tri - sg|"),
    "src_stack_tri_std": ("tri_stack", "nanstd(S11, axis=0)"),
    "src_stack_tri_range": ("tri_stack", "nanmax(S11) - nanmin(S11)"),
    "src_stack_tri_mean": ("tri_stack", "nanmean(S11)"),
    # ---- hmm_raw (2列 + opt 1) ----
    "hmm_base_minus_{a}_base": ("hmm_raw", "hmm_base - anchor"),
    "sg_prop_minus_hmm_base": ("hmm_raw", "sg - hmm_base"),
    "hmm_base_d_raw": ("hmm_raw", "hmm_base (passthrough; 既定 OFF=trainer と重複するため)"),
    # ================= ★exp269 ⑦d: SDF 系 25列 =================
    # ---- sdf_symmetric (9列) ----
    "sdf_sg_minus_sg_prop": ("sdf_symmetric", "sdf_sg - sg"),
    "abs_sdf_sg_minus_sg_prop": ("sdf_symmetric", "|sdf_sg - sg|"),
    "sdf_sg_minus_memb_best": ("sdf_symmetric", "sdf_sg - memb_best"),
    "abs_sdf_sg_minus_memb_best": ("sdf_symmetric", "|sdf_sg - memb_best|"),
    "sdf_sg_minus_memb_mean": ("sdf_symmetric", "sdf_sg - memb_mean"),
    "abs_sdf_sg_minus_memb_mean": ("sdf_symmetric", "|sdf_sg - memb_mean|"),
    "sdf_sg_minus_{a}_base": ("sdf_symmetric", "sdf_sg - anchor"),
    "abs_sdf_sg_minus_{a}_base": ("sdf_symmetric", "|sdf_sg - anchor|"),
    "sdf_sg_minus_sdf_base": ("sdf_symmetric", "sdf_sg - sdf_base"),
    # ---- tri_origin (追加8列。既存 dual_origin 4列は不変) ----
    "warp_sg_minus_sdf_sg": ("tri_origin", "warp_sg - sdf_sg"),
    "abs_warp_sg_minus_sdf_sg": ("tri_origin", "|warp_sg - sdf_sg|"),
    "warp_base_minus_sdf_base": ("tri_origin", "warp_base - sdf_base"),
    "abs_warp_base_minus_sdf_base": ("tri_origin", "|warp_base - sdf_base|"),
    "hmm_sg_minus_sdf_sg": ("tri_origin", "hmm_sg - sdf_sg"),
    "abs_hmm_sg_minus_sdf_sg": ("tri_origin", "|hmm_sg - sdf_sg|"),
    "hmm_base_minus_sdf_base": ("tri_origin", "hmm_base - sdf_base"),
    "abs_hmm_base_minus_sdf_base": ("tri_origin", "|hmm_base - sdf_base|"),
    # ---- quad_stack (6列。既存 tri_stack 6列は不変) ----
    "blend_quad_sg_d": ("quad_stack", "(sg + warp_sg + hmm_sg + sdf_sg) / 4"),
    "blend_quad_minus_{a}_base": ("quad_stack", "blend_quad - anchor"),
    "abs_blend_quad_minus_sg_prop": ("quad_stack", "|blend_quad - sg|"),
    "src_stack_quad_std": ("quad_stack", "nanstd(S13, axis=0)"),
    "src_stack_quad_range": ("quad_stack", "nanmax(S13) - nanmin(S13)"),
    "src_stack_quad_mean": ("quad_stack", "nanmean(S13)"),
    # ---- sdf_raw (2列) ----
    "sdf_base_minus_{a}_base": ("sdf_raw", "sdf_base - anchor"),
    "sg_prop_minus_sdf_base": ("sdf_raw", "sg - sdf_base"),
}

GROUP_ORDER = ["base_cross", "hmm_symmetric", "dual_origin", "tri_stack", "hmm_raw",
               "sdf_symmetric", "tri_origin", "quad_stack", "sdf_raw"]

# S9  = [sg, warp_sg, memb_best, memb_mean, anchor, warp_base, pf, beam, sc]  (yiyu 同順)
# S11 = [sg, warp_sg, hmm_sg, memb_best, memb_mean, anchor, warp_base, hmm_base, pf, beam, sc]
# S13 = [sg, warp_sg, hmm_sg, sdf_sg, memb_best, memb_mean, anchor, warp_base, hmm_base, sdf_base, pf, beam, sc]
#   ★既存 src_stack_warp_sg_* / src_stack_tri_* は列名も値も**変えない**。SDF 込みは src_stack_quad_* を新規追加。

VARIANTS = {
    "v4": dict(with_hmm=True, with_sdf=False, anchor_label="exp249", ablation=False),
    "v3base": dict(with_hmm=False, with_sdf=False, anchor_label="exp249", ablation=False),
    "v2repro": dict(with_hmm=False, with_sdf=False, anchor_label="full249", ablation=False),
    "ablation": dict(with_hmm=False, with_sdf=False, anchor_label="exp249", ablation=True),
    # ★exp269
    "v5": dict(with_hmm=True, with_sdf=True, anchor_label="exp265", ablation=False),
    "v5base": dict(with_hmm=True, with_sdf=False, anchor_label="exp265", ablation=False),
    "v5na": dict(with_hmm=True, with_sdf=True, anchor_label="exp249", ablation=False),
}


def _blend_infix(anchor_label: str) -> str:
    # ★trainer(add_cross_warp)は非 full249 で 'exp249sg' をハードコードする(blend035 は
    #   0.65sg+0.35warp_sg でアンカー非依存＝名前だけのラベル、値は正しい)。exp265 でも
    #   trainer は 'exp249sg' を出すので、auditor もそれに合わせる(WARP35 由来の名残・§3 で不変扱い)。
    return "fullsg" if anchor_label == "full249" else "exp249sg"


def resolve(template: str, anchor_label: str) -> str:
    return template.format(a=anchor_label, sg=_blend_infix(anchor_label))


def formula_of(name: str, anchor_label: str) -> tuple[str, str]:
    for tpl, meta in FORMULA_TEMPLATES.items():
        if resolve(tpl, anchor_label) == name:
            return meta
    raise KeyError(f"column {name!r} not registered in FORMULA_TEMPLATES")


# ---------------------------------------------------------------- 本体


def add_cross_features(
    work: pd.DataFrame,
    with_hmm: bool = True,
    anchor_label: str = "exp249",
    ablation: bool = False,
    emit_hmm_base_raw: bool = False,
    with_sdf: bool = False,           # ★exp269 ⑦d
    verbose: bool = True,
) -> list[str]:
    """`work` に cross 特徴を in-place で追加し、追加した列名リストを返す。

    train_modelb.add_cross_warp / add_cross_hmm / add_cross_sdf と列名・順序・値が一致する。
    """
    if with_sdf and not with_hmm:
        raise ValueError("with_sdf は with_hmm=True が前提(sdf 系は warp_sg/hmm_sg を参照する)")
    cols: list[str] = []
    f32 = np.float32

    def add(name: str, values) -> None:
        formula_of(name, anchor_label)  # 未登録列を弾く
        work[name] = np.asarray(values, dtype=f32)
        cols.append(name)

    def get(c: str) -> np.ndarray:
        return work[c].to_numpy(f32)

    need = ["sg_prop_d", "memb_prop_best_d", "memb_prop_mean_d", "public_lgb_base_d"]
    if not ablation:
        need += ["warp_sg_prop_d", "warp_base_d"]
    if with_hmm:
        need += HMM_REQUIRED
    if with_sdf:
        need += SDF_REQUIRED
    missing = [c for c in need if c not in work.columns]
    if missing:
        raise KeyError(f"missing required columns: {missing}")

    sg = get("sg_prop_d")
    base = get("public_lgb_base_d")

    # ---- ablation: warp 依存列を一切作らず、唯一の warp 非依存列だけを出す
    if ablation:
        add(resolve("sg_prop_minus_{a}_base", anchor_label), sg - base)
        if verbose:
            print(f"[cross] added={len(cols)} (ablation: warp-independent only)", flush=True)
        return cols

    warp_sg = get("warp_sg_prop_d")
    memb_best = get("memb_prop_best_d")
    memb_mean = get("memb_prop_mean_d")
    warp_base = get("warp_base_d")
    # trainer と同じく soft 列は無ければ anchor で代替
    pf = get("pf_ancc_d") if "pf_ancc_d" in work.columns else base
    beam = get("beam_mean_d") if "beam_mean_d" in work.columns else base
    sc = get("sc_ens_d") if "sc_ens_d" in work.columns else base

    # ================= base_cross (yiyu 準拠 17列) =================
    add("warp_sg_minus_sg_prop", warp_sg - sg)
    add("abs_warp_sg_minus_sg_prop", np.abs(warp_sg - sg))
    add("warp_sg_minus_memb_best", warp_sg - memb_best)
    add("abs_warp_sg_minus_memb_best", np.abs(warp_sg - memb_best))
    add("warp_sg_minus_memb_mean", warp_sg - memb_mean)
    add("abs_warp_sg_minus_memb_mean", np.abs(warp_sg - memb_mean))
    add(resolve("warp_sg_minus_{a}_base", anchor_label), warp_sg - base)
    add(resolve("abs_warp_sg_minus_{a}_base", anchor_label), np.abs(warp_sg - base))
    add("warp_sg_minus_warp_base", warp_sg - warp_base)
    add(resolve("sg_prop_minus_{a}_base", anchor_label), sg - base)

    blend035 = (0.65 * sg + 0.35 * warp_sg).astype(f32)
    add(resolve("blend035_{sg}_warpsg_d", anchor_label), blend035)
    add(resolve("blend035_minus_{a}_base", anchor_label), blend035 - base)
    add("blend035_minus_memb_best", blend035 - memb_best)
    add("abs_blend035_minus_sg_prop", np.abs(blend035 - sg))

    stack9 = np.vstack(
        [sg, warp_sg, memb_best, memb_mean, base, warp_base, pf, beam, sc]
    ).astype(f32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN 列
        add("src_stack_warp_sg_std", np.nanstd(stack9, axis=0))
        add("src_stack_warp_sg_range", np.nanmax(stack9, axis=0) - np.nanmin(stack9, axis=0))
        add("src_stack_warp_sg_mean", np.nanmean(stack9, axis=0))
    del stack9

    if not with_hmm:
        if verbose:
            print(f"[cross] added={len(cols)} (no-hmm baseline)", flush=True)
        return cols

    hmm_sg = get("hmm_sg_prop_d")
    hmm_base = get("hmm_base_d")

    # ================= hmm_symmetric (9列) =================
    add("hmm_sg_minus_sg_prop", hmm_sg - sg)
    add("abs_hmm_sg_minus_sg_prop", np.abs(hmm_sg - sg))
    add("hmm_sg_minus_memb_best", hmm_sg - memb_best)
    add("abs_hmm_sg_minus_memb_best", np.abs(hmm_sg - memb_best))
    add("hmm_sg_minus_memb_mean", hmm_sg - memb_mean)
    add("abs_hmm_sg_minus_memb_mean", np.abs(hmm_sg - memb_mean))
    add(resolve("hmm_sg_minus_{a}_base", anchor_label), hmm_sg - base)
    add(resolve("abs_hmm_sg_minus_{a}_base", anchor_label), np.abs(hmm_sg - base))
    add("hmm_sg_minus_hmm_base", hmm_sg - hmm_base)

    # ================= dual_origin (4列) ★★最重要 =================
    add("warp_sg_minus_hmm_sg", warp_sg - hmm_sg)
    add("abs_warp_sg_minus_hmm_sg", np.abs(warp_sg - hmm_sg))
    add("warp_base_minus_hmm_base", warp_base - hmm_base)
    add("abs_warp_base_minus_hmm_base", np.abs(warp_base - hmm_base))

    # ================= tri_stack (6列) =================
    blend_tri = ((sg + warp_sg + hmm_sg) / 3.0).astype(f32)
    add("blend_tri_sg_d", blend_tri)
    add(resolve("blend_tri_minus_{a}_base", anchor_label), blend_tri - base)
    add("abs_blend_tri_minus_sg_prop", np.abs(blend_tri - sg))

    stack11 = np.vstack(
        [sg, warp_sg, hmm_sg, memb_best, memb_mean, base, warp_base, hmm_base, pf, beam, sc]
    ).astype(f32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        add("src_stack_tri_std", np.nanstd(stack11, axis=0))
        add("src_stack_tri_range", np.nanmax(stack11, axis=0) - np.nanmin(stack11, axis=0))
        add("src_stack_tri_mean", np.nanmean(stack11, axis=0))
    del stack11

    # ================= hmm_raw (2列) =================
    add(resolve("hmm_base_minus_{a}_base", anchor_label), hmm_base - base)
    add("sg_prop_minus_hmm_base", sg - hmm_base)
    if emit_hmm_base_raw:
        add("hmm_base_d_raw", hmm_base)

    if not with_sdf:
        if verbose:
            print(f"[cross] added={len(cols)} (with hmm)", flush=True)
        return cols

    # ================= ★exp269 ⑦d: SDF 系 25列 =================
    sdf_sg = get("sdf_sg_prop_d")
    sdf_base = get("sdf_base_d")

    # sdf_symmetric (9列)
    add("sdf_sg_minus_sg_prop", sdf_sg - sg)
    add("abs_sdf_sg_minus_sg_prop", np.abs(sdf_sg - sg))
    add("sdf_sg_minus_memb_best", sdf_sg - memb_best)
    add("abs_sdf_sg_minus_memb_best", np.abs(sdf_sg - memb_best))
    add("sdf_sg_minus_memb_mean", sdf_sg - memb_mean)
    add("abs_sdf_sg_minus_memb_mean", np.abs(sdf_sg - memb_mean))
    add(resolve("sdf_sg_minus_{a}_base", anchor_label), sdf_sg - base)
    add(resolve("abs_sdf_sg_minus_{a}_base", anchor_label), np.abs(sdf_sg - base))
    add("sdf_sg_minus_sdf_base", sdf_sg - sdf_base)

    # tri_origin (追加8列。既存 dual_origin 4列は不変)
    add("warp_sg_minus_sdf_sg", warp_sg - sdf_sg)
    add("abs_warp_sg_minus_sdf_sg", np.abs(warp_sg - sdf_sg))
    add("warp_base_minus_sdf_base", warp_base - sdf_base)
    add("abs_warp_base_minus_sdf_base", np.abs(warp_base - sdf_base))
    add("hmm_sg_minus_sdf_sg", hmm_sg - sdf_sg)
    add("abs_hmm_sg_minus_sdf_sg", np.abs(hmm_sg - sdf_sg))
    add("hmm_base_minus_sdf_base", hmm_base - sdf_base)
    add("abs_hmm_base_minus_sdf_base", np.abs(hmm_base - sdf_base))

    # quad_stack (6列。既存 tri_stack 6列は不変)
    blend_quad = ((sg + warp_sg + hmm_sg + sdf_sg) / 4.0).astype(f32)
    add("blend_quad_sg_d", blend_quad)
    add(resolve("blend_quad_minus_{a}_base", anchor_label), blend_quad - base)
    add("abs_blend_quad_minus_sg_prop", np.abs(blend_quad - sg))
    stack13 = np.vstack(
        [sg, warp_sg, hmm_sg, sdf_sg, memb_best, memb_mean, base, warp_base, hmm_base, sdf_base, pf, beam, sc]
    ).astype(f32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        add("src_stack_quad_std", np.nanstd(stack13, axis=0))
        add("src_stack_quad_range", np.nanmax(stack13, axis=0) - np.nanmin(stack13, axis=0))
        add("src_stack_quad_mean", np.nanmean(stack13, axis=0))
    del stack13

    # sdf_raw (2列)
    add(resolve("sdf_base_minus_{a}_base", anchor_label), sdf_base - base)
    add("sg_prop_minus_sdf_base", sg - sdf_base)

    if verbose:
        print(f"[cross] added={len(cols)} (with hmm+sdf)", flush=True)
    return cols


def build_meta(
    cols: list[str],
    n_rows: int,
    variant: str,
    cfg: dict,
    source: str | None,
    frame: pd.DataFrame | None = None,
    timing: dict | None = None,
) -> dict:
    anchor_label = cfg["anchor_label"]
    groups: dict[str, list[str]] = {}
    for c in cols:
        groups.setdefault(formula_of(c, anchor_label)[0], []).append(c)

    stats = {}
    if frame is not None:
        for c in cols:
            v = frame[c].to_numpy(np.float64)
            fin = np.isfinite(v)
            stats[c] = {
                "mean": float(v[fin].mean()) if fin.any() else None,
                "std": float(v[fin].std()) if fin.any() else None,
                "min": float(v[fin].min()) if fin.any() else None,
                "max": float(v[fin].max()) if fin.any() else None,
                "n_nonfinite": int((~fin).sum()),
            }

    req = ["sg_prop_d", "memb_prop_best_d", "memb_prop_mean_d", "public_lgb_base_d"]
    if not cfg["ablation"]:
        req += ["warp_sg_prop_d", "warp_base_d"] + list(SOFT_SOURCE_COLS)
    if cfg["with_hmm"]:
        req += HMM_REQUIRED
    if cfg.get("with_sdf", False):
        req += SDF_REQUIRED

    return {
        "exp": "exp269",
        "step": "Step1-7d",
        "variant": variant,
        "with_hmm": cfg["with_hmm"],
        "with_sdf": cfg.get("with_sdf", False),
        "ablation": cfg["ablation"],
        "anchor_label": anchor_label,
        "n_rows": int(n_rows),
        "n_cols": len(cols),
        "source_frame": source,
        "reference_impl": [
            "yiyu_/rogii-modelb-v3-pairgate-warp35-v001.py L828-876 add_cross_features (base_cross 17)",
            "EXP/exp262/train_modelb.py add_cross_warp / add_cross_hmm (17 + 21)",
        ],
        "required_input_columns": req,
        "group_order": [g for g in GROUP_ORDER if g in groups],
        "group_counts": {g: len(groups[g]) for g in GROUP_ORDER if g in groups},
        "groups": {g: groups[g] for g in GROUP_ORDER if g in groups},
        "columns": [
            {
                "name": c,
                "group": formula_of(c, anchor_label)[0],
                "formula": formula_of(c, anchor_label)[1],
                "index": i,
            }
            for i, c in enumerate(cols)
        ],
        "stack_definitions": {
            "S9": ["sg", "warp_sg", "memb_best", "memb_mean", "anchor", "warp_base", "pf", "beam", "sc"],
            "S11": [
                "sg", "warp_sg", "hmm_sg", "memb_best", "memb_mean", "anchor",
                "warp_base", "hmm_base", "pf", "beam", "sc",
            ],
        },
        "column_stats": stats,
        "timing": timing or {},
        "notes": [
            "base_cross は 17列（README の『11列』は abs/blend/stack のみ数えた部分集合で誤り）",
            "src_stack_warp_sg_* は v2 資産互換のため定義を変更していない。HMM 込みは src_stack_tri_*",
            "blend035 の 0.65/0.35 は WARP35 由来のハードコードで、exp249 アンカー下では意味論的に残骸",
            "hmm_base_d_raw は既定で出さない（trainer が hmm_base_d を base 側で足すため重複になる）",
            "本 parquet は監査用。train_modelb.py は cross を inline で再計算する（値は一致）",
        ],
    }


# ---------------------------------------------------------------- I/O


def load_frame(path: Path) -> pd.DataFrame:
    if path.suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        return pd.DataFrame({k: z[k] for k in z.files})
    return pd.read_parquet(path)


def peak_rss_gb() -> float:
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / (1024**3) if sys.platform == "darwin" else v / (1024**2)


def assemble_from_sidecars(a: argparse.Namespace, cfg: dict, verbose: bool = True) -> pd.DataFrame:
    """sidecar / anchor / Xy から cross の入力フレームを最小メモリで組み立てる。

    ★必要列だけを columns= で読み、float32 を維持する（RAM 16GB 制約）。
    """
    t0 = time.time()
    cols: dict[str, np.ndarray] = {}

    def take(path: Path, col: str, out: str) -> None:
        v = pd.read_parquet(path, columns=[col])[col].to_numpy(np.float32)
        v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)  # trainer の read_sidecar 準拠
        cols[out] = v
        if verbose:
            print(f"[in] {path.name}:{col} -> {out}  n={len(v)}", flush=True)

    def anchor(path: Path, out: str) -> None:
        v = np.load(path).astype(np.float32)
        cols[out] = v
        if verbose:
            print(f"[in] {Path(path).name} -> {out}  n={len(v)} "
                  f"mean={v.mean():.6f} std={v.std():.6f}", flush=True)

    anchor(a.anchor_oof, "public_lgb_base_d")
    take(a.sg_sidecar, "sg_prop_d", "sg_prop_d")
    take(a.member_sidecar, "memb_prop_best_d", "memb_prop_best_d")
    take(a.member_sidecar, "memb_prop_mean_d", "memb_prop_mean_d")

    if not cfg["ablation"]:
        anchor(a.warp_oof, "warp_base_d")
        take(a.warp_sg_sidecar, "sg_prop_d", "warp_sg_prop_d")
        # soft 列は Xy.parquet から（3列だけ読む）
        want = [c for c in SOFT_SOURCE_COLS]
        soft = pd.read_parquet(a.xy, columns=want)
        for c in want:
            cols[c] = soft[c].to_numpy(np.float32)
            if verbose:
                print(f"[in] Xy.parquet:{c}  n={len(cols[c])}", flush=True)
        del soft
        gc.collect()

    if cfg["with_hmm"]:
        anchor(a.hmm_oof, "hmm_base_d")
        take(a.hmm_sg_sidecar, "sg_prop_d", "hmm_sg_prop_d")

    n = {len(v) for v in cols.values()}
    if len(n) != 1:
        raise RuntimeError(f"row count mismatch across inputs: "
                           f"{ {k: len(v) for k, v in cols.items()} }")
    df = pd.DataFrame(cols)
    del cols
    gc.collect()
    if verbose:
        print(f"[in] assembled {df.shape[0]} x {df.shape[1]} in {time.time()-t0:.1f}s "
              f"(peak RSS {peak_rss_gb():.2f} GB)", flush=True)
    return df


def gate_row_alignment(a: argparse.Namespace, cfg: dict, tol: float = 1e-4) -> dict:
    """sidecar の sg_base_d が対応アンカーと一致するか（行順ゲート）。"""
    gates = {}
    pairs = [(a.sg_sidecar, a.anchor_oof, "sg_base_d vs anchor")]
    if not cfg["ablation"]:
        pairs.append((a.warp_sg_sidecar, a.warp_oof, "warp_sg_base_d vs warp_oof"))
    if cfg["with_hmm"]:
        pairs.append((a.hmm_sg_sidecar, a.hmm_oof, "hmm_sg_base_d vs hmm_oof"))
    for side, anc, label in pairs:
        s = pd.read_parquet(side, columns=["sg_base_d"])["sg_base_d"].to_numpy(np.float64)
        v = np.load(anc).astype(np.float64)
        d = float(np.max(np.abs(s - v)))
        gates[label] = d
        tag = "OK" if d <= tol else "⚠ MISMATCH"
        print(f"[gate] {label}: max|Δ|={d:.6g} {tag}", flush=True)
        if d > tol:
            raise RuntimeError(f"row/anchor mismatch: {label} max|Δ|={d:.6g} > {tol}")
        del s, v
        gc.collect()
    return gates


def make_synthetic(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = BASE_REQUIRED + HMM_REQUIRED + SDF_REQUIRED   # ★exp269: sdf 列も生成
    df = pd.DataFrame({c: rng.normal(0, 8, n).astype(np.float32) for c in cols})
    for c in ("pf_ancc_d", "beam_mean_d"):
        idx = rng.choice(n, size=max(1, n // 20), replace=False)
        df.loc[idx, c] = np.nan
    return df


# ---------------------------------------------------------------- 検証


def _exec_fn(path: Path, fname: str, ns_extra: dict | None = None):
    """重い import を避け、関数ソースだけ切り出して exec する。"""
    src = path.read_text()
    start = src.index(f"def {fname}(")
    end = src.index("\ndef ", start + 1)
    ns: dict = {"np": np, "pd": pd, "warnings": warnings}
    ns.update(ns_extra or {})
    exec(compile(src[start:end], str(path), "exec"), ns)  # noqa: S102
    return ns[fname]


def verify_against_yiyu(n: int = 5000, seed: int = 7) -> bool:
    """yiyu の実装を import して base_cross 17列の bit 一致を確認（anchor=exp249）。"""
    ref_path = REPO / "yiyu_" / "rogii-modelb-v3-pairgate-warp35-v001.py"
    if not ref_path.exists():
        print(f"[verify:yiyu] reference not found: {ref_path}", flush=True)
        return False
    ref_fn = _exec_fn(ref_path, "add_cross_features")

    df = make_synthetic(n, seed)
    a, b = df.copy(), df.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref_cols = ref_fn(a)
        ours = add_cross_features(b, with_hmm=True, anchor_label="exp249", verbose=False)

    ok = True
    base_ours = [c for c in ours if formula_of(c, "exp249")[0] == "base_cross"]
    if ref_cols != base_ours:
        print("[verify:yiyu] FAIL: base_cross column names/order differ", flush=True)
        print(f"  ref  = {ref_cols}\n  ours = {base_ours}", flush=True)
        ok = False
    for c in ref_cols:
        if not np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True):
            d = np.nanmax(np.abs(a[c].to_numpy() - b[c].to_numpy()))
            print(f"[verify:yiyu] FAIL {c}: max_abs_diff={d:.6g}", flush=True)
            ok = False
    print(f"[verify:yiyu] {'PASS' if ok else 'FAIL'}: base_cross {len(ref_cols)} cols "
          f"bit-identical (n={n})", flush=True)
    return ok


def verify_against_trainer(n: int = 5000, seed: int = 11) -> bool:
    """train_modelb.py の inline 実装と全 38列の bit 一致を確認（両 anchor_label）。"""
    ref_path = EXP_DIR / "train_modelb.py"
    if not ref_path.exists():
        print(f"[verify:trainer] not found: {ref_path}", flush=True)
        return False
    warp_fn = _exec_fn(ref_path, "add_cross_warp")
    hmm_fn = _exec_fn(ref_path, "add_cross_hmm")

    ok = True
    for label in ("exp249", "full249"):
        df = make_synthetic(n, seed)
        a, b = df.copy(), df.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref_cols, _ = warp_fn(a, label)
            ref_cols = list(ref_cols) + list(hmm_fn(a, label))
            ours = add_cross_features(b, with_hmm=True, anchor_label=label, verbose=False)
        if ref_cols != ours:
            print(f"[verify:trainer:{label}] FAIL: column names/order differ", flush=True)
            print(f"  only-ref  = {[c for c in ref_cols if c not in ours]}", flush=True)
            print(f"  only-ours = {[c for c in ours if c not in ref_cols]}", flush=True)
            ok = False
        for c in ref_cols:
            if c not in b.columns:
                continue
            if not np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True):
                d = np.nanmax(np.abs(a[c].to_numpy() - b[c].to_numpy()))
                print(f"[verify:trainer:{label}] FAIL {c}: max_abs_diff={d:.6g}", flush=True)
                ok = False
        print(f"[verify:trainer:{label}] {'PASS' if ok else 'FAIL'}: {len(ref_cols)} cols", flush=True)

    # ablation の 1列も trainer の式と一致するか
    df = make_synthetic(n, seed)
    ours = add_cross_features(df, with_hmm=False, anchor_label="exp249",
                              ablation=True, verbose=False)
    exp_nm = "sg_prop_minus_exp249_base"
    same = ours == [exp_nm] and np.array_equal(
        df[exp_nm].to_numpy(),
        (df["sg_prop_d"].to_numpy(np.float32) - df["public_lgb_base_d"].to_numpy(np.float32)).astype(np.float32),
    )
    print(f"[verify:trainer:ablation] {'PASS' if same else 'FAIL'}: 1 col == {exp_nm}", flush=True)

    # ★exp269: v5 の 63列(warp17 + hmm21 + sdf25)が trainer と bit 一致するか(anchor=exp265)
    sdf_fn = _exec_fn(ref_path, "add_cross_sdf")
    ok_v5 = True
    for label in ("exp265", "exp249"):
        df = make_synthetic(n, seed)
        a2, b2 = df.copy(), df.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rc, _ = warp_fn(a2, label)
            rc = list(rc) + list(hmm_fn(a2, label)) + list(sdf_fn(a2, label))
            our = add_cross_features(b2, with_hmm=True, with_sdf=True,
                                     anchor_label=label, verbose=False)
        if rc != our:
            print(f"[verify:trainer:v5:{label}] FAIL: 列名/順序 differ "
                  f"only-ref={[c for c in rc if c not in our][:5]} "
                  f"only-ours={[c for c in our if c not in rc][:5]}", flush=True)
            ok_v5 = False
        for c in rc:
            if c in b2.columns and not np.array_equal(a2[c].to_numpy(), b2[c].to_numpy(), equal_nan=True):
                d = np.nanmax(np.abs(a2[c].to_numpy() - b2[c].to_numpy()))
                print(f"[verify:trainer:v5:{label}] FAIL {c}: max_abs_diff={d:.6g}", flush=True)
                ok_v5 = False
        print(f"[verify:trainer:v5:{label}] {'PASS' if ok_v5 else 'FAIL'}: {len(rc)} cols", flush=True)
    return ok and same and ok_v5


def self_check(n: int = 5000, seed: int = 0) -> bool:
    df = make_synthetic(n, seed)
    cols = add_cross_features(df, with_hmm=True, verbose=False)
    ok = True

    def chk(name: str, cond: bool) -> None:
        nonlocal ok
        print(f"[self-check] {'OK  ' if cond else 'FAIL'} {name}", flush=True)
        ok = ok and bool(cond)

    chk("n_cols == 38", len(cols) == 38)
    chk("no duplicate names", len(set(cols)) == len(cols))
    chk("all float32", all(df[c].dtype == np.float32 for c in cols))
    chk("hmm_base_d_raw absent by default", "hmm_base_d_raw" not in cols)

    sg = df["sg_prop_d"].to_numpy(np.float32)
    warp_sg = df["warp_sg_prop_d"].to_numpy(np.float32)
    hmm_sg = df["hmm_sg_prop_d"].to_numpy(np.float32)
    lhs = df["warp_sg_minus_hmm_sg"].to_numpy(np.float64)
    rhs = (df["warp_sg_minus_sg_prop"].to_numpy(np.float64)
           - df["hmm_sg_minus_sg_prop"].to_numpy(np.float64))
    chk("identity warp_sg-hmm_sg", float(np.max(np.abs(lhs - rhs))) < 1e-3)
    tri = df["blend_tri_sg_d"].to_numpy(np.float64)
    chk("identity blend_tri",
        float(np.max(np.abs(tri - (sg.astype(np.float64) + warp_sg + hmm_sg) / 3.0))) < 1e-3)
    abs_cols = [c for c in cols if c.startswith("abs_")]
    chk(f"abs_* ({len(abs_cols)}) non-negative",
        all(bool(np.nanmin(df[c].to_numpy()) >= 0) for c in abs_cols))
    chk("tri_range >= warp_range",
        bool(np.all(df["src_stack_tri_range"].to_numpy(np.float64)
                    >= df["src_stack_warp_sg_range"].to_numpy(np.float64) - 1e-4)))

    d2 = make_synthetic(n, seed)
    c2 = add_cross_features(d2, with_hmm=False, verbose=False)
    chk("v3base == 17 cols", len(c2) == 17)
    chk("v3base subset of v4",
        set(c2) == {c for c in cols if formula_of(c, "exp249")[0] == "base_cross"})
    chk("v3base values identical",
        all(np.array_equal(d2[c].to_numpy(), df[c].to_numpy(), equal_nan=True) for c in c2))

    d3 = make_synthetic(n, seed)
    c3 = add_cross_features(d3, with_hmm=False, ablation=True, verbose=False)
    chk("ablation == 1 col", len(c3) == 1)
    chk("ablation col is warp-independent", c3 == ["sg_prop_minus_exp249_base"])
    chk("ablation value identical to v3base",
        np.array_equal(d3[c3[0]].to_numpy(), df[c3[0]].to_numpy(), equal_nan=True))

    d4 = make_synthetic(n, seed)
    c4 = add_cross_features(d4, with_hmm=False, anchor_label="full249", verbose=False)
    chk("v2repro == 17 cols", len(c4) == 17)
    chk("v2repro uses full249 names",
        "warp_sg_minus_full249_base" in c4 and "blend035_fullsg_warpsg_d" in c4)
    return ok


# ---------------------------------------------------------------- CLI

D = dict(
    xy=FULL249_DIR / "Xy.parquet",
    sg=ART / "sidecars" / "exp249_sg_path_features.parquet",
    member=ART / "sidecars" / "exp249_member_path_features.parquet",
    warp_sg=ART / "sidecars" / "warp_sg_path_features.parquet",
    hmm_sg=ART / "sidecars" / "hmm_sg_path_features.parquet",
    anchor=ART / "anchors" / "exp249_oof.npy",
    warp_oof=ART / "anchors" / "warp_oof.npy",
    hmm_oof=ART / "anchors" / "hmm_oof.npy",
    out=ART / "cross",
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="exp262 ⑦c cross feature builder")
    p.add_argument("--variant", choices=sorted(VARIANTS), default=None,
                   help="v4 / v3base / v2repro / ablation")
    p.add_argument("--all-variants", action="store_true",
                   help="v4, v3base, ablation を順に生成（773井フル運用の既定手順）")
    p.add_argument("--from-sidecars", action="store_true",
                   help="sidecar/anchor/Xy から入力フレームを自動組み立てる")
    p.add_argument("--frame", type=Path, default=None, help="入力 parquet/npz")
    p.add_argument("--out", type=Path, default=D["out"])
    p.add_argument("--xy", type=Path, default=D["xy"])
    p.add_argument("--sg-sidecar", type=Path, default=D["sg"])
    p.add_argument("--member-sidecar", type=Path, default=D["member"])
    p.add_argument("--warp-sg-sidecar", type=Path, default=D["warp_sg"])
    p.add_argument("--hmm-sg-sidecar", type=Path, default=D["hmm_sg"])
    p.add_argument("--anchor-oof", type=Path, default=D["anchor"])
    p.add_argument("--warp-oof", type=Path, default=D["warp_oof"])
    p.add_argument("--hmm-oof", type=Path, default=D["hmm_oof"])
    p.add_argument("--anchor-label", default=None, help="variant の既定を上書き")
    p.add_argument("--emit-hmm-base-raw", action="store_true",
                   help="hmm_base_d_raw を追加（trainer と重複するので既定 OFF）")
    p.add_argument("--skip-gate", action="store_true", help="行順ゲートを飛ばす")
    p.add_argument("--synthetic", type=int, default=0)
    p.add_argument("--self-check", action="store_true")
    p.add_argument("--verify-against-yiyu", action="store_true")
    p.add_argument("--verify-against-trainer", action="store_true")
    p.add_argument("--no-write", action="store_true")
    a = p.parse_args(argv)

    rc = 0
    ran_verify = False
    if a.self_check:
        rc |= 0 if self_check() else 1
        ran_verify = True
    if a.verify_against_yiyu:
        rc |= 0 if verify_against_yiyu() else 1
        ran_verify = True
    if a.verify_against_trainer:
        rc |= 0 if verify_against_trainer() else 1
        ran_verify = True
    if ran_verify:
        return rc

    variants = ["v4", "v3base", "ablation"] if a.all_variants else [a.variant or "v4"]
    a.out.mkdir(parents=True, exist_ok=True)
    summary = []

    for variant in variants:
        cfg = dict(VARIANTS[variant])
        if a.anchor_label:
            cfg["anchor_label"] = a.anchor_label
        print(f"\n{'='*70}\n[variant] {variant}  cfg={cfg}\n{'='*70}", flush=True)
        t0 = time.time()

        if a.synthetic:
            df, source = make_synthetic(a.synthetic), f"synthetic:{a.synthetic}"
            gates = {}
        elif a.frame is not None:
            df, source = load_frame(a.frame), str(a.frame)
            gates = {}
        elif a.from_sidecars:
            gates = {} if a.skip_gate else gate_row_alignment(a, cfg)
            df = assemble_from_sidecars(a, cfg)
            source = "sidecars:" + ",".join(
                str(x) for x in [a.anchor_oof, a.sg_sidecar, a.member_sidecar]
            )
        else:
            p.error("--from-sidecars / --frame / --synthetic のいずれかが必要")

        t_load = time.time() - t0
        print(f"[in] rows={len(df)} cols={df.shape[1]} source={source[:80]}", flush=True)

        t1 = time.time()
        cols = add_cross_features(
            df,
            with_hmm=cfg["with_hmm"],
            anchor_label=cfg["anchor_label"],
            ablation=cfg["ablation"],
            emit_hmm_base_raw=a.emit_hmm_base_raw,
            with_sdf=cfg.get("with_sdf", False),
        )
        t_compute = time.time() - t1

        t2 = time.time()
        out_path = a.out / f"cross_features_{variant}.parquet"
        if not a.no_write:
            df[cols].to_parquet(out_path, index=False)
        t_write = time.time() - t2

        timing = {
            "load_s": round(t_load, 2),
            "compute_s": round(t_compute, 2),
            "write_s": round(t_write, 2),
            "total_s": round(time.time() - t0, 2),
            "peak_rss_gb": round(peak_rss_gb(), 3),
            "row_alignment_gates": gates,
        }
        meta = build_meta(cols, len(df), variant, cfg, source, frame=df, timing=timing)
        meta_path = a.out / f"cross_features_meta_{variant}.json"
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

        nonfin = sum(v["n_nonfinite"] for v in meta["column_stats"].values())
        print(f"[out] meta -> {meta_path}", flush=True)
        if not a.no_write:
            mb = out_path.stat().st_size / 1e6
            print(f"[out] parquet -> {out_path} ({len(df)} x {len(cols)}, {mb:.1f} MB)", flush=True)
        for g in meta["group_order"]:
            print(f"  {g:14s} {meta['group_counts'][g]:3d}", flush=True)
        print(f"[done] {variant}: {len(cols)} cols, nonfinite={nonfin}, "
              f"{timing['total_s']}s, peak RSS {timing['peak_rss_gb']} GB", flush=True)

        summary.append({
            "variant": variant, "n_cols": len(cols), "n_rows": len(df),
            "anchor_label": cfg["anchor_label"], "n_nonfinite": nonfin,
            "parquet": None if a.no_write else str(out_path), "meta": str(meta_path),
            **{k: timing[k] for k in ("total_s", "peak_rss_gb")},
        })
        del df
        gc.collect()

    idx = a.out / "cross_features_index.json"
    idx.write_text(json.dumps({"exp": "exp262", "variants": summary}, indent=2, ensure_ascii=False))
    print(f"\n[index] -> {idx}", flush=True)
    for s in summary:
        print(f"  {s['variant']:10s} {s['n_cols']:3d} cols  {s['n_rows']} rows  "
              f"{s['total_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())


# =====================================================================
# ★exp283: M2 cross(19列 / with_sg=True で36列)。
#   ★EXP/exp283/train_modelb.py の add_cross_m2 と **文字列レベルで同一の本体**を
#   置いている(verify_cross_m2.py がランダム入力で bit 一致を検証する)。
# =====================================================================
def add_cross_m2(work: pd.DataFrame, anchor_label: str, with_sg: bool) -> list[str]:
    """★exp283 の新規 cross. add_cross_sdf と対称。既存 warp/hmm/sdf 系列は一切書き換えない.

    内訳(with_sg=False): m2_symmetric 8 + 四原点不一致 6 + penta_stack 5 = 19
         (with_sg=True): 上記 19 + m2_sg_symmetric 9 + sg 不一致 6 + m3 差分 2 = 36
    ★m2 は sg pass を持たない variant があるので、代表値は常に `m2_base_d`(生 M2)を使う。
      sdf 版の (a) が sdf_sg 基準なのに対し、ここは生基準である点だけが非対称。
    """
    cols: list[str] = []

    def add(name, v):
        work[name] = np.asarray(v, dtype=np.float32)
        cols.append(name)

    f = lambda c: work[c].to_numpy(np.float32)  # noqa: E731
    sg = f("sg_prop_d")
    warp_sg = f("warp_sg_prop_d")
    hmm_sg = f("hmm_sg_prop_d")
    sdf_sg = f("sdf_sg_prop_d")
    mb = f("memb_prop_best_d")
    mm = f("memb_prop_mean_d")
    base = f("public_lgb_base_d")
    warp = f("warp_base_d")
    hmm = f("hmm_base_d")
    sdf = f("sdf_base_d")
    m2 = f("m2_base_d")

    # (a) 生 M2 の対称8列
    add("m2_minus_sg_prop", m2 - sg)
    add("abs_m2_minus_sg_prop", np.abs(m2 - sg))
    add("m2_minus_memb_best", m2 - mb)
    add("abs_m2_minus_memb_best", np.abs(m2 - mb))
    add("m2_minus_memb_mean", m2 - mm)
    add("abs_m2_minus_memb_mean", np.abs(m2 - mm))
    add(f"m2_base_minus_{anchor_label}_base", m2 - base)
    add(f"abs_m2_base_minus_{anchor_label}_base", np.abs(m2 - base))

    # (b) 四原点不一致 6列(既存の warp×hmm / warp×sdf / hmm×sdf は不変)
    add("warp_base_minus_m2_base", warp - m2)
    add("abs_warp_base_minus_m2_base", np.abs(warp - m2))
    add("hmm_base_minus_m2_base", hmm - m2)
    add("abs_hmm_base_minus_m2_base", np.abs(hmm - m2))
    add("sdf_base_minus_m2_base", sdf - m2)
    add("abs_sdf_base_minus_m2_base", np.abs(sdf - m2))

    # (c) penta stack 5列(既存 quad_stack / tri_stack / src_stack_* は不変)
    penta = ((sg + warp_sg + hmm_sg + sdf_sg + m2) / 5.0).astype(np.float32)
    add("blend_penta_d", penta)
    add(f"blend_penta_minus_{anchor_label}_base", penta - base)
    stack = np.vstack([sg, warp_sg, hmm_sg, sdf_sg, m2, mb, mm, base, warp, hmm, sdf]).astype(np.float32)
    add("src_stack_penta_std", np.nanstd(stack, axis=0))
    add("src_stack_penta_range", np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0))
    add("src_stack_penta_mean", np.nanmean(stack, axis=0))

    if with_sg:
        m2_sg = f("m2_sg_prop_d")
        add("m2_sg_minus_sg_prop", m2_sg - sg)
        add("abs_m2_sg_minus_sg_prop", np.abs(m2_sg - sg))
        add("m2_sg_minus_memb_best", m2_sg - mb)
        add("abs_m2_sg_minus_memb_best", np.abs(m2_sg - mb))
        add("m2_sg_minus_memb_mean", m2_sg - mm)
        add("abs_m2_sg_minus_memb_mean", np.abs(m2_sg - mm))
        add(f"m2_sg_minus_{anchor_label}_base", m2_sg - base)
        add(f"abs_m2_sg_minus_{anchor_label}_base", np.abs(m2_sg - base))
        add("m2_sg_minus_m2_base", m2_sg - m2)
        add("warp_sg_minus_m2_sg", warp_sg - m2_sg)
        add("abs_warp_sg_minus_m2_sg", np.abs(warp_sg - m2_sg))
        add("hmm_sg_minus_m2_sg", hmm_sg - m2_sg)
        add("abs_hmm_sg_minus_m2_sg", np.abs(hmm_sg - m2_sg))
        add("sdf_sg_minus_m2_sg", sdf_sg - m2_sg)
        add("abs_sdf_sg_minus_m2_sg", np.abs(sdf_sg - m2_sg))
        m3 = f("m3_base_d")
        add("m3_base_minus_m2_base", m3 - m2)
        add("abs_m3_base_minus_m2_base", np.abs(m3 - m2))

    print(f"[cross:m2] added {len(cols)} cols (with_sg={with_sg})", flush=True)
    return cols
