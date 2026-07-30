#!/usr/bin/env python3
"""exp262 ⑧ ModelB 学習器（設計書 Step 1 の ⑧ ＋ §5 アブレーション）.

yiyu の `public_train19_sgpath_member_warp_modelb_v2.py` /
`public_train19_exp249_modelb_v3.py` をローカル用に再実装したもの。
特徴表(Xy.parquet 249列) + sidecar parquet 群を横結合し、GroupKFold(5, groups=well)
で LightGBM を学習して drift の OOF を出す。

--------------------------------------------------------------------------
列セット (--features)
--------------------------------------------------------------------------
  v2                 : base249 + sg17 + memb29 + warp_sg17 + cross17          = 329
                       anchor = full249 OOF               （yiyu ModelB-v2 の再現）
  v3                 : 同じ 329列。anchor = exp249 OOF、cross の *_full249_base
                       が *_exp249_base にリネームされる（yiyu ModelB-v3 と同形）
  v4                 : v3 + hmm_base_d(1) + hmm_sg17 + 新cross21              = 368 ★本命
                       新cross = 対称9 + 二原点不一致4 + 三者/stack6 + 生HMM差分2
  ablation_no_warpsg : base249 + sg17 + memb29 + cross のうち warp 非依存1列   = 296
                       （設計書 §5: ⑦a を削って sg pass 機構の有効性を測る）

  ★列数はいずれも「sidecar が期待通りの列を持っていれば」の値。実際の値は
    起動時に print され、--expect-cols を渡すと不一致で異常終了する。

--------------------------------------------------------------------------
recon:modelb_training の結論に従った点
--------------------------------------------------------------------------
  * 329 の内訳は 249/17/29/17/17（設計書 README の 18/29/22/11 は誤り）
  * groups は `df["well"].astype(str)`、GroupKFold は shuffle 無しで決定論的
    → v2/v3/v4/ablation で fold は完全に同一。同一分割で A/B できる
  * target は Xy.parquet の `target` 列 = drift（絶対TVTではない）
  * 結合は join key の無い `pd.concat(axis=1)` = 行順一致が暗黙契約
    → 行数一致 assert に加え、`sg_base_d ≈ anchor` の整合ゲートを置いた
  * LGB ハイパラは local_training_metadata.json に一致
    (lr0.02 / n_est4000 / leaves127 / mcs80 / sub0.8 freq1 / col0.6 /
     a1.0 l10.0 / max_bin256 / seed=42+fold / early_stopping200)
  * n_jobs は既定 4・上限 8 にクランプ（ローカル M5 方針）
  * 既存 v2 資産と互換を切らないため src_stack_warp_sg_* は名前も値も不変。
    HMM を含む stack は src_stack_tri_* として別名で追加する

--------------------------------------------------------------------------
未検証（★正直な申告）
--------------------------------------------------------------------------
  * ★本番データでの実行は未検証。Xy.parquet / sidecar parquet は本 exp の
    他タスクがまだ生成していないため、動作確認は**合成フィクスチャ**
    (artifacts/_smoke_fixture/) を用いた --smoke 実行のみで行った。
    検証済みなのは「配線・列組み立て・fold 分割・LGB 学習・出力書き出し・
    drop-cols・4つの feature セットすべてが例外なく通ること」まで。
  * ★再現ゲート（v2 で 6.4145 が出るか）は未実行。実データが無いため
    ゲート機構が動くこと（期待値との差分計算と PASS/WARN 表示）だけを
    合成データで確認した。実データで初めて意味のある値になる。
  * ★v4 / ablation の実効列数（368 / 296）は合成 sidecar 上で確認した値。
    本物の sidecar が recon 通りの列名を持っていれば一致するはずだが、
    本物では未確認。
  * 実データ規模(3,783,989行 × 368列 ≈ 5.6GB)でのメモリ挙動は未検証。
    recon の見積りではピーク 12-14GB で、17.2GB マシンでは余裕が無い。
  * ローカル 4-6 スレッドでの本番 5fold は 6-12時間の見込み（未実測）。

使用例:
  python3 train_modelb.py --features v2   --expect-cols 329
  python3 train_modelb.py --features v4   --expect-cols 368
  python3 train_modelb.py --features ablation_no_warpsg
  python3 train_modelb.py --features v4 --drop-cols 'hmm_sg_base_d,warp_sg_base_d'
  python3 train_modelb.py --features v2 --smoke --smoke-wells 30

--------------------------------------------------------------------------
--smoke と合成フィクスチャ（2026-07-20 追記）
--------------------------------------------------------------------------
  本番 artifacts (Xy.parquet / sidecar) が未生成の間、`--smoke` 単体では
  FileNotFoundError で落ちていた（既定パスが本番を指すため）。現在は
  `--smoke` かつ本番 Xy.parquet が無い場合に限り artifacts/_smoke_fixture/
  へ自動フォールバックする。明示するなら `--fixture`。

  ★フィクスチャは合成乱数データなので RMSE は一切意味を持たない。
    検証できるのは配線・列数・fold 分割・出力書き出しだけ。
  ★フィクスチャの sidecar はアンカーから作られていないため anchor 整合
    ゲート (sg_base_d ≈ public_lgb_base_d) は原理的に不成立で、
    フィクスチャ時のみ警告に降格する。実データでは降格せず例外のまま。
  ★repro-gate はフィクスチャ時 SKIPPED。
  本番 artifacts が揃えば自動フォールバックは発火せず実データで走る。
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ART = EXP_DIR / "artifacts"

# ---------------------------------------------------------------- 期待列定義

ID_COLS = ("well", "id", "target")

SG_COLS = [
    "sg_base_d",
    "sg_prop_d",
    "sg_move_d",
    "sg_abs_move_d",
    "sg_move_x_frac",
    "sg_abs_move_x_frac",
    "sg_abs_move_x_mdsqrt",
    "sg_prop_minus_ext50",
    "sg_prop_minus_ext200",
    "sg_prop_minus_extall",
    "sg_prop_minus_pf_ancc",
    "sg_prop_minus_beam_mean",
    "sg_prop_minus_sc_ens",
    "sg_prop_minus_cal_proj",
    "sg_prop_minus_noc_proj",
    "sg_candidate_disagree_std",
    "sg_candidate_disagree_range",
]  # 17

MEMBER_COLS = [
    "memb_base_d",
    "memb_prop_best_d",
    "memb_prop_mean_d",
    "memb_prop_std_d",
    "memb_prop_range_d",
    "memb_best_minus_memberbase",
    "memb_mean_minus_memberbase",
    "memb_best_minus_sg_prop",
    "memb_mean_minus_sg_prop",
    "memb_best_minus_ext50",
    "memb_best_minus_ext200",
    "memb_best_minus_pf_ancc",
    "memb_best_minus_beam_mean",
    "memb_best_minus_sc_ens",
    "memb_best_minus_cal_proj",
    "memb_best_minus_noc_proj",
    "memb_abs_best_move_x_frac",
    "memb_abs_best_sg_gap_x_frac",
    "memb_prop_std_x_frac",
    "memb_prop_range_x_frac",
    "memb_abs_best_move_x_mdsqrt",
    "memb_path_mtw0_d",
    "memb_path_mtw0p25_d",
    "memb_path_mtw0p5_d",
    "memb_path_mtw1_d",
    "memb_path_mtw2_d",
    "memb_path_mtw4_d",
    "memb_candidate_disagree_std",
    "memb_candidate_disagree_range",
]  # 29

# cross 材料として存在が望ましい列（無ければ anchor で代替する）
SOFT_SOURCE_COLS = ("pf_ancc_d", "beam_mean_d", "sc_ens_d")

# ---------------------------------------------------------------- 既定パス

REPO = EXP_DIR.parent.parent
# ★exp242 が 2026-07-16 に生成した本物の 249特徴表。合成フィクスチャは廃止し、これを既定にする。
#   行順は targets.parquet / 各アームの npy と bit 一致（well 列一致・target max|Δ|=0.0 を実測）。
FULL249_DIR = REPO / "EXP" / "exp242" / "artifacts" / "full"

D = dict(
    xy=FULL249_DIR / "Xy.parquet",
    features=FULL249_DIR / "features.json",
    full_oof=ART / "anchors" / "full249_oof.npy",
    warp_oof=ART / "anchors" / "warp_oof.npy",
    hmm_oof=ART / "anchors" / "hmm_oof.npy",
    exp249_oof=ART / "anchors" / "exp249_oof.npy",
    exp265_oof=ART / "anchors" / "exp265_oof.npy",   # ★exp269
    sdf_oof=ART / "anchors" / "sdf_oof.npy",          # ★exp269 (⑦d 用・生 SDF)
    # ★2026-07-20: sidecar の実ファイル名は build_sidecars.py が出した通りの
    #   {anchor}_{sg|member}_path_features.parquet。旧既定 (anchor_*.parquet) は実在しない。
    #   sg/member はアンカー依存なので --features に応じて下で差し替える(既定は v2=full249)。
    sg=ART / "sidecars" / "full249_sg_path_features.parquet",
    member=ART / "sidecars" / "full249_member_path_features.parquet",
    exp249_sg=ART / "sidecars" / "exp249_sg_path_features.parquet",
    exp249_member=ART / "sidecars" / "exp249_member_path_features.parquet",
    warp_sg=ART / "sidecars" / "warp_sg_path_features.parquet",
    hmm_sg=ART / "sidecars" / "hmm_sg_path_features.parquet",
    exp265_sg=ART / "sidecars" / "exp265_sg_path_features.parquet",       # ★exp269
    exp265_member=ART / "sidecars" / "exp265_member_path_features.parquet",  # ★exp269
    sdf_sg=ART / "sidecars" / "sdf_sg_path_features.parquet",             # ★exp269 (⑦d)
    out=ART / "modelb",
)
# ★exp283: 既存の anchors/sidecars は exp276 の資産をそのまま読む(exp283 では作らない)。
#   出力(modelb)と M2 関連(m2_oof/m3_oof/m2_row_features/m2_sg)だけ exp283 配下。
_E276 = REPO / "EXP" / "exp276" / "artifacts"
for _k in ("full_oof", "warp_oof", "hmm_oof", "exp249_oof", "exp265_oof", "sdf_oof",
           "sg", "member", "exp249_sg", "exp249_member", "warp_sg", "hmm_sg",
           "exp265_sg", "exp265_member", "sdf_sg"):
    D[_k] = _E276 / D[_k].relative_to(ART)
D["m2_oof"] = ART / "m2_oof.npy"                                  # ★exp283 STEP0(A層)
D["m3_oof"] = ART / "m3_oof.npy"                                  # ★exp283 STEP0(A層, v6full のみ)
D["m2_features"] = ART / "m2_row_features.parquet"                # ★exp283 STEP0(B層15列)
D["m2_sg"] = ART / "sidecars" / "m2_sg_path_features.parquet"     # ★exp283 STEP1(v6full のみ)

# ★exp283 B層(材料15列)。build_m2_features.py の B_COLS と厳密一致していること。
M2_MAT_COLS = [
    "m2_dhat_ll_raw", "m2_dhat_ll_sm", "m2_dhat_knn", "m2_dhat_ll_minus_knn",
    "m2_dhat_raw_minus_sm", "m2_donor_dist", "m2_donor_bin", "m2_proj", "m2_gated",
    "m2_theta_loc_rot", "m2_committee", "m2_pos", "m2_g_raw", "m2_cum_g_raw", "m2_cum_g_sm",
]  # 15

# --features のラベル → 正準の列セット。ラベルは出力/summary にそのまま残す。
FEATURE_ALIAS = {
    "v2repro": "v2",     # 再現ゲート（anchor=full249）
    "v3base": "v3",      # v4 の対照（anchor=exp249, hmm_sg 無し）
    "ablation": "ablation_no_warpsg",
}

FIXTURE = ART / "_smoke_fixture"  # 合成フィクスチャ（配線確認専用。スコアは無意味）

MODELB_V2_REFERENCE_RMSE = 6.41454  # yiyu final_summary.csv fold=0 (pooled OOF)


def use_fixture(a: argparse.Namespace, root: Path) -> list[str]:
    """既定値のままの入力パスだけを fixture root 配下へ差し替える。

    ユーザが明示指定したパスは尊重する（値が D の既定と異なるものは触らない）。
    返り値は差し替えたキー名。
    """
    swapped = []
    for key, argname in (
        ("xy", "xy"), ("features", "features_json"),
        ("full_oof", "full_oof"), ("exp249_oof", "exp249_oof"),
        ("warp_oof", "warp_oof"), ("hmm_oof", "hmm_oof"),
        ("sg", "sg_sidecar"), ("member", "member_sidecar"),
        ("warp_sg", "warp_sg_sidecar"), ("hmm_sg", "hmm_sg_sidecar"),
    ):
        if Path(getattr(a, argname)) != D[key]:
            continue  # 明示指定 → 触らない
        setattr(a, argname, root / D[key].relative_to(ART))
        swapped.append(argname)
    return swapped


# ---------------------------------------------------------------- ユーティリティ


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, np.float64) - np.asarray(p, np.float64)) ** 2)))


def diagnose_level_shape(wells: np.ndarray, pred: np.ndarray, y: np.ndarray) -> dict:
    """yiyu の diagnose_level_shape と同一（井平均=level / 残り=swing）."""
    work = pd.DataFrame({"well": wells, "pred": pred, "target": y})
    mean = work.groupby("well", sort=False)[["pred", "target"]].transform("mean")
    lp, lt = mean["pred"].to_numpy(), mean["target"].to_numpy()
    level = float(np.sqrt(np.mean((lp - lt) ** 2)))
    swing = float(
        np.sqrt(np.mean(((work["pred"].to_numpy() - lp) - (work["target"].to_numpy() - lt)) ** 2))
    )
    return {"level_resid": level, "swing_resid": swing}


def lgb_params(seed: int, a: argparse.Namespace) -> dict:
    return {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": float(a.learning_rate),
        "n_estimators": int(a.n_estimators),
        "num_leaves": int(a.num_leaves),
        "min_child_samples": int(a.min_child_samples),
        "subsample": float(a.subsample),
        "subsample_freq": 1,
        "colsample_bytree": float(a.colsample_bytree),
        "reg_alpha": float(a.reg_alpha),
        "reg_lambda": float(a.reg_lambda),
        "max_bin": int(a.max_bin),
        "random_state": int(seed),
        "n_jobs": int(a.n_jobs),
        "verbosity": -1,
    }


def read_sidecar(path: Path, *, prefix: str | None = None) -> pd.DataFrame:
    side = pd.read_parquet(path)
    side = side.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    if prefix:
        side = side.rename(columns={c: f"{prefix}{c}" for c in side.columns})
    print(f"[sidecar] {path.name} shape={side.shape} prefix={prefix or ''}", flush=True)
    return side


def check_features(cols: list[str]) -> None:
    bad = [c for c in cols if any(s in c.lower() for s in ("target", "truth", "oracle"))]
    if bad:
        raise RuntimeError(f"leaky feature names detected: {bad[:30]}")
    vc = pd.Series(cols).value_counts()
    dup = vc[vc > 1]
    if len(dup):
        raise RuntimeError(f"duplicate feature names: {dup.head(20).to_dict()}")


# ---------------------------------------------------------------- cross 特徴


def add_cross_warp(work: pd.DataFrame, anchor_label: str) -> tuple[list[str], list[str]]:
    """yiyu add_cross_features と同一（17列）.

    returns (all_cols, warp_independent_cols)
    warp_independent_cols は ablation_no_warpsg で残す列。
    """
    cols: list[str] = []

    def add(name, v):
        work[name] = np.asarray(v, dtype=np.float32)
        cols.append(name)

    f = lambda c: work[c].to_numpy(np.float32)  # noqa: E731
    sg = f("sg_prop_d")
    warp_sg = f("warp_sg_prop_d")
    mb = f("memb_prop_best_d")
    mm = f("memb_prop_mean_d")
    base = f("public_lgb_base_d")
    warp = f("warp_base_d")
    pf = f("pf_ancc_d") if "pf_ancc_d" in work.columns else base
    beam = f("beam_mean_d") if "beam_mean_d" in work.columns else base
    sc = f("sc_ens_d") if "sc_ens_d" in work.columns else base

    add("warp_sg_minus_sg_prop", warp_sg - sg)
    add("abs_warp_sg_minus_sg_prop", np.abs(warp_sg - sg))
    add("warp_sg_minus_memb_best", warp_sg - mb)
    add("abs_warp_sg_minus_memb_best", np.abs(warp_sg - mb))
    add("warp_sg_minus_memb_mean", warp_sg - mm)
    add("abs_warp_sg_minus_memb_mean", np.abs(warp_sg - mm))
    add(f"warp_sg_minus_{anchor_label}_base", warp_sg - base)
    add(f"abs_warp_sg_minus_{anchor_label}_base", np.abs(warp_sg - base))
    add("warp_sg_minus_warp_base", warp_sg - warp)
    add(f"sg_prop_minus_{anchor_label}_base", sg - base)  # ← 唯一の warp 非依存列

    blend = (0.65 * sg + 0.35 * warp_sg).astype(np.float32)
    add(f"blend035_{'fullsg' if anchor_label == 'full249' else 'exp249sg'}_warpsg_d", blend)
    add(f"blend035_minus_{anchor_label}_base", blend - base)
    add("blend035_minus_memb_best", blend - mb)
    add("abs_blend035_minus_sg_prop", np.abs(blend - sg))

    stack = np.vstack([sg, warp_sg, mb, mm, base, warp, pf, beam, sc]).astype(np.float32)
    add("src_stack_warp_sg_std", np.nanstd(stack, axis=0))
    add("src_stack_warp_sg_range", np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0))
    add("src_stack_warp_sg_mean", np.nanmean(stack, axis=0))

    print(f"[cross:warp] added {len(cols)} cols (anchor_label={anchor_label})", flush=True)
    return cols, [f"sg_prop_minus_{anchor_label}_base"]


def add_cross_hmm(work: pd.DataFrame, anchor_label: str) -> list[str]:
    """exp262 の新規 cross（21列）. 既存 v2 列は一切書き換えない."""
    cols: list[str] = []

    def add(name, v):
        work[name] = np.asarray(v, dtype=np.float32)
        cols.append(name)

    f = lambda c: work[c].to_numpy(np.float32)  # noqa: E731
    sg = f("sg_prop_d")
    warp_sg = f("warp_sg_prop_d")
    hmm_sg = f("hmm_sg_prop_d")
    mb = f("memb_prop_best_d")
    mm = f("memb_prop_mean_d")
    base = f("public_lgb_base_d")
    warp = f("warp_base_d")
    hmm = f("hmm_base_d")
    pf = f("pf_ancc_d") if "pf_ancc_d" in work.columns else base
    beam = f("beam_mean_d") if "beam_mean_d" in work.columns else base
    sc = f("sc_ens_d") if "sc_ens_d" in work.columns else base

    # (a) WARP と対称な 9列
    add("hmm_sg_minus_sg_prop", hmm_sg - sg)
    add("abs_hmm_sg_minus_sg_prop", np.abs(hmm_sg - sg))
    add("hmm_sg_minus_memb_best", hmm_sg - mb)
    add("abs_hmm_sg_minus_memb_best", np.abs(hmm_sg - mb))
    add("hmm_sg_minus_memb_mean", hmm_sg - mm)
    add("abs_hmm_sg_minus_memb_mean", np.abs(hmm_sg - mm))
    add(f"hmm_sg_minus_{anchor_label}_base", hmm_sg - base)
    add(f"abs_hmm_sg_minus_{anchor_label}_base", np.abs(hmm_sg - base))
    add("hmm_sg_minus_hmm_base", hmm_sg - hmm)

    # (b) ★★二原点不一致 4列（本 exp で最重要）
    add("warp_sg_minus_hmm_sg", warp_sg - hmm_sg)
    add("abs_warp_sg_minus_hmm_sg", np.abs(warp_sg - hmm_sg))
    add("warp_base_minus_hmm_base", warp - hmm)
    add("abs_warp_base_minus_hmm_base", np.abs(warp - hmm))

    # (c) 三者ブレンド / stack 拡張 6列（既存 src_stack_warp_sg_* は不変）
    tri = ((sg + warp_sg + hmm_sg) / 3.0).astype(np.float32)
    add("blend_tri_sg_d", tri)
    add(f"blend_tri_minus_{anchor_label}_base", tri - base)
    add("abs_blend_tri_minus_sg_prop", np.abs(tri - sg))
    stack = np.vstack([sg, warp_sg, hmm_sg, mb, mm, base, warp, hmm, pf, beam, sc]).astype(np.float32)
    add("src_stack_tri_std", np.nanstd(stack, axis=0))
    add("src_stack_tri_range", np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0))
    add("src_stack_tri_mean", np.nanmean(stack, axis=0))

    # (d) 生 HMM 差分 2列
    add(f"hmm_base_minus_{anchor_label}_base", hmm - base)
    add("sg_prop_minus_hmm_base", sg - hmm)

    print(f"[cross:hmm] added {len(cols)} cols", flush=True)
    return cols


def add_cross_sdf(work: pd.DataFrame, anchor_label: str) -> list[str]:
    """exp269 の新規 cross（25列）. add_cross_hmm と対称。既存 warp/hmm 系列は一切書き換えない.

    内訳: sdf_symmetric 9 + 三原点不一致(追加分)8 + quad_stack 6 + sdf_raw 2 = 25。
    既存 dual_origin(warp×hmm)4列 / tri_stack 6列 / src_stack_* は不変(値も名前も)。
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
    pf = f("pf_ancc_d") if "pf_ancc_d" in work.columns else base
    beam = f("beam_mean_d") if "beam_mean_d" in work.columns else base
    sc = f("sc_ens_d") if "sc_ens_d" in work.columns else base

    # (a) hmm_symmetric と対称な 9列
    add("sdf_sg_minus_sg_prop", sdf_sg - sg)
    add("abs_sdf_sg_minus_sg_prop", np.abs(sdf_sg - sg))
    add("sdf_sg_minus_memb_best", sdf_sg - mb)
    add("abs_sdf_sg_minus_memb_best", np.abs(sdf_sg - mb))
    add("sdf_sg_minus_memb_mean", sdf_sg - mm)
    add("abs_sdf_sg_minus_memb_mean", np.abs(sdf_sg - mm))
    add(f"sdf_sg_minus_{anchor_label}_base", sdf_sg - base)
    add(f"abs_sdf_sg_minus_{anchor_label}_base", np.abs(sdf_sg - base))
    add("sdf_sg_minus_sdf_base", sdf_sg - sdf)

    # (b) 三原点不一致(追加分 8列)。既存 warp×hmm 4列は add_cross_hmm 側で不変のまま。
    add("warp_sg_minus_sdf_sg", warp_sg - sdf_sg)
    add("abs_warp_sg_minus_sdf_sg", np.abs(warp_sg - sdf_sg))
    add("warp_base_minus_sdf_base", warp - sdf)
    add("abs_warp_base_minus_sdf_base", np.abs(warp - sdf))
    add("hmm_sg_minus_sdf_sg", hmm_sg - sdf_sg)
    add("abs_hmm_sg_minus_sdf_sg", np.abs(hmm_sg - sdf_sg))
    add("hmm_base_minus_sdf_base", hmm - sdf)
    add("abs_hmm_base_minus_sdf_base", np.abs(hmm - sdf))

    # (c) quad_stack 6列（既存 tri_stack / src_stack_* は不変）
    quad = ((sg + warp_sg + hmm_sg + sdf_sg) / 4.0).astype(np.float32)
    add("blend_quad_sg_d", quad)
    add(f"blend_quad_minus_{anchor_label}_base", quad - base)
    add("abs_blend_quad_minus_sg_prop", np.abs(quad - sg))
    stack = np.vstack(
        [sg, warp_sg, hmm_sg, sdf_sg, mb, mm, base, warp, hmm, sdf, pf, beam, sc]
    ).astype(np.float32)   # S13
    add("src_stack_quad_std", np.nanstd(stack, axis=0))
    add("src_stack_quad_range", np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0))
    add("src_stack_quad_mean", np.nanmean(stack, axis=0))

    # (d) 生 SDF 差分 2列
    add(f"sdf_base_minus_{anchor_label}_base", sdf - base)
    add("sg_prop_minus_sdf_base", sg - sdf)

    print(f"[cross:sdf] added {len(cols)} cols", flush=True)
    return cols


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


def add_cross_ctl(work: pd.DataFrame) -> list[str]:
    """★exp283 対照(v6ctl): add_cross_m2 の src_stack_penta_* から **m2 だけを抜いた** 10ソース版。

    交絡の切り分け用。add_cross_m2 の penta stack(11ソース)は v5na の既存
    `src_stack_quad_mean`(13ソース = pf_ancc_d/beam_mean_d/sc_ens_d を含む)と比べて
      (a) m2 を足した   (b) 弱ソース pf/beam/sc を外した
    の2つが同時に変わっている。本 variant は (b) だけを行い、(a) の寄与を差分で取る。
    """
    cols: list[str] = []

    def add(name, v):
        work[name] = np.asarray(v, dtype=np.float32)
        cols.append(name)

    f = lambda c: work[c].to_numpy(np.float32)  # noqa: E731
    stack = np.vstack([f("sg_prop_d"), f("warp_sg_prop_d"), f("hmm_sg_prop_d"), f("sdf_sg_prop_d"),
                       f("memb_prop_best_d"), f("memb_prop_mean_d"), f("public_lgb_base_d"),
                       f("warp_base_d"), f("hmm_base_d"), f("sdf_base_d")]).astype(np.float32)  # S10
    add("src_stack10_std", np.nanstd(stack, axis=0))
    add("src_stack10_range", np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0))
    add("src_stack10_mean", np.nanmean(stack, axis=0))
    print(f"[cross:ctl] added {len(cols)} cols (m2 を含まない 10ソース stack)", flush=True)
    return cols


# ---------------------------------------------------------------- 組み立て


def build_matrix(a: argparse.Namespace) -> tuple[pd.DataFrame, list[str], dict]:
    fs = a.features
    V6 = ("v6mat", "v6arm", "v6full", "v6ctl")                            # ★exp283: v5na 土台 + M2(v6ctl は対照)
    need_warp_sg = fs in ("v2", "v3", "v4", "v5", "v5base", "v5na") + V6
    need_hmm = fs in ("v4", "v5", "v5base", "v5na") + V6
    need_sdf = fs in ("v5", "v5na") + V6             # ★exp269: ⑦d の sdf sg pass
    # ★exp283: M2 の3層。B層(材料15列) / A層(m2_base_d + cross) / sg pass(+m3)
    need_m2_mat = fs in ("v6mat", "v6full")
    need_m2_arm = fs in ("v6arm", "v6full")
    need_m2_sg = fs in ("v6full",)
    need_ctl = fs == "v6ctl"                        # ★対照: m2 を含まない 10ソース stack のみ
    if a.anchor_label:
        anchor_label = a.anchor_label
    elif fs in ("v5", "v5base"):
        anchor_label = "exp265"                     # ★v5/v5base の土台は exp265
    elif fs in ("v3", "v4", "v5na") + V6:
        anchor_label = "exp249"                     # v5na / v6* は弱アンカー exp249
    else:
        anchor_label = "full249"
    # ★anchor_path は二値分岐でなく dict 引き(exp265 を full249 に黙って落とす landmine 回避。README §4-2)
    anchor_oof_map = {"full249": a.full_oof, "exp249": a.exp249_oof, "exp265": a.exp265_oof}
    if anchor_label not in anchor_oof_map:
        raise SystemExit(f"anchor_label={anchor_label!r} に対応する OOF パスが無い")
    anchor_path = Path(anchor_oof_map[anchor_label])
    # ★anchor_label に sdf/hmm/warp を渡すと sg_prop_minus_{a}_base が sdf_raw/hmm_raw 列と自己衝突する
    assert anchor_label in ("full249", "exp249", "exp265"), \
        f"anchor_label={anchor_label!r} は禁止(列名自己衝突)。full249/exp249/exp265 のみ"

    base_features = json.loads(Path(a.features_json).read_text(encoding="utf-8"))
    # ★メモリ厳守(RAM 16GB): 'id' は学習に一切使わないので読まない。
    #   249特徴 float32 × 3.78M = 3.8GB なので、これ以上の余分な列は致命的。
    cols_needed = sorted(set(["well", "target"] + base_features))

    # ★--wells N は Xy の読み込み時点で効かせる。build_matrix の後に絞ると
    #   sidecar(部分集合で作ってある)と行数が合わずゲートで落ちるため。
    if a.wells:
        import pyarrow.dataset as _ds
        wcol = _ds.dataset(str(a.xy), format="parquet").to_table(columns=["well"])
        w_all = wcol.column("well").to_numpy(zero_copy_only=False).astype(str)
        del wcol
        _, first_idx = np.unique(w_all, return_index=True)
        keep_wells = list(w_all[np.sort(first_idx)][: a.wells])
        mask = np.isin(w_all, keep_wells)
        row_hi = int(np.max(np.nonzero(mask)[0])) + 1
        assert mask[:row_hi].all(), "先頭N井が連続ブロックでない = 行順の前提が壊れている"
        del w_all, mask
        print(f"[subset] 先頭 {len(keep_wells)} 井 = 行 0..{row_hi} を読む", flush=True)
    else:
        keep_wells, row_hi = None, None

    if keep_wells is None:
        df = pd.read_parquet(a.xy, columns=cols_needed)
    else:
        import pyarrow.dataset as _ds
        tbl = _ds.dataset(str(a.xy), format="parquet").to_table(
            columns=cols_needed, filter=_ds.field("well").isin(keep_wells))
        df = tbl.to_pandas()
        del tbl
    n = len(df)
    if keep_wells is not None and n != row_hi:
        raise RuntimeError(f"部分集合の行数 {n} != 連続ブロック長 {row_hi}")
    print(f"[base] rows={n:,} wells={df['well'].nunique()} base_features={len(base_features)} "
          f"mem={df.memory_usage(deep=True).sum() / 1e9:.2f} GB", flush=True)

    def load_anchor(p, name):
        v = np.load(p).astype(np.float32)
        # 部分集合なら先頭 n 行を切り出す（先頭N井が行 0..n の連続ブロックであることは上で assert 済）
        if keep_wells is not None and len(v) > n:
            v = v[:n]
        if len(v) != n:
            raise RuntimeError(f"row mismatch {name}: {len(v)} vs Xy {n}")
        print(f"[anchor] {name}={Path(p).name} mean={float(v.mean()):.6f} std={float(v.std()):.6f}", flush=True)
        return v

    df = df.reset_index(drop=True)
    df["public_lgb_base_d"] = load_anchor(anchor_path, f"anchor({anchor_label})")
    df["warp_base_d"] = load_anchor(a.warp_oof, "warp_base_d")
    if need_hmm:
        df["hmm_base_d"] = load_anchor(a.hmm_oof, "hmm_base_d")
    if need_sdf:
        df["sdf_base_d"] = load_anchor(a.sdf_oof, "sdf_base_d")   # ★exp269 生 SDF アンカー
    if need_m2_arm:
        df["m2_base_d"] = load_anchor(a.m2_oof, "m2_base_d")      # ★exp283 生 M2 アンカー
    if need_m2_sg:
        df["m3_base_d"] = load_anchor(a.m3_oof, "m3_base_d")      # ★exp283 生 M3(v6full のみ)

    parts = [df]
    sg = read_sidecar(Path(a.sg_sidecar))
    member = read_sidecar(Path(a.member_sidecar))
    parts += [sg, member]
    sg_cols, member_cols = list(sg.columns), list(member.columns)
    warp_sg_cols: list[str] = []
    hmm_sg_cols: list[str] = []
    sdf_sg_cols: list[str] = []
    if need_warp_sg:
        warp_sg = read_sidecar(Path(a.warp_sg_sidecar), prefix="warp_")
        parts.append(warp_sg)
        warp_sg_cols = list(warp_sg.columns)
    if need_hmm:
        hmm_sg = read_sidecar(Path(a.hmm_sg_sidecar), prefix="hmm_")
        parts.append(hmm_sg)
        hmm_sg_cols = list(hmm_sg.columns)
    if need_sdf:
        sdf_sg = read_sidecar(Path(a.sdf_sg_sidecar), prefix="sdf_")   # ★exp269 ⑦d
        parts.append(sdf_sg)
        sdf_sg_cols = list(sdf_sg.columns)
    m2_sg_cols: list[str] = []
    m2_mat_cols: list[str] = []
    if need_m2_sg:
        m2_sg = read_sidecar(Path(a.m2_sg_sidecar), prefix="m2_")      # ★exp283 v6full
        parts.append(m2_sg)
        m2_sg_cols = list(m2_sg.columns)
    if need_m2_mat:
        # ★B層は well 列を持つ = join key の無い concat に対する明示的な行順検証ができる
        mat = pd.read_parquet(a.m2_features)
        if keep_wells is not None and len(mat) > n:
            mat = mat.iloc[:n].reset_index(drop=True)
        if len(mat) != n:
            raise RuntimeError(f"m2 material row mismatch: {len(mat)} vs {n}")
        mat_well = mat.pop("well").astype(str).to_numpy()
        if not np.array_equal(mat_well, df["well"].astype(str).to_numpy()):
            raise RuntimeError("m2_row_features の well 列が Xy と一致しない(行順契約違反)")
        print(f"[gate] m2 material well 列一致 OK (rows={len(mat)})", flush=True)
        missing = [c for c in M2_MAT_COLS if c not in mat.columns]
        extra = [c for c in mat.columns if c not in M2_MAT_COLS]
        if missing or extra:
            raise RuntimeError(f"m2 material 列不一致 missing={missing} extra={extra}")
        mat = mat[M2_MAT_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
        parts.append(mat)
        m2_mat_cols = list(mat.columns)

    for p in parts[1:]:
        if len(p) != n:
            raise RuntimeError(f"sidecar row mismatch: {len(p)} vs {n}")
    work = pd.concat([p.reset_index(drop=True) for p in parts], axis=1)

    # ---- 行順・アンカー整合ゲート（join key が無いための最低限の防御線）
    gates = {}
    for side_col, anchor_col in (
        ("sg_base_d", "public_lgb_base_d"),
        ("memb_base_d", "public_lgb_base_d"),
        ("warp_sg_base_d", "warp_base_d"),
        ("hmm_sg_base_d", "hmm_base_d"),
        ("sdf_sg_base_d", "sdf_base_d"),      # ★exp269 ⑦d の行順ゲート
        ("m2_sg_base_d", "m2_base_d"),        # ★exp283 v6full の行順ゲート
    ):
        if side_col in work.columns and anchor_col in work.columns:
            d = float(np.max(np.abs(work[side_col].to_numpy(np.float64) - work[anchor_col].to_numpy(np.float64))))
            gates[f"{side_col}_vs_{anchor_col}_maxabs"] = d
            tag = "OK" if d <= a.anchor_tol else "⚠ MISMATCH"
            print(f"[gate] {side_col} vs {anchor_col}: max|Δ|={d:.6g} {tag}", flush=True)
            if d > a.anchor_tol and not a.allow_anchor_mismatch:
                raise RuntimeError(
                    f"sidecar {side_col} does not match anchor {anchor_col} (max|Δ|={d:.6g} > {a.anchor_tol}). "
                    "行順が違うか、sidecar が別アンカーで作られている。"
                    "意図的なら --allow-anchor-mismatch"
                )

    # ---- cross
    cross_all, cross_warp_indep = add_cross_warp(work, anchor_label) if need_warp_sg else ([], [])
    cross_hmm = add_cross_hmm(work, anchor_label) if need_hmm else []
    cross_sdf = add_cross_sdf(work, anchor_label) if need_sdf else []   # ★exp269 ⑦d cross(25列)
    cross_m2 = add_cross_m2(work, anchor_label, need_m2_sg) if need_m2_arm else []  # ★exp283
    if need_ctl:
        cross_m2 = add_cross_ctl(work)              # ★対照(v6ctl)

    if fs == "ablation_no_warpsg":
        # warp_sg 17列 と warp 依存 cross を削り、warp 非依存 cross のみ残す
        # (warp_sg sidecar は読んでいないので、cross も sg_prop_minus_* を直接作る)
        base_d = work["public_lgb_base_d"].to_numpy(np.float32)
        nm = f"sg_prop_minus_{anchor_label}_base"
        work[nm] = (work["sg_prop_d"].to_numpy(np.float32) - base_d).astype(np.float32)
        cross_all = [nm]
        print(f"[cross:ablation] added 1 warp-independent col ({nm})", flush=True)

    feats = list(dict.fromkeys(
        base_features + sg_cols + member_cols + warp_sg_cols + hmm_sg_cols + sdf_sg_cols
        + m2_sg_cols + m2_mat_cols + cross_all + cross_hmm + cross_sdf + cross_m2))
    if need_hmm:
        feats = list(dict.fromkeys(feats + ["hmm_base_d"]))
    if need_sdf:
        feats = list(dict.fromkeys(feats + ["sdf_base_d"]))
    if need_m2_arm:
        feats = list(dict.fromkeys(feats + ["m2_base_d"]))
    if need_m2_sg:
        feats = list(dict.fromkeys(feats + ["m3_base_d"]))

    # ★重複列名の早期検出(dict.fromkeys が黙って潰す前に。README §4-2)
    _dup = pd.Series(feats).value_counts()
    _dup = _dup[_dup > 1]
    assert len(_dup) == 0, f"重複特徴名: {_dup.head(20).to_dict()}"

    meta = {
        "feature_set": fs,
        "anchor_label": anchor_label,
        "anchor_path": str(anchor_path),
        "n_base": len(base_features),
        "n_sg": len(sg_cols),
        "n_member": len(member_cols),
        "n_warp_sg": len(warp_sg_cols),
        "n_hmm_sg": len(hmm_sg_cols),
        "n_sdf_sg": len(sdf_sg_cols),
        "n_cross_warp": len(cross_all),
        "n_cross_hmm": len(cross_hmm),
        "n_cross_sdf": len(cross_sdf),
        "n_m2_sg": len(m2_sg_cols),
        "n_m2_mat": len(m2_mat_cols),
        "n_cross_m2": len(cross_m2),
        "gates": gates,
    }
    return work, feats, meta


def apply_drop(feats: list[str], patterns: list[str]) -> tuple[list[str], list[str]]:
    if not patterns:
        return feats, []
    dropped = [c for c in feats if any(fnmatch.fnmatch(c, p) for p in patterns)]
    kept = [c for c in feats if c not in set(dropped)]
    return kept, dropped


# ---------------------------------------------------------------- 学習


def _rss_gb() -> float:
    try:
        import resource
        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return v / 1e9 if v > 1e10 else v / 1e9  # darwin は bytes
    except Exception:
        return float("nan")


def train(holder: list, feats: list[str], a: argparse.Namespace, out_dir: Path) -> dict:
    """★RAM 16GB 前提の低メモリ実装.

    329列 × 3.78M行 float32 = 4.98GB。`work`(同規模) と同時に持つと 10GB を超え、
    さらに fold ごとの `x.iloc[tr]` コピー(4GB)と LGB Dataset が乗ると確実に落ちる。
    対策:
      1. 特徴行列は **ディスク上の np.memmap** に書き出す（ページはカーネルが破棄できる）
      2. 書き終えたら `work` を呼び出し側の参照ごと解放する（holder[0] を None に）
      3. sklearn API をやめて `lgb.Dataset(free_raw_data=True)` + `lgb.train` を使い、
         Dataset 構築直後に生スライスを del する
    """
    import gc

    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold

    out_dir.mkdir(parents=True, exist_ok=True)
    work = holder[0]
    y = work["target"].to_numpy(np.float32)
    groups = work["well"].astype(str).to_numpy()

    nrow, ncol = len(work), len(feats)
    mm_path = out_dir / "_X.f32.memmap"
    # ★C order 必須: fold の行スライス xv[tr] を lgb.Dataset へ渡すとき、C 連続なら
    #   コピーは1本(4GB)で済む。F order だと fancy index 後に ascontiguousarray が
    #   もう1本(計8GB)作って 16GB マシンが落ちる。
    xv = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(nrow, ncol), order="C")
    # 列を1本ずつ C order へ書くと 4B ごとの飛び飛び書き込みになるため、行チャンクで転送する
    cols = [work[c].to_numpy(np.float32, copy=False) for c in feats]
    nbad = 0
    CH = 262_144
    for s in range(0, nrow, CH):
        e = min(s + CH, nrow)
        block = np.empty((e - s, ncol), dtype=np.float32)
        for j, cv in enumerate(cols):
            block[:, j] = cv[s:e]
        m = ~np.isfinite(block)
        if m.any():
            nbad += int(m.sum())
            block[m] = np.nan
        xv[s:e] = block
        del block, m
    del cols
    xv.flush()
    if nbad:
        print(f"[clean] non-finite -> NaN: {nbad}", flush=True)

    # ★work をここで完全に解放する（呼び出し側の参照も切る）
    holder[0] = None
    del work
    gc.collect()
    print(f"[matrix] X memmap={mm_path.name} shape=({nrow},{ncol}) "
          f"({nrow * ncol * 4 / 1e9:.2f} GB float32 on disk)  RSS_peak={_rss_gb():.2f} GB", flush=True)

    oof = np.full(nrow, np.nan, dtype=np.float32)
    rows, imps = [], []
    params = lgb_params(int(a.seed), a)
    n_rounds = int(params.pop("n_estimators"))

    # ★exp276: GroupKFold(groups=well) 実行時生成 → geo_kmeans fold map 駆動に差替。
    #   全アーム(full249=exp270 / WARP=exp271 / SDF=exp264 / HMM=fold非依存)と同一 fold に揃え、
    #   fold-mismatch peer confound を除去する。groups(行別well)はそのまま、seed 系列(42+fold, fold=1..5)も不変。
    _geo_fold_of = json.loads(Path(a.foldmap_geo).read_text())["fold_of"]
    _missing = sorted({w for w in groups if w not in _geo_fold_of})
    assert not _missing, f"geo fold が引けない well: {_missing[:5]} (計 {len(_missing)})"
    _row_fold = np.fromiter((_geo_fold_of[w] for w in groups), dtype=np.int64, count=nrow)
    _sizes = {int(f): int((_row_fold == f).sum()) for f in range(int(a.n_splits))}
    print(f"[foldmap-geo] {a.foldmap_geo} 行別fold分布={_sizes} wells={len(set(groups))} 未割当0", flush=True)
    _fold_splits = [(f + 1, np.nonzero(_row_fold != f)[0], np.nonzero(_row_fold == f)[0])
                    for f in range(int(a.n_splits))]

    for fold, tr, va in _fold_splits:
        t0 = time.time()
        p = dict(params)
        # ★random_state と seed は LightGBM の同一エイリアス。両方入れると警告＋不定になるので1本に絞る
        p.pop("random_state", None)
        p["seed"] = int(a.seed) + fold
        # 生スライスは Dataset 構築後すぐ捨てる（free_raw_data=True）
        # xv は C 連続 memmap なので xv[tr] は C 連続の実体コピー1本（追加コピー無し）
        # ★params は Dataset 生成時に渡す。construct() 後に lgb.train が max_bin を
        #   入れ直そうとすると "Cannot change max_bin after constructed Dataset handle" で落ちる。
        xtr = xv[tr]
        dtr = lgb.Dataset(xtr, label=y[tr], params=p, feature_name=list(feats), free_raw_data=True)
        dtr.construct()
        del xtr
        gc.collect()
        xva = xv[va]
        dva = lgb.Dataset(xva, label=y[va], reference=dtr, params=p,
                          feature_name=list(feats), free_raw_data=True)
        dva.construct()
        gc.collect()
        # ★--early-stopping 0 (以下) で early stopping を完全に無効化する（Phase3: 固定 iteration）。
        #   このとき booster.best_iteration は 0 になるので、必ず n_rounds を使い切る。
        cbs = [lgb.log_evaluation(int(a.log_period))]
        if int(a.early_stopping) > 0:
            cbs.insert(0, lgb.early_stopping(int(a.early_stopping), verbose=False))
        booster = lgb.train(
            p, dtr, num_boost_round=n_rounds, valid_sets=[dva], valid_names=["val"],
            callbacks=cbs,
        )
        bi = int(booster.best_iteration or n_rounds)
        pred = booster.predict(xva, num_iteration=bi).astype(np.float32)
        del dtr, dva, xva
        gc.collect()

        oof[va] = pred
        booster.save_model(str(out_dir / f"model_fold{fold}.txt"), num_iteration=bi)
        diag = diagnose_level_shape(groups[va], pred, y[va])
        row = {
            "fold": fold, "n_train": int(len(tr)), "n_val": int(len(va)),
            "n_features": len(feats), "best_iteration": bi,
            "rmse": rmse(y[va], pred), "elapsed_s": round(time.time() - t0, 1), **diag,
        }
        rows.append(row)
        imps.append(pd.DataFrame({
            "feature": feats,
            "gain": booster.feature_importance("gain"),
            "split": booster.feature_importance("split"),
            "fold": fold,
        }))
        del booster, pred
        gc.collect()
        warn = "  ⚠ hit num_boost_round (early stopping did not trigger)" if bi >= n_rounds else ""
        print(
            f"fold {fold}: rmse={row['rmse']:.6f} level={diag['level_resid']:.6f} "
            f"swing={diag['swing_resid']:.6f} best_iter={bi} ({row['elapsed_s']}s) "
            f"RSS_peak={_rss_gb():.2f} GB{warn}",
            flush=True,
        )
        # 途中結果を毎 fold 保存（冪等・再開の材料）
        np.save(out_dir / "oof_partial.npy", oof)
        pd.DataFrame(rows).to_csv(out_dir / "summary_partial.csv", index=False)

    del xv
    gc.collect()
    try:
        mm_path.unlink()  # 5GB のスクラッチを残さない（空きディスク 26GB）
    except OSError:
        pass

    if not np.isfinite(oof).all():
        raise RuntimeError("OOF contains NaN")
    pooled = {"fold": 0, "n_val": nrow, "n_features": len(feats), "rmse": rmse(y, oof),
              **diagnose_level_shape(groups, oof, y)}
    rows.append(pooled)

    np.save(out_dir / "oof.npy", oof)
    imp = (pd.concat(imps, ignore_index=True)
             .groupby("feature", as_index=False)[["gain", "split"]].sum()
             .sort_values("gain", ascending=False))
    imp["gain_pct"] = 100.0 * imp["gain"] / imp["gain"].sum()
    imp.to_csv(out_dir / "feature_importances.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "features.json").write_text(json.dumps(feats, indent=2) + "\n", encoding="utf-8")
    for f in ("oof_partial.npy", "summary_partial.csv"):
        try:
            (out_dir / f).unlink()
        except OSError:
            pass
    return {"folds": rows, "pooled": pooled, "top_features": imp.head(30).to_dict("records")}


# ---------------------------------------------------------------- 再現ゲート


def repro_gate(a: argparse.Namespace, pooled: dict) -> dict:
    """--features v2 のとき yiyu ModelB-v2 pooled OOF RMSE 6.41454 と突合せる."""
    if a.features != "v2" or a.smoke or a.wells or getattr(a, "fixture", None) is not None:
        return {"status": "SKIPPED",
                "reason": "gate only meaningful for --features v2 on the full 773-well set "
                          "with real (non-fixture) inputs"}
    got, exp = float(pooled["rmse"]), MODELB_V2_REFERENCE_RMSE
    d = got - exp
    status = "PASS" if abs(d) <= a.repro_tol else "WARN"
    print(
        f"\n[repro-gate] ModelB-v2 pooled OOF RMSE: got={got:.5f} expected={exp:.5f} "
        f"delta={d:+.5f} tol=±{a.repro_tol} -> {status}",
        flush=True,
    )
    if status == "WARN":
        print(
            "[repro-gate] ⚠ 大きく外れている。疑うべき順: (1) sidecar の行順 / "
            "(2) anchor が full249 OOF か / (3) 249列が feature_columns.json と集合一致か / "
            "(4) target が drift か",
            flush=True,
        )
    return {"status": status, "got": got, "expected": exp, "delta": d, "tol": a.repro_tol}


# ---------------------------------------------------------------- main


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="exp262 ModelB trainer")
    p.add_argument("--features",
                   choices=["v2", "v2repro", "v3", "v3base", "v4", "ablation", "ablation_no_warpsg",
                            "v5", "v5base", "v5na",   # ★exp269
                            "v6mat", "v6arm", "v6full", "v6ctl"],   # ★exp283
                   default="v2")
    p.add_argument("--anchor-label", choices=["full249", "exp249", "exp265"], default=None,
                   help="cross 列名に使うアンカー名。既定は v2/ablation=full249, v3/v4/v5na=exp249, v5/v5base=exp265")
    p.add_argument("--xy", type=Path, default=D["xy"])
    p.add_argument("--features-json", type=Path, default=D["features"], help="249列名の json")
    p.add_argument("--full-oof", type=Path, default=D["full_oof"])
    p.add_argument("--exp249-oof", type=Path, default=D["exp249_oof"])
    p.add_argument("--exp265-oof", type=Path, default=D["exp265_oof"])   # ★exp269
    p.add_argument("--sdf-oof", type=Path, default=D["sdf_oof"])          # ★exp269
    p.add_argument("--warp-oof", type=Path, default=D["warp_oof"])
    p.add_argument("--hmm-oof", type=Path, default=D["hmm_oof"])
    p.add_argument("--sg-sidecar", type=Path, default=D["sg"])
    p.add_argument("--member-sidecar", type=Path, default=D["member"])
    p.add_argument("--warp-sg-sidecar", type=Path, default=D["warp_sg"])
    p.add_argument("--hmm-sg-sidecar", type=Path, default=D["hmm_sg"])
    p.add_argument("--sdf-sg-sidecar", type=Path, default=D["sdf_sg"])   # ★exp269 ⑦d
    # ★exp283
    p.add_argument("--m2-oof", type=Path, default=D["m2_oof"])
    p.add_argument("--m3-oof", type=Path, default=D["m3_oof"])
    p.add_argument("--m2-features", type=Path, default=D["m2_features"],
                   help="B層15列 parquet。--leave-fold-out 版を指すと fold-out A/B になる")
    p.add_argument("--m2-sg-sidecar", type=Path, default=D["m2_sg"])
    p.add_argument("--out-root", type=Path, default=D["out"])
    p.add_argument("--tag", default=None, help="出力ディレクトリ名（既定は features+timestamp）")

    p.add_argument("--drop-cols", default="", help="除外する列。カンマ区切り、glob 可。@file で1行1列")
    p.add_argument("--expect-cols", type=int, default=0, help="最終列数がこれと違えば異常終了")

    p.add_argument("--n-splits", type=int, default=5)
    # ★exp276: fold を GroupKFold 実行時生成でなく geo_kmeans map で決定論生成(全アームと同一分割に揃える)
    p.add_argument("--foldmap-geo", type=Path,
                   default=REPO / "EXP" / "exp276" / "foldmap_geo.json",   # ★exp283: exp276 の canonical を参照
                   help="{'fold_of': {well: 0..4}} の JSON。exp276 は geo_kmeans fold で全アームと揃える")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-estimators", type=int, default=4000)
    p.add_argument("--learning-rate", type=float, default=0.02)
    p.add_argument("--num-leaves", type=int, default=127)
    p.add_argument("--min-child-samples", type=int, default=80)
    p.add_argument("--subsample", type=float, default=0.8)
    p.add_argument("--colsample-bytree", type=float, default=0.6)
    p.add_argument("--reg-alpha", type=float, default=1.0)
    p.add_argument("--reg-lambda", type=float, default=10.0)
    p.add_argument("--max-bin", type=int, default=256)
    p.add_argument("--early-stopping", type=int, default=200)
    p.add_argument("--log-period", type=int, default=300)
    p.add_argument("--n-jobs", type=int, default=4, help="LGB スレッド数（1-8 にクランプ）")

    p.add_argument("--wells", type=int, default=0, help="先頭 N 井だけ使う（デバッグ）")
    p.add_argument("--smoke", action="store_true", help="少数井 + 少数木の高速モード")
    p.add_argument("--smoke-wells", type=int, default=40)
    p.add_argument("--fixture", type=Path, default=None, nargs="?", const=FIXTURE,
                   help="入力を合成フィクスチャに差し替える（既定 artifacts/_smoke_fixture）。"
                        "--smoke で本番 Xy.parquet が無い場合は自動で有効化される。"
                        "★スコアは乱数データ由来で意味を持たない（配線確認専用）")
    p.add_argument("--repro-tol", type=float, default=0.05)
    p.add_argument("--anchor-tol", type=float, default=1e-3)
    p.add_argument("--allow-anchor-mismatch", action="store_true")
    a = p.parse_args(argv)

    # ラベル(v2repro 等)を保存してから正準名へ解決する
    a.features_label = a.features
    a.features = FEATURE_ALIAS.get(a.features, a.features)
    # sg/member sidecar はアンカー依存。明示指定は尊重し、既定のときだけアンカーに合わせて差し替える。
    # ★exp269: v3/v4/v5na=exp249 土台 / v5/v5base=exp265 土台。
    if a.features in ("v3", "v4", "v5na", "v6mat", "v6arm", "v6full", "v6ctl"):
        if Path(a.sg_sidecar) == D["sg"]:
            a.sg_sidecar = D["exp249_sg"]
        if Path(a.member_sidecar) == D["member"]:
            a.member_sidecar = D["exp249_member"]
    elif a.features in ("v5", "v5base"):
        if Path(a.sg_sidecar) == D["sg"]:
            a.sg_sidecar = D["exp265_sg"]
        if Path(a.member_sidecar) == D["member"]:
            a.member_sidecar = D["exp265_member"]

    if not Path(a.foldmap_geo).exists():
        raise SystemExit(f"--foldmap-geo が無い: {a.foldmap_geo}")
    for _lbl, _p in (("m2-oof", a.m2_oof), ("m2-features", a.m2_features),
                     ("m3-oof", a.m3_oof), ("m2-sg-sidecar", a.m2_sg_sidecar)):
        if a.features in ("v6mat", "v6arm", "v6full") and not Path(_p).exists():
            need = {"v6mat": ("m2-features",), "v6arm": ("m2-oof",), "v6ctl": (),
                    "v6full": ("m2-oof", "m3-oof", "m2-features", "m2-sg-sidecar")}[a.features]
            if _lbl in need:
                raise SystemExit(f"--{_lbl} が無い: {_p} (features={a.features} に必要)")

    a.n_jobs = max(1, min(8, int(a.n_jobs)))
    if a.smoke:
        a.wells = a.wells or a.smoke_wells
        a.n_estimators = min(a.n_estimators, 200)
        a.learning_rate = max(a.learning_rate, 0.06)
        a.early_stopping = min(a.early_stopping, 50)
        a.log_period = 50

    # フィクスチャ差し替え。--smoke で本番 Xy.parquet が未生成なら自動で有効化する
    # （本番 artifacts が揃えばこの分岐は起きず、実データで走る）
    # ★2026-07-20: 合成フィクスチャへの自動フォールバックは廃止した。
    #   exp242 の本物 Xy.parquet が既定パスに実在するため、--smoke も実データで走る。
    #   --fixture を明示したときだけ合成データを使う（配線デバッグ専用）。
    a.fixture_auto = False
    if not Path(a.xy).exists() and a.fixture is None:
        raise SystemExit(f"Xy.parquet が無い: {a.xy}")
    if a.fixture is not None:
        swapped = use_fixture(a, Path(a.fixture))
        why = "本番 Xy.parquet が未生成のため自動選択" if a.fixture_auto else "明示指定"
        print(f"[fixture] {why}: {a.fixture}  ({len(swapped)} paths swapped)", flush=True)
        print("[fixture] ⚠ 合成乱数データ。RMSE 等のスコアは無意味で、"
              "確認できるのは配線・列数・fold 分割・出力のみ", flush=True)
        # フィクスチャの sidecar はアンカーから作られていないので
        # sg_base_d≈anchor の恒等ゲートは原理的に通らない。警告に降格する
        # （実データでは降格しない = ゲートは本番で有効なまま）
        if not a.allow_anchor_mismatch:
            a.allow_anchor_mismatch = True
            print("[fixture] anchor 整合ゲートは警告に降格（合成 sidecar のため原理的に不成立）", flush=True)
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    t0 = time.time()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    label = getattr(a, "features_label", a.features)
    out_dir = Path(a.out_root) / (a.tag or f"{label}_{'smoke_' if a.smoke else ''}{stamp}")

    print(f"=== exp262 train_modelb  features={label} (canonical={a.features}) "
          f"smoke={a.smoke} n_jobs={a.n_jobs} ===", flush=True)
    work, feats, meta = build_matrix(a)

    # ★--wells は build_matrix 内(Xy 読み込み時)で既に効かせてある。ここでの再絞り込みは不要。

    patterns = []
    if a.drop_cols:
        if a.drop_cols.startswith("@"):
            patterns = [l.strip() for l in Path(a.drop_cols[1:]).read_text().splitlines() if l.strip()]
        else:
            patterns = [s.strip() for s in a.drop_cols.split(",") if s.strip()]
    feats, dropped = apply_drop(feats, patterns)
    if dropped:
        print(f"[drop] {len(dropped)} cols dropped: {dropped[:20]}{' ...' if len(dropped) > 20 else ''}", flush=True)

    check_features(feats)
    print(
        f"[features] {a.features}: base={meta['n_base']} sg={meta['n_sg']} memb={meta['n_member']} "
        f"warp_sg={meta['n_warp_sg']} hmm_sg={meta['n_hmm_sg']} "
        f"cross_warp={meta['n_cross_warp']} cross_hmm={meta['n_cross_hmm']} "
        f"sdf_sg={meta['n_sdf_sg']} cross_sdf={meta['n_cross_sdf']} "
        f"m2_sg={meta.get('n_m2_sg', 0)} m2_mat={meta.get('n_m2_mat', 0)} "
        f"cross_m2={meta.get('n_cross_m2', 0)} "
        f"dropped={len(dropped)} -> TOTAL={len(feats)}",
        flush=True,
    )
    if a.expect_cols and len(feats) != a.expect_cols:
        raise SystemExit(f"column count {len(feats)} != --expect-cols {a.expect_cols}")

    holder = [work]
    del work  # 参照は holder 1本だけにする（train が中で解放できるように）
    res = train(holder, feats, a, out_dir)
    pooled = res["pooled"]
    print(
        f"\n[pooled] rmse={pooled['rmse']:.6f} level={pooled['level_resid']:.6f} "
        f"swing={pooled['swing_resid']:.6f} n_features={len(feats)}",
        flush=True,
    )
    gate = repro_gate(a, pooled)

    summary = {
        "feature_set": label,
        "feature_set_canonical": a.features,
        "hyperparams_match_yiyu": {
            "learning_rate": a.learning_rate, "n_estimators": a.n_estimators,
            "num_leaves": a.num_leaves, "min_child_samples": a.min_child_samples,
            "subsample": a.subsample, "colsample_bytree": a.colsample_bytree,
            "reg_alpha": a.reg_alpha, "reg_lambda": a.reg_lambda,
            "max_bin": a.max_bin, "early_stopping": a.early_stopping,
            "identical_to_yiyu_local_training_metadata": (
                a.learning_rate == 0.02 and a.n_estimators == 4000 and a.num_leaves == 127
                and a.min_child_samples == 80 and a.subsample == 0.8
                and a.colsample_bytree == 0.6 and a.reg_alpha == 1.0
                and a.reg_lambda == 10.0 and a.max_bin == 256 and a.early_stopping == 200
            ),
        },
        "n_features": len(feats),
        "dropped_cols": dropped,
        "meta": meta,
        "rmse": pooled["rmse"],
        "level_resid": pooled["level_resid"],
        "swing_resid": pooled["swing_resid"],
        "folds": res["folds"],
        "repro_gate": gate,
        "top_features": res["top_features"],
        "args": {k: str(v) for k, v in vars(a).items()},
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nout_dir={out_dir}  ({summary['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
