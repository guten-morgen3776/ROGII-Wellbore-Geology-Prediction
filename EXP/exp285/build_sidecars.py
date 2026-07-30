#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp262 Step1: 任意アンカーで sg_path / member_path sidecar 特徴を生成する。

設計書 EXP/exp262/README.md §4 Step1 (⑦b HMM アンカーの sg pass 追加) の中核。
現行 yiyu パイプラインは sg pass を「exp249 アンカー」と「生 WARP アンカー」の2本しか
走らせていない。本スクリプトは --anchor で任意のアンカー(exp249/warp/hmm/full249)を
選び、同一の sg/member ライブラリを通して sidecar parquet を吐く。

------------------------------------------------------------------------------
使い方
------------------------------------------------------------------------------
  # 3井スモーク(軽量特徴パス, 数分)
  python3 build_sidecars.py --anchor hmm --prefix hmm_ --wells 3 --mode sg

  # 773井フル(要 --feature-table。build_full249_features.py の出力)
  python3 build_sidecars.py --anchor hmm --prefix hmm_ --mode sgmember \
      --feature-table artifacts/full249/features.parquet --workers 4

------------------------------------------------------------------------------
特徴表(test_df 相当)の2系統  ← recon:sg_contract §1 / recon:full249_contract §5
------------------------------------------------------------------------------
sg ライブラリが test_df に要求する列は:
  ハード必須 : id, well, last_tvt          (無いと KeyError)
  ソフト     : frac, md_since, ext_50, ext_200, ext_all,
               pf_ancc_d, beam_mean_d, beam_med_d, sc_ens_d, cal_proj_d, noc_proj_d
               (無いと .get() で 0.0 に落ち、例外は出ない = 静かに壊れる)

(A) --feature-table を渡した場合 [推奨・本番]
    build_full249_features.py が吐いた 249特徴表からこの15列を抜いて使う。
    12ソフト列すべてが本物。

(B) --feature-table 省略時 [軽量パス・スモーク/配線検証用]
    input/train/*.csv から id/well/last_tvt/frac/md_since/ext_{50,200,all} だけを
    public_xgb_train19_source.build_well (L631-760) と同一定義で純 numpy 再実装する。
    numba 不要なので pyenv 3.13 で動く。
    ★ pf_ancc_d / beam_mean_d / beam_med_d / sc_ens_d / cal_proj_d / noc_proj_d は
      0.0 になる。→ sg_prop_minus_* 5列 と disagree 2列が本番と別物になる。
      sg_prop_d / sg_move_d / sg_base_d(=アンカー経路そのもの)は正しい。
    → 軽量パスの出力を ModelB 学習にそのまま使ってはならない。--allow-degraded 必須。

------------------------------------------------------------------------------
pseudo-root  ← recon:sg_contract §5
------------------------------------------------------------------------------
sg lib は data_root/test/{wid}__horizontal_well.csv (+__typewell.csv) を読む。
train の horizontal_well から [MD,X,Y,Z,GR,TVT_input] 6列だけ抜いて test 形式で書き、
typewell はコピー(symlink)する。data_root/train は formation prior のため実 input/train
への symlink。artifacts/pseudo_root/ にキャッシュし、既存井はスキップする。

★ ROGII_SURFACE_PRIOR_EXCLUDE_SELF=1 を既定で立てる。pseudo-root では自井が
  train prior に居るので、立てないと surface prior が自己リークする。
  --prior-include-self で無効化可(deploy 忠実性が要るとき)。

★注意: full249 特徴表(A)の生成は is_train=True (自井除外あり)が正しい。pseudo-root は
  sg lib の候補生成のためだけに使うもので、full249 特徴生成には使わない。
  (recon:full249_contract §3)

------------------------------------------------------------------------------
実測 (2026-07-20, pyenv 3.13.0, MacBook Pro M5)
------------------------------------------------------------------------------
  --anchor hmm    --wells 3  --mode sg        : 10.8s  anchor 4.3925 → sg_prop 5.6594
  --anchor exp249 --wells 8  --mode sgmember  : 15.2s  anchor 8.4666 → sg_prop 8.3610
  --anchor warp   --wells 32 --mode sgmember  : 47.7s  anchor 11.0460 → sg_prop 11.1307
  773井 anchor RMSE ゲート: hmm 11.0444 / warp 11.3089(exp207単一) / persistence 15.9099 いずれも一致
  memb_path_mtw0_d vs sg_prop_d の max|Δ| = 0.000000 (recon:sg_contract §7 のサニティ合格)

  ★773井フル推定: 限界コスト約 1.4 s/well (workers=6, sgmember) → 約 20-30 分/アンカー。
    sg のみなら約 15-20 分。member_paths は sg_proposal の約6倍だが候補プールを再利用
    するため追加は +25% 程度。→ sg pass を 2本→3本に増やす追加コストは 30分未満で、
    README §4 が懸念する「推論時間 +50%」はローカル CV では問題にならない。
    (Kaggle 9時間制限の評価は別途カーネル側で実測すること)

------------------------------------------------------------------------------
未検証 / 既知の制約  ★正直な申告
------------------------------------------------------------------------------
* 未検証: 773井フル実行。最大 32井までしか流していない。
* 未検証: --feature-table を実データで通していない (build_full249_features.py が未完成)。
  列抜き出し・欠損アサート・行順復元は「全15列を持つダミー parquet を行シャッフルして
  読み戻す」配線テストで確認済だが、本物の 249特徴表では未実行。
* 未検証: yiyu の keep24 sg_prop RMSE 7.4536 の再現。773井フルでしか比較できない。
  スモークの RMSE は母数が小さく参考値にならない。
* 解決済(2026-07-20): et.joblib が sklearn 1.8 でロードできなかった問題
  (`AttributeError: 'SimpleImputer' object has no attribute '_fill_dtype'`)。
  et.joblib は sklearn 1.3.2 産(圧縮を展開して sklearn_version を実測)。新 sklearn は
  fit 時に `_fill_dtype = X.dtype` を保存し transform で読むが 1.3.2 pickle には無い。
  `_install_simpleimputer_shim()` が `statistics_.dtype` から厳密に復元する
  (数値パイプラインでは fit 時 X.dtype と一致)。旧 venv を用意する必要は無い。
  実測: et.joblib mean=0.2429/std=0.3851 が LGB と併せて tab_score に入る。
* 既知: sg lib の KEEP は head(24) ハードコード。keep60 にするには
  keep60_full_scheme2_pipeline_20260718.py の patch_keep() が要る。本スクリプトは
  keep24 のみ(--keep60 は未実装)。
* 既知: arms.py の実 API は load_yiyu_pack()/load_our_arms() であり、
  load_aligned()/load()/load_arms() は存在しない(旧 API 案との食い違い)。
  load_arms() は実 API を呼び、内蔵フォールバック(recon:arms_alignment S1-S3 の
  アサート込み)と全配列が一致することを検証してから採用する。不一致なら
  既知値ゲート済みのフォールバックを優先し警告を出す。
* 既知: full249 は exp242 移植版と yiyu 版で bit 一致しない(LightGBM 実行系差,
  max|Δ|≈0.79ft, 誤差相関 0.999992, RMSE 差 7e-6)。下流のゲート/特徴は yiyu 版の上に
  組まれているため既定は yiyu (--full249-source で切替可)。両版で全 RMSE は
  小数4桁まで不変であることを実測済み。
* 既知: honest WARP の既定は exp229 idea5 S=3 ensemble。無ければ exp207 単一に落ちる
  (警告を出す)。yiyu の raw_warp は ensemble-replay で leaky なので使わない。
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# パス設定 (ここだけ直せば済むように集約)
# ---------------------------------------------------------------------------
REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
EXP = REPO / "EXP" / "exp276"          # ★exp276: exp269 から fork。sidecar/anchor は exp276 配下に書く
ART = EXP / "artifacts"
# ★exp285: 出力先だけ exp285 側へ振る(exp276 の資産は読むだけで汚さない。exp283 と同じ流儀)
ART = REPO / "EXP/exp285/artifacts"

INPUT_TRAIN = REPO / "input" / "train"
ASSET_ROOT = (
    REPO
    / "yiyu_/rogii_memberpath_modelb_v2_assets_pack_20260718/assets"
    / "rogii-online-common-memberpath-assets-v001"
)
REPRO_PACK = REPO / "yiyu_" / "rogii_exp1_exp2_full_local_repro_B_20260718"
TARGETS_PARQUET = REPRO_PACK / "data" / "targets.parquet"
WELL_CACHES = REPRO_PACK / "data" / "well_caches.pkl"

P_HMM = REPO / "EXP/exp223/cv773_hmm.npz"          # 絶対TVT: keys wid,n,true,hmm,pf(fold非依存=不変)
# ★exp276: full249/WARP を geo_kmeans fold の OOF に差替(exp270/exp271)。HMM/SDF は fold非依存/geo native で不変。
P_WARP_SINGLE = REPO / "EXP/exp271/oof_raw_geo.npz"  # ★exp276 geo: 絶対TVT keys wid,n,pred,true(fold付)
P_WARP_ENS = REPO / "EXP/exp229/idea5/results-5/oof_multiseed.npz"  # 絶対TVT: ensemble(未使用)
P_FULL249 = REPO / "EXP/exp270/artifacts/main/oof_geo.npz"          # ★exp276 geo: drift keys well,target,oof,fold(id無し)
P_OOF_CAND = REPRO_PACK / "data" / "oof_candidates.npz"            # yiyu 側 9アーム
# ★exp269: CNN-SDF アーム(exp264 canonical 行順・drift 空間)。keys: exp264_argmin/exp264_viterbi/_true_abs
# ★exp285 PATCH: SDF 源を env で差せるようにする(既定は exp276 と完全に同一 = 再現ゲートが通る)。
#   ROGII_SDF_NPZ … npz パス / ROGII_SDF_KEY … drift 配列のキー
#   どちらも未設定なら exp264 argmin。npz には行順ゲート用の _true_abs が必要。
P_SDF = Path(os.environ.get("ROGII_SDF_NPZ", REPO / "EXP/exp264/arm264_canonical.npz"))
SDF_KEY = os.environ.get("ROGII_SDF_KEY", "exp264_argmin")
# ★exp285: argmin_sg(savgol 101,3)/ vit_best(penalty .05, seg_w 0)/ fused(0.5-0.5) は
#   いずれも **773井 OOF の上で選ばれた復号ハイパラ**。処置側だけに選択バイアスが乗るので禁止。
#   argmin は |sdf| の argmin 以外の自由度を持たない。
_HP_FREE = {"exp264_argmin", "sdf_e264", "sdf_v351", "sdf_avg", "sdf_half"}
assert SDF_KEY in _HP_FREE, (
    f"ROGII_SDF_KEY={SDF_KEY!r} は復号ハイパラが 773 で調整されたセル。許可={sorted(_HP_FREE)}")

# full249 は exp242 移植版と yiyu 版で bit 一致しない(LightGBM 実行系差, max|Δ|≈0.79ft,
# 誤差相関 0.999992, RMSE 差 7e-6)。下流のゲート/特徴は yiyu 版の上に組まれているため既定は yiyu。
# ★exp276 geo: full249 アームは exp270(exp242-lineage を geo_kmeans fold で再学習)を使う。
#   yiyu full249 は well-fold しか無く geo に載せ替えられない(warp/sdf は geo なので anchor が
#   fold-mismatch になり confound を再導入してしまう)。"exp242" スロット = P_FULL249 = exp270 geo。
FULL249_SOURCE_DEFAULT = "exp242"

PSEUDO_ROOT = EXP / "artifacts" / "pseudo_root"   # ★exp285: exp276 の既存 pseudo_root(307MB)を再利用
SIDECAR_DIR = ART / "sidecars"
ANCHOR_DIR = ART / "anchors"

# ★exp242 が 2026-07-16 に 9184s かけて生成した本物の 249特徴表 (3.06GB, 252列)。
#   sg lib が要求する 15列 (HARD_COLS + SOFT_COLS) はすべて実在することを確認済。
#   行順は targets.parquet と完全一致 (well 列 bit 一致 / target max|Δ|=0.0 を実測)。
XY_PARQUET = REPO / "EXP/exp242/artifacts/full/Xy.parquet"

# sg lib がソフト参照する列 (recon:sg_contract §1-B)
SOFT_COLS = [
    "frac", "md_since",
    "ext_50", "ext_200", "ext_all",
    "pf_ancc_d", "beam_mean_d", "beam_med_d", "sc_ens_d", "cal_proj_d", "noc_proj_d",
]
HARD_COLS = ["id", "well", "last_tvt"]
# 軽量パスで本物を再現できる列 (それ以外は 0 埋め = degraded)
LIGHT_OK = {"frac", "md_since", "ext_50", "ext_200", "ext_all"}

EXP249_W = (0.60, 0.20, 0.20)  # full249 / WARP / HMM  ★ユーザ指示によりスコープ外・固定
# ★exp269: exp265 4-arm blend の重み (full249 / WARP e207 raw / HMM e224 / SDF exp264 argmin)。
#   773 honest CV 最適 0.387/0.063/0.130/0.420 を 0.05 刻みに丸めた値(exp265 weights.json cv_round)。
#   full773 再計算で RMSE 6.794628(exp265 headline 6.794670 と Δ4e-5)。★重み和 assert を resolve_anchor に置く。
EXP265_W = (0.40, 0.05, 0.15, 0.40)

N_ROWS_EXPECTED = 3_783_989
N_WELLS_EXPECTED = 773


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ===========================================================================
# 1. アーム整列 (arms.py があればそれを使い、無ければ内蔵フォールバック)
# ===========================================================================
def _load_arms_fallback(full249_source: str = FULL249_SOURCE_DEFAULT) -> dict:
    """recon:arms_alignment S1-S3 の最小実装。arms.py が使えないときの経路。"""
    tgt = pd.read_parquet(TARGETS_PARQUET)
    order_full = tgt["well"].astype(str).to_numpy()
    target = tgt["target"].to_numpy(np.float64)

    hmm_z = np.load(P_HMM, allow_pickle=True)
    wid = hmm_z["wid"].astype(str)
    n = hmm_z["n"].astype(np.int64)

    # --- S2 アサーション ---
    assert len(wid) == N_WELLS_EXPECTED, f"wid len={len(wid)}"
    assert int(n.sum()) == N_ROWS_EXPECTED, f"sum(n)={n.sum()}"
    # targets の well 出現順 == wid
    starts = np.concatenate([[0], np.cumsum(n)])
    assert np.array_equal(order_full[starts[:-1]], wid), "targets の well 順が wid と不一致"
    for i in range(len(wid)):
        assert order_full[starts[i]] == wid[i]

    warp_z = np.load(P_WARP_SINGLE, allow_pickle=True)
    assert np.array_equal(warp_z["wid"].astype(str), wid), "exp207 wid 不一致"
    assert np.array_equal(warp_z["n"].astype(np.int64), n), "exp207 n 不一致"

    caches = pickle.loads(WELL_CACHES.read_bytes())
    assert len(caches) == N_WELLS_EXPECTED
    for i, wc in enumerate(caches):
        assert str(wc["well"]) == wid[i], f"well_caches 順不一致 @{i}"
    last_tvt = np.repeat(np.array([float(c["last_tvt"]) for c in caches]), n)

    f249_z = np.load(P_FULL249, allow_pickle=True)
    f249_well = f249_z["well"].astype(str)
    assert np.array_equal(f249_well[starts[:-1]], wid), "exp242 well 出現順不一致"
    assert float(np.max(np.abs(target - f249_z["target"].astype(np.float64)))) == 0.0, \
        "exp242 target が targets.parquet と bit 一致しない"

    arms: dict[str, np.ndarray] = {}
    arms["full249_exp242"] = f249_z["oof"].astype(np.float64)
    if P_OOF_CAND.exists():
        yz = np.load(P_OOF_CAND, allow_pickle=True)
        if "full249" in yz.files:
            arms["full249_yiyu"] = yz["full249"].astype(np.float64)
    if full249_source not in ("yiyu", "exp242"):
        raise ValueError(f"unknown full249_source: {full249_source!r}")
    key = f"full249_{full249_source}"
    if key not in arms:
        alt = "exp242" if full249_source == "yiyu" else "yiyu"
        log(f"⚠ full249 source '{full249_source}' が無い → '{alt}' を使う")
        key = f"full249_{alt}"
    arms["full249"] = arms[key]
    log(f"full249 source = {key}")
    arms["hmm"] = hmm_z["hmm"].astype(np.float64) - last_tvt
    arms["warp_single"] = warp_z["pred"].astype(np.float64) - last_tvt
    # ★honest WARP は exp207 単一seed で固定 (2026-07-21 ユーザ指示「exp229 は使うな」)。
    # 理由: exp229 multi-seed ens は単体は良いが blend で脱相関を殺して負ける
    # (exp249 e207=7.4831 vs e229=7.5343)。deploy の warp_raw_bundle.pt も e207 単一。
    arms["warp"] = arms["warp_single"]
    if P_WARP_ENS.exists():
        # 参照専用に別キーで載せる(honest warp としては使わない)
        ez = np.load(P_WARP_ENS, allow_pickle=True)
        key = "ensemble" if "ensemble" in ez.files else ez.files[0]
        arms["warp_e229_ens"] = ez[key].astype(np.float64) - last_tvt

    # ★exp269: CNN-SDF アーム(exp264, geo-fold, best-epoch OOF, drift 空間)。
    #   npz は wid/n を持たないので、行順は _true_abs == target+last_tvt の bit 一致で担保する
    #   (RMSE 一致だけでは行順崩れを検出できない。README §2.1)。
    if P_SDF.exists():
        sz = np.load(P_SDF, allow_pickle=True)
        sdf = sz[SDF_KEY].astype(np.float64)                       # ★exp285: キーを env で差替
        assert sdf.shape == target.shape, f"sdf rows={sdf.shape} != target {target.shape}"
        d = float(np.max(np.abs(sz["_true_abs"].astype(np.float64) - (target + last_tvt))))
        assert d < 1e-3, f"sdf npz の行順が canonical と不一致 (max|Δ|={d:.3e})"
        arms["sdf"] = sdf
        if "exp264_viterbi" in sz.files:
            arms["sdf_viterbi"] = sz["exp264_viterbi"].astype(np.float64)
        log(f"sdf({P_SDF.name}:{SDF_KEY}) 装着: rows={len(sdf)} _true_abs 整合 max|Δ|={d:.2e}")

    return dict(order=wid, n=n, starts=starts[:-1], last_tvt=last_tvt,
                target=target, arms=arms, wells_all=order_full)


def _load_arms_via_module(arms_mod, warp_source: str = "exp207") -> dict:
    """arms.py の実 API (load_yiyu_pack + load_our_arms) を本モジュールの dict 形に変換。

    ★arms.py には load_aligned/load/load_arms は存在しない(2026-07-20 実測)。
    実 API は load_yiyu_pack() -> YiyuPack / load_our_arms(pack, warp_source) -> {name: Arm}。
    """
    pack = arms_mod.load_yiyu_pack(with_traj_gr=False)
    ours = arms_mod.load_our_arms(pack, warp_source=warp_source)

    flat: dict[str, np.ndarray] = {}
    # yiyu 側候補(full249 等)も同じ名前空間に載せる。我々のアームを後勝ちにする。
    for k, v in pack.oof.items():
        flat[k] = np.asarray(v, dtype=np.float64)
    for k, v in ours.items():
        flat[k] = np.asarray(v.drift, dtype=np.float64)
    # resolve_anchor が期待するキー名に正規化
    if "warp" not in flat:
        for cand in (f"warp_{warp_source[3:]}", "warp_e207"):  # ★exp229 は自動フォールバック対象から除外
            if cand in flat:
                flat["warp"] = flat[cand]
                break

    # ★exp269: SDF アームを module 経路にも注入(fallback と同一 npz なので等価ゲートで max|Δ|=0)。
    #   これを片方だけにすると、fallback に落ちた瞬間 resolve_anchor が KeyError になる(README §2.2)。
    if "sdf" not in flat and P_SDF.exists():
        sz = np.load(P_SDF, allow_pickle=True)
        y = np.asarray(pack.y, dtype=np.float64)
        lt = np.asarray(pack.last_tvt, dtype=np.float64)
        sdf = sz[SDF_KEY].astype(np.float64)                       # ★exp285: キーを env で差替
        assert sdf.shape == y.shape, f"sdf rows={sdf.shape} != target {y.shape}"
        d = float(np.max(np.abs(sz["_true_abs"].astype(np.float64) - (y + lt))))
        assert d < 1e-3, f"sdf npz の行順が canonical と不一致 (max|Δ|={d:.3e})"
        flat["sdf"] = sdf
        if "exp264_viterbi" in sz.files:
            flat["sdf_viterbi"] = sz["exp264_viterbi"].astype(np.float64)

    return dict(order=np.asarray(pack.order).astype(str),
                n=np.asarray(pack.n).astype(np.int64),
                starts=np.asarray(pack.starts).astype(np.int64),
                last_tvt=np.asarray(pack.last_tvt, dtype=np.float64),
                target=np.asarray(pack.y, dtype=np.float64),
                arms=flat,
                wells_all=np.asarray(pack.wells).astype(str))


def load_arms(prefer_module: bool = True,
              full249_source: str = FULL249_SOURCE_DEFAULT) -> dict:
    """アームを読む。arms.py が使えればそれを使い、内蔵フォールバックと等価性を検証する。

    等価性ゲート: 両者が同じ配列を返すことを確認してから arms.py 側を採用する。
    不一致なら内蔵フォールバック(既知値ゲート済み)を優先し、警告を出す。
    """
    fb = _load_arms_fallback(full249_source=full249_source)
    if not prefer_module:
        return fb

    sys.path.insert(0, str(EXP))
    try:
        import arms as arms_mod  # noqa
    except Exception as e:
        log(f"arms.py を import できないので内蔵フォールバックを使う: {type(e).__name__}: {e}")
        return fb
    try:
        mod = _load_arms_via_module(arms_mod)
    except Exception as e:
        log(f"arms.py の実 API 呼び出しに失敗したので内蔵フォールバックを使う: "
            f"{type(e).__name__}: {e}")
        return fb

    # --- 等価性ゲート: フォールバックと一致しなければ採用しない ---
    diffs = []
    for k in ("full249", "hmm", "warp", "sdf"):   # ★exp269: sdf も突合(両経路同一 npz→max|Δ|=0 のはず)
        if k in fb["arms"] and k in mod["arms"]:
            d = float(np.max(np.abs(fb["arms"][k] - mod["arms"][k])))
            diffs.append((k, d))
    tgt_d = float(np.max(np.abs(fb["target"] - mod["target"])))
    lt_d = float(np.max(np.abs(fb["last_tvt"] - mod["last_tvt"])))
    worst = max([d for _, d in diffs] + [tgt_d, lt_d])
    detail = " ".join(f"{k}={d:.2e}" for k, d in diffs)
    if worst > 1e-6:
        log(f"⚠ arms.py と内蔵フォールバックが不一致 (max|Δ|={worst:.3e}: {detail} "
            f"target={tgt_d:.2e} last_tvt={lt_d:.2e})。既知値ゲート済みの"
            f"内蔵フォールバックを優先する")
        return fb
    log(f"arms.py 実 API を使用 (内蔵フォールバックと一致: max|Δ|={worst:.2e})")
    return mod


def _install_simpleimputer_shim(sg_mod) -> None:
    """sklearn 1.3.2 で pickle された et.joblib を新 sklearn で使えるようにする。

    et.joblib は sklearn 1.3.2 産(圧縮展開して sklearn_version='1.3.2' を実測)。
    sklearn>=1.6 の SimpleImputer は fit 時に `_fill_dtype = X.dtype` を保存し
    transform でそれを読むが、1.3.2 の pickle には無いので AttributeError で落ち、
    ライブラリは ET を skip して LGB 単独スコアになる(= yiyu 本番と別物)。

    `_fill_dtype` は fit 時の X.dtype でしかなく、数値パイプラインでは
    `statistics_.dtype` と一致する(統計量は X から算出されるため)。よって
    statistics_.dtype を埋めれば厳密に復元できる。用途は
    (a) can_cast チェック (b) statistics.astype(_fill_dtype) の2つだけで、
    どちらも statistics_.dtype と同値なら no-op になる。

    ライブラリ本体は改変せず、既存の互換フック
    `_patch_sklearn_tree_pickle_compat` をラップして差し込む。
    """
    try:
        from sklearn.impute import SimpleImputer
    except Exception as e:  # sklearn 無し等
        log(f"⚠ SimpleImputer shim を入れられない: {type(e).__name__}: {e}")
        return

    orig = getattr(sg_mod, "_patch_sklearn_tree_pickle_compat", None)
    if orig is None:
        log("⚠ sg lib に _patch_sklearn_tree_pickle_compat が無い → shim 未適用")
        return

    def _fix(obj) -> int:
        """obj 配下の SimpleImputer に _fill_dtype を補う。補った数を返す。"""
        n = 0
        seen: set[int] = set()
        stack = [obj]
        while stack:
            o = stack.pop()
            if id(o) in seen:
                continue
            seen.add(id(o))
            if isinstance(o, SimpleImputer) and not hasattr(o, "_fill_dtype"):
                stats = getattr(o, "statistics_", None)
                if stats is not None and hasattr(stats, "dtype"):
                    o._fill_dtype = stats.dtype
                    n += 1
            for attr in ("steps", "transformers_", "estimators_", "named_steps"):
                v = getattr(o, attr, None)
                if isinstance(v, dict):
                    stack.extend(v.values())
                elif isinstance(v, (list, tuple)):
                    for it in v:
                        stack.extend(it if isinstance(it, (list, tuple)) else [it])
        return n

    def patched(model, *a, **kw):
        res = orig(model, *a, **kw)
        try:
            n = _fix(model)
            if n:
                log(f"[shim] SimpleImputer._fill_dtype を {n} 個補完 (sklearn1.3.2 pickle 互換)")
        except Exception as e:
            log(f"⚠ SimpleImputer shim 失敗(無視して続行): {type(e).__name__}: {e}")
        return res

    sg_mod._patch_sklearn_tree_pickle_compat = patched
    log("[shim] SimpleImputer 互換 shim を装着")


def resolve_anchor(name: str, A: dict) -> np.ndarray:
    a = A["arms"]

    def need(k):
        if k not in a:
            raise KeyError(f"アーム '{k}' が無い。利用可能: {sorted(a)}")
        return a[k]

    if name == "full249":
        v = need("full249")
    elif name == "upf_level":
        v = need("upf_level")
    elif name == "hmm":
        v = need("hmm")
    elif name == "warp":
        v = need("warp")
    elif name == "exp249":
        wf, ww, wh = EXP249_W
        assert abs(wf + ww + wh - 1.0) < 1e-12, "exp249 の重み和が 1 でない"
        v = wf * need("full249") + ww * need("warp") + wh * need("hmm")
    elif name == "sdf":                       # ★exp269: 生 SDF アンカー(⑦d の sg pass 用)
        v = need("sdf")
    elif name == "exp265":                    # ★exp269: 4-arm blend アンカー(v5base/v5 の土台)
        wf, ww, wh, ws = EXP265_W
        assert abs(wf + ww + wh + ws - 1.0) < 1e-12, "exp265 の重み和が 1 でない"
        v = (wf * need("full249") + ww * need("warp")
             + wh * need("hmm") + ws * need("sdf"))
    else:
        raise ValueError(f"unknown anchor: {name}")
    return np.asarray(v, dtype=np.float64)


def rmse(x: np.ndarray, y: np.ndarray) -> float:
    d = np.asarray(x, np.float64) - np.asarray(y, np.float64)
    return float(np.sqrt(np.mean(d * d)))


# ===========================================================================
# 2. pseudo-root  (recon:sg_contract §5)
# ===========================================================================
TEST_COLS = ["MD", "X", "Y", "Z", "GR", "TVT_input"]


def ensure_pseudo_root(wells: list[str], root: Path = PSEUDO_ROOT, force: bool = False) -> Path:
    test_dir = root / "test"
    test_dir.mkdir(parents=True, exist_ok=True)

    train_link = root / "train"
    if train_link.is_symlink() or train_link.exists():
        if force and train_link.is_symlink():
            train_link.unlink()
    if not (train_link.is_symlink() or train_link.exists()):
        train_link.symlink_to(INPUT_TRAIN)
    log(f"pseudo-root train -> {os.readlink(train_link) if train_link.is_symlink() else train_link}")

    made = 0
    for wid in wells:
        hw_out = test_dir / f"{wid}__horizontal_well.csv"
        tw_out = test_dir / f"{wid}__typewell.csv"
        if hw_out.exists() and tw_out.exists() and not force:
            continue
        src_hw = INPUT_TRAIN / f"{wid}__horizontal_well.csv"
        src_tw = INPUT_TRAIN / f"{wid}__typewell.csv"
        if not src_hw.exists() or not src_tw.exists():
            raise FileNotFoundError(f"train に {wid} が無い: {src_hw}")
        hw = pd.read_csv(src_hw)
        missing = [c for c in TEST_COLS if c not in hw.columns]
        if missing:
            raise RuntimeError(f"{wid}: test 形式に必要な列が無い {missing}")
        hw[TEST_COLS].to_csv(hw_out, index=False)
        shutil.copyfile(src_tw, tw_out)
        made += 1
    log(f"pseudo-root: test 井 {len(wells)} 本 (新規書き出し {made})  at {root}")
    return root


# ===========================================================================
# 3. 特徴表(test_df 相当)の組み立て
# ===========================================================================
def _robust_slope(x, y) -> float:
    """public_xgb_train19_source.robust_slope (L426) と同一定義。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2 or np.std(x[m]) < 1e-6:
        return 0.0
    return float(np.polyfit(x[m], y[m], 1)[0])


def build_frame_light(wells: list[str]) -> pd.DataFrame:
    """input/train から sg lib 必須列だけを再構成する軽量パス。

    build_well (public_xgb_train19_source.py L631-760) の該当部分と同一定義。
    pf_ancc_d 等の重い列は 0.0 になる (degraded)。
    """
    rows = []
    for wid in wells:
        hw = pd.read_csv(INPUT_TRAIN / f"{wid}__horizontal_well.csv")
        kn = hw[hw["TVT_input"].notna()]
        ev = hw[hw["TVT_input"].isna()]
        if len(ev) == 0 or len(kn) < 10:
            raise RuntimeError(f"{wid}: eval行={len(ev)} known行={len(kn)} で build_well の足切りに掛かる")
        lk = kn.iloc[-1]
        last_tvt = float(lk["TVT_input"])
        kmd = kn["MD"].to_numpy(float)
        ktvt = kn["TVT_input"].to_numpy(float)
        slp_all = _robust_slope(kmd, ktvt)
        slp_200 = _robust_slope(kmd[-200:], ktvt[-200:])
        slp_50 = _robust_slope(kmd[-50:], ktvt[-50:])

        md_since = (ev["MD"].to_numpy(float) - float(lk["MD"])).astype(np.float32)
        nh = len(ev)
        frac = (np.arange(nh) / max(nh - 1, 1)).astype(np.float32)
        d = {
            "well": wid,
            # ★ id は horizontal_well.csv の 0始まり行 index (build_well と同一)
            "id": [f"{wid}_{i}" for i in ev.index],
            "last_tvt": np.float32(last_tvt),
            "md_since": md_since,
            "frac": frac,
            "ext_all": (slp_all * md_since).astype(np.float32),
            "ext_200": (slp_200 * md_since).astype(np.float32),
            "ext_50": (slp_50 * md_since).astype(np.float32),
        }
        rows.append(pd.DataFrame(d))
    out = pd.concat(rows, ignore_index=True)
    for c in SOFT_COLS:
        if c not in out.columns:
            out[c] = np.float32(0.0)
    return out


def build_frame_from_table(path: Path, wells: list[str]) -> pd.DataFrame:
    """Xy.parquet から sg lib が要る 15列だけを抜く。

    ★メモリ厳守 (RAM 16GB): 252列 × 3.78M行を全部読むと 5GB 近い。必ず columns= で
      15列だけに絞り、部分集合実行時は pyarrow の filter で行も読む前に落とす。
    """
    import pyarrow.dataset as ds

    log(f"特徴表を読む: {path}")
    cols = HARD_COLS + SOFT_COLS
    dset = ds.dataset(str(path), format="parquet")
    have = set(dset.schema.names)
    missing = [c for c in cols if c not in have]
    if missing:
        raise RuntimeError(f"特徴表に列が無い: {missing}")

    filt = None
    if len(wells) < N_WELLS_EXPECTED:
        filt = ds.field("well").isin(list(wells))
    tbl = dset.to_table(columns=cols, filter=filt)
    df = tbl.to_pandas()
    del tbl
    df["well"] = df["well"].astype(str)
    if filt is None:
        df = df.loc[df["well"].isin(set(wells))]
    df = df.reset_index(drop=True)
    log(f"読み込み {df.shape}  mem={df.memory_usage(deep=True).sum() / 1e9:.2f} GB")
    zero_cols = [c for c in SOFT_COLS if float(np.abs(df[c].to_numpy(np.float64)).max()) == 0.0]
    if zero_cols:
        log(f"⚠ 特徴表で全ゼロのソフト列: {zero_cols}")
    return df


def align_frame(frame: pd.DataFrame, wells: list[str], n_sub: np.ndarray) -> pd.DataFrame:
    """well が正準順の連続ブロックになるよう並べ替える。

    ★ sg lib の _well_slices はランレングス走査なので、well が飛び飛びだと
      後半ブロックが黙って捨てられる (recon:sg_contract §1-A)。ここが唯一の防御線。
    """
    order = {w: i for i, w in enumerate(wells)}
    frame = frame.copy()
    frame["_wo"] = frame["well"].map(order)
    if frame["_wo"].isna().any():
        bad = frame.loc[frame["_wo"].isna(), "well"].unique()[:5]
        raise RuntimeError(f"特徴表に想定外の well: {bad}")
    frame["_ri"] = frame["id"].astype(str).str.rsplit("_", n=1).str[-1].astype(int)
    frame = frame.sort_values(["_wo", "_ri"], kind="mergesort").drop(columns=["_wo", "_ri"])
    frame = frame.reset_index(drop=True)

    got = frame.groupby("well", sort=False).size()
    got = got.reindex(wells).to_numpy()
    if not np.array_equal(got, n_sub):
        bad = [(w, int(g), int(e)) for w, g, e in zip(wells, got, n_sub) if g != e][:5]
        raise RuntimeError(f"行数が正準 n と不一致 (well, got, expected): {bad}")
    # 連続ブロック性の最終確認
    w = frame["well"].to_numpy(str)
    changes = int((w[1:] != w[:-1]).sum()) + 1
    assert changes == len(wells), f"well が連続ブロックでない (blocks={changes} != {len(wells)})"
    return frame


# ===========================================================================
# 4. main
# ===========================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="exp262: 任意アンカーの sg/member sidecar 生成")
    ap.add_argument("--anchor", required=True,
                    choices=["exp249", "warp", "hmm", "full249", "upf_level", "sdf", "exp265"])
    ap.add_argument("--full249-source", default=FULL249_SOURCE_DEFAULT,
                    choices=["yiyu", "exp242"],
                    help="full249 の出所。既定 yiyu(下流のゲート/特徴が組まれている側)")
    ap.add_argument("--mode", default="sg", choices=["sg", "sgmember"])
    ap.add_argument("--prefix", default="", help="出力列のプレフィックス (例: warp_ / hmm_)")
    ap.add_argument("--feature-table", default=str(XY_PARQUET),
                    help=f"249特徴表 parquet。既定は exp242 の本物 ({XY_PARQUET})")
    ap.add_argument("--light", action="store_true",
                    help="特徴表を使わず input/train から軽量再構成する(degraded、配線検証専用)")
    ap.add_argument("--dump-anchor", action="store_true",
                    help="解決したアンカーの 773井フルベクトルを artifacts/anchors/ に .npy で保存する")
    ap.add_argument("--wells", type=int, default=0, help="先頭N井だけ処理するスモークモード (0=全773)")
    ap.add_argument("--workers", type=int, default=4, help="候補生成の並列数 (最大8)")
    ap.add_argument("--out", default=None, help="出力 parquet パス (既定: artifacts/sidecars/...)")
    ap.add_argument("--anchor-out-tag", default="",
                    help="★exp285: anchors/{tag}_oof.npy と sidecars/{tag}_{mode}_meta.json の "
                         "basename (既定は --anchor)。1源=1ファイルにするため")
    ap.add_argument("--allow-degraded", action="store_true",
                    help="軽量パス(pf/beam/sc/proj が 0)でも 773井フルを走らせる")
    ap.add_argument("--prior-include-self", action="store_true",
                    help="surface prior から自井を除外しない (既定は除外=リーク防止)")
    ap.add_argument("--force-pseudo-root", action="store_true")
    # --- ramped move のノブ (Phase2) ---
    # sg_path_online_lib.generate_sg_proposal は alpha=0.64 / clip=12.0 をリテラルで
    # 呼んでいる (sg_path_online_lib.py:604)。exp262 diag(perwell_compare) で
    # 我々の候補に対する最適 move スケールは 0.285 と実測されており、0.64 は約2.2倍の
    # 過大適用。ここで apply_ramped_move を monkeypatch して掃引可能にする。
    ap.add_argument("--sg-alpha", type=float, default=None,
                    help="apply_ramped_move の alpha を上書き (既定 None = ライブラリ既定 0.64)")
    ap.add_argument("--sg-clip", type=float, default=None,
                    help="apply_ramped_move の clip を上書き (既定 None = ライブラリ既定 12.0)")
    args = ap.parse_args()

    if not 1 <= args.workers <= 8:
        ap.error("--workers は 1..8 (CLAUDE.md のマシン方針)")
    if args.light:
        args.feature_table = None
    elif not Path(args.feature_table).exists():
        ap.error(f"--feature-table が無い: {args.feature_table}  (軽量パスなら --light)")

    t_start = time.time()
    ART.mkdir(parents=True, exist_ok=True)
    SIDECAR_DIR.mkdir(parents=True, exist_ok=True)

    # --- 環境変数 (sg lib を import する前に立てる) ---
    os.environ["ROGII_SGPATH_CAND_WORKERS"] = str(args.workers)
    # ★exp276: setdefault だと親シェルの export に負けて 0 混入で自己リーク(0.843ft)。flag駆動の無条件代入に固定。
    os.environ["ROGII_SURFACE_PRIOR_EXCLUDE_SELF"] = "0" if args.prior_include_self else "1"
    log(f"ROGII_SGPATH_CAND_WORKERS={os.environ['ROGII_SGPATH_CAND_WORKERS']} "
        f"ROGII_SURFACE_PRIOR_EXCLUDE_SELF={os.environ['ROGII_SURFACE_PRIOR_EXCLUDE_SELF']}")

    # --- アーム整列 ---
    A = load_arms(full249_source=args.full249_source)
    order, n, target = A["order"], A["n"], A["target"]
    anchor_full = resolve_anchor(args.anchor, A)
    assert anchor_full.shape == target.shape, \
        f"anchor shape {anchor_full.shape} != target {target.shape}"

    # 再現ゲート: persistence(drift=0) は 15.9099 (exp001)
    per = rmse(np.zeros_like(target), target)
    log(f"[gate] persistence RMSE = {per:.4f} (期待 15.9099)")
    assert abs(per - 15.9099) < 1e-3, f"集計ハーネスが壊れている: persistence={per}"
    log(f"[gate] anchor '{args.anchor}' 773井 RMSE = {rmse(anchor_full, target):.4f}")

    if args.dump_anchor:
        ANCHOR_DIR.mkdir(parents=True, exist_ok=True)
        # train_modelb.py は artifacts/anchors/{name}_oof.npy を読む。
        # ★行順は Xy.parquet と一致（targets.parquet と bit 一致を実測済）。
        ap_path = ANCHOR_DIR / f"{(args.anchor_out_tag or args.anchor)}_oof.npy"
        np.save(ap_path, anchor_full.astype(np.float32))
        log(f"[dump-anchor] {ap_path}  n={len(anchor_full)} rmse={rmse(anchor_full, target):.4f}")

    # --- 井の部分集合 ---
    nw = len(order) if args.wells <= 0 else min(args.wells, len(order))
    wells = [str(w) for w in order[:nw]]
    n_sub = n[:nw]
    row_end = int(np.sum(n_sub))
    anchor = anchor_full[:row_end]
    y = target[:row_end]
    log(f"対象: {nw} 井 / {row_end} 行  (anchor={args.anchor}, mode={args.mode}, prefix='{args.prefix}')")

    if nw == len(order) and args.feature_table is None and not args.allow_degraded:
        ap.error("773井フルを軽量パス(degraded)で回そうとしている。"
                 "--feature-table を渡すか、承知の上なら --allow-degraded を付けること")

    # --- 特徴表 ---
    if args.feature_table:
        frame = build_frame_from_table(Path(args.feature_table), wells)
        degraded = False
    else:
        log("軽量パスで特徴表を組む (pf_ancc_d/beam_*/sc_ens_d/*_proj_d は 0 = degraded)")
        frame = build_frame_light(wells)
        degraded = True
    frame = align_frame(frame, wells, n_sub)
    log(f"特徴表 shape={frame.shape}")

    # --- アンカー列を注入 ---
    BASE_COL = "exp262_anchor_d"
    frame[BASE_COL] = anchor.astype(np.float32)
    # ★ recon:sg_contract §1-C: base_source のタイポは例外にならず静かに zeros になる。
    #    ライブラリ呼び出し前の自前 assert が唯一の防御線。
    assert BASE_COL in frame.columns, "base_source 列が frame に無い"
    log(f"[gate] anchor 部分集合 RMSE = {rmse(anchor, y):.4f}")

    # --- pseudo-root ---
    ensure_pseudo_root(wells, force=args.force_pseudo_root)

    # --- sg lib ---
    sys.path.insert(0, str(ASSET_ROOT))
    import sg_path_online_lib as sg  # noqa: E402

    _install_simpleimputer_shim(sg)

    # --- ramped move の alpha/clip 上書き ---
    if args.sg_alpha is not None or args.sg_clip is not None:
        _orig_ramp = sg.apply_ramped_move

        def _patched_ramp(base, cand, *, alpha, clip, _o=_orig_ramp,
                          _a=args.sg_alpha, _c=args.sg_clip):
            return _o(base, cand,
                      alpha=(alpha if _a is None else float(_a)),
                      clip=(clip if _c is None else float(_c)))

        sg.apply_ramped_move = _patched_ramp
        log(f"[patch] apply_ramped_move alpha={args.sg_alpha} clip={args.sg_clip} "
            f"(None=ライブラリ既定 0.64/12.0)")

    t0 = time.time()
    if args.mode == "sg":
        sg_side = sg.build_sg_path_features(
            frame, PSEUDO_ROOT, ASSET_ROOT, base_source=BASE_COL)
        member_side = None
    else:
        import member_path_online_lib as mp  # noqa: E402
        sg_side, member_side = mp.build_sg_and_member_path_features(
            frame, PSEUDO_ROOT, ASSET_ROOT, base_source=BASE_COL)
    elapsed = time.time() - t0
    log(f"sg pass 完了: {elapsed:.1f}s  ({elapsed / max(nw, 1):.2f} s/well)")

    # --- 検証と RMSE ---
    assert len(sg_side) == len(frame), f"sg_side 行数 {len(sg_side)} != frame {len(frame)}"
    base_back = sg_side["sg_base_d"].to_numpy(np.float64)
    md = float(np.max(np.abs(base_back - anchor)))
    log(f"[gate] sg_base_d vs anchor max|Δ| = {md:.6f} (float32 丸めのみのはず)")
    assert md < 1e-2, "sg_base_d がアンカーと一致しない = base_source が効いていない"

    prop = sg_side["sg_prop_d"].to_numpy(np.float64)
    r_anchor, r_prop = rmse(anchor, y), rmse(prop, y)
    print("=" * 72)
    print(f"  anchor           = {args.anchor}")
    print(f"  wells / rows     = {nw} / {row_end}")
    print(f"  anchor  RMSE     = {r_anchor:.4f}")
    print(f"  sg_prop RMSE     = {r_prop:.4f}   (Δ vs anchor = {r_prop - r_anchor:+.4f})")
    print(f"  参考: yiyu keep24 full249アンカー sg_prop = 7.4536 / keep60 = 6.791 (773井)")
    if nw < N_WELLS_EXPECTED:
        print(f"  ⚠ {nw}井のスモーク値。母数が小さく 7.4536 とは比較不能")
    if degraded:
        print(f"  ⚠ DEGRADED: pf_ancc_d/beam_*/sc_ens_d/*_proj_d = 0 のため")
        print(f"     sg_prop_minus_* 5列と disagree 2列は本番と別物")
    if member_side is not None:
        m0 = member_side["memb_path_mtw0_d"].to_numpy(np.float64)
        print(f"  memb_path_mtw0 vs sg_prop max|Δ| = {np.max(np.abs(m0 - prop)):.6f} "
              f"(0 に近いのが正常: recon §7)")
    print("=" * 72)

    # --- 出力 ---
    tag = f"{args.anchor}{'_smoke%d' % nw if nw < N_WELLS_EXPECTED else ''}"
    outs = []
    for side, kind in ((sg_side, "sg_path"), (member_side, "member_path")):
        if side is None:
            continue
        side = side.copy()
        if args.prefix:
            side.columns = [f"{args.prefix}{c}" for c in side.columns]
        if args.out and kind == "sg_path":
            p = Path(args.out)
        else:
            p = SIDECAR_DIR / f"{tag}_{kind}_features.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        side.to_parquet(p, index=False)
        log(f"書き出し: {p}  shape={side.shape}")
        outs.append(str(p))

    meta = dict(
        anchor=args.anchor, mode=args.mode, prefix=args.prefix, wells=nw, rows=row_end,
        degraded=degraded, feature_table=args.feature_table, workers=args.workers,
        anchor_rmse=r_anchor, sg_prop_rmse=r_prop,
        sg_alpha=args.sg_alpha, sg_clip=args.sg_clip,
        sg_cols=list(sg_side.columns),
        member_cols=(list(member_side.columns) if member_side is not None else []),
        elapsed_sg_pass_s=elapsed, s_per_well=elapsed / max(nw, 1),
        est_773_hours=elapsed / max(nw, 1) * N_WELLS_EXPECTED / 3600.0,
        outputs=outs,
    )
    mp_path = SIDECAR_DIR / f"{(args.anchor_out_tag or tag)}_{args.mode}_meta.json"
    mp_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    log(f"meta: {mp_path}")
    log(f"773井フル推定: {meta['est_773_hours']:.2f} h (sg pass のみ, workers={args.workers})")
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    peak_ch = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e9
    meta["peak_rss_gb"] = peak
    meta["peak_rss_child_gb"] = peak_ch
    mp_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    log(f"ピークRSS: self={peak:.2f} GB / child_max={peak_ch:.2f} GB")
    log(f"総経過 {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
