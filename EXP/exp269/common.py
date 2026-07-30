"""exp262 共通基盤 — パス定数 / 資産チェック / lib 注入 / 日本語フォント / 指標 / 再現ゲート.

全スクリプトがここを import する。

設計根拠（recon 済み事実。README §7 の資産マップに対応）:
  - 正準行順は yiyu の targets.parquet (N=3,783,989, 773井, well 昇順)。
    exp223/exp207 の wid, exp242 の well 出現順, well_caches.pkl の well 順は
    すべてこれと一致することを検証済み（並べ替え写像は恒等）。
  - diagnose() は yiyu scheme2 スクリプト L184-193 と同一定義（level/swing 分解）。
  - full249 特徴生成 (public_xgb_train19_source) は numba を要するため
    py3.13 ではなく /Users/aokitenju/.venvs/numba311/bin/python3 で回す。
    本モジュール自体は numba に依存しない（py3.13 で import 可）。

検証済み (py3.13.0, 2026-07-20):
  - check_assets() 30/30 present、setup_online_libs()、setup_japanese_font()
    (IPAexGothic 登録)、self_test() すべて成功。
  - rmse()/diagnose() を 773井フル実データで既知値と照合:
    persistence 15.909853 / HMM 11.044430 / WARP 11.308900 / PF 10.724829 /
    full249(exp242) 7.876978 / full249(yiyu) 7.876971 / raw_warp 9.256014 /
    errcorr(HMM,WARP) 0.258602 / exp249_leaky 7.238464  — 全て tol 1e-3 で OK。
  - diagnose() は yiyu scheme2 の diagnose() と max diff 0.0（bit 一致）。

未検証:
  - setup_japanese_font(): addfont と rcParams 設定までは確認済み。実際に日本語
    ラベル付き .png を描画して文字化けしないことは未確認。
  - setup_online_libs(): sys.path 追加は確認済みだが、sg_path_online_lib 等の
    実 import は行っていない（重い依存のため）。
  - NUMBA311_PY: 存在確認のみ。MODELB_V3_DIR は「存在しない」ことが既知。
  - KNOWN_RMSE のうち warp_ens_exp229_S3 / exp249_honest_* / warp35 / modelb_v2 は
    recon 報告値の転記で、本モジュールからは未照合。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- パス定数
ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
EXP = ROOT / "EXP" / "exp269"          # ★exp269: exp262 から fork。artifacts は exp269 配下に書く
ARTIFACTS = EXP / "artifacts"
INPUT_DIR = ROOT / "input"
TRAIN_DIR = INPUT_DIR / "train"
TEST_DIR = INPUT_DIR / "test"

YIYU = ROOT / "yiyu_"

# ①〜⑥ オンライン lib 一式（候補生成・sg/member path・selector 重み）
ASSET_PACK = YIYU / "rogii_memberpath_modelb_v2_assets_pack_20260718" / "assets"
ASSET_ONLINE = ASSET_PACK / "rogii-online-common-memberpath-assets-v001"
LIVE_V2_GEN = ASSET_ONLINE / "live_v2_candidate_generator.py"
SG_PATH_LIB = ASSET_ONLINE / "sg_path_online_lib.py"
MEMBER_PATH_LIB = ASSET_ONLINE / "member_path_online_lib.py"
PUBLIC_XGB_SRC_ASSET = ASSET_ONLINE / "public_xgb_train19_source.py"
ONLINE_MANIFEST = ASSET_ONLINE / "manifest.json"
SG_SELECTOR_ET = ASSET_ONLINE / "sg_selector_models" / "et.joblib"
SG_SELECTOR_LGB = ASSET_ONLINE / "sg_selector_lgb" / "lgb_selector.txt"
MEMBER_SELECTOR_LGB = ASSET_ONLINE / "member_selector_online_common_lgb.txt"

# 材料 full249（249特徴生成本体 + fold1-5 重み）
FULL249_DIR = YIYU / "full249"
FULL249_SRC = FULL249_DIR / "public_xgb_train19_source.py"
FULL249_REPRO = FULL249_DIR / "public_train19_lgb5fold_repro.py"
FULL249_FEATCOLS = FULL249_DIR / "feature_columns.json"
FULL249_MODELS = FULL249_DIR / "models"

# ⑧ ModelB-v2 重み（v3 は手元に無い）
MODELB_V2_DIR = ASSET_PACK / "rogii-modelb-v2-warpsg-assets-v001"
MODELB_V2_FEATCOLS = MODELB_V2_DIR / "feature_columns.json"
MODELB_V2_FOLDS = MODELB_V2_DIR / "final_lgb_modelb_v2_warpsg_rel_folds"
MODELB_V3_DIR = None  # ★存在しない（README §7 ⑧）

# ⑨ ゲート repro pack
REPRO_PACK = YIYU / "rogii_exp1_exp2_full_local_repro_B_20260718"
REPRO_SCRIPTS = REPRO_PACK / "scripts"
REPRO_DATA = REPRO_PACK / "data"
TARGETS_PARQUET = REPRO_DATA / "targets.parquet"
OOF_CANDIDATES = REPRO_DATA / "oof_candidates.npz"
LOWO_CANDIDATES = REPRO_DATA / "lowo_candidates.npz"
TRAJ_GR_PARQUET = REPRO_DATA / "traj_gr_all_candidates.parquet"
WELL_CACHES = REPRO_DATA / "well_caches.pkl"
EXPECTED_METRICS = REPRO_DATA / "expected_metrics.json"
GATE_SCRIPT = REPRO_SCRIPTS / "scheme2_candidate_pool_experiments_20260716.py"
REPRO_ENTRY = REPRO_SCRIPTS / "reproduce_exp1_exp2.py"

# deploy カーネル（PairGate 実装の乖離確認用）
DEPLOY_KERNEL = YIYU / "rogii-modelb-v3-pairgate-warp35-v001.py"

# 我々のアーム OOF（すべて773井・行順一致検証済）
HMM_NPZ = ROOT / "EXP" / "exp223" / "cv773_hmm.npz"          # 絶対TVT: hmm/pf/true
WARP_NPZ = ROOT / "EXP" / "exp207" / "oof_raw.npz"            # 絶対TVT: pred/true
WARP_MULTISEED_NPZ = ROOT / "EXP" / "exp229" / "idea5" / "results-5" / "oof_multiseed.npz"
FULL249_OOF_NPZ = ROOT / "EXP" / "exp242" / "artifacts" / "full" / "oof_full249.npz"

# 特徴生成用インタプリタ（numba 0.65.1 / py3.11）
NUMBA311_PY = Path("/Users/aokitenju/.venvs/numba311/bin/python3")

N_ROWS = 3_783_989
N_WELLS = 773

# 既知値（再現ゲート用）。drift 空間 pooled RMSE。
KNOWN_RMSE = {
    "persistence": 15.9099,
    "hmm_exp223": 11.0444,
    "warp_exp207": 11.3089,
    "pf_exp223": 10.7248,
    "full249_exp242": 7.8770,
    "full249_yiyu": 7.8770,
    "warp_ens_exp229_S3": 10.8941,
    "raw_warp_yiyu_LEAKY": 9.2560,
    "warp35_yiyu_LEAKY": 7.3628,
    "modelb_v2_yiyu_LEAKY": 6.4145,
    "exp249_leaky": 7.2385,
    "exp249_honest_e207": 7.4831,
    "exp249_honest_ens": 7.5343,
    # ★exp269 追加(CNN-SDF アーム / exp265 4-arm アンカー)。実測再現済(→ EXP/exp269/README §2.1)
    "sdf_exp264_argmin": 8.0830,
    "sdf_exp264_viterbi": 8.1946,
    "exp265_4arm_round": 6.7946,   # 0.40/0.05/0.15/0.40、full773 再計算 6.794628
    "exp265_4arm_opt": 6.7888,
}
KNOWN_GATE = {
    "EXP1_loose_pair_warp35_oof": 6.9571191792834135,
    "EXP2_scheme2_warp35_modelb_oof": 7.10173859007076,
}

# ★leaky（ensemble-replay 汚染）なアーム名。honest 値と横並び比較禁止。
LEAKY_ARMS = {"raw_warp", "warp20", "warp35", "warp50", "sg_prop",
              "modelb_v2", "upf_sg_modelb"}


# ---------------------------------------------------------------- 資産チェック
_ASSET_TABLE: list[tuple[str, Path, bool]] = [
    ("input/train",            TRAIN_DIR,            True),
    ("input/test",             TEST_DIR,             True),
    ("artifacts",              ARTIFACTS,            True),
    ("online: live_v2_gen",    LIVE_V2_GEN,          True),
    ("online: sg_path_lib",    SG_PATH_LIB,          True),
    ("online: member_path_lib", MEMBER_PATH_LIB,     True),
    ("online: manifest.json",  ONLINE_MANIFEST,      True),
    ("online: sg selector ET", SG_SELECTOR_ET,       True),
    ("online: sg selector LGB", SG_SELECTOR_LGB,     True),
    ("online: member sel LGB", MEMBER_SELECTOR_LGB,  True),
    ("full249: source.py",     FULL249_SRC,          True),
    ("full249: repro.py",      FULL249_REPRO,        True),
    ("full249: feature_columns", FULL249_FEATCOLS,   True),
    ("full249: models/",       FULL249_MODELS,       True),
    ("modelb_v2: feature_columns", MODELB_V2_FEATCOLS, True),
    ("modelb_v2: folds/",      MODELB_V2_FOLDS,      True),
    ("repro: targets.parquet", TARGETS_PARQUET,      True),
    ("repro: oof_candidates",  OOF_CANDIDATES,       True),
    ("repro: lowo_candidates", LOWO_CANDIDATES,      True),
    ("repro: traj_gr.parquet", TRAJ_GR_PARQUET,      True),
    ("repro: well_caches.pkl", WELL_CACHES,          True),
    ("repro: expected_metrics", EXPECTED_METRICS,    True),
    ("repro: gate script",     GATE_SCRIPT,          True),
    ("repro: reproduce entry", REPRO_ENTRY,          True),
    ("deploy kernel v3",       DEPLOY_KERNEL,        False),
    ("arm: HMM exp223",        HMM_NPZ,              True),
    ("arm: WARP exp207",       WARP_NPZ,             True),
    ("arm: WARP ens exp229",   WARP_MULTISEED_NPZ,   True),
    ("arm: full249 exp242",    FULL249_OOF_NPZ,      True),
    ("py3.11 numba venv",      NUMBA311_PY,          False),
]


def check_assets(verbose: bool = True) -> dict[str, bool]:
    """各資産パスの有無を Kaggle NB 慣習（OK / MISSING）で表示し、dict を返す。

    必須(required)が欠けている場合は末尾に警告を出すが、例外は投げない。
    """
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    status: dict[str, bool] = {}
    missing_required: list[str] = []
    width = max(len(lbl) for lbl, _, _ in _ASSET_TABLE)
    if verbose:
        print("=" * (width + 60))
        print(f"{'ASSET':<{width}}  {'STATUS':<9} PATH")
        print("-" * (width + 60))
    for label, path, required in _ASSET_TABLE:
        ok = path.exists()
        status[label] = ok
        if verbose:
            mark = "OK" if ok else ("MISSING" if required else "MISSING?")
            print(f"{label:<{width}}  {mark:<9} {path}")
        if required and not ok:
            missing_required.append(label)
    if verbose:
        print("-" * (width + 60))
        n_ok = sum(status.values())
        print(f"{n_ok}/{len(status)} present")
        if missing_required:
            print(f"[WARN] MISSING (required): {missing_required}")
        else:
            print("[OK] all required assets present")
        print(f"note: ModelB-v3 fold weights are known NOT to exist (README section 7).")
        print("=" * (width + 60))
    return status


# ---------------------------------------------------------------- lib 注入
def setup_online_libs(include_full249: bool = True,
                      include_repro: bool = True) -> list[str]:
    """sys.path にオンライン lib / full249 / repro scripts を追加する。

    ★注意: full249 の public_xgb_train19_source は numba 必須 & @njit(cache=True)
    の .nbc がモジュール実名でピクルスされているため、必ず実名
    `public_xgb_train19_source` で sys.modules に登録すること（別名 import は失敗）。
    また import 前に DATA_DIR を設定すること（module import 時にグローバル束縛される）。
    """
    added: list[str] = []
    cands: list[Path] = [ASSET_ONLINE]
    if include_full249:
        cands.append(FULL249_DIR)
    if include_repro:
        cands.append(REPRO_SCRIPTS)
    for d in cands:
        s = str(d)
        if not d.exists():
            print(f"[setup_online_libs] WARN: not found, skipped: {s}")
            continue
        if s not in sys.path:
            sys.path.insert(0, s)
            added.append(s)
    return added


def set_data_dir(path: Path | str | None = None) -> str:
    """public_xgb_train19_source を import する *前* に DATA_DIR を設定する。

    ★pseudo-root は使わない。実データ input/ を指し is_train=True で呼ぶのが正しい
    （pseudo-root + is_train=False は近傍 imputer の自己リークになる。recon 参照）。
    """
    p = str(Path(path) if path is not None else INPUT_DIR)
    os.environ["DATA_DIR"] = p
    return p


# ---------------------------------------------------------------- 日本語フォント
def setup_japanese_font(verbose: bool = True) -> str | None:
    """japanize-matplotlib は py3.12+ で壊れているため ipaexg.ttf を直接登録する。

    見つからない場合は警告のみ（例外は投げない）。登録したフォント名を返す。
    """
    import matplotlib
    from matplotlib import font_manager

    cands: list[Path] = []
    for base in sys.path:
        if not base:
            continue
        cands.append(Path(base) / "japanize_matplotlib" / "fonts" / "ipaexg.ttf")
    try:
        import site
        for base in site.getsitepackages() + [site.getusersitepackages()]:
            cands.append(Path(base) / "japanize_matplotlib" / "fonts" / "ipaexg.ttf")
    except Exception:
        pass

    ttf = next((p for p in cands if p.exists()), None)
    if ttf is None:
        if verbose:
            print("[setup_japanese_font] WARN: ipaexg.ttf not found; "
                  "Japanese labels will be garbled (tofu).")
        return None
    font_manager.fontManager.addfont(str(ttf))
    name = font_manager.FontProperties(fname=str(ttf)).get_name()
    matplotlib.rcParams["font.family"] = name
    matplotlib.rcParams["axes.unicode_minus"] = False
    if verbose:
        print(f"[setup_japanese_font] OK: {name}  <- {ttf}")
    return name


# ---------------------------------------------------------------- 指標
def rmse(pred, true) -> float:
    """773井 pooled RMSE（全予測点をプールした公式指標と同一定義）。"""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(true, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {t.shape}")
    return float(np.sqrt(np.mean((p - t) ** 2)))


def diagnose(wells, y, pred) -> dict:
    """井別 level/swing 分解。yiyu scheme2 スクリプト L184-193 と同一定義。

    level = sqrt( sum_w n_w (pm_w - ym_w)^2 / N )   … 井別平均オフセット成分
    swing = sqrt( mean( ((pred-pm) - (y-ym))^2 ) )  … 井内変動成分
    rmse^2 = level^2 + swing^2 （直交分解）
    """
    wells = np.asarray(wells)
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    codes, _ = pd.factorize(wells.astype(str), sort=False)
    counts = np.bincount(codes).astype(np.float64)
    ym = np.bincount(codes, weights=y, minlength=len(counts)) / counts
    pm = np.bincount(codes, weights=pred, minlength=len(counts)) / counts
    level = float(np.sqrt(np.sum(counts * (pm - ym) ** 2) / len(y)))
    swing = float(np.sqrt(np.mean(((pred - pm[codes]) - (y - ym[codes])) ** 2)))
    r = float(np.sqrt(np.mean((pred - y) ** 2)))
    mpw = float(np.mean(np.sqrt(
        np.bincount(codes, weights=(pred - y) ** 2, minlength=len(counts)) / counts)))
    return {"rmse": r, "level": level, "swing": swing, "mean_per_well_rmse": mpw}


def per_well_rmse(wells, y, pred) -> pd.Series:
    """井別 RMSE を well 出現順の Series で返す。"""
    wells = np.asarray(wells).astype(str)
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    codes, uniq = pd.factorize(wells, sort=False)
    counts = np.bincount(codes).astype(np.float64)
    sse = np.bincount(codes, weights=(pred - y) ** 2, minlength=len(counts))
    return pd.Series(np.sqrt(sse / counts), index=uniq, name="rmse")


def err_corr(a_err, b_err) -> float:
    """点ごと誤差ベクトルの Pearson 相関。"""
    a = np.asarray(a_err, dtype=np.float64)
    b = np.asarray(b_err, dtype=np.float64)
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------- 再現ゲート
class ReproGateError(AssertionError):
    """既知値の再現に失敗した（= 何かが壊れている）。"""


def assert_close(actual: float, expected: float, tol: float, label: str,
                 verbose: bool = True) -> float:
    """再現ゲート。|actual-expected| <= tol でなければ ReproGateError。差分を返す。"""
    a = float(actual)
    e = float(expected)
    d = abs(a - e)
    if verbose:
        mark = "OK" if d <= tol else "FAIL"
        print(f"[gate] {mark:<4} {label:<40} actual={a:.6f} expected={e:.6f} "
              f"|diff|={d:.3e} tol={tol:.1e}")
    if d > tol:
        raise ReproGateError(
            f"{label}: actual={a!r} expected={e!r} |diff|={d:.6e} > tol={tol:.1e}")
    return d


def assert_honest(names) -> None:
    """leaky アームと honest アームの混在比較を API レベルで拒否する。

    yiyu の raw_warp / warp35 / modelb_v2 等は ensemble-replay 汚染（recon 参照）。
    honest な我々のアームと横並びで絶対値比較してはならない。
    """
    names = list(names)
    bad = [n for n in names if n in LEAKY_ARMS]
    if bad and len(bad) != len(names):
        raise ReproGateError(
            f"leaky/honest mixed comparison: leaky={bad} others={[n for n in names if n not in LEAKY_ARMS]}")


def self_test(verbose: bool = True) -> None:
    """common.py 自身の軽量セルフテスト（外部の重い資産に依存しない部分）。"""
    w = np.array(["a"] * 3 + ["b"] * 2)
    y = np.array([1.0, 2.0, 3.0, 10.0, 12.0])
    p = np.array([1.5, 2.5, 3.5, 11.0, 11.0])
    d = diagnose(w, y, p)
    assert abs(d["rmse"] ** 2 - (d["level"] ** 2 + d["swing"] ** 2)) < 1e-9, \
        "level/swing decomposition must be orthogonal"
    assert abs(d["rmse"] - rmse(p, y)) < 1e-12
    assert abs(per_well_rmse(w, y, p)["a"] - 0.5) < 1e-12
    assert_close(1.0, 1.0 + 1e-9, 1e-6, "self_test/assert_close", verbose=False)
    try:
        assert_close(1.0, 2.0, 1e-6, "self_test/should_fail", verbose=False)
    except ReproGateError:
        pass
    else:
        raise AssertionError("assert_close failed to raise")
    try:
        assert_honest(["hmm_exp223", "warp35"])
    except ReproGateError:
        pass
    else:
        raise AssertionError("assert_honest failed to raise")
    if verbose:
        print("[self_test] OK")


if __name__ == "__main__":
    check_assets()
    print()
    print("[setup_online_libs] added:", setup_online_libs())
    setup_japanese_font()
    self_test()
