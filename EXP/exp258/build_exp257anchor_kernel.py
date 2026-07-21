#!/usr/bin/env python3
"""exp258: warp35 アンカー版を土台に、ゲートのアンカーを **exp257**(full249 + film_e6 2seed + HMM)に
差し替え、**modelb_v2 候補を復活**させた 5候補版の提出カーネルを生成する。

  EXP/exp008/.venv/bin/python EXP/exp258/build_exp257anchor_kernel.py
    土台: EXP/exp255/rogii-exp2-scheme2-warp35-modelb-v001.py (warp35 アンカー, modelb_v2 込み)
    HMM : EXP/exp224/hmm2_gpu.py + hmm2_cuda.py を inline(exp249/exp255 と同一手順)
    -> rogii-exp258-scheme2-exp257anchor-5cand-v001.py

## exp255 との差分は 2 点だけ

1) **アンカーを exp257 に**(exp255 は exp249 アンカー)
     exp255  gate_anchor = 0.60*full249 + 0.20*WARP(exp207)   + 0.20*HMM
     exp258  gate_anchor = 0.60*full249 + 0.20*film_e6(2seed) + 0.20*HMM
   重み 0.60/0.20/0.20 は exp249/exp257 から **一切動かさない**(clean A/B)。

2) **modelb_v2 候補を復活**(exp255 は B案で除外)。teammate 資産
   (`rogii-online-common-memberpath-assets-v001` / `rogii-modelb-v2-warpsg-assets-v001`)が
   `yiyu_/rogii_memberpath_modelb_v2_assets_pack_20260718/` で揃ったため。
   → 候補プールは土台と同じ 5候補(sg_prop / upf_sg_modelb / upf_level / modelb_v2 / full249)。

## ★★重要な設計判断: WARP は 2 系統を **両方** 走らせる

`warp_pred`(exp207 WARP)は土台では 2 つの役割を兼ねていた:
  (a) warp35 アンカーの成分       → **exp258 では film_e6 に置換**(= ユーザ指示「exp257 をアンカーに」)
  (b) modelb_v2 の入力特徴        → **exp207 WARP のまま据え置く**

(b) を film_e6 に替えては **いけない**。ModelB-v2 の manifest が明示している:

    "anchor_policy": "Train uses OOF full249 and OOF WARP anchors. Test must use full249 5fold
                      mean plus deployed WARP path before generating sidecars."
    "requires_warp_asset": "exp207-warp deploy_warp.py + warp_raw_bundle.pt or equivalent WARP test path"

ModelB-v2 の LGB(329特徴)は `warp_base_d` と `warp_sg_*` サイドカーを **exp207 WARP の OOF で学習済み**。
そこへ film_e6 の drift を流すと train/test 分布不一致になる(候補が壊れる)。
→ カーネルは `predict_warp_drift`(exp207)と `predict_geom_drift`(film_e6 2seed)を **両方**呼ぶ。
   アンカーに入るのは film_e6 だけなので **二重計上は無い**。

ゲート本体(コスト関数・margin/gap/wins・move=0.70*clip(±6ft))は土台から不変。
HMM は学習済み重み不要・各井自己完結・numba.cuda で GPU 実行(scheme2 は enable_gpu:true)。
"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP224 = HERE.parent / "exp224"
BASE_PATH = HERE.parent / "exp255" / "rogii-exp2-scheme2-warp35-modelb-v001.py"
OUT_PATH = HERE / "rogii-exp258-scheme2-exp257anchor-5cand-v001.py"

# ---------------------------------------------------------------------------
# 1) HMM 実装(exp224)を inline 用に読む(exp249/exp255 と同一処理)
# ---------------------------------------------------------------------------
gpu_src = (EXP224 / "hmm2_gpu.py").read_text(encoding="utf-8")
_i = gpu_src.index("import numpy as np")
gpu_src = gpu_src[_i:]

cuda_src = (EXP224 / "hmm2_cuda.py").read_text(encoding="utf-8")
cuda_src = cuda_src.replace(
    "import sys, os\n"
    "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
    "from hmm2_gpu import _prep, _identity_pad_tables  # noqa  (テーブル生成を共有)\n",
    "",
)
assert "from hmm2_gpu import" not in cuda_src, "cross-import が残っている"
# ノート/インライン njit は source file を持たない場合 cache=True で no locator。
assert "cache=True" not in (gpu_src + cuda_src), "njit cache=True 混入"
# exp235 で修正した batched 初期rate事前バグ(先頭井の rate 格子流用)が戻っていないこと
assert 'S["rates"].astype(np.float64)' in cuda_src, "🔴 exp235 の rates バグ修正が入っていない"

HMM_BLOCK = (
    "\n\n# ============================================================================\n"
    "# HMM 実装(exp224: hmm2_gpu の prep/tables + hmm2_cuda 融合カーネル, inline)\n"
    "#   exp249/exp257 の 3本目アーム。学習済み重みなし・各井自己完結・numba.cuda で GPU 実行。\n"
    "# ============================================================================\n"
    + gpu_src
    + "\n\n# ---------------- numba.cuda kernels ----------------\n"
    + cuda_src
    + "\n"
)

# ---------------------------------------------------------------------------
# 2) 追加する関数群(film_e6 ファインダ + 推論 / HMM 駆動)
# ---------------------------------------------------------------------------
PREDICT_EXTRA = '''

def find_geom_asset_root() -> Path:
    """film_e6(exp253)の deploy_geom.py + bundle 2本 を持つデータセットを探す。"""
    candidates = []
    env_asset = os.environ.get("ROGII_GEOM_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend(
        [
            KAGGLE_GEOM_ASSET,
            Path("/kaggle/input/rogii-exp253-film-e5"),
            Path("/kaggle/input/exp253-film-e6"),
            LOCAL_GEOM_ASSET,
        ]
    )
    for root in candidates:
        if (root / "deploy_geom.py").exists() and all((root / b).exists() for b in GEOM_BUNDLES):
            return root
    raise FileNotFoundError(
        f"film_e6 asset root not found (deploy_geom.py + {list(GEOM_BUNDLES)}); "
        "set ROGII_GEOM_ASSET"
    )


def predict_geom_drift(geom_asset: Path, test_df: pd.DataFrame, data_root: Path) -> np.ndarray:
    """exp257 arm2: film_e6(exp253 GeomFiLM)の 2-seed x 5-fold = 10モデル平均 drift。

    build_gr_features_one / predict_ensemble のシグネチャは deploy_warp と同一(exp253
    verify_deploy.py で特徴ビルダーが exp204 cache と bit 一致を確認済)なので、
    ループ本体は predict_warp_drift と 1 文字も違わない。
    """
    sys.path.insert(0, str(geom_asset))
    import deploy_geom as geom  # noqa: WPS433

    device = "cpu"  # Kaggle GPU にこのモデル用 sm80 カーネルが無い(exp253/exp257 の判断を踏襲)
    print(f"[geom] asset={geom_asset} device={device} bundles={list(GEOM_BUNDLES)}", flush=True)
    # ★load_bundles(複数形)には依存しない = 古い deploy_geom.py でも動くようインライン連結
    models = [m for _b in GEOM_BUNDLES for m in geom.load_bundle(geom_asset / _b, device)]
    if len(models) != 5 * len(GEOM_BUNDLES):
        raise RuntimeError(f"film_e6 モデル数が想定外: {len(models)} (expected {5 * len(GEOM_BUNDLES)})")
    print(
        f"[geom] loaded {len(models)} models = {len(GEOM_BUNDLES)} seed x 5 fold (film_e6)",
        flush=True,
    )

    wells = test_df["well"].astype(str).to_numpy()
    drift_geom = np.zeros(len(test_df), dtype=np.float32)
    uw = np.unique(wells)
    n_null = 0
    for wi, wid in enumerate(uw):
        m = wells == wid
        hw = pd.read_csv(data_root / "test" / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(data_root / "test" / f"{wid}__typewell.csv")
        S = geom.build_gr_features_one(hw, tw)
        if S is not None:
            pred_tvt = geom.predict_ensemble(models, S, device)
            drift_geom[m] = (pred_tvt - S["last_tvt"]).astype(np.float32)
        else:
            n_null += 1
        if (wi + 1) % 20 == 0:
            print(f"[geom] {wi + 1}/{len(uw)} wells ({time.time() - T0:.0f}s)", flush=True)
    print(
        f"[geom] drift mean={float(drift_geom.mean()):.6f} std={float(drift_geom.std()):.6f} "
        f"| persistence(S is None) {n_null}/{len(uw)} wells",
        flush=True,
    )
    return drift_geom.astype(np.float64)


def _hmm_buckets(preps, budget_gb):
    """alpha メモリ予算で井をバケット化(exp249 driver と同一)。"""
    order = sorted(range(len(preps)), key=lambda i: len(preps[i]["dm"]))
    buckets, cur = [], []
    for i in order:
        cur.append(i)
        Tmax = max(len(preps[j]["dm"]) for j in cur)
        Pmax = max(preps[j]["em"].shape[1] for j in cur)
        if (Tmax + 1) * len(cur) * Pmax * 41 * 4 > budget_gb * 1e9 and len(cur) > 1:
            buckets.append(cur[:-1])
            cur = [i]
    if cur:
        buckets.append(cur)
    return buckets


def predict_hmm_drift(test_df: pd.DataFrame, data_root: Path) -> np.ndarray:
    """exp249/exp257 arm3: HMM の絶対 TVT を drift(= tvt - last_tvt)へ。欠けは persistence(0)。"""
    from numba import cuda

    if not cuda.is_available():
        if HMM_STRICT:
            raise RuntimeError("HMM requires GPU (numba.cuda) but cuda.is_available()=False")
        print("[hmm] cuda unavailable -> persistence fallback (drift_hmm=0)", flush=True)
        return np.zeros(len(test_df), dtype=np.float64)

    test_dir = Path(data_root) / "test"
    wells = test_df["well"].astype(str).to_numpy()
    last_tvt = test_df["last_tvt"].to_numpy(np.float64)
    uw = np.unique(wells)
    t0 = time.time()
    preps = []
    for w in uw:
        try:
            hw = pd.read_csv(test_dir / f"{w}__horizontal_well.csv")
            tw = pd.read_csv(test_dir / f"{w}__typewell.csv")
            S = _prep(hw, tw, **HMM_CFG)
        except Exception as exc:  # noqa: BLE001
            print(f"[hmm] prep failed (skip, persistence): {w}: {type(exc).__name__}: {exc}", flush=True)
            S = None
        if S is None:
            continue
        S["_wid"] = w
        preps.append(S)

    if not preps:
        if HMM_STRICT:
            raise RuntimeError("HMM produced no usable preps")
        print("[hmm] no preps -> persistence fallback", flush=True)
        return np.zeros(len(test_df), dtype=np.float64)

    buckets = _hmm_buckets(preps, HMM_BUDGET_GB)
    print(f"[hmm] {len(preps)} wells, {len(buckets)} buckets", flush=True)

    hmm_tvt_map: dict[str, float] = {}
    for bi, b in enumerate(buckets):
        res = run_batch_cuda([preps[i] for i in b], tpb=HMM_TPB)
        for i, (mean, _std) in zip(b, res):
            S = preps[i]
            for idx, val in zip(S["ev_index"], mean):
                v = float(val)
                if np.isfinite(v):
                    hmm_tvt_map[f"{S['_wid']}_{int(idx)}"] = v
        if (bi + 1) % 10 == 0:
            print(f"[hmm] bucket {bi + 1}/{len(buckets)} {time.time() - t0:.0f}s", flush=True)
    print(f"[hmm] done: {len(hmm_tvt_map)} preds in {time.time() - t0:.0f}s", flush=True)

    ids = test_df["id"].astype(str).to_numpy()
    hmm_tvt = np.array([hmm_tvt_map.get(i, np.nan) for i in ids], dtype=np.float64)
    n_missing = int(np.isnan(hmm_tvt).sum())
    drift_hmm = np.where(np.isnan(hmm_tvt), 0.0, hmm_tvt - last_tvt)
    print(
        f"[hmm] drift mean={drift_hmm.mean():.4f} std={drift_hmm.std():.4f} "
        f"| persistence {n_missing}/{len(ids)} ({100 * n_missing / len(ids):.2f}%)",
        flush=True,
    )
    if n_missing >= 0.25 * len(ids):
        msg = f"HMM missing too high ({n_missing}/{len(ids)}) -- id format mismatch?"
        if HMM_STRICT:
            raise RuntimeError("🔴 " + msg)
        print("[hmm] ⚠ " + msg, flush=True)
    return drift_hmm.astype(np.float64)

'''

# ---------------------------------------------------------------------------
# 3) 土台(warp35)を読み、文字列置換で exp257 アンカー版へ
# ---------------------------------------------------------------------------
src = BASE_PATH.read_text(encoding="utf-8")


def sub(old: str, new: str, src: str, label: str) -> str:
    n = src.count(old)
    if n != 1:
        raise RuntimeError(f"[{label}] 置換対象が一意でない(count={n}): {old[:80]!r}")
    return src.replace(old, new)


# --- R1: docstring ---
OLD_DOC = '''"""EXP2: Strict Scheme2 gate with warp35 anchor + ModelB-v2 in the pool.

Anchor key remains 'full249' but value is warp35 = 0.65*full249 + 0.35*WARP.
Pool: upf_level, sg_prop (UPF-anchor), upf_sg_modelb, modelb_v2.
Gate: Scheme2-exact alpha=0.70, cap=6, margin=0.75, gap=0.05, req_wins=1.
Local OOF CV ~7.101739 / LOWO-proxy ~7.182616.

Set ROGII_MAX_TEST_WELLS to a positive number only for local smoke/runtime tests.
"""'''
NEW_DOC = '''"""EXP258 (exp257-anchor, 5候補): Strict Scheme2 gate anchored on the exp257 3-arm blend.

Anchor key remains 'full249' but its VALUE is the exp257 blend:
    gate_anchor = 0.60*full249 + 0.20*film_e6(2seed) + 0.20*HMM
(= exp249 の 0.60/0.20/0.20 のまま、WARP 枠だけ exp253 の 2-seed film_e6 に差し替えた exp257 比率)

Only the anchor changes; the gate (alpha=0.70, cap=6, margin=0.75, gap=0.05, req_wins=1) and the
5-candidate pool (sg_prop, upf_sg_modelb, upf_level, modelb_v2, full249) are untouched.

★WARP 系は 2 系統を両方走らせる(役割が別):
  - predict_geom_drift (film_e6 2seed, deploy_geom)  -> アンカーの 0.20 枠 **のみ**
  - predict_warp_drift (exp207 WARP, deploy_warp)    -> modelb_v2 の入力特徴 **のみ**
    ModelB-v2 の manifest anchor_policy が "Test must use ... deployed WARP path before generating
    sidecars" / requires_warp_asset="exp207-warp ..." と明示しており、warp_base_d と warp_sg_* は
    exp207 WARP の OOF で学習済み。film_e6 を流すと train/test 分布不一致になるため据え置く。
  アンカーに入るのは film_e6 だけなので二重計上は無い。

HMM (exp224 GPU fused kernel; exp235 batched-rates bug fixed) has no trained weights and is
self-contained per well; it runs on numba.cuda (scheme2 kernel already has enable_gpu:true).

Set ROGII_MAX_TEST_WELLS to a positive number only for local smoke/runtime tests.
Set ROGII_HMM_STRICT=0 to fall back to persistence (drift_hmm=0) if GPU/HMM is unavailable.
"""'''
src = sub(OLD_DOC, NEW_DOC, src, "R1-docstring")

# --- R2: constants(WARP_WEIGHT を廃し、exp257 の 3-arm 重み + film_e6 アセット + HMM 設定へ)---
OLD_CONST = '''WARP_WEIGHT = 0.35
TOP4_ANCHOR_MODE = "exp2_scheme2_warp35_plus_modelb"'''
NEW_CONST = '''# ---- film_e6(exp253 GeomFiLM)アセット: exp257 のアンカー第2アーム ----
LOCAL_GEOM_ASSET = Path(__file__).resolve().parent.parent / "exp253"
KAGGLE_GEOM_ASSET = Path("/kaggle/input/datasets/taka3776toshi/rogii-exp253-film-e5")
# seed49 + seed777 の raw bundle(★ema ではなく raw)。env で上書き可(カンマ区切り)。
GEOM_BUNDLES = tuple(
    b.strip()
    for b in os.environ.get(
        "ROGII_GEOM_BUNDLES", "warp_film_e6_raw_bundle.pt,warp_film_e6_s777_raw_bundle.pt"
    ).split(",")
    if b.strip()
)

# exp257 3-arm anchor weights (full249 / film_e6 / HMM)。★exp249 から一切動かさない(clean A/B)。
W_F249, W_GEOM, W_HMM = 0.60, 0.20, 0.20
# HMM 実行設定(exp224/exp249/exp255 と同一)。学習済み重みなし。
HMM_CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
               sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")
HMM_BUDGET_GB = 6.0
HMM_TPB = 128
HMM_STRICT = os.environ.get("ROGII_HMM_STRICT", "1") == "1"
TOP4_ANCHOR_MODE = "exp257_3arm_anchor_scheme2_gate_5cand"'''
src = sub(OLD_CONST, NEW_CONST, src, "R2-constants")

# --- R3: HMM 実装ブロックを @dataclass の直前に注入 ---
OLD_DC = "\n\n@dataclass(frozen=True)\nclass FamilyConfig:"
src = sub(OLD_DC, HMM_BLOCK + "\n@dataclass(frozen=True)\nclass FamilyConfig:", src, "R3-hmm-block")

# --- R4: film_e6 / HMM の関数群を predict_warp_drift の直後に注入 ---
OLD_WARP_RET = "    return drift_warp.astype(np.float64)\n"
src = sub(OLD_WARP_RET, OLD_WARP_RET + PREDICT_EXTRA, src, "R4-predict-geom-hmm")

# --- R5: main のアセット解決に film_e6 を追加 ---
src = sub(
    '''    warp_asset_root = find_warp_asset_root()
    member_asset_root = find_member_asset_root()''',
    '''    warp_asset_root = find_warp_asset_root()
    geom_asset_root = find_geom_asset_root()
    member_asset_root = find_member_asset_root()''',
    src,
    "R5-asset-resolution",
)

# --- R6: [asset-warp] print(役割の別を明示)---
src = sub(
    'print(f"[asset-warp] root={warp_asset_root} weight={WARP_WEIGHT}", flush=True)',
    'print(\n'
    '        f"[asset-warp] root={warp_asset_root} (modelb_v2 特徴専用) | "\n'
    '        f"[asset-geom] root={geom_asset_root} bundles={list(GEOM_BUNDLES)} (アンカー専用) | "\n'
    '        f"anchor_w=(f249={W_F249},geom={W_GEOM},hmm={W_HMM})",\n'
    '        flush=True,\n'
    '    )',
    src,
    "R6-asset-print",
)

# --- R7: main のアンカー構築を warp35 -> exp257 3-arm へ ---
#     warp_pred は残す(modelb_v2 の入力特徴として下流で使う)。アンカーには geom_pred を使う。
OLD_ANCHOR = '''    warp_pred = predict_warp_drift(warp_asset_root, test_df, data_root)
    gate_anchor = ((1.0 - WARP_WEIGHT) * base_pred.astype(np.float64) + WARP_WEIGHT * warp_pred).astype(np.float64)
    print(
        f"[warp35-anchor] weight={WARP_WEIGHT} mean={float(np.mean(gate_anchor)):.6f} "
        f"std={float(np.std(gate_anchor)):.6f} "
        f"mean_abs_vs_full249={float(np.mean(np.abs(gate_anchor - base_pred))):.6f}",
        flush=True,
    )
    step = stamp("warp35_anchor", step)'''
NEW_ANCHOR = '''    # ★exp207 WARP: アンカーには入れない。modelb_v2 の warp_base_d / warp_sg_* 専用
    #   (ModelB-v2 manifest anchor_policy = deployed WARP path で学習済のため据え置き)。
    warp_pred = predict_warp_drift(warp_asset_root, test_df, data_root)
    step = stamp("warp_exp207_for_modelb", step)

    # ★exp257 アンカー: full249 + film_e6(2seed) + HMM
    geom_pred = predict_geom_drift(geom_asset_root, test_df, data_root)
    step = stamp("geom_film_e6_predict", step)
    hmm_drift = predict_hmm_drift(test_df, data_root)
    gate_anchor = (
        W_F249 * base_pred.astype(np.float64)
        + W_GEOM * geom_pred.astype(np.float64)
        + W_HMM * hmm_drift.astype(np.float64)
    ).astype(np.float64)
    print(
        f"[exp257-anchor] w=(f249={W_F249},geom={W_GEOM},hmm={W_HMM}) "
        f"mean={float(np.mean(gate_anchor)):.6f} std={float(np.std(gate_anchor)):.6f} "
        f"mean_abs_vs_full249={float(np.mean(np.abs(gate_anchor - base_pred))):.6f} "
        f"mean_abs_geom_vs_warp207={float(np.mean(np.abs(geom_pred - warp_pred))):.6f}",
        flush=True,
    )
    step = stamp("exp257_anchor", step)'''
src = sub(OLD_ANCHOR, NEW_ANCHOR, src, "R7-anchor")

# --- R8: candidates dict のコメント ---
src = sub(
    "        # EXP2: key stays 'full249'; value is warp35 anchor.",
    "        # exp257-anchor: key stays 'full249'; value is the exp257 3-arm blend "
    "(full249+film_e6 2seed+HMM).",
    src,
    "R8-candidates-comment",
)

# --- R9: main の print ラベル ---
src = sub(
    'f"[exp2-scheme2-warp35-modelb] mode={TOP4_ANCHOR_MODE} candidates={TOP4_CANDIDATES} "',
    'f"[exp258-exp257anchor-scheme2-5cand] mode={TOP4_ANCHOR_MODE} candidates={TOP4_CANDIDATES} "',
    src,
    "R9-main-print-label",
)

# --- R10: summary の recipe / cv ---
src = sub(
    '''        "semantic_local_cv_rmse": 7.101739,
        "semantic_recipe": "EXP2 strict Scheme2 + warp35-anchor + ModelB-v2",''',
    '''        "semantic_local_cv_rmse": None,
        "semantic_recipe": (
            "exp257 3-arm anchor (full249 + film_e6 2seed + HMM) + strict Scheme2 gate "
            "(5-way incl. ModelB-v2; ModelB-v2 keeps exp207-WARP sidecars)"
        ),''',
    src,
    "R10-summary-recipe",
)

# --- R11: summary の warp_weight -> anchor_weights + hmm_cfg + geom ---
src = sub(
    '''            "posterior_anchor": "full249_key_warp35_value",
            "warp_weight": WARP_WEIGHT,''',
    '''            "posterior_anchor": "full249_key_exp257_3arm_value",
            "anchor_weights": {"full249": W_F249, "geom_film_e6": W_GEOM, "hmm": W_HMM},
            "geom_bundles": list(GEOM_BUNDLES),
            "warp_exp207_role": "modelb_v2_sidecar_only (not in anchor)",
            "hmm_cfg": HMM_CFG,''',
    src,
    "R11-summary-params",
)

# --- R12: summary に geom_asset_root を追加 ---
src = sub(
    '        "warp_asset_root": str(warp_asset_root),\n',
    '        "warp_asset_root": str(warp_asset_root),\n'
    '        "geom_asset_root": str(geom_asset_root),\n',
    src,
    "R12-summary-geom-root",
)

# ---------------------------------------------------------------------------
# 4) 最終確認
# ---------------------------------------------------------------------------
assert "WARP_WEIGHT" not in src, "🔴 WARP_WEIGHT の参照が残っている"
assert "predict_hmm_drift" in src and "run_batch_cuda" in src and "def _prep(" in src
assert "predict_geom_drift" in src and "import deploy_geom as geom" in src
# ★exp207 WARP は残す(modelb_v2 用)。film_e6 に置換していないこと。
assert "import deploy_warp as warp" in src, "🔴 exp207 WARP が消えている(modelb_v2 が壊れる)"
assert "warp_pred = predict_warp_drift(" in src
assert "modelb_v2_drift = predict_modelb_v2_drift(" in src, "🔴 modelb_v2 候補が消えている"
assert 'TOP4_CANDIDATES = ("sg_prop", "upf_sg_modelb", "upf_level", "modelb_v2", "full249")' in src, \
    "🔴 5候補プールが崩れている"
# ★アンカーに exp207 WARP が混ざっていないこと(二重計上の防止)
assert "W_GEOM * geom_pred" in src and "W_GEOM * warp_pred" not in src
assert "W_F249, W_GEOM, W_HMM = 0.60, 0.20, 0.20" in src, "🔴 重みが exp249/exp257 から動いている"
# ★modelb_v2 には exp207 WARP が渡っていること
assert "test_df, data_root, base_pred, warp_pred, member_asset_root, modelb_asset_root" in src, \
    "🔴 modelb_v2 に渡す warp_pred が入れ替わっている"
# ノートのセルは source file を持たないため njit(cache=True) は落ちる
assert "cache=True" not in src, "🔴 njit cache=True 混入"
assert ".load_bundles(" not in src, "🔴 load_bundles(複数形)は古い deploy_geom.py で落ちる"

OUT_PATH.write_text(src, encoding="utf-8")
print(f"[build] wrote {OUT_PATH} ({len(src.splitlines())} lines)")
