#!/usr/bin/env python3
"""exp255: warp35 アンカー版を土台に、ゲートのアンカーを exp249(full249+WARP+HMM 3-arm)に
差し替えた提出カーネルを生成する。

  EXP/exp008/.venv/bin/python EXP/exp255/build_exp249anchor_kernel.py
    土台: rogii-exp2-scheme2-warp35-modelb-v001.py (warp35 アンカー, modelb_v2 込み)
    HMM : exp224/hmm2_gpu.py + hmm2_cuda.py を inline(exp249 と同一手順)
    -> rogii-exp2-scheme2-exp249anchor-modelb-v001.py

変更は「アンカーの中身」だけ:
  旧 gate_anchor = 0.65*full249 + 0.35*WARP           (warp35)
  新 gate_anchor = 0.60*full249 + 0.20*WARP + 0.20*HMM (exp249, public LB 6.558 の実物)

ゲート本体(コスト関数・margin/gap/wins・move=0.70*clip(±6ft))と候補プール(modelb_v2 込み)は不変。
WARP は exp249 ブレンド内に 0.20 で一度だけ登場するので二重計上なし(warp35 を置換)。
HMM は学習済み重み不要・各井自己完結。numba.cuda で GPU 実行(scheme2 は enable_gpu:true)。
"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP224 = HERE.parent / "exp224"
BASE_PATH = HERE / "rogii-exp2-scheme2-warp35-modelb-v001.py"
# B案: modelb_v2 候補を外した 4候補版(必要アセットは #1-6 のみ=全て手元/Kaggle に揃う)
OUT_PATH = HERE / "rogii-exp255-scheme2-exp249anchor-4cand-v001.py"

# ---------------------------------------------------------------------------
# 1) HMM 実装(exp224)を inline 用に読む(exp249 build_submission_nb.py と同一処理)
# ---------------------------------------------------------------------------
gpu_src = (EXP224 / "hmm2_gpu.py").read_text(encoding="utf-8")
# 先頭のモジュール docstring を落として import から始める(埋め込み時の可読性)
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
# ノート/インライン njit は source file を持たない場合 cache=True で no locator。ここは .py だが安全側で確認。
assert "cache=True" not in (gpu_src + cuda_src), "njit cache=True 混入"
# exp235 で修正した batched 初期rate事前バグ(先頭井の rate 格子流用)が戻っていないこと
assert 'S["rates"].astype(np.float64)' in cuda_src, "🔴 exp235 の rates バグ修正が入っていない"

HMM_BLOCK = (
    "\n\n# ============================================================================\n"
    "# HMM 実装(exp224: hmm2_gpu の prep/tables + hmm2_cuda 融合カーネル, inline)\n"
    "#   exp249 の 3本目アーム。学習済み重みなし・各井自己完結・numba.cuda で GPU 実行。\n"
    "# ============================================================================\n"
    + gpu_src
    + "\n\n# ---------------- numba.cuda kernels ----------------\n"
    + cuda_src
    + "\n"
)

# HMM 駆動関数(exp249 CELL_HMM_DRIVER を関数化)
PREDICT_HMM = '''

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
    """exp249 arm3: HMM の絶対 TVT を drift(= tvt - last_tvt)へ。欠けは persistence(0)。"""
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
# 2) 土台(warp35)を読み、文字列置換で exp249 アンカー版へ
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
NEW_DOC = '''"""EXP255 (exp249-anchor, B案/4候補): Strict Scheme2 gate anchored on the exp249 3-arm blend.

Anchor key remains 'full249' but its VALUE is the exp249 blend:
    gate_anchor = 0.60*full249 + 0.20*WARP + 0.20*HMM   (public LB 6.558 の実物比率)
Only the anchor changes; the gate (alpha=0.70, cap=6, margin=0.75, gap=0.05, req_wins=1) is
untouched. B案: the ModelB-v2 candidate is DROPPED from the pool, so the pool is 4 candidates
(sg_prop, upf_level, upf_sg_modelb, full249) and the member-path / ModelB-v2 datasets are NOT
required — only assets #1-6 (comp, public-train19, upf-level, sg_path, upf-sg-modelb, WARP).

WARP is the SAME artifact as before (deploy_warp + warp_raw_bundle.pt); it appears once at
0.20 inside the exp249 blend (the old warp35 mix is replaced, so there is no double-count).
HMM (exp224 GPU fused kernel; exp235 batched-rates bug fixed) has no trained weights and is
self-contained per well; it runs on numba.cuda (scheme2 kernel already has enable_gpu:true).

(predict_modelb_v2_drift / add_modelb_cross_features / find_member/modelb finders remain defined
 as dead code but are never called.)

Set ROGII_MAX_TEST_WELLS to a positive number only for local smoke/runtime tests.
Set ROGII_HMM_STRICT=0 to fall back to persistence (drift_hmm=0) if GPU/HMM is unavailable.
"""'''
src = sub(OLD_DOC, NEW_DOC, src, "R1-docstring")

# --- R2: constants ---
OLD_CONST = '''WARP_WEIGHT = 0.35
TOP4_ANCHOR_MODE = "exp2_scheme2_warp35_plus_modelb"'''
NEW_CONST = '''# exp249 3-arm anchor weights (full249 / WARP / HMM) = deploy 値(public LB 6.558)。
W_F249, W_WARP, W_HMM = 0.60, 0.20, 0.20
# HMM 実行設定(exp224/exp249 と同一)。学習済み重みなし。
HMM_CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
               sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")
HMM_BUDGET_GB = 6.0
HMM_TPB = 128
HMM_STRICT = os.environ.get("ROGII_HMM_STRICT", "1") == "1"
TOP4_ANCHOR_MODE = "exp249_3arm_anchor_scheme2_gate"'''
src = sub(OLD_CONST, NEW_CONST, src, "R2-constants")

# --- R3: HMM 実装ブロックを @dataclass の直前に注入 ---
OLD_DC = "\n\n@dataclass(frozen=True)\nclass FamilyConfig:"
src = sub(OLD_DC, HMM_BLOCK + "\n@dataclass(frozen=True)\nclass FamilyConfig:", src, "R3-hmm-block")

# --- R4: predict_hmm_drift を predict_warp_drift の直後に注入 ---
OLD_WARP_RET = "    return drift_warp.astype(np.float64)\n"
src = sub(OLD_WARP_RET, OLD_WARP_RET + PREDICT_HMM, src, "R4-predict-hmm")

# --- R5: main のアンカー構築を warp35 -> exp249 3-arm へ ---
OLD_ANCHOR = '''    warp_pred = predict_warp_drift(warp_asset_root, test_df, data_root)
    gate_anchor = ((1.0 - WARP_WEIGHT) * base_pred.astype(np.float64) + WARP_WEIGHT * warp_pred).astype(np.float64)
    print(
        f"[warp35-anchor] weight={WARP_WEIGHT} mean={float(np.mean(gate_anchor)):.6f} "
        f"std={float(np.std(gate_anchor)):.6f} "
        f"mean_abs_vs_full249={float(np.mean(np.abs(gate_anchor - base_pred))):.6f}",
        flush=True,
    )
    step = stamp("warp35_anchor", step)'''
NEW_ANCHOR = '''    warp_pred = predict_warp_drift(warp_asset_root, test_df, data_root)
    hmm_drift = predict_hmm_drift(test_df, data_root)
    gate_anchor = (
        W_F249 * base_pred.astype(np.float64)
        + W_WARP * warp_pred.astype(np.float64)
        + W_HMM * hmm_drift.astype(np.float64)
    ).astype(np.float64)
    print(
        f"[exp249-anchor] w=(f249={W_F249},warp={W_WARP},hmm={W_HMM}) "
        f"mean={float(np.mean(gate_anchor)):.6f} std={float(np.std(gate_anchor)):.6f} "
        f"mean_abs_vs_full249={float(np.mean(np.abs(gate_anchor - base_pred))):.6f}",
        flush=True,
    )
    step = stamp("exp249_anchor", step)'''
src = sub(OLD_ANCHOR, NEW_ANCHOR, src, "R5-anchor")

# --- R6: [asset-warp] print ---
src = sub(
    'print(f"[asset-warp] root={warp_asset_root} weight={WARP_WEIGHT}", flush=True)',
    'print(f"[asset-warp] root={warp_asset_root} anchor_w=(f249={W_F249},warp={W_WARP},hmm={W_HMM})", flush=True)',
    src,
    "R6-asset-warp-print",
)

# --- R7: candidates dict のコメント ---
src = sub(
    "        # EXP2: key stays 'full249'; value is warp35 anchor.",
    "        # exp249-anchor: key stays 'full249'; value is exp249 3-arm blend (full249+WARP+HMM).",
    src,
    "R7-candidates-comment",
)

# --- R8: main の print ラベル ---
src = sub(
    'f"[exp2-scheme2-warp35-modelb] mode={TOP4_ANCHOR_MODE} candidates={TOP4_CANDIDATES} "',
    'f"[exp249-anchor-scheme2-modelb] mode={TOP4_ANCHOR_MODE} candidates={TOP4_CANDIDATES} "',
    src,
    "R8-main-print-label",
)

# --- R9: summary の recipe / cv ---
src = sub(
    '''        "semantic_local_cv_rmse": 7.101739,
        "semantic_recipe": "EXP2 strict Scheme2 + warp35-anchor + ModelB-v2",''',
    '''        "semantic_local_cv_rmse": None,
        "semantic_recipe": "exp249 3-arm anchor (full249+WARP+HMM) + strict Scheme2 gate (4-way, no ModelB-v2)",''',
    src,
    "R9-summary-recipe",
)

# --- R10: summary の warp_weight -> anchor_weights + hmm_cfg ---
src = sub(
    '''            "posterior_anchor": "full249_key_warp35_value",
            "warp_weight": WARP_WEIGHT,''',
    '''            "posterior_anchor": "full249_key_exp249_3arm_value",
            "anchor_weights": {"full249": W_F249, "warp": W_WARP, "hmm": W_HMM},
            "hmm_cfg": HMM_CFG,''',
    src,
    "R10-summary-params",
)

# ---------------------------------------------------------------------------
# 3) B案: modelb_v2 候補と member/modelb アセット依存を main から除去
#    (predict_modelb_v2_drift 等の def は dead code として残すが呼ばれない)
# ---------------------------------------------------------------------------
# M1: 候補プールから modelb_v2 を外す(4候補)
src = sub(
    'TOP4_CANDIDATES = ("sg_prop", "upf_sg_modelb", "upf_level", "modelb_v2", "full249")',
    'TOP4_CANDIDATES = ("sg_prop", "upf_sg_modelb", "upf_level", "full249")',
    src,
    "M1-candidates-const",
)

# M2: main の member/modelb アセット解決を削除
src = sub(
    '''    warp_asset_root = find_warp_asset_root()
    member_asset_root = find_member_asset_root()
    modelb_asset_root = find_modelb_asset_root()
    upf_sg_modelb_manifest = json.loads((upf_sg_modelb_asset_root / "manifest.json").read_text(encoding="utf-8"))
    upf_sg_modelb_features = json.loads((upf_sg_modelb_asset_root / "feature_columns.json").read_text(encoding="utf-8"))
    upf_sg_modelb_dir = ensure_upf_sg_modelb_dir(upf_sg_modelb_asset_root)
    modelb_manifest = json.loads((modelb_asset_root / "manifest.json").read_text(encoding="utf-8"))''',
    '''    warp_asset_root = find_warp_asset_root()
    upf_sg_modelb_manifest = json.loads((upf_sg_modelb_asset_root / "manifest.json").read_text(encoding="utf-8"))
    upf_sg_modelb_features = json.loads((upf_sg_modelb_asset_root / "feature_columns.json").read_text(encoding="utf-8"))
    upf_sg_modelb_dir = ensure_upf_sg_modelb_dir(upf_sg_modelb_asset_root)''',
    src,
    "M2-asset-resolution",
)

# M3: [asset-modelb] print を削除(先行の [asset-warp] print は R6 で置換済み・不変)
src = sub(
    '''
    print(
        f"[asset-modelb] root={modelb_asset_root} recipe={modelb_manifest.get('recipe')} "
        f"cv={modelb_manifest.get('local_cv_rmse')} member={member_asset_root}",
        flush=True,
    )''',
    "",
    src,
    "M3-asset-modelb-print",
)

# M4: modelb_v2_drift の推論呼び出しを削除
src = sub(
    '''
    modelb_v2_drift = predict_modelb_v2_drift(
        test_df, data_root, base_pred, warp_pred, member_asset_root, modelb_asset_root
    )
    step = stamp("modelb_v2_predict", step)''',
    "",
    src,
    "M4-modelb-predict-call",
)

# M5: candidates 辞書から modelb_v2 を削除
src = sub(
    '        "modelb_v2": modelb_v2_drift,\n',
    "",
    src,
    "M5-candidates-dict",
)

# M6: summary の member/modelb アセットパスを削除
src = sub(
    '''        "member_asset_root": str(member_asset_root),
        "modelb_asset_root": str(modelb_asset_root),
''',
    "",
    src,
    "M6-summary-fields",
)

# 残存参照が無いことを最終確認
assert "WARP_WEIGHT" not in src, "🔴 WARP_WEIGHT の参照が残っている"
assert "predict_hmm_drift" in src and "run_batch_cuda" in src and "def _prep(" in src
# B案: main 側に member/modelb の呼び出し・使用が残っていないこと(def は dead code として残る)
assert "member_asset_root = find_member_asset_root()" not in src, "🔴 member 解決が残っている"
assert "modelb_asset_root = find_modelb_asset_root()" not in src, "🔴 modelb 解決が残っている"
assert '"modelb_v2": modelb_v2_drift' not in src, "🔴 candidates に modelb_v2 が残っている"
assert "modelb_v2_drift = predict_modelb_v2_drift" not in src, "🔴 modelb_v2 推論呼び出しが残っている"
assert 'TOP4_CANDIDATES = ("sg_prop", "upf_sg_modelb", "upf_level", "full249")' in src

OUT_PATH.write_text(src, encoding="utf-8")
print(f"[build] wrote {OUT_PATH} ({len(src.splitlines())} lines)")
