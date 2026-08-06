"""exp296/exp297 deploy 共通 — **C354 アーム**をエンジンに差し込むためのパッチ部品。

C354 = yiyu `FG2_NUPF_A2_M2`(354特徴 LightGBM 5fold)。**old/CV609 版の重みが手元にある**
(`yiyu_/ROGII_CV609_D_REPRO_PACKAGE_20260729/deployment/assets/`、必要69ファイル欠落0)。

★移植は yiyu の staged kernel `rogii-cv610-strict-d-geo5-v002.py` の該当ブロックに忠実。
  上流4ドリフト = warp(yiyu版) / **hmm(我々の `hmm_d` を流用)** / stride / m2(yiyu版)。
  hmm を我々ので代用してよい根拠: 彼らの kernel の HMM 設定は
  `step=0.20 n_rates=41 rate_span=0.10 sig_r=0.002 sig_p=0.02 mom=0.998 lam=1.0 gauss/std`
  = コメントに「exp224 CV=11.05 の構成」とあり **我々の `compute_hmm_exp224_drift` と同一**
  (OOF 実測 ρ=1.000 / 11.0443 vs 11.0444)。

★モジュール名衝突の扱い(2026-08-04 に実ファイルで確認):
  - `m2_arm`      … exp283 版がエンジンで import 済み → **明示パス + 一意名**でロード
  - `deploy_warp` … 我々の e207 WARP が import 済み → 同上
  - `upf_torch_deploy` … exp289 の upload と **sha256 バイト一致**なので衝突しても無害
  - `public_xgb_train19_source` … yiyu の `a2_deploy._import_source` が
    `sys.modules.pop(name)` してから明示パスで再ロードするので競合しない。
    ただし `os.environ["DATA_DIR"]/MODE/feature_env` を書き換えるため、
    **本ブロックは全特徴生成の後(= `arms` 組み立ての直前)に置く**。
"""
from __future__ import annotations

# --------------------------------------------------------------------- config
CONFIG_ANCHOR = '# ---- 各資産 ----'
CONFIG_ADD = '''# ---- ★C354(yiyu FG2_NUPF_A2_M2, old/CV609 版)の4資産 ----
C354_ROOT = Path("/kaggle/input/rogii-yiyu-c354-assets")
_C354_LOCAL = Path("{repo}/yiyu_/ROGII_CV609_D_REPRO_PACKAGE_20260729/deployment/assets")
if not C354_ROOT.exists() and _C354_LOCAL.exists():
    C354_ROOT = _C354_LOCAL
C354_A2   = C354_ROOT / "rogii-full249-a2-geo5-deploy-assets-v001"
C354_FG2  = C354_ROOT / "rogii-fg2-nupf-geo5-deploy-assets-v001"
C354_D    = C354_ROOT / "rogii-cv609-d-geo5-deploy-assets-v001"
C354_WARP = C354_ROOT / "rogii-physical5fold-warp-arm-v001"

# ---- 各資産 ----'''

# ★_CFG dict と存在チェックのアンカーは土台(exp292 / exp293)で文言が違う。
#   exp293 は `"M2_LIB": M2_LIB` と M2_LIB のチェック行を足しているので、両方に対応する。
#   2026-08-05: exp297 で exp292 版アンカーを使ってしまい `KeyError: 'M2_LIB'` を Kaggle で踏んだ。
CFG_DICT_ANCHORS = (
    '    "UPF_CODE": UPF_CODE, "TABM_ASSET": TABM_ASSET, "M2_LIB": M2_LIB,\n}}',   # exp293 土台
    '    "UPF_CODE": UPF_CODE, "TABM_ASSET": TABM_ASSET,\n}}',                     # exp292 土台
)
CFG_DICT_TAIL = ('    "C354_A2": C354_A2, "C354_FG2": C354_FG2,\n'
                 '    "C354_D": C354_D, "C354_WARP": C354_WARP,\n}}')

CHECKS_ANCHORS = (
    '           ("M2_LIB", M2_LIB), ("  m2_arm.py", M2_LIB / "m2_arm.py")]',        # exp293 土台
    '           ("  tabm s43 fold4", TABM_ASSET / "tabm_s43_fold4.pt")]',           # exp292 土台
)
CHECKS_TAIL = '''
           ("C354_A2", C354_A2), ("  full249 f0", C354_A2 / "full249_models" / "model_fold0.txt"),
           ("  a2 f4", C354_A2 / "a2_models" / "model_fold4.txt"),
           ("  imputers f0", C354_A2 / "imputers" / "imputers_fold0.joblib"),
           ("  stride f0", C354_A2 / "stride_models" / "fold0.txt"),
           ("  stride index", C354_A2 / "stride_surface_index.npz"),
           ("C354_FG2", C354_FG2), ("  marker f0", C354_FG2 / "marker_models" / "marker_fold0.txt"),
           ("  surface f4", C354_FG2 / "surface_models" / "surface_fold4.npz"),
           ("  struct cloud", C354_FG2 / "upf_struct_cloud.npz"),
           ("C354_D", C354_D), ("  c354 f0", C354_D / "fg2_nupf_a2_m2_models" / "model_fold0.txt"),
           ("  c354 f4", C354_D / "fg2_nupf_a2_m2_models" / "model_fold4.txt"),
           ("  m2_arm.py", C354_D / "m2_arm.py"),
           ("C354_WARP", C354_WARP), ("  warp bundle", C354_WARP / "warp_raw_bundle.pt")]'''

# --------------------------------------------------------------------- engine
ENGINE_BLOCK = '''    # ========================================================================
    # ★C354(yiyu FG2_NUPF_A2_M2, old/CV609 版)アーム
    #   単体 773CV 6.9563(strict 版 6.9715 と ρ0.990。手元にあるのは old の重み)
    #   上流: warp(yiyu) / hmm(★我々の hmm_d) / stride / m2(yiyu) → 5fold LGBM 平均
    #   ⚠ `m2_arm` と `deploy_warp` はエンジン側と名前が衝突するので一意名でロードする
    # ========================================================================
    import importlib.util as _iluC
    import sys as _sysC

    def _load_named_c354(_path, _name):
        _sp = _iluC.spec_from_file_location(_name, _path)
        _md = _iluC.module_from_spec(_sp)
        _sysC.modules[_name] = _md
        _sp.loader.exec_module(_md)
        return _md

    _cA2, _cFG2 = Path(cfg["C354_A2"]), Path(cfg["C354_FG2"])
    _cD, _cW = Path(cfg["C354_D"]), Path(cfg["C354_WARP"])
    _croot = Path(data_root)
    # ★`upf_torch_deploy` → `cv_runner._find_root()` が ROGII_ROOT を要求する
    #   (UPF ブロックで既に setdefault 済みのはずだが、順序が変わっても壊れないよう明示)
    import os as _osC
    _osC.environ.setdefault("ROGII_ROOT", str(_croot))
    _osC.environ.setdefault("DATA_DIR", str(_croot))
    _cids = test_df["id"].astype(str).to_numpy()
    _cwells = test_df["well"].astype(str).to_numpy()
    _t_c354 = time.time()

    # ★メモリ解放 — UPF10 sidecar は既に test_df に入っており、以降 UPF は使わない。
    #   `pf_torch_motion_prior_exact._STRUCT_CLOUD` は **3,783,989点の構造ドナー雲**を
    #   モジュールレベルで保持し続けるので、C354(自前で prepacked cloud を読む)の前に外す。
    #   2026-08-04: これを外さないと 16GB Mac のローカル e2e が STRIDE の LGB predict で
    #   シグナル kill された(トレースバック無し)。Kaggle は 30GB なので余裕はあるが、
    #   ピークを下げておく方が安全。
    import gc as _gcC
    _pfm = _sysC.modules.get("pf_torch_motion_prior_exact")
    if _pfm is not None:
        for _attr in ("_STRUCT_CLOUD", "_OFFSET_RGT_PACKS", "_TRUE_F_JUMP_STATS"):
            if hasattr(_pfm, _attr):
                setattr(_pfm, _attr, None)
    _freed = _gcC.collect()
    print(f"[c354] gc.collect -> {_freed} objects (UPF struct cloud を解放)", flush=True)

    # (a) yiyu M2 — 学習済み重みなし。train 773井からその場フィット
    _ym2 = _load_named_c354(_cD / "m2_arm.py", "yiyu_m2_arm")
    _ym2_fit = _ym2.fit(_croot, models=("M2",), exclude="loo", verbose=False)
    _ym2_map = {}
    for _hp in sorted((_croot / "test").glob("*__horizontal_well.csv")):
        _wid = _hp.name.split("__", 1)[0]
        _r = _ym2.predict(_ym2_fit, _hp, "M2")
        _ix = np.arange(_r["s"] + 1, _r["s"] + 1 + _r["n"], dtype=int)
        if len(_ix) != len(_r["drift"]):
            raise RuntimeError(f"C354/M2 row mismatch: {_wid}")
        _ym2_map.update({f"{_wid}_{int(_i)}": float(_v) for _i, _v in zip(_ix, _r["drift"])})
    _cm2 = np.asarray([_ym2_map.get(_v, np.nan) for _v in _cids], dtype=np.float32)
    if not np.isfinite(_cm2).all():
        raise RuntimeError(f"C354/M2 missing {int((~np.isfinite(_cm2)).sum())} rows")
    print(f"[c354:m2] mean={_cm2.mean():.6f} std={_cm2.std():.6f}", flush=True)

    # (b) STRIDE
    if str(_cA2) not in _sysC.path:
        _sysC.path.insert(0, str(_cA2))
    from stride_deploy import predict_stride as _pstride
    _cst = np.asarray(_pstride(_croot, _cA2, _cids), dtype=np.float32)
    if not np.isfinite(_cst).all():
        raise RuntimeError("C354/STRIDE に非有限値")
    print(f"[c354:stride] mean={_cst.mean():.6f} std={_cst.std():.6f}", flush=True)

    # (c) yiyu WARP(★我々の e207 WARP とは別物 ρ0.858)
    _ywp = _load_named_c354(_cW / "deploy_warp.py", "yiyu_deploy_warp")
    _ywp_m = _ywp.load_bundle(_cW / "warp_raw_bundle.pt", "cpu")
    _cwp = np.zeros(len(test_df), dtype=np.float32)
    for _wid in np.unique(_cwells):
        _hw = pd.read_csv(_croot / "test" / f"{_wid}__horizontal_well.csv")
        _tw = pd.read_csv(_croot / "test" / f"{_wid}__typewell.csv")
        _st = _ywp.build_gr_features_one(_hw, _tw)
        if _st is not None:
            _cwp[_cwells == _wid] = (
                _ywp.predict_ensemble(_ywp_m, _st, "cpu") - _st["last_tvt"]).astype(np.float32)
    print(f"[c354:warp] mean={_cwp.mean():.6f} std={_cwp.std():.6f}", flush=True)

    # (d) C354 本体(5 fold 平均)
    for _p in (_cFG2, _cD):
        if str(_p) not in _sysC.path:
            _sysC.path.insert(0, str(_p))
    from fg2_nupf_a2_m2_deploy import predict_fg2_nupf_a2_m2_geo5 as _pc354
    c354_d, _c354_paths = _pc354(
        _croot, _cA2, _cFG2, _cids,
        _cwp, np.asarray(hmm_d, np.float32), _cst, _cm2, model_asset=_cD)
    c354_d = np.asarray(c354_d, dtype=np.float32)
    if c354_d.shape != (len(test_df),):
        raise RuntimeError(f"c354_d の形が違う: {c354_d.shape} != {(len(test_df),)}")
    if not np.isfinite(c354_d).all():
        raise RuntimeError("c354_d に非有限値")
    print(f"[c354] total={time.time()-_t_c354:.1f}s mean={c354_d.mean():+.4f} std={c354_d.std():.4f} "
          f"p1={np.percentile(c354_d, 1):+.2f} p99={np.percentile(c354_d, 99):+.2f}", flush=True)
    t = stamp("c354_arm", t)

'''

# アームを組み立てる直前に差し込む(全特徴生成の後)
ENGINE_ANCHOR = '    arms = np.vstack(['


def apply(src: str, patches: list[tuple[str, str]]) -> str:
    """アンカーの一意性を検査してから置換する。"""
    for old, new in patches:
        n = src.count(old)
        if n != 1:
            raise SystemExit(f"アンカーが {n} 箇所(一意でない/見つからない):\n---\n{old[:220]}\n---")
        src = src.replace(old, new)
    return src


def _pick(src: str, anchors: tuple[str, ...]) -> str:
    """土台テンプレートに実在するアンカーを1つだけ選ぶ。"""
    hits = [a for a in anchors if src.count(a) == 1]
    if len(hits) != 1:
        raise SystemExit(f"CONFIG アンカーを一意に特定できない(hits={len(hits)}): {anchors[0][:80]}")
    return hits[0]


def config_patches(repo: str, tmpl: str) -> list[tuple[str, str]]:
    """`tmpl`(exp292 or exp293 の CONFIG_TMPL)に合わせたパッチ列を返す。"""
    a_cfg = _pick(tmpl, CFG_DICT_ANCHORS)
    a_chk = _pick(tmpl, CHECKS_ANCHORS)
    return [(CONFIG_ANCHOR, CONFIG_ADD.replace("{repo}", repo)),
            (a_cfg, a_cfg[:-3] + CFG_DICT_TAIL),                      # `\n}}` を差し替え
            (a_chk, a_chk[:-1] + "," + CHECKS_TAIL)]                  # 末尾 `]` を差し替え


ATTACH_ROWS = """| ★**`rogii-yiyu-c354-assets`** | `/kaggle/input/rogii-yiyu-c354-assets` | ★**新規**。\
`yiyu_/ROGII_CV609_D_REPRO_PACKAGE_20260729/deployment/assets/` の**4ディレクトリ**をそのまま上げる\
(`rogii-full249-a2-geo5-deploy-assets-v001` 132MB / `rogii-fg2-nupf-geo5-deploy-assets-v001` 177MB / \
`rogii-cv609-d-geo5-deploy-assets-v001` 47MB / `rogii-physical5fold-warp-arm-v001` 9.2MB = **計 365MB**)。\
★GSN v3.1/v3.51 の2つは**上げない**(我々は自前の CNN-SDF を使う) |"""
