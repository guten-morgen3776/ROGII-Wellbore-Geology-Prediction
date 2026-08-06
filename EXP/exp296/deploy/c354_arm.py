"""C354(FG2_NUPF_A2_M2, **old/CV609 版**)の test 推論を1関数にまとめる。

yiyu の staged kernel `rogii-cv610-strict-d-geo5-v002.py` の該当ブロックを**忠実に移植**したもの。
資産は `yiyu_/ROGII_CV609_D_REPRO_PACKAGE_20260729/deployment/assets/` に全て同梱されている
(検証: [verify_c354_assets.py](verify_c354_assets.py) = 必要69ファイル欠落0)。

    ids ──┬─ drift_m2      (m2_arm: 773 train 井からその場フィット)
          ├─ drift_stride  (stride_deploy.predict_stride)
          ├─ drift_warp    (deploy_warp: yiyu の warp_raw_bundle.pt)
          └─ drift_hmm     (★呼び出し側から渡す = 我々のエンジンの HMM を流用)
                └→ predict_fg2_nupf_a2_m2_geo5(...) → drift_c354

★yiyu の Kaggle 実行ログ(3井 visible test)に残る期待値をゲートにできる:
    [M2]     mean=-0.832784 std=7.129217
    [STRIDE] mean=-2.502622 std=10.203408
    [FG2_NUPF_A2] fold0 -1.337290 / fold1 -1.093384 / fold2 -0.765221 / fold3 -0.572362 / fold4 -0.577213
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# yiyu の実行ログ(3井 visible test)に残る期待値
GATE_M2 = (-0.832784, 7.129217)
GATE_STRIDE = (-2.502622, 10.203408)
GATE_C354_FOLD_MEAN = (-1.337290, -1.093384, -0.765221, -0.572362, -0.577213)


def _sys_path(p: Path) -> None:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def build_test_index(comp_dir: Path) -> pd.DataFrame:
    """提出行(TVT_input が NaN の行)を well 昇順で作る。kernel と同一実装。"""
    rows = []
    for hpath in sorted((Path(comp_dir) / "test").glob("*__horizontal_well.csv")):
        well = hpath.name.split("__")[0]
        hw = pd.read_csv(hpath, usecols=["TVT_input"])
        values = pd.to_numeric(hw["TVT_input"], errors="coerce").to_numpy(float)
        known = np.isfinite(values)
        last = float(values[known][-1])
        rows.extend({"id": f"{well}_{int(i)}", "well": well, "last_tvt": last}
                    for i in np.flatnonzero(~known))
    return pd.DataFrame(rows)


def predict_m2_yiyu(comp_dir: Path, d_asset: Path, ids: np.ndarray) -> np.ndarray:
    """yiyu の M2 アーム(m2_arm.py)。学習済み重みを持たず 773 train 井からその場フィット。"""
    _sys_path(Path(d_asset))
    import m2_arm  # noqa: PLC0415

    t0 = time.time()
    fit = m2_arm.fit(Path(comp_dir), models=("M2",), exclude="loo", verbose=False)
    m2_map: dict[str, float] = {}
    for hpath in sorted((Path(comp_dir) / "test").glob("*__horizontal_well.csv")):
        wid = hpath.name.split("__", 1)[0]
        res = m2_arm.predict(fit, hpath, "M2")
        idx = np.arange(res["s"] + 1, res["s"] + 1 + res["n"], dtype=int)
        if len(idx) != len(res["drift"]):
            raise RuntimeError(f"M2 row mismatch: {wid}")
        m2_map.update({f"{wid}_{int(i)}": float(v) for i, v in zip(idx, res["drift"])})
    out = np.asarray([m2_map.get(v, np.nan) for v in ids], dtype=np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError(f"M2 missing rows: {int((~np.isfinite(out)).sum())}")
    print(f"[M2] total={time.time()-t0:.2f}s mean={out.mean():.6f} std={out.std():.6f}", flush=True)
    return out


def predict_stride_yiyu(comp_dir: Path, a2_asset: Path, ids: np.ndarray) -> np.ndarray:
    _sys_path(Path(a2_asset))
    from stride_deploy import predict_stride  # noqa: PLC0415

    t0 = time.time()
    out = np.asarray(predict_stride(Path(comp_dir), Path(a2_asset), ids), dtype=np.float32)
    print(f"[STRIDE] total={time.time()-t0:.2f}s mean={out.mean():.6f} std={out.std():.6f}", flush=True)
    return out


def predict_warp_yiyu(comp_dir: Path, warp_asset: Path, test_df: pd.DataFrame,
                      device: str = "cpu") -> np.ndarray:
    """yiyu の WARP(strict replay bundle)。★我々の exp207 WARP とは別物(ρ 0.858)。"""
    _sys_path(Path(warp_asset))
    import deploy_warp as warp  # noqa: PLC0415

    t0 = time.time()
    models = warp.load_bundle(Path(warp_asset) / "warp_raw_bundle.pt", device)
    wells = test_df["well"].astype(str).to_numpy()
    out = np.zeros(len(test_df), dtype=np.float32)
    for wid in np.unique(wells):
        hw = pd.read_csv(Path(comp_dir) / "test" / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(Path(comp_dir) / "test" / f"{wid}__typewell.csv")
        state = warp.build_gr_features_one(hw, tw)
        if state is not None:
            pred = warp.predict_ensemble(models, state, device)
            out[wells == wid] = (pred - state["last_tvt"]).astype(np.float32)
    print(f"[warp:yiyu] total={time.time()-t0:.2f}s mean={out.mean():.6f} std={out.std():.6f}", flush=True)
    return out


def predict_c354(comp_dir: Path, a2_asset: Path, fg2_asset: Path, d_asset: Path,
                 ids: np.ndarray, drift_warp: np.ndarray, drift_hmm: np.ndarray,
                 drift_stride: np.ndarray, drift_m2: np.ndarray) -> np.ndarray:
    """C354 本体。5 fold の LightGBM を平均する(deploy コードの内部で実施)。"""
    # ★`upf_torch_deploy` → `cv_runner._find_root()` が ROGII_ROOT を要求する
    #   (NB のエンジンは UPF ブロックで既に setdefault 済みだが、単体実行では未設定)
    os.environ.setdefault("ROGII_ROOT", str(Path(comp_dir)))
    os.environ.setdefault("DATA_DIR", str(Path(comp_dir)))
    _sys_path(Path(a2_asset))
    _sys_path(Path(fg2_asset))
    _sys_path(Path(d_asset))
    from fg2_nupf_a2_m2_deploy import predict_fg2_nupf_a2_m2_geo5  # noqa: PLC0415

    t0 = time.time()
    drift, _ = predict_fg2_nupf_a2_m2_geo5(
        Path(comp_dir), Path(a2_asset), Path(fg2_asset), np.asarray(ids, dtype=object),
        np.asarray(drift_warp, np.float32), np.asarray(drift_hmm, np.float32),
        np.asarray(drift_stride, np.float32), np.asarray(drift_m2, np.float32),
        model_asset=Path(d_asset),
    )
    drift = np.asarray(drift, dtype=np.float32)
    print(f"[C354] total={time.time()-t0:.2f}s mean={drift.mean():.6f} std={drift.std():.6f}", flush=True)
    return drift
