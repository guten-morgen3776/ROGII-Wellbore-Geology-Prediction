"""
exp008: 公開NB の特徴生成(cell4)を local 並列実行用モジュール nbcore.py に組み立てる。

- cell4(numba予測子 + FormationPlaneKNN/DenseANCCImputer + build_well)をそのまま再利用。
- モジュール import 時に FI/DI を作らない(worker 再import で再読込しないため)→ run.py で構築し
  Pool initializer で各 worker の global に注入。
- FormationCloudPlane(exp007 検証済 12.29)を挿入、build_well に USE_CLOUD ゲートで cloud 特徴を追加。
- build_dataset を multiprocessing.Pool(spawn)版に置換 → 坑井単位で真の並列(10コア)。
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "pub_nb" / "9-251-rogii-wellbore-geology-prediction-dwt-based.ipynb"
CLASS_FILE = ROOT / "EXP" / "exp007" / "formation_cloud_plane.py"
DST = HERE / "nbcore.py"


def cell_src(cells, needle):
    for c in cells:
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if needle in s:
            return s
    raise RuntimeError(f"cell with {needle!r} not found")


def cloud_class():
    txt = CLASS_FILE.read_text()
    block = txt[txt.index("CP_K = "):]      # 定数+_rmse+クラス
    return block.replace("_rmse", "_cp_rmse")


HEADER = '''"""
exp008 nbcore — 公開NB の特徴生成を local 並列(arm64 venv, numba)で動かすモジュール。
build_well は NB と同一処理 + FormationCloudPlane(cloud平面)を USE_CLOUD で切替。
build_dataset_parallel が multiprocessing.Pool(spawn) で坑井並列。
FI/DI/CP は import 時に作らない(run.py で構築 → Pool initializer で worker に注入)。
"""
import os
import warnings
import multiprocessing
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.signal import savgol_filter
from numba import njit, prange

warnings.filterwarnings("ignore")

IS_KAGGLE = Path("/kaggle").exists()
_ROOT = Path(__file__).resolve().parents[2]


class CFG:
    dataset_path = (Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction")
                    if IS_KAGGLE else _ROOT / "input")


# worker が参照する global(Pool initializer で設定)
_FI = None
_DI = None
_CP = None
USE_CLOUD = True

'''

PARALLEL = '''

# =============================================================================
# 並列 build(multiprocessing.Pool spawn)。imputer は initializer で一度だけ注入。
# =============================================================================
def _init_worker(fi, di, cp, use_cloud):
    global _FI, _DI, _CP, USE_CLOUD
    _FI, _DI, _CP, USE_CLOUD = fi, di, cp, use_cloud


def build_dataset_parallel(paths, is_train, FI, DI, CP, use_cloud=True, n_jobs=10):
    args = [(str(p),
             str(p.parent / f'{p.stem.replace("__horizontal_well", "")}__typewell.csv'),
             is_train)
            for p in paths
            if (p.parent / f'{p.stem.replace("__horizontal_well", "")}__typewell.csv').exists()]
    if n_jobs <= 1:
        _init_worker(FI, DI, CP, use_cloud)
        res = [build_well(hp, tp, it) for hp, tp, it in args]
    else:
        ctx = mp.get_context("spawn")
        cs = max(1, len(args) // (n_jobs * 4))
        with ctx.Pool(n_jobs, initializer=_init_worker,
                      initargs=(FI, DI, CP, use_cloud)) as pool:
            res = pool.starmap(build_well, args, chunksize=cs)
    parts = [r for r in res if r is not None]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
'''


def main():
    nb = json.loads(SRC.read_text())
    cells = nb["cells"]
    cell4 = cell_src(cells, "def build_well(")

    # part_A = cell4 の先頭〜(FI/DI 構築ブロックの直前)
    a_end = cell4.index('hw_paths = sorted((CFG.dataset_path / "train")')
    part_A = cell4[:a_end]

    # FI/DI 構築ブロックを飛ばして part_B(ANCH_OFFS〜build_dataset)を取得
    b_start = cell4.index("_FI = FI; _DI = DI") + len("_FI = FI; _DI = DI")
    part_B = cell4[b_start:]

    # --- part_B への編集 ---
    # E3: build_well の global に _CP, USE_CLOUD
    assert part_B.count("    global _FI, _DI") == 1
    part_B = part_B.replace("    global _FI, _DI", "    global _FI, _DI, _CP, USE_CLOUD")

    # E4: feats 構築直後に cloud 特徴を USE_CLOUD ゲートでマージ
    assert part_B.count("    result = pd.DataFrame(feats)") == 1
    merge = (
        "    if USE_CLOUD and _CP is not None:\n"
        "        _cpf = _CP.well_features(hw, wid, is_train)\n"
        "        if _cpf is not None:\n"
        "            for _k, _v in _cpf.items():\n"
        "                feats[_k] = _v\n"
    )
    part_B = part_B.replace("    result = pd.DataFrame(feats)", merge + "    result = pd.DataFrame(feats)")

    # E5: 旧 build_dataset(Parallel threads)を削除(末尾の関数定義を切り落とす)
    bd = part_B.index("def build_dataset(paths, is_train, label):")
    part_B = part_B[:bd].rstrip() + "\n"

    nbcore = HEADER + part_A + "\n\n" + cloud_class() + "\n\n" + part_B + PARALLEL
    DST.write_text(nbcore)
    print(f"[exp008] wrote {DST}  ({len(nbcore)} chars, {nbcore.count(chr(10))} lines)")


if __name__ == "__main__":
    main()
