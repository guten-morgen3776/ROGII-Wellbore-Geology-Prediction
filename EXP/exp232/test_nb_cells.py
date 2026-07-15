"""
exp232 — 生成 .ipynb の **セル配線** をローカルで縮小リハーサルする(手書き転記バグ検出)。
exp180/test_nb_cells.py と同じ趣旨。test_local.py が「部品の正しさ」を見るのに対し、
ここは「NB のセルを順に exec して通るか(変数名/順序/フラグ/図)」を見る。

縮小の仕方:
  - COMP_DIR → ローカル input/ 、LIB_DIR/TMP_DIR/OUT_DIR → 一時ディレクトリ
  - 井戸を 12 井に限定、U2Net の epochs を 2 に、GPU likpf は CUDASIM が遅すぎるのでスタブ
    (実 CUDA コードパスは test_local.py の T6 が CUDASIM で通し済)
  - CPU likpf(control アーム)は **本物**を回す(12井 × 8.3s / 4proc ≈ 30秒)

Run: NUMBA_ENABLE_CUDASIM=1 EXP/exp008/.venv/bin/python EXP/exp232/test_nb_cells.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("NUMBA_ENABLE_CUDASIM", "1")   # cell3 の GPU チェックを通すため
os.environ.setdefault("EXP180_TPB", "32")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NB = HERE / "exp232_gpu_likpf_u2net_cv.ipynb"
N_WELLS = 12
EPOCHS = 2


def main():
    tmp = Path(tempfile.mkdtemp(prefix="exp232_nb_"))
    nb = json.load(open(NB))
    code = [("".join(c["source"]), c["cell_type"]) for c in nb["cells"]]
    assert [t for _, t in code] == ["markdown"] + ["code"] * 9, "セル構成が想定と違う"

    for i, (src, t) in enumerate(code):
        if t == "code":
            compile(src, f"cell{i}", "exec")
    print(f"✅ 全 {len(code)-1} コードセルが compile() OK")

    G = {"__name__": "__main__"}

    # ---- cell1: パス設定(ローカル向けに置換) ----
    c1 = code[1][0]
    c1 = c1.replace('COMP_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"',
                    f'COMP_DIR = "{ROOT / "input"}"')
    c1 = c1.replace('LIB_DIR  = "/kaggle/working/exp232_lib"', f'LIB_DIR  = "{tmp / "lib"}"')
    c1 = c1.replace('TMP_DIR  = "/kaggle/temp/exp232"', f'TMP_DIR  = "{tmp / "tmp"}"')
    c1 = c1.replace('OUT_DIR  = "/kaggle/working/exp232"', f'OUT_DIR  = "{tmp / "out"}"')
    c1 = c1.replace("RUN_E160_ARM  = False", "RUN_E160_ARM  = False")
    print("\n── cell1 (paths) ──")
    exec(c1, G)

    print("\n── cell2 (write libs + import) ──")
    exec(code[2][0], G)

    print("\n── cell3 (GPU check, CUDASIM) ──")
    exec(code[3][0], G)

    # ---- 縮小: 12井 / epochs=2 / GPU likpf はスタブ ----
    X, U = G["X"], G["U"]
    wids12 = sorted(p.stem.replace("__horizontal_well", "")
                    for p in (ROOT / "input/train").glob("*__horizontal_well.csv"))[:N_WELLS]
    _orig_build = X.build_base_features
    X.build_base_features = lambda td, **kw: _orig_build(td, **{**kw, "only_wids": wids12,
                                                                "cache_path": None})

    def _gpu_via_cpu_twin(wids, **kw):
        """CUDASIM は 128seed×全eval が現実的でないので、GPU likpf の代わりに
        **その CPU 双子(exp160 正準 PF = pf_numba_diag)** を回す。
        → likpf の値は本物 = ゲート(corr>=0.5 / 非likpf bit 一致)が実弾で効く。
        実 CUDA カーネル自体の疎通は test_local.py の T6(CUDASIM)が担保。"""
        print("[gpu-likpf/CPU-TWIN] CUDASIM 代替: exp160 正準 CPU PF で likpf を計算")
        return X.compute_likpf_e160(ROOT / "input/train", wids)
    X.compute_likpf_gpu = _gpu_via_cpu_twin

    _orig_train = X.train_cv

    def _small_train(wd31, tag, out_dir, **kw):
        cfg = U.TrainConfig()
        U.TrainConfig = lambda: type(cfg)(epochs=EPOCHS, patience=EPOCHS)  # 2 epoch
        try:
            return _orig_train(wd31, tag, out_dir, **kw)
        finally:
            U.TrainConfig = type(cfg)
    X.train_cv = _small_train

    for i, name in [(4, "pass1 features"), (5, "pass2 GPU likpf + gates"),
                    (6, "pass3 train GPU arm"), (7, "pass4 control arm"),
                    (8, "e160 arm (off)"), (9, "report + figure")]:
        print(f"\n── cell{i} ({name}) ──")
        exec(code[i][0], G)

    res = G["res"]
    png = Path(G["OUT_DIR"]) / "exp232_cv.png"
    ok = ("gpu" in res and "ctrl" in res and png.exists()
          and (Path(G["OUT_DIR"]) / "gpu_likpf" / "fold0.pt").exists()
          and (Path(G["OUT_DIR"]) / "summary_all.json").exists())
    print("\n" + "=" * 70)
    print(f"  arms trained : {list(res)}")
    print(f"  figure       : {png.exists()}  ({png})")
    print(f"  fold weights : {(Path(G['OUT_DIR']) / 'gpu_likpf' / 'fold0.pt').exists()}")
    shutil.rmtree(tmp, ignore_errors=True)
    if not ok:
        print("❌ NB セル通し実行に欠落あり")
        sys.exit(1)
    print("✅ NB セル通し実行 OK(12井/2epoch の縮小版) — 配線に転記バグなし")


if __name__ == "__main__":
    main()
