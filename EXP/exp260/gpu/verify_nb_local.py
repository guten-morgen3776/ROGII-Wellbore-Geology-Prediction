"""exp260: 生成した Kaggle NB の **GPU 不要な部分**をローカルで実行して検証する。

Kaggle 往復を1回減らすのが目的。検証するのは:
  1. cut 再生成が cut_info.npz と完全一致するか(=577MB を上げない仕掛けの正しさ)
  2. NB 内の prep_from_frames が pf_common.prep_well と一致するか
  3. cut 側 prep(メモリ上で TVT_input を NaN 化)が、ローカルで CSV 材料化した
     cut_wells 由来の prep と一致するか ★これが本命(NB は CSV を書かないので)
  4. NB のセルが構文として妥当か(py_compile)

GPU が要る部分(PF/HMM カーネル)は当然ここでは検証できない。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP260 = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(EXP260, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp160"))
sys.path.insert(0, EXP260)

import pf_common  # noqa: E402
import prep_cuts  # noqa: E402

NB = os.path.join(HERE, "exp260_gpu_features.ipynb")
TRAIN_DIR = pf_common.train_dir()
CUT_DIR = os.path.join(EXP260, "cut_wells")
N_CHECK = int(os.environ.get("N_CHECK", "60"))


def nb_cells(path):
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    return ["\n".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def extract_prep_from_frames(cells):
    """NB の prep セルから prep_from_frames の定義だけを取り出して exec する。"""
    src = next(c for c in cells if "def prep_from_frames" in c)
    start = src.index("def prep_from_frames")
    end = src.index("# ---- ★prep_from_frames")
    ns = {"np": np, "pd": pd}
    exec(compile(src[start:end], "<nb prep_from_frames>", "exec"), ns)
    return ns["prep_from_frames"]


def main():
    cells = nb_cells(NB)
    print(f"NB code cells = {len(cells)}")

    # ---- 4. 構文チェック ---------------------------------------------------
    for i, c in enumerate(cells):
        try:
            compile(c, f"<cell{i}>", "exec")
        except SyntaxError as e:
            print(f"*** cell{i} 構文エラー: {e}")
            sys.exit(1)
    print("[gate] 全セル構文 OK ✅")

    wids = sorted({f.split("__")[0] for f in os.listdir(TRAIN_DIR)
                   if f.endswith("__horizontal_well.csv")})[:N_CHECK]
    print(f"検証対象 {len(wids)} 井")

    # ---- 1. cut 再生成の一致 -----------------------------------------------
    ci = np.load(os.path.join(EXP260, "cut_info.npz"), allow_pickle=True)
    ref_k = {str(w): int(k) for w, k in zip(ci["wids"], ci["k"])}
    ref_row = {str(w): int(r) for w, r in zip(ci["wids"], ci["cut_row"])}
    mism = []
    regen = {}
    for wid in wids:
        hw = pd.read_csv(os.path.join(TRAIN_DIR, f"{wid}__horizontal_well.csv"))
        cal = prep_cuts.cal_indices(hw)
        ks = prep_cuts.lateral_split_ks(hw, cal, len(cal), 1, 20)
        if not ks:
            continue
        regen[wid] = (int(ks[0]), int(cal[ks[0]]))
        if wid in ref_k and (ref_k[wid] != regen[wid][0] or ref_row[wid] != regen[wid][1]):
            mism.append(wid)
    print(f"[gate] cut 再生成: {len(regen)} 井, 不一致 {len(mism)} "
          f"{'✅ 完全一致' if not mism else '*** ' + str(mism[:5])}")
    assert not mism

    # ---- 2/3. prep 一致 ----------------------------------------------------
    prep_from_frames = extract_prep_from_frames(cells)
    KEYS_ARR = ("md_v", "z_v", "gr_v", "tw_tvt", "tw_gr", "true")
    KEYS_SCL = ("gs", "last_tvt", "last_Z", "last_MD", "ir", "lo", "hi", "n")

    n_orig = n_cut = 0
    for wid in wids:
        hw, tw = pf_common.load_well(wid, TRAIN_DIR)
        a = pf_common.prep_well(wid, TRAIN_DIR)
        b = prep_from_frames(wid, hw, tw)
        if a is None:
            continue
        for k in KEYS_ARR:
            assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), f"orig {wid}/{k}"
        for k in KEYS_SCL:
            assert a[k] == b[k], f"orig {wid}/{k}: {a[k]} vs {b[k]}"
        n_orig += 1

        # ★本命: NB のメモリ上 truncate が、ローカルの CSV 材料化と一致するか
        if wid in regen and os.path.exists(os.path.join(CUT_DIR, f"{wid}__horizontal_well.csv")):
            hw_mem = hw.copy()
            hw_mem.loc[hw_mem.index >= regen[wid][1], "TVT_input"] = np.nan
            bm = prep_from_frames(wid, hw_mem, tw)
            ad = pf_common.prep_well(wid, CUT_DIR)      # ローカル CSV 経由
            if ad is None or bm is None:
                continue
            for k in KEYS_ARR:
                assert np.array_equal(np.asarray(ad[k]), np.asarray(bm[k])), f"cut {wid}/{k}"
            for k in KEYS_SCL:
                assert ad[k] == bm[k], f"cut {wid}/{k}: {ad[k]} vs {bm[k]}"
            n_cut += 1

    print(f"[gate] prep_from_frames == pf_common.prep_well   orig {n_orig} 井 ✅")
    print(f"[gate] ★NB メモリ truncate == ローカル CSV 材料化  cut {n_cut} 井 ✅")
    print("\nGPU 不要な部分は全て一致。残るは PF/HMM カーネル(Kaggle T4 で実行)。")


if __name__ == "__main__":
    main()
