"""
exp235: 生成した sweep NB を **ローカルで実際に実行して**検証する(GPU 無しでも駆動部は全部通せる)。

方法: NB のコードセルを順に exec し、CUDA エンジン `run_batch_cuda` だけを
**torch-CPU 版 `_fb_torch_batch`**(exp224 で CPU numba と CV等価を実証済)に差し替える。
→ prep-per-bucket / バケット化 / config ループ / npz 保存 / pooled 集計 / per-well RMSE /
   RESUME / 時間ガード / サマリCSV を、実データ(input/train)で end-to-end 検証できる。

さらに 3 つの正しさゲート:
  G1. base config の pooled が **numba CPU 参照(hmm2_cpu.run_hmm2)と一致**(同じ井集合で)。
  G2. config を変える(lam1.5)と予測が実際に変わる(= cfg が engine まで届いている)。
  G3. RESUME が既存 npz をスキップする。

  ../exp008/.venv/bin/python verify_nb_local.py
"""
import os, sys, json, shutil, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP224 = os.path.join(ROOT, "EXP", "exp224")
sys.path.insert(0, EXP224)

NB = os.path.join(HERE, "sweep_exp235_hmm_nb.ipynb")
TMP = os.path.join(HERE, "_verify_out")
# ★テスト井は「span が食い違う井」を必ず含める。
#   wells[:5] は全て span=0.10 なので、per-well rates バグ(exp224で修正)を **G1 が検出できない**
#   = 回帰しても素通りする(敵対検証で指摘)。764072a5 は |ir|=0.08 → span=0.12。
WELLS_TEST = ["fba7683c", "764072a5", "404c4384", "ce8399b7"]   # 先頭 span0.10 / 2番目 span0.12(混在バッチ)


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP, exist_ok=True)
    nb = json.load(open(NB))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    print(f"code cells: {len(cells)}")

    ns = {"__name__": "__nb__"}

    # ---- cell0: CONFIG(numba.cuda の assert は GPU 無しで落ちるので手前まで / Kaggleパスはローカルに読替) ----
    src = cells[0].split("from numba import cuda")[0]
    src = src.replace('"/kaggle/working"', repr(TMP))
    src = src.replace('"/kaggle/input/competitions/rogii-wellbore-geology-prediction"',
                      repr(os.path.join(ROOT, "input")))
    exec(src, ns)
    assert ns["OUT_DIR"] == TMP and ns["COMP_DIR"] == os.path.join(ROOT, "input")
    ns["N_WELLS"] = len(WELLS_TEST)
    ns["BUDGET_GB"] = 4.0            # 4井が 1 バケットに入る予算 = span 混在バッチを強制(バグ再現条件)
    ns["TPB"] = 128
    ns["TIME_BUDGET_H"] = 2.0
    ns["CONFIG_SLICE"] = (0, 2)      # base + lam1.5 の 2 config
    ns["RESUME"] = True
    assert os.path.isdir(os.path.join(ns["COMP_DIR"], "train")), "ローカル input/train が無い"

    # ---- cell1: IO / cell2: import json / cell3: hmm2_gpu / cell4: hmm2_cuda ----
    for i in (1, 2, 3, 4):
        exec(cells[i], ns)
    assert "_prep" in ns and "run_batch_cuda" in ns and "_fb_torch_batch" in ns
    ns["list_train_wells"] = lambda base=None: list(WELLS_TEST)   # span 混在の固定集合を使う

    # ---- CUDA エンジンを torch-CPU に差し替え(唯一の改変) ----
    _fb = ns["_fb_torch_batch"]
    calls = {"n": 0}

    def run_batch_cuda_cpu(S_list, tpb=128):
        calls["n"] += 1
        return _fb(S_list, "cpu")

    ns["run_batch_cuda"] = run_batch_cuda_cpu

    # ---- cell5: SWEEP グリッド / cell6: driver / cell7: summary ----
    exec(cells[5], ns)
    assert [c["tag"] for c in ns["SWEEP"]] == ["base", "lam1.5"], ns["SWEEP"]
    exec(cells[6], ns)
    exec(cells[7], ns)
    print(f"\nrun_batch_cuda 呼出 = {calls['n']} 回(バケット数×config)")

    # =============== ゲート ===============
    meta = np.load(os.path.join(TMP, "sweep_meta.npz"), allow_pickle=True)
    d_base = np.load(os.path.join(TMP, "sweep_base.npz"), allow_pickle=True)
    d_lam = np.load(os.path.join(TMP, "sweep_lam1.5.npz"), allow_pickle=True)
    wids = [str(w) for w in meta["wid"]]
    true = meta["true"]
    print(f"\nmeta: wells={len(wids)} points={len(true)}  n={meta['n']}")

    # 形/整合
    assert len(d_base["pred"]) == len(true) == len(d_lam["pred"])
    assert not np.isnan(d_base["pred"]).any() and not np.isnan(d_base["std"]).any()
    assert len(d_base["rw"]) == len(wids)
    pooled_base = float(d_base["pooled"]); pooled_lam = float(d_lam["pooled"])
    # pooled の再計算一致
    rec = float(np.sqrt(np.mean((d_base["pred"].astype(np.float64) - true) ** 2)))
    assert abs(rec - pooled_base) < 1e-4, (rec, pooled_base)
    print(f"pooled base={pooled_base:.4f}  lam1.5={pooled_lam:.4f}  (再計算一致 {rec:.4f})")

    # G2: config が engine に届いている(予測が変わる)
    dmax = float(np.abs(d_base["pred"] - d_lam["pred"]).max())
    assert dmax > 0.01, f"G2 FAIL: lam を変えても予測が不変(cfg が engine に届いていない) dmax={dmax}"
    print(f"G2 OK: lam1.5 で予測が変化 max|Δ|={dmax:.3f} ft")

    # G0: テスト集合が **span 混在の 1 バケット** であること(= per-well rates バグの再現条件)。
    #     これが無いと G1 は rates バグの回帰を検出できない(全井 span=0.10 では素通りする)。
    HMM_KEYS = ns["HMM_KEYS"]
    cfg0 = {k: ns["SWEEP"][0][k] for k in HMM_KEYS}
    base_dir = os.path.join(ns["COMP_DIR"], "train")
    spans = {}
    for w in wids:
        hw, tw = ns["load_well"](w, base_dir)
        spans[w] = round(float(ns["_prep"](hw, tw, **cfg0)["rates"][-1]), 3)
    nbk = len(ns["make_buckets"](cfg0["n_rates"], ns["BUDGET_GB"]))
    print(f"G0: spans={spans}  buckets={nbk}")
    assert len(set(spans.values())) > 1, "G0 FAIL: span が全井同一 → G1 が rates バグを検出できない"
    assert nbk == 1, f"G0 FAIL: 混在バッチになっていない(buckets={nbk})"
    print("G0 OK: span 混在(0.10/0.12)が 1 バケット = rates バグの再現条件を満たす")

    # G1: numba CPU 参照(hmm2_cpu)と base が一致(★上記より rates バグの回帰も守れる)
    from hmm2_cpu import run_hmm2  # noqa
    off = np.concatenate([[0], np.cumsum(meta["n"])])
    dmax_ref = 0.0
    worst = None
    for i, w in enumerate(wids):
        hw, tw = ns["load_well"](w, base_dir)
        ref = run_hmm2(hw, tw, **cfg0)["pred"][hw["TVT_input"].isna().to_numpy()]
        got = d_base["pred"][off[i]:off[i + 1]].astype(np.float64)
        dd = float(np.abs(ref - got).max())
        if dd > dmax_ref:
            dmax_ref, worst = dd, w
    print(f"G1: base vs numba CPU 参照 max|Δ| = {dmax_ref:.5f} ft (worst={worst})  "
          f"{'✅' if dmax_ref < 0.05 else '🔴 FAIL(rates バグが復活している可能性)'}")
    assert dmax_ref < 0.05

    # G3: RESUME(再実行で既存 npz をスキップ。driver は毎回 warmup を1回だけ呼ぶのでそれは許容)
    before = calls["n"]
    exec(cells[6], ns)
    added = calls["n"] - before
    assert added == 1, f"G3 FAIL: RESUME が効かず再計算した(warmup 1 回のみのはずが {added} 回)"
    print(f"G3 OK: RESUME で全 config スキップ(追加呼出は warmup の 1 回だけ)")

    # サマリCSV
    import csv as _csv
    rows = list(_csv.DictReader(open(os.path.join(TMP, "sweep_summary.csv"))))
    assert [r["tag"] for r in rows] == ["base", "lam1.5"], rows
    print(f"summary.csv: {[(r['tag'], r['pooled']) for r in rows]}")

    print("\n🟢 ALL GATES PASS — NB の駆動部はローカル実データで end-to-end 健全")
    print("   (Kaggle では run_batch_cuda が numba.cuda 実体になるだけ。CV等価は exp224 で実証済)")


if __name__ == "__main__":
    main()
