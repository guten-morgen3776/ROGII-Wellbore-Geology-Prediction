"""
exp237 — 生成した Kaggle NB(train_exp237_crf_nb.ipynb)を **ローカル実データで end-to-end 実行**して検証する。

Kaggle GPU が無いので、NB のコードセルを順に exec しつつ以下だけ差し替える:
  - CUDA エンジン `run_batch_cuda` → **torch-CPU 版 `_fb_torch_batch`**(exp224 で CV等価を実証済)
  - device/dtype: cuda/f32 → cpu/f64
  - 規模: 井 6(fold0=2 + 非fold0=4)・steps 2・batch 2・TMAX 300(数分)

検証ゲート:
  G1 ★**spe 床の撤廃 + BASE(sig_p=0.07)が、元の hmm2_cpu(sig_p=0.02 → spe=max(0.02,0.07)=0.07)と一致する**
     = 「床を外しても base は 11.0444 を厳密復元する」の実証。NB のゲートの前提そのもの。
  G2 学習が回り、**soft-CLL が記録され** λ が動く(勾配がエンジンまで届いている)
  G3 fold ごとの **base vs CRF ペア比較** が成立(同一井で両方の予測が出て、値が異なる)
  G4 配線 / NaN / persistence 集計 / crf_oof.npz の中身
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp224"))
import hmm2_cpu  # noqa: E402

NB = os.path.join(HERE, "train_exp237_crf_nb.ipynb")
OUT = os.path.join(HERE, "_verify_out")

# code セルの並び: 0=CFG 1=IO 2=hmm2_gpu 3=hmm2_cuda 4=crf 5=FOLDS 6=DATA 7=LOOP 8=SUMMARY
C_CFG, C_CUDA, C_DATA, C_LOOP = 0, 3, 6, 7


def patch(i, src):
    if i == C_CFG:
        src = src.replace('COMP_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"',
                          f'COMP_DIR = {os.path.join(ROOT, "input")!r}')
        src = src.replace('OUT_DIR = "/kaggle/working"', f'OUT_DIR = {OUT!r}')
        src = src.replace('assert torch.cuda.is_available() and cuda.is_available(), '
                          '"GPU を ON に(Settings → Accelerator → GPU T4)"',
                          'print("(ローカル検証: GPU アサートをスキップ)")')
    if i == C_DATA:
        src = src.replace('ALL = [w for w in ALL if FOLD[w] == 0][:8] + [w for w in ALL if FOLD[w] != 0][:24]',
                          'ALL = [w for w in ALL if FOLD[w] == 0][:2] + [w for w in ALL if FOLD[w] != 0][:4]')
        src = src.replace("STEPS, BATCH, TMAX, FOLDS_RUN = 4, 4, 600, [0]",
                          "STEPS, BATCH, TMAX, FOLDS_RUN = 2, 2, 300, [0]")
    if i == C_LOOP:
        src = src.replace('DEV, DT = "cuda", torch.float32', 'DEV, DT = "cpu", torch.float64')
    return src.replace("gc.collect(); torch.cuda.empty_cache()", "gc.collect()")


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))

    cells = [c for c in json.load(open(NB))["cells"] if c["cell_type"] == "code"]
    ns = {"__name__": "__main__"}
    torch.set_num_threads(4)

    for i, c in enumerate(cells):
        print(f"--- cell{i} ---")
        exec(compile(patch(i, "".join(c["source"])), f"<cell{i}>", "exec"), ns)
        if i == C_CUDA:      # ★CUDA エンジンを torch-CPU 版に差し替える(exp224 で CV等価を実証済)
            ns["run_batch_cuda"] = lambda S_list, tpb=128: ns["_fb_torch_batch"](S_list, "cpu")
            print("      run_batch_cuda → torch-CPU 版に差し替え")

    # ================= ゲート =================
    print("\n" + "=" * 72)
    ok = {}
    z = np.load(os.path.join(OUT, "crf_oof.npz"), allow_pickle=True)
    wids, npts, base, crf, true = z["wid"], z["n"], z["base"], z["crf"], z["true"]
    off = np.concatenate([[0], np.cumsum(npts)])

    # G1: 床撤廃 + BASE(sig_p=0.07)が、元の hmm2_cpu(sig_p=0.02 → spe=0.07)と一致するか
    CPU_KW = dict(step=0.20, n_rates=41, rate_span=0.10, sig_r=0.002, sig_p=0.02, emission="gauss",
                  lam=1.0, sigma_mode="std", start_sig=0.75, r0_sig=0.01, band_pad=150.0,
                  mom=0.998, rate_center="zero")
    dmax = 0.0
    for k, w in enumerate(wids):
        hw, tw = ns["load_well"](str(w), ns["base_dir"])
        ref = hmm2_cpu.run_hmm2(hw, tw, **CPU_KW)
        ev = hw["TVT_input"].isna().to_numpy()
        dmax = max(dmax, float(np.abs(ref["pred"][ev] - base[off[k]:off[k + 1]]).max()))
    ok["G1"] = dmax <= 0.02
    print(f"G1 床撤廃+BASE(sig_p=0.07) vs 元 hmm2_cpu(sig_p=0.02): max|Δ| = {dmax:.6f} ft "
          f"→ {'PASS' if ok['G1'] else 'FAIL'}  (合格線 0.02)")

    # G2: 学習が回り λ が動く / soft-CLL が記録されている
    lam = ns["LAMBDAS"][0]
    ref0 = dict(lam=1.0, sig_p=0.07, sig_r=0.002, mom=0.998, start_sig=0.75, r0_sig=0.01)
    moved = sum(1 for k, v in ref0.items() if abs(lam[k] - v) > 1e-6)
    has_cll = ("cll_first" in lam and "cll_last" in lam and np.isfinite(lam["cll_first"]))
    ok["G2"] = moved >= 4 and has_cll
    print(f"G2 学習: λ が {moved}/6 個 移動 / soft-CLL 記録={has_cll} "
          f"(cll {lam.get('cll_first', float('nan')):.4f} → {lam.get('cll_last', float('nan')):.4f}) "
          f"→ {'PASS' if ok['G2'] else 'FAIL'}")

    # G3: fold ごとの base vs CRF ペア比較が成立(同一井で両方出て、値が違う)
    rows = ns["ROWS"]
    d = float(np.abs(base - crf).max())
    ok["G3"] = (len(rows) >= 1 and d > 0.01
                and all(np.isfinite([r["base"], r["crf"], r["delta"]]).all() for r in rows))
    for r in rows:
        print(f"G3 fold{r['fold']} ({r['n_wells']}井): base={r['base']:.4f} CRF={r['crf']:.4f} "
              f"Δ={r['delta']:+.4f}   max|Δ(pred)| = {d:.4f} ft(★0 でないこと)")
    print(f"   → {'PASS' if ok['G3'] else 'FAIL'}")

    # G4: 配線 / NaN
    ok["G4"] = bool(np.isfinite(base).all() and np.isfinite(crf).all()
                    and len(base) == npts.sum() == len(true) and ns["pooled_per"] > 0)
    print(f"G4 配線/NaN: {len(base)}点 = Σn {npts.sum()} / NaN 無し / persistence={ns['pooled_per']:.4f} "
          f"→ {'PASS' if ok['G4'] else 'FAIL'}")

    print("=" * 72)
    for k, v in ok.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    main()
