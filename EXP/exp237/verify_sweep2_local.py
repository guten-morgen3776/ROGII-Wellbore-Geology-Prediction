"""
exp237 Stage2 — 生成した sweep NB(sweep2_exp237_crf_nb.ipynb)を **ローカル実データで end-to-end 実行**して検証。

Kaggle GPU が無いので、NB のコードセルを順に exec しつつ以下だけ差し替える:
  - device/dtype: cuda/f32 → cpu/f64
  - 規模: eval 長が最短の 3 井 / メモリ予算 2GB(バケットを小さく)

検証ゲート:
  G1 ★**base(ジャンプ off)が numba CPU 参照 hmm2_cpu(= HMM)を再現する**。合格線 max|Δ| ≤ 0.02 ft。
     これが崩れたら sweep の全 config が無意味になるので、NB のゲートの前提そのもの。
  G2 ★**ジャンプ経路が生きている**(jump config の予測が base と異なり、有限値である)。
  G3 出力の配線(sweep2_meta.npz / sweep2_<tag>.npz / sweep2_summary.csv)と NaN 無し。
  G4 RESUME が既存 npz を正しくスキップする(井数・cfg 一致時のみ)。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp224"))
import hmm2_cpu  # noqa: E402

NB = os.path.join(HERE, "sweep2_exp237_crf_nb.ipynb")
OUT = os.path.join(HERE, "_verify2_out")

# code セルの並び: 0=CFG 1=IO 2=crf 3=GRID 4=DRIVER 5=SUMMARY
C_CFG, C_DRIVER = 0, 4

# exp223/224 の deploy config(hmm2_cpu.run_hmm2 の引数)= base の参照
CPU_KW = dict(step=0.20, n_rates=41, rate_span=0.10, sig_r=0.002, sig_p=0.02, emission="gauss",
              lam=1.0, sigma_mode="std", start_sig=0.75, r0_sig=0.01, band_pad=150.0,
              mom=0.998, rate_center="zero")

SEL_WELLS = '''wells = sorted(
    [w for w in wells
     if int(pd.read_csv(os.path.join(base_dir, f"{w}__horizontal_well.csv"),
                        usecols=["TVT_input"]).TVT_input.isna().sum()) >= 50],
    key=lambda w: int(pd.read_csv(os.path.join(base_dir, f"{w}__horizontal_well.csv"),
                                  usecols=["TVT_input"]).TVT_input.isna().sum()))[:3]'''


def patch(i, src):
    if i == C_CFG:
        src = src.replace('COMP_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"',
                          f'COMP_DIR = {os.path.join(ROOT, "input")!r}')
        src = src.replace('OUT_DIR = "/kaggle/working"', f'OUT_DIR = {OUT!r}')
        src = src.replace("BUDGET_GB     = 8.0", "BUDGET_GB     = 2.0")
        src = src.replace('assert torch.cuda.is_available(), "GPU を ON に(Settings → Accelerator → GPU T4)"\n'
                          'print("GPU:", torch.cuda.get_device_name(0))',
                          'print("(ローカル検証: GPU アサートをスキップ)")')
    if i == C_DRIVER:
        src = src.replace('DEV, DT = "cuda", torch.float32', 'DEV, DT = "cpu", torch.float64')
        src = src.replace("    wells = wells[:20]", "    " + SEL_WELLS.replace("\n", "\n    "))
        src = src.replace("gc.collect(); torch.cuda.empty_cache()", "gc.collect()")
    return src


def run_nb():
    cells = [c for c in json.load(open(NB))["cells"] if c["cell_type"] == "code"]
    ns = {"__name__": "__main__"}
    torch.set_num_threads(4)
    for i, c in enumerate(cells):
        print(f"--- cell{i} ---")
        exec(compile(patch(i, "".join(c["source"])), f"<cell{i}>", "exec"), ns)
    return ns


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))

    ns = run_nb()
    print("\n" + "=" * 74)
    ok = {}

    meta = np.load(os.path.join(OUT, "sweep2_meta.npz"), allow_pickle=True)
    wids, npts, true = meta["wid"], meta["n"], meta["true"]
    off = np.concatenate([[0], np.cumsum(npts)])
    zb = np.load(os.path.join(OUT, "sweep2_base.npz"), allow_pickle=True)
    base = zb["pred"]

    # G1: base(ジャンプ off)が numba CPU 参照 hmm2_cpu(= HMM)を再現するか
    dmax = 0.0
    for k, w in enumerate(wids):
        hw, tw = ns["load_well"](str(w), ns["base_dir"])
        ref = hmm2_cpu.run_hmm2(hw, tw, **CPU_KW)
        ev = hw["TVT_input"].isna().to_numpy()
        dmax = max(dmax, float(np.abs(ref["pred"][ev] - base[off[k]:off[k + 1]]).max()))
    ok["G1"] = dmax <= 0.02
    print(f"G1 base(ジャンプoff) vs numba CPU HMM: max|Δ| = {dmax:.6f} ft "
          f"→ {'PASS' if ok['G1'] else 'FAIL'}  (合格線 0.02)")

    # G2: ジャンプ経路が生きているか
    jt = [t for t in ns["results"] if t.startswith("jump")]
    ok["G2"] = False
    for t in jt:
        zj = np.load(os.path.join(OUT, f"sweep2_{t}.npz"), allow_pickle=True)
        pj = zj["pred"]
        d = float(np.abs(pj - base).max())
        finite = bool(np.isfinite(pj).all())
        ok["G2"] = d > 0.01 and finite
        print(f"G2 {t}: max|Δ(base, jump)| = {d:.4f} ft(★0 でないこと)/ 有限={finite} "
              f"| pooled base={ns['results']['base']:.4f} jump={ns['results'][t]:.4f} "
              f"Δ={ns['results'][t]-ns['results']['base']:+.4f}  → {'PASS' if ok['G2'] else 'FAIL'}")

    # G3: 出力の配線 / NaN
    csv = pd.read_csv(os.path.join(OUT, "sweep2_summary.csv"))
    ok["G3"] = bool(len(base) == npts.sum() == len(true) and np.isfinite(base).all()
                    and len(csv) == len(ns["results"]) and ns["pooled_per"] > 0)
    print(f"G3 配線: pred {len(base)}点 = Σn {npts.sum()} / NaN 無し / summary {len(csv)}行 "
          f"/ persistence={ns['pooled_per']:.4f} → {'PASS' if ok['G3'] else 'FAIL'}")

    # G4: RESUME(2 回目の実行で既存 npz をスキップするか)
    print("\n--- RESUME 検証(2 回目の実行)---")
    ns2 = run_nb()
    ok["G4"] = all(abs(ns2["results"][t] - ns["results"][t]) < 1e-9 for t in ns["results"]) \
        and len(ns2["done_secs"]) == 0          # ★1 本も再計算していないこと
    print(f"G4 RESUME: 再計算した config = {len(ns2['done_secs'])} 本(0 であること)"
          f" / pooled 一致 → {'PASS' if ok['G4'] else 'FAIL'}")

    print("=" * 74)
    for k, v in ok.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    main()
