"""提出ノートを CUDASIM で通し実行検証(FORCE_HIDDEN で PF 経路を通す、prep 切詰めで高速化)。
batched は sim アーティファクトで gate FAIL→per-well fallback で PF→submission.csv 生成を確認。
  NUMBA_ENABLE_CUDASIM=1 ../exp008/.venv/bin/python test_submit181.py
"""
import os, sys, json, numpy as np
assert os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
nb = json.load(open("submission_exp181_gpu_pf128_submit.ipynb"))
code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
ns = {"__name__": "__submit181__"}

def run(i):
    exec(compile("".join(code_cells[i]["source"]), f"<cell{i}>", "exec"), ns)

for i in range(len(code_cells)):
    run(i)
    if i == 0:  # env
        ns.update(TPB=32, N_SEEDS=2, GATE_SEEDS=2, GATE_WELLS=2, FORCE_HIDDEN=True, TEST_LIMIT=3)
        print("  [patch] TPB=32 N_SEEDS=2 FORCE_HIDDEN=True TEST_LIMIT=3")
    if i == 1:  # prep def -> wrap to truncate eval zones
        _orig = ns["prep_well"]
        def _trunc(wid, base, _orig=_orig):
            S = _orig(wid, base)
            if S is None: return None
            k = min(10, len(S["md_v"]))
            for key in ("md_v", "z_v", "gr_v"):
                S[key] = S[key][:k]
            S["ev_index"] = S["ev_index"][:k]; S["n"] = k
            return S
        ns["prep_well"] = _trunc
        print("  [patch] prep_well truncate<=10")
    print(f"  cell{i} OK")

import pandas as pd
sub = pd.read_csv("submission.csv")
samp = pd.read_csv(ns["INPUT_DIR"] + "/sample_submission.csv")
print(f"\nsubmission rows={len(sub)}  sample rows={len(samp)}  cols={list(sub.columns)}")
assert list(sub.columns) == ["id", "tvt"], "bad columns"
assert len(sub) == len(samp), f"row mismatch {len(sub)} vs {len(samp)}"
assert np.isfinite(sub["tvt"].values).all(), "non-finite tvt"
print("head:\n", sub.head().to_string())
print("\nSUBMISSION NOTEBOOK END-TO-END (CUDASIM): PASS")
