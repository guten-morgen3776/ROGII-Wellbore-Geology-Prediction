"""
生成した .ipynb の**インライン化コードそのもの**を CUDASIM で通し実行して検証。
手書き転記のバグ(kernel/batched/集計)を Kaggle 往復前に潰す。

  NUMBA_ENABLE_CUDASIM=1 ../exp008/.venv/bin/python test_nb_cells.py

小さく回すため cell1 実行後に TPB=32 / N_SEEDS=2 / N_WELLS_LIMIT=4 に上書きし、
cell5(prep)後に eval ゾーンを 12 点へ切詰める。cell9 の plot まで完走すれば PASS。
"""
import os
import sys
import json
import numpy as np

assert os.environ.get("NUMBA_ENABLE_CUDASIM") == "1", "run with NUMBA_ENABLE_CUDASIM=1"
HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "submission_exp180_gpu_pf_bench.ipynb")

nb = json.load(open(NB))
code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
print(f"[nb] {len(code_cells)} code cells")

ns = {"__name__": "__nbtest__"}
os.chdir(HERE)  # so input/ finder resolves to repo input


def run_cell(i, patch=None):
    src = "".join(code_cells[i]["source"])
    exec(compile(src, f"<cell{i}>", "exec"), ns)
    if patch:
        patch()
    print(f"  cell{i} OK")


for i in range(len(code_cells)):
    def _patch(i=i):
        if i == 1:  # after env/const cell -> shrink for CUDASIM
            ns["TPB"] = 32
            ns["N_SEEDS"] = 2
            ns["N_WELLS_LIMIT"] = 4
            ns["F64_PARITY_WELLS"] = 2
            print("    [patch] TPB=32 N_SEEDS=2 N_WELLS_LIMIT=4")
        if i == 4:  # after prep-all cell -> truncate eval zones
            preps = ns["preps"]
            for w, S in preps.items():
                k = min(12, len(S["md_v"]))
                for key in ("md_v", "z_v", "gr_v", "true"):
                    if S[key] is not None:
                        S[key] = S[key][:k]
                S["n"] = k
            print(f"    [patch] truncated {len(preps)} preps to <=12 eval pts")
    run_cell(i, _patch)

print("\n[RESULTS]")
for r in ns["RESULTS"]:
    print(" ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
assert len(ns["RESULTS"]) >= 1, "no engine ran"
for r in ns["RESULTS"]:
    assert np.isfinite(r["pooled_rmse"]), f"{r['engine']} rmse not finite"
print("\nNOTEBOOK CELLS END-TO-END (CUDASIM): PASS")
