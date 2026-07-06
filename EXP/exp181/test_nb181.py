"""exp181 notebook を CUDASIM で通し実行して検証(小 TPB/seed/wells)。
batched は CUDASIM で gate FAIL → per-well fallback で sweep 完走を確認(実 T4 では batched で走る)。
  NUMBA_ENABLE_CUDASIM=1 ../exp008/.venv/bin/python test_nb181.py
"""
import os, sys, json, numpy as np
assert os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
nb = json.load(open("submission_exp181_seed_sweep_nb.ipynb"))
code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
ns = {"__name__": "__nb181__"}

def run(i):
    exec(compile("".join(code_cells[i]["source"]), f"<cell{i}>", "exec"), ns)

for i in range(len(code_cells)):
    run(i)
    if i == 0:  # env -> shrink for CUDASIM
        ns["TPB"] = 32; ns["SEEDS"] = [2, 4]; ns["N_WELLS_LIMIT"] = 3
        ns["GATE_WELLS"] = 3; ns["GATE_SEEDS"] = 2
        print("  [patch] TPB=32 SEEDS=[2,4] N_WELLS_LIMIT=3 GATE_SEEDS=2")
    if i == 4:  # prep-all -> truncate eval zones
        for w, S in ns["preps"].items():
            k = min(10, len(S["md_v"]))
            for key in ("md_v", "z_v", "gr_v", "true"):
                if S[key] is not None: S[key] = S[key][:k]
            S["n"] = k
        print(f"  [patch] truncated {len(ns['preps'])} preps")
    print(f"  cell{i} OK")

sw = ns.get("SWEEP", [])
print("\n[SWEEP]")
for r in sw:
    print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
assert len(sw) == len(ns["SEEDS"]), "sweep did not produce all seed points"
for r in sw:
    assert np.isfinite(r["pooled_rmse"]), "non-finite CV"
print(f"\nengine used: {sw[0]['engine']}")
print("EXP181 NOTEBOOK END-TO-END (CUDASIM): PASS")
