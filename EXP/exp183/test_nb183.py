"""exp183 notebook を CUDASIM で通し実行検証(小 TPB/seed/wells)。
build_engine(TPB) の TPB-closure が効くか + 粒子スイープ(gate→per-well fallback)完走を確認。
  NUMBA_ENABLE_CUDASIM=1 ../exp008/.venv/bin/python test_nb183.py
"""
import os, sys, json, numpy as np
assert os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
nb = json.load(open("submission_exp183_particle_sweep_nb.ipynb"))
code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
ns = {"__name__": "__nb183__"}

def run(i):
    exec(compile("".join(code_cells[i]["source"]), f"<cell{i}>", "exec"), ns)

for i in range(len(code_cells)):
    run(i)
    if i == 0:  # env
        ns.update(PARTICLES=[16, 32], N_SEEDS=2, GATE_WELLS=2, N_WELLS_LIMIT=3)
        print("  [patch] PARTICLES=[16,32] N_SEEDS=2 N_WELLS_LIMIT=3")
    if i == 1:  # prep def -> wrap truncate
        _orig = ns["prep_well"]
        def _trunc(wid, base, _orig=_orig):
            S = _orig(wid, base)
            if S is None: return None
            k = min(10, len(S["md_v"]))
            for key in ("md_v", "z_v", "gr_v", "true"):
                if S[key] is not None: S[key] = S[key][:k]
            S["n"] = k
            return S
        ns["prep_well"] = _trunc
        print("  [patch] prep_well truncate<=10")
    print(f"  cell{i} OK")

sw = ns.get("SWEEP", [])
print("\n[SWEEP]")
for r in sw:
    print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
assert len(sw) == len(ns["PARTICLES"]), "sweep incomplete"
for r in sw:
    assert np.isfinite(r["pooled_rmse"]), "non-finite CV"
    assert (r["n_particles"] & (r["n_particles"] - 1)) == 0, "TPB not power of 2"
print(f"\nengine used: {sw[0]['engine']}")
print("EXP183 NOTEBOOK END-TO-END (CUDASIM): PASS")
