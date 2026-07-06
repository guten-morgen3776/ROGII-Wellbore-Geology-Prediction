"""exp186 notebook の非GPU部(env/prep/engine定義/prep-all)が完走し、build_cap_engine が
prec×cap の各組で run_cuda/run_cuda_batched を定義できるか検証。
GPU driver(cell5)は CUDASIM で per-object scramble するため除外(実 GPU で Kaggle 検証)。
  NUMBA_ENABLE_CUDASIM=1 ../exp008/.venv/bin/python test_nb186_prep.py
"""
import os, sys, json
assert os.environ.get("NUMBA_ENABLE_CUDASIM") == "1", "NUMBA_ENABLE_CUDASIM=1 で実行"
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
nb = json.load(open("submission_exp186_capsweep_nb.ipynb"))
cc = [c for c in nb["cells"] if c["cell_type"] == "code"]
ns = {"__name__": "__nb186__"}
for i in range(4):   # 0..3 code: env, prep, engine-def, (prep-all is cc[3])
    src = "".join(cc[i]["source"])
    if i == 0:
        # find_input_dir はローカル input/ を拾う。掃引はローカルでは軽く f32 のみに縮小。
        exec(compile(src, "<c0>", "exec"), ns)
        ns["N_WELLS_LIMIT"] = 20
        print("  [patch] N_WELLS_LIMIT=20")
    else:
        exec(compile(src, f"<c{i}>", "exec"), ns)
    print(f"  cell{i} OK")
# cell3 (=cc[3]) prep-all
exec(compile("".join(cc[3]["source"]), "<c3prep>", "exec"), ns)
print("  cell3(prep-all) OK")

import numpy as np
preps = ns["preps"]; WIDS = ns["WIDS"]
print(f"\npreps: {len(WIDS)} wells")
S0 = preps[WIDS[0]]
need = ["md_v", "z_v", "gr_v", "true", "tw_tvt", "tw_gr", "gs", "last_tvt", "last_Z", "last_MD", "ir", "lo", "hi"]
assert all(k in S0 for k in need), [k for k in need if k not in S0]
print(f"  S keys OK  n={S0['n']}  gs={S0['gs']:.2f}  persist={ns['pooled_persist'](preps):.4f}")

build = ns["build_cap_engine"]
assert ns["default_cap"]("f32") == 120.0 and ns["default_cap"]("f64") == 600.0
for prec, cap in [("f32", 60.0), ("f32", 120.0), ("f32", 138.0), ("f64", 120.0), ("f64", 600.0), ("f64", 1200.0)]:
    eng = build(prec=prec, cap=cap, rng_seed=12345)
    assert "run_cuda" in eng and "run_cuda_batched" in eng and eng["cap"] == cap and eng["prec"] == prec
print("  build_cap_engine(prec×cap) -> run_cuda / run_cuda_batched OK for all combos")
print("\nEXP186 PREP/ENGINE-DEF (CUDASIM, non-GPU): PASS")
