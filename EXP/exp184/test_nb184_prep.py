"""exp184 notebook の非GPU部(env/prep/kde-bank/build_setup/engine定義/prep-all)が完走するか検証。
GPU driver(cell5)は CUDASIM で scramble するため除外(実 T4 で Kaggle 検証)。
  NUMBA_ENABLE_CUDASIM=1 ../exp008/.venv/bin/python test_nb184_prep.py
"""
import os, sys, json
assert os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
nb = json.load(open("submission_exp184_variants_nb.ipynb"))
cc = [c for c in nb["cells"] if c["cell_type"] == "code"]
ns = {"__name__": "__nb184__"}
for i in range(5):   # 0..4: env, prep, prep-helpers, gpu-def, prep-all
    if i == 0:
        exec(compile("".join(cc[0]["source"]), "<c0>", "exec"), ns)
        ns["N_WELLS_LIMIT"] = 24   # 小さめだが kde bank 非退化
        print("  [patch] N_WELLS_LIMIT=24")
    else:
        exec(compile("".join(cc[i]["source"]), f"<c{i}>", "exec"), ns)
    print(f"  cell{i} OK")

import numpy as np
preps = ns["preps"]; WIDS = ns["WIDS"]
print(f"\npreps: {len(WIDS)} wells")
w0 = WIDS[0]; S = preps[w0]
print(f"  has_build={S.get('has_build')} w_steps∈[{S['w_steps'].min():.3f},{S['w_steps'].max():.3f}]" if S.get('has_build') else "  no build")
print(f"  innov n={len(S['innov'])} mom_kde={S['mom_kde']:.5f} rlo={S['rlo']:.4f} rhi={S['rhi']:.4f}")
assert "build_variant_engine" in ns, "engine not defined"
eng = ns["build_variant_engine"]("t8", prec="f32")  # 定義できるか(compile はしない)
assert "run_cuda_batched" in eng and "run_cuda" in eng
print("  build_variant_engine('t8') -> run_cuda / run_cuda_batched OK")
print("\nEXP184 PREP/ENGINE-DEF (CUDASIM, non-GPU): PASS")
