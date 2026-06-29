"""Execute the generated submission NB's code cells end-to-end on the local sample test.
Verifies: cells run, submission.csv produced, ids == sample_submission, NaN=0. (exp137-style check.)
Run from repo root: EXP/exp008/.venv/bin/python EXP/exp144/run_nb_local.py
"""
import json, sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "EXP" / "exp144"))   # so augment cell's relative bits resolve if needed

nb = json.load(open(ROOT / "EXP" / "exp144" / "submission_exp144_full64_lr5e3_nb.ipynb"))
code_cells = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
print(f"executing {len(code_cells)} code cells ...\n")
g = {"__name__": "__nb__"}
for i, src in enumerate(code_cells):
    print(f"----- exec cell {i+1} -----", flush=True)
    exec(compile(src, f"<cell{i+1}>", "exec"), g)

import pandas as pd
sub = pd.read_csv(ROOT / "submission.csv")
sample = pd.read_csv(ROOT / "input" / "sample_submission.csv")
print("\n=== E2E verification ===")
print("submission rows :", len(sub), " sample rows:", len(sample))
print("ids match sample:", list(sub["id"]) == list(sample["id"]))
print("NaN in tvt      :", int(sub["tvt"].isna().sum()))
print("tvt range       :", f"{sub['tvt'].min():.1f} .. {sub['tvt'].max():.1f}")
print("OK" if (len(sub) == len(sample) and sub["tvt"].isna().sum() == 0) else "FAIL")
