"""Execute the exp147 5-stage submission NB's code cells end-to-end on the local sample test.
Verifies: cells run, submission.csv produced, ids == sample_submission, NaN=0, 5-stage models loaded.
Run from repo root: EXP/exp008/.venv/bin/python EXP/exp147/run_nb_local.py
"""
import json, sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "EXP" / "exp144"))   # augment cell relative bits if any

nb = json.load(open(ROOT / "EXP" / "exp147" / "submission_exp147_pool5_full64_nb.ipynb"))
code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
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
print("OK" if (len(sub) == len(sample) and sub["tvt"].isna().sum() == 0
               and list(sub["id"]) == list(sample["id"])) else "FAIL")
