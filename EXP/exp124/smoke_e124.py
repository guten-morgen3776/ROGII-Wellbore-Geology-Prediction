"""Smoke test for the exp124 submission NB:
 (1) feature-definition parity: NB cell-16 _e124_consist == make_train_table.feats3 (train==test).
 (2) real end-to-end on 3 local test wells (force_hidden=True): exercises the raw-arm harvest
     edit (cell 13) + the 3-arm joint shallow gate blend (cell 16) against real geometry.
"""
import os, sys, json, glob, types
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

# ---------- (1) feature parity ----------
import make_train_table as MTT  # defines feats3
nb = json.load(open(os.path.join(HERE, "submission_exp124_joint_gate_nb.ipynb")))
cell16_src = "".join(nb["cells"][16]["source"])
ns = {"np": np, "pd": pd, "os": os, "glob": glob, "HistGradientBoostingRegressor": HistGradientBoostingRegressor}
# extract just the _e124_consist def by exec-ing the cell up to where it's defined is hard;
# instead exec the whole consist function block by pulling it out:
start = cell16_src.index("def _e124_consist")
end = cell16_src.index("\n\n", start)
exec(compile(cell16_src[start:end], "<consist>", "exec"), ns)
_e124_consist = ns["_e124_consist"]

rng = np.random.default_rng(0)
maxd = 0.0
for _ in range(20):
    n = rng.integers(30, 200)
    s, u, h, sd = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n), np.abs(rng.normal(size=n)) + 0.1
    a = _e124_consist(s, u, h, sd)
    b = MTT.feats3(s, u, h, sd)
    for k in a:
        maxd = max(maxd, abs(a[k] - b[k]))
print(f"(1) feature parity NB vs table-builder: max|Δ| = {maxd:.2e}  {'OK' if maxd < 1e-9 else 'MISMATCH!!'}")
assert maxd < 1e-9, "feature definitions diverge -> train/test mismatch"

# ---------- (2) real end-to-end on 3 local wells ----------
# exec the patched cell 13 (vendored combiner) in a namespace
cell13_src = "".join(nb["cells"][13]["source"])
g = {"__name__": "_e124_smoke"}
exec(compile(cell13_src, "<cell13>", "exec"), g)
# point input detection at repo input
input_dir = os.path.join(ROOT, "input")
assert os.path.isdir(os.path.join(input_dir, "test")), input_dir
# ensure the 2-arm gate table is findable (cwd)
assert os.path.exists(os.path.join(HERE, "..", "exp119", "exp119_train_table.csv"))
# monkeypatch find_train_table / find_input_dir to local
g["find_train_table"] = lambda: os.path.join(ROOT, "EXP", "exp119", "exp119_train_table.csv")
g["find_input_dir"] = lambda: input_dir

print("(2) training 2-arm gate + running run_predictions(force_hidden=True) on 3 local wells ...", flush=True)
ma, mb, med = g["train_gbdt"]()
exp041_df = g["run_predictions"](input_dir, ma, mb, med, force_hidden=True, verbose=True)
RAW_ARMS = g["RAW_ARMS"]; PHYS_WELLS = g["PHYS_WELLS"]
print(f"   RAW_ARMS wells={list(RAW_ARMS.keys())}  PHYS_WELLS={PHYS_WELLS}")
assert len(RAW_ARMS) >= 1, "raw-arm harvest produced nothing"
for w, ra in RAW_ARMS.items():
    assert np.isfinite(ra["d_sel"]).all() and np.isfinite(ra["d_uk"]).all() and np.isfinite(ra["seed_std"]).all()

# mock sub1_df (hgb absolute tvt) from exp041_df + small offset (smoke only tests plumbing)
sub1_df = exp041_df.copy()
sub1_df["tvt"] = sub1_df["tvt"].astype(float) + 0.5  # synthetic hgb

# run the cell-16 3-arm blend
CFG = types.SimpleNamespace(dataset_path=__import__("pathlib").Path(input_dir))
ns16 = dict(np=np, pd=pd, os=os, glob=glob, HistGradientBoostingRegressor=HistGradientBoostingRegressor,
            sub1_df=sub1_df, exp041_df=exp041_df, RAW_ARMS=RAW_ARMS, PHYS_WELLS=PHYS_WELLS, CFG=CFG)
os.chdir(HERE)  # so submission.csv writes here and exp124_train_table.csv is found in cwd
exec(compile(cell16_src, "<cell16>", "exec"), ns16)
sub = ns16["submission"]
print(f"   submission rows={len(sub)}  all_finite={sub['tvt'].notna().all()}  "
      f"3arm_wells={ns16['_n3']}  fallback={ns16['_nfb']}")
assert sub["tvt"].notna().all() and len(sub) > 0
assert ns16["_n3"] >= 1, "no well went through the 3-arm gate"
print("\nSMOKE PASS: feature parity exact + harvest + 3-arm gate produce a complete finite submission.")
