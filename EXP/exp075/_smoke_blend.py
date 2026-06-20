"""Local end-to-end smoke of submission_blend_top50_nb.ipynb on the 3-well sample (input/).
Execs all code cells in order in one namespace; verifies sub1_df / exp041_df / submission + blend math."""
import os, sys, json, shutil, time
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT)
NB = os.path.join(ROOT, "EXP", "exp075", "submission_blend_top50_nb.ipynb")

# make exp041_train_table.csv discoverable via cwd-relative search (Kaggle uses /kaggle/input glob)
SRC_TBL = os.path.join(ROOT, "EXP", "exp041", "exp041_train_table.csv")
TMP_TBL = os.path.join(ROOT, "exp041_train_table.csv")
copied = False
if not os.path.exists(TMP_TBL):
    shutil.copy(SRC_TBL, TMP_TBL); copied = True

# numba @njit(cache=True) needs a file locator (real Jupyter/Kaggle kernel has one; bare exec does not).
# Strip the cache kwarg for the smoke only — JIT stays on, behaviour identical.
import numba as _numba
_real_njit = _numba.njit
def _njit_nocache(*args, **kwargs):
    kwargs.pop("cache", None)
    return _real_njit(*args, **kwargs)
_numba.njit = _njit_nocache

ns = {"__name__": "__nbsmoke__"}
nb = json.load(open(NB))
code_cells = [("".join(c["source"]), i) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
try:
    for srccode, idx in code_cells:
        t0 = time.time()
        print(f"\n===== exec cell [{idx}] =====", flush=True)
        exec(compile(srccode, f"<cell {idx}>", "exec"), ns)
        print(f"----- cell [{idx}] ok ({time.time()-t0:.0f}s) -----", flush=True)
finally:
    if copied and os.path.exists(TMP_TBL):
        os.remove(TMP_TBL)

# ---- verifications ----
print("\n===== SMOKE VERIFICATION =====")
sub1 = ns["sub1_df"]; e041 = ns["exp041_df"]; sub = ns["submission"]
sample = pd.read_csv(os.path.join(ROOT, "input", "sample_submission.csv"))
print("sub1_df rows :", len(sub1), " exp041_df rows:", len(e041))
print("submission rows:", len(sub), " sample rows:", len(sample))
assert len(sub) == len(sample), "row count != sample_submission"
assert set(sub["id"]) == set(sample["id"]), "id set != sample_submission"
assert sub["tvt"].notna().all(), "NaN in submission"
assert np.isfinite(sub["tvt"].to_numpy(float)).all(), "non-finite in submission"
# blend math check on overlapping ids
m = e041.rename(columns={"tvt": "t41"}).merge(sub1.rename(columns={"tvt": "ts"}), on="id")
m = m.merge(sub.rename(columns={"tvt": "tb"}), on="id")
expected = 0.85 * m["t41"] + 0.15 * m["ts"]
maxerr = float((expected - m["tb"]).abs().max())
print(f"blend math max|err| = {maxerr:.2e}  (expect ~0)")
assert maxerr < 1e-6, "blend != 0.85*exp041+0.15*sub1"
print(f"tvt range: [{sub['tvt'].min():.1f}, {sub['tvt'].max():.1f}]  mean={sub['tvt'].mean():.2f}")
print(f"mean|blend-exp041| = {float((m['tb']-m['t41']).abs().mean()):.3f}  "
      f"mean|sub1-exp041| = {float((m['ts']-m['t41']).abs().mean()):.3f}")
print("\nSMOKE PASSED ✅  submission.csv =", os.path.join(ROOT, "submission.csv"))
