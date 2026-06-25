"""Record the user's explicit Kaggle dataset paths into the submission NB as the FIRST
candidate of each finder (glob fallback kept). Anchored, assert-checked, idempotent-ish."""
import json

NB = "submission_exp124_joint_gate_nb.ipynb"
COMP = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
PARQUET = "/kaggle/input/datasets/taka3776toshi/exp075-train-top50/exp075_train_top50.parquet"
T119 = "/kaggle/input/datasets/taka3776toshi/rogii-exp119-train-table/exp119_train_table.csv"
T124 = "/kaggle/input/datasets/taka3776toshi/rogii-exp124-train-table/exp124_train_table.csv"

nb = json.load(open(NB))
cells = nb["cells"]

def g(i): return "".join(cells[i]["source"])
def s(i, v): cells[i]["source"] = v
def rep1(src, old, new, tag):
    assert src.count(old) == 1, f"anchor !unique for {tag}: {src.count(old)}"
    return src.replace(old, new)

# --- cell 2: _find_comp scans only one level -> add explicit competition path first ---
c2 = g(2)
c2 = rep1(c2,
    "def _find_comp():\n    cands = []\n",
    "def _find_comp():\n    cands = []\n"
    f'    _EXPLICIT = "{COMP}"\n'
    "    if os.path.isdir(os.path.join(_EXPLICIT, 'train')) and os.path.isdir(os.path.join(_EXPLICIT, 'test')):\n"
    "        return Path(_EXPLICIT)\n",
    "comp explicit")
s(2, c2)

# --- cell 7: exp075_train_top50.parquet explicit first (existence-guarded) ---
c7 = g(7)
c7 = rep1(c7,
    'slim = (glob.glob("/kaggle/input/**/exp075_train_top50.parquet", recursive=True)',
    f'slim = ([p for p in ["{PARQUET}"] if os.path.exists(p)]\n'
    '        + glob.glob("/kaggle/input/**/exp075_train_top50.parquet", recursive=True)',
    "parquet explicit")
s(7, c7)

# --- cell 13: find_train_table (exp119) explicit first ---
c13 = g(13)
c13 = rep1(c13,
    '    cands = [os.path.join(HERE, "exp119_train_table.csv"),\n',
    f'    cands = ["{T119}",\n'
    '             os.path.join(HERE, "exp119_train_table.csv"),\n',
    "exp119 table explicit")
# find_input_dir already lists the competition path; add explicit COMP first for safety
c13 = rep1(c13,
    "    cands = ['/kaggle/input/rogii-wellbore-geology-prediction',\n",
    f"    cands = ['{COMP}',\n             '/kaggle/input/rogii-wellbore-geology-prediction',\n",
    "find_input_dir explicit")
s(13, c13)

# --- cell 16: _e124_find_table (exp124) explicit first ---
c16 = g(16)
c16 = rep1(c16,
    '    cands = ["exp124_train_table.csv", os.path.join(os.getcwd(), "exp124_train_table.csv")]',
    f'    cands = ["{T124}",\n'
    '             "exp124_train_table.csv", os.path.join(os.getcwd(), "exp124_train_table.csv")]',
    "exp124 table explicit")
s(16, c16)

json.dump(nb, open(NB, "w"), ensure_ascii=False, indent=1)

# sanity: compile all code cells + assert each explicit path string is present
nbad = 0
for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    try:
        compile("".join(c["source"]), f"<c{i}>", "exec")
    except SyntaxError as e:
        print(f"SYNTAX ERR cell {i}: {e}"); nbad += 1
joined = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
for p in [COMP, PARQUET, T119, T124]:
    assert p in joined, f"missing {p}"
print("patched paths into NB; all code cells compile" if nbad == 0 else f"{nbad} cells failed")
for tag, p in [("competition", COMP), ("parquet", PARQUET), ("exp119_table", T119), ("exp124_table", T124)]:
    print(f"  {tag:13s} {p}")
