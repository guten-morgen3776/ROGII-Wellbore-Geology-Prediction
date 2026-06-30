"""Create a no-overlap-contact-override version of rogii-lb7295-public-rebuild.ipynb.

ONLY removes the overlap-well contact override (the train-contact ground-truth leak); every
other cell is byte-identical to the original. Three touchpoints are neutralized:
  - cell 17 : in-loop physical override  (tvt_phys = tvt_from_contacts -> None; selector used)
  - cell 36 : guarded post-blend override (whole cell -> documented no-op, keeps the blend)
  - cell 38 : gold contact candidate (line ~269) + override re-apply (line ~648) removed
Each edit asserts exactly one match so a silent failure is impossible.
"""
import json, sys, copy

SRC = "pub_nb/rogii-lb7295-public-rebuild.ipynb"
DST = "pub_nb/rogii-lb7295-public-rebuild-NO-OVERLAP-OVERRIDE.ipynb"

nb = json.load(open(SRC))
cells = nb["cells"]

def get(i):
    return "".join(cells[i].get("source", []))

def put(i, s):
    cells[i]["source"] = s.splitlines(keepends=True)
    # clear any stored outputs/exec count for cleanliness of a fresh notebook
    if cells[i].get("cell_type") == "code":
        cells[i]["outputs"] = []
        cells[i]["execution_count"] = None

def replace_once(s, old, new, tag):
    n = s.count(old)
    assert n == 1, f"[{tag}] expected exactly 1 match, found {n}"
    return s.replace(old, new)

# ---- cell 17: disable the in-loop contact override (tvt_phys) ----
c17 = get(17)
c17 = replace_once(
    c17,
    "            tvt_phys = tvt_from_contacts(hw_tr, tw_tr)\n            print(f'  Physical model OK')",
    "            tvt_phys = None  # CONTACT OVERRIDE REMOVED (overlap leak): use selector for every well\n"
    "            print(f'  visible well: contact override disabled -> selector')",
    "cell17 tvt_phys",
)
# sanity: the only remaining tvt_from_contacts in cell17 must be gone (now 0 calls)
assert "tvt_from_contacts(" not in c17, "cell17 still calls tvt_from_contacts"
put(17, c17)

# ---- cell 36: neutralize the whole guarded override cell (keep the blend) ----
put(36,
    "# overlap-well contact override REMOVED (no-leak version).\n"
    "# The original cell re-applied tvt_from_contacts on train<->test overlap wells (a ground-truth\n"
    "# leak that is a no-op on the disjoint private set). Here it is a documented no-op so the\n"
    "# 0.55*sp45 + 0.45*fleongg blend is kept unchanged.\n"
    "print('guarded contact override REMOVED (no-leak version): submission.csv kept as the blend')\n")

# ---- cell 38: remove the gold contact candidate + the override re-apply ----
c38 = get(38)
c38 = replace_once(
    c38,
    "    out.update(_gold_contact_candidate(wid, hw_masked, data_dir))\n",
    "    # CONTACT CANDIDATE REMOVED (overlap leak): out.update(_gold_contact_candidate(wid, hw_masked, data_dir))\n",
    "cell38 contact candidate",
)
c38 = replace_once(
    c38,
    "        _profile_sub = _gold_reapply_guarded_contact_override(_profile_sub[['id', 'tvt']], _GOLD_DATA)\n",
    "        _profile_sub = _profile_sub[['id', 'tvt']]  # CONTACT OVERRIDE RE-APPLY REMOVED (overlap leak)\n",
    "cell38 reapply",
)
put(38, c38)

# ---- top markdown note (documentation only; no computation) ----
note = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "# NO-OVERLAP-OVERRIDE variant of `rogii-lb7295-public-rebuild`\n",
        "\n",
        "Identical to the original notebook **except** the overlap-well *contact override* is removed\n",
        "(the only change). This isolates how much of the public LB 7.295 came from the train↔test\n",
        "overlap contact leak (a no-op on the disjoint private set) vs genuine model quality.\n",
        "\n",
        "Removed in exactly 3 places (everything else byte-identical):\n",
        "- **cell ~18 (was 17)**: in-loop `tvt_phys = tvt_from_contacts(...)` → `None` (selector used for every well)\n",
        "- **cell ~37 (was 36)**: guarded post-blend contact override → documented no-op (keeps the blend)\n",
        "- **cell ~39 (was 38)**: gold `_gold_contact_candidate` dropped from the pool + `_gold_reapply_guarded_contact_override` not applied\n",
        "\n",
        "Expectation (from EXP/exp162 leak-free honest CV = 9.136): public LB should rise toward ~9 ft.\n",
    ],
}
cells.insert(0, note)

json.dump(nb, open(DST, "w"), ensure_ascii=False, indent=1)

# ---- verify: tvt_from_contacts / override are only DEFINED or COMMENTED, never CALLED ----
nb2 = json.load(open(DST))
calls = []
for i, c in enumerate(nb2["cells"]):
    s = "".join(c.get("source", []))
    for ln in s.splitlines():
        st = ln.strip()
        if st.startswith("#"):
            continue
        # a real call = name followed by '(' but not a 'def ' line
        for fn in ["tvt_from_contacts(", "_gold_contact_candidate(", "_gold_reapply_guarded_contact_override("]:
            if fn in ln and not st.startswith("def "):
                calls.append((i, fn, st[:80]))
print("wrote", DST, "cells:", len(nb2["cells"]))
print("remaining LIVE override calls (should be empty):")
for c in calls:
    print("  ", c)
assert not calls, "an override path is still live!"
print("OK: no live contact-override calls remain.")
