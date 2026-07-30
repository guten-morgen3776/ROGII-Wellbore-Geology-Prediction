# Typewell duplication in the ROGII dataset, and the group assignment

**ROGII – Wellbore Geology Prediction** — findings and the derived split table.

| File | Contents |
|---|---|
| `README.md` | This document |
| `typewell_groups.csv` | `case, split, typewell_group` for all 776 cases (773 train + 3 test) |
| `figures/typewell_groups.png` | Group-size distribution; threshold sensitivity |

Verified on `input/train/*__typewell.csv` (773 files) and `input/test/*__typewell.csv` (3 files),
2026-06-01.

---

## 1. Findings

- The dataset contains **776 typewell files**, holding **54–57 physically unique typewells**.
- The same logged well is issued to many cases after being cut to a **different depth window** and
  shifted to a **different TVT datum**.
- **763 of 776 cases (98%)** carry a typewell that is shared with at least one other case.
- The largest group covers **71 cases**; median group size 11, mean 14.3; 13 groups are singletons.
- Group sizes:

  | 1 case | 2–5 | 6–10 | 11–20 | 21–40 | 41–71 |
  |---|---|---|---|---|---|
  | 13 groups | 4 | 9 | 14 | 11 | 3 |

- The groups coincide with geographic fields:
  - median inter-well distance **6,631 ft within a group** vs **61,205 ft across groups**; every
    group's widest pair is under 25,000 ft;
  - **90% of wells have their nearest neighbour in their own group** (81% at k=5, 72% at k=10);
  - within a group the bottom of the typewell slice (`tw_tvt_max`) is **identical for 100% of the
    cases** (spread 0) while the top varies (380–1016 ft) — the slices are cut upward from a shared
    bottom anchor, i.e. one group shares one absolute TVT datum.
- Under `GroupKFold(groups=well)`, **88–100% of the validation typewell groups in each fold are
  also present in the training fold**. Under `GroupKFold(groups=typewell_group)`, no typewell —
  and, per the point above, no field — is shared across a fold boundary.

---

## 2. Why direct comparison does not reveal it

| Comparison method | "Unique" typewells (of 776) | Reason |
|---|---|---|
| Exact file/byte match | 755 | Catches whole-file copies only (16 groups) |
| Exact GR-series match (rounded) | 752 | A different window or datum makes the log look different |
| GR match on absolute TVT | ≈ whole-file copies only | Only literal copies align on the same TVT axis |
| **Lag-aligned match + exact RMSE** | **54–57** | Recovers the duplicates once the datum shift is undone |

```
        one physical reference well (e.g. the reference well of field X)
              |
              +-- issued to case A: depth window [11200, 12100], TVT datum +0    \
              +-- issued to case B: depth window [11500, 12400], TVT datum +37    > different window
              +-- issued to case C: depth window [11000, 11900], TVT datum -12   /  AND different datum
                                                                                   => three distinct files

        On the overlapping interval, shifted by the datum difference,
        the GR curves match point for point (RMSE = 0): the same recorded log.
```

TVT spans range from 322 to 1399 ft per case (median ≈ 900 ft), and most duplicate pairs disagree
on absolute TVT.

---

## 3. Method

All 776 x 776 pairs were compared. Three numerical points, each of which otherwise over-splits the
groups:

1. **Common absolute phase grid.** Each well is interpolated onto `TVT / RES` lattice points with
   `RES = 0.5 ft`. A grid built relative to each well's own `tmin` introduces a sub-sample phase
   shift from the fractional part of `tmin`, and an identical log then fails to match at any
   integer lag (a residual of a few GR units remains).
2. **Lag search by FFT normalised cross-correlation**, with the "absolute-TVT alignment" lag added
   as a candidate. The lag is the datum shift.
3. **RMSE evaluated exactly in the time domain.** Assembling `Σa² + Σb² − 2Σab` via FFT suffers
   catastrophic cancellation and reports RMSE 2–7 for identical pairs; an earlier attempt using it
   concluded there were ~100 unique typewells.

Pairs satisfying (overlap ≥ threshold ft) and (RMSE ≤ threshold GR) are linked with union-find; the
connected components are the unique typewells.

**Sensitivity.** The RMSE tolerance does not affect the count, because matching segments agree
exactly:

| RMSE tolerance (GR) | 0.3 | 0.5 | 1.0 | 1.5 | 2.0 | 3.0 | 5.0 |
|---|---|---|---|---|---|---|---|
| Unique typewells | 54 | 54 | 54 | 54 | 54 | 54 | 54 |

Requiring a longer overlap separates groups whose only evidence was a short common interval:

| Minimum overlap (ft) | 100 | 150 | 200 | 300 | **400** | 500 |
|---|---|---|---|---|---|---|
| Unique typewells | 54 | 54 | 54 | 54 | **57** | 60 |

The "57 unique typewells" figure reported on the forum corresponds to a 400 ft minimum overlap.

**Cliques, not chains.** In the largest group all 2,485 of 2,485 pairs match directly, so the
components are not merged by transitivity:

```
group size 71 : edge density 1.00 (2485/2485 pairs match directly)
group size 53 : edge density 1.00 (1378/1378)
group size 42 : edge density 1.00 ( 861/ 861)
```

**Shipped assignment:** RMSE tolerance 1.0 GR, minimum overlap 200 ft → **54 groups**
(`typewell_groups.csv`). A 400 ft minimum overlap gives the 57-group variant.

---

## 4. Using the table

```python
import pandas as pd
from sklearn.model_selection import GroupKFold

g  = pd.read_csv("typewell_groups.csv")            # case, split, typewell_group
tw = train_df["well"].map(g.set_index("case").typewell_group)

for tr, va in GroupKFold(n_splits=5).split(X, y, groups=tw):
    ...   # no typewell, and no field, is shared between train and validation
```

| Column | Description |
|---|---|
| `case` | Case / well id, as in the file names (`<case>__typewell.csv`) |
| `split` | `train` (773) or `test` (3) |
| `typewell_group` | Integer group id, 0-based, 54 groups. Same id ⇔ physically the same typewell |

---

## 5. Note on the public test cases

The 3 public test cases fall into groups that already exist in train (groups #19, #2, #19), and
their typewell files are byte-identical to the training files of the same id. These 3 cases are a
submission-format sample, not a sample of the hidden test, so this says nothing about which
typewells or fields the hidden test contains.
