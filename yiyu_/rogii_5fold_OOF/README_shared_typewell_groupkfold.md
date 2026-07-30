# Shared 5-Fold CV Split (Typewell GroupKFold)

## Purpose

This split is a **shared, fixed** cross-validation assignment for the ROGII Wellbore Geology Prediction training set. All teammates should use the same fold IDs when reporting local CV and when blending / stacking OOF predictions, so that ensemble tuning does not leak validation information across people or models.

Motivation comes from the competition discussion that **multiple horizontal wells can share the same typewell** (including pseudo-typewells). A naive GroupKFold by horizontal-well ID can place wells that share a typewell into both train and validation, which leaks typewell-related signal.

## File

- `well_id_fold.csv` — columns:
  - `well_id`: horizontal well ID (filename stem before `__horizontal_well.csv`)
  - `fold`: validation fold index in `{0,1,2,3,4}`

There are **773** wells and **no feature / target columns** in this file.

## How the folds are defined

| Item | Value |
|------|--------|
| Splitter | `sklearn.model_selection.GroupKFold(n_splits=5)` |
| Shuffle | **No** (deterministic; no random seed) |
| Sample unit | One horizontal well |
| Well order | `sorted(train/*__horizontal_well.csv)` |
| Group key | Typewell GR fingerprint: `md5(np.round(typewell["GR"], 2).tobytes())` |

Rule: wells with the **same typewell GR fingerprint** always stay in the **same** fold (entire group is either in train or in validation for a given fold).

For fold `k`, validation wells are those with `fold == k`; training wells are the remaining wells.

## Fold sizes

| fold | # validation wells |
|-----:|-------------------:|
| 0 | 155 |
| 1 | 155 |
| 2 | 155 |
| 3 | 154 |
| 4 | 154 |

Under this fingerprinting there are **752** typewell groups; **13** groups contain more than one well (**34** wells total). Those multi-well groups are the ones that would leak under well-ID-only GroupKFold.

## Usage notes

1. Use this CSV as the **only** well→fold map for shared CV / OOF blending.
2. Fold indices are **0-based** (`0..4`), matching `GroupKFold` order.
3. Do not reshuffle wells or regenerate groups with a different hash / rounding if you want numbers to stay comparable across the team.
4. This file does **not** contain TVT, GR, trajectories, or any other training features.

## Minimal Python example

```python
import pandas as pd

assign = pd.read_csv("well_id_fold.csv")  # well_id, fold

for k in range(5):
    val_ids = set(assign.loc[assign["fold"] == k, "well_id"])
    train_ids = set(assign.loc[assign["fold"] != k, "well_id"])
    # train on train_ids, validate on val_ids
```

## Provenance

Aligned with the typewell-duplicate discussion on the competition forum and the team’s `typewell_group` GroupKFold recipe (group by typewell GR hash, then `GroupKFold(n_splits=5)` with no shuffle).
