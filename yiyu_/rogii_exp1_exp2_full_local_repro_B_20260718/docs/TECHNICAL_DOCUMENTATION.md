# Technical Documentation — Full Local Repro Pack (Plan B)

**Package name:** `rogii_exp1_exp2_full_local_repro_B_20260718`  
**Competition:** `rogii-wellbore-geology-prediction`  
**Routes covered:**  
1. **EXP2** — Strict Scheme2 gate, warp35 protected anchor + ModelB-v2 (and Scheme2 sidecars)  
2. **EXP1** — Loose PairGate, warp35 vs ModelB-v2  

**Document date:** 2026-07-18  
**Verified on this machine:** `scripts/reproduce_exp1_exp2.py` → **ALL CHECKS PASSED** (OOF/LOWO RMSE deltas &lt; 1e−9; pred max abs delta ≈ 7.6e−6 float32)

---

## 0. What “Plan B” means

This pack is a **slim but scientifically complete local CV reproduction kit**.

| Included | Not included (intentionally) |
| --- | --- |
| Row-aligned targets (`well`, `target`) | Full `Xy.parquet` feature table (~2.85 GB) |
| Precomputed candidate OOF/LOWO paths (`.npz`) | Re-training LightGBM / WARP / ModelB |
| Per-well GR/trajectory caches for gate costs | Raw competition train CSV dump (optional for online) |
| Precomputed traj/GR cost table (`traj_gr_*.parquet`) | Multi‑GB Kaggle weight archives (needed only for online kernels) |
| Gate library + one-command repro script | — |
| Frozen reference predictions for bit-level checks | — |
| Online kernel source + dataset slug list | Automatic Kaggle submit |

With this pack a teammate can:

1. Re-run EXP1 and EXP2 gates offline and match published CV numbers;  
2. Inspect costs, per-well decisions, and difficulty buckets;  
3. Push the included kernels on Kaggle **if** they attach the listed weight datasets.

---

## 1. Executive summary of the two baselines

Shared geometric anchor:

```text
warp35 = full249 + 0.35 * (WARP − full249)
       = 0.65 * full249 + 0.35 * WARP
```

In both gates the dictionary key remains `"full249"` but the **array value** is `warp35`.

| ID | Gate | Pool | α | cap | margin | gap | OOF RMSE | LOWO-proxy RMSE | Public LB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EXP2** | Strict Scheme2 | 5 candidates | 0.70 | 6 | 0.75 | 0.05 | **7.101739** | **7.182616** | **6.461** |
| **EXP1** | Loose PairGate | 2 candidates | 1.00 | 12 | 0.00 | 0.00 | **6.957119** | **6.948709** | **6.535** |

**Deployment guidance:** prefer EXP2 online; treat EXP1 as a high-coverage local upper bound (better OOF, worse LB).

OOF choice counts (from successful repro):

```text
EXP1: stay warp35=371, modelb_v2=402   (moved 402/773)
EXP2: stay=595, sg_prop=105, modelb_v2=38, upf_level=19, upf_sg_modelb=16  (moved 178/773)
```

---

## 2. Package layout

```text
rogii_exp1_exp2_full_local_repro_B_20260718/
  README.md
  MANIFEST.json
  docs/
    TECHNICAL_DOCUMENTATION.md          # this file
    HANDOFF_20260717_WARP35_ANCHOR_MODELB.md
  data/
    targets.parquet                     # well, target (3,783,989 rows)
    oof_candidates.npz                  # float32 candidate paths (OOF protocol)
    lowo_candidates.npz                 # float32 candidate paths (LOWO-proxy)
    well_caches.pkl                     # 773 well GR/traj/typewell caches
    traj_gr_all_candidates.parquet      # precomputed C_traj / C_gr per well×candidate
    expected_metrics.json               # golden RMSE + tolerances
  reference_outputs/
    EXP1_loose_pair_warp35_modelb/      # frozen preds/diags/buckets/summaries
    EXP2_scheme2_warp35_plus_modelb/
  summaries/
    summary_all.csv / summary_all.json
  scripts/
    reproduce_exp1_exp2.py              # ★ one-command local CV repro
    scheme2_candidate_pool_experiments_20260716.py
    warp35_anchor_modelb_experiments_20260717.py  # original research script (needs /root/rogii)
  kernels/
    exp2_scheme2_warp35_modelb/
    pairgate_warp35_modelb/
```

---

## 3. Data contracts (must stay aligned)

### 3.1 Row index

All of the following share the **same row order** (length `N = 3,783,989`):

- `data/targets.parquet`
- every array inside `oof_candidates.npz` / `lowo_candidates.npz`
- `reference_outputs/*/pred_*.npy`

Wells are contiguous blocks. Helper: `scheme2_candidate_pool_experiments_20260716.well_slices(wells)`.

### 3.2 `targets.parquet`

| Column | Dtype | Meaning |
| --- | --- | --- |
| `well` | string | well id |
| `target` | float64 | true drift `d` used in local CV (`TVT = last_tvt + d`) |

This is a **slim export** of the public train19 cache; it does **not** contain model features.

### 3.3 Candidate NPZ keys

Both `oof_candidates.npz` and `lowo_candidates.npz` contain:

| Key | Meaning |
| --- | --- |
| `full249` | tabular base path (OOF or LOWO depending on file) |
| `raw_warp` | WARP path |
| `warp20` / `warp35` / `warp50` | blends `full249 + α (WARP−full249)` |
| `modelb_v2` | ModelB-v2 challenger |
| `sg_prop` | sg-path proposal |
| `upf_level` | UPF-level GBDT (OOF in both files for LOWO-proxy limitation) |
| `upf_sg_modelb` | UPF+sg ModelB variant (same proxy note) |

**LOWO-proxy caveat (critical):**

```text
Honest LOWO arrays:     full249, warp*, sg_prop, modelb_v2
Still 5-fold OOF proxy: upf_level, upf_sg_modelb
```

Always write **LOWO-proxy** in reports when EXP2 is evaluated under that protocol.

### 3.4 `well_caches.pkl`

List of 773 dicts (one per well), used when recomputing support costs / online-equivalent GR caches:

```text
well, s, e, md, dz, gr, last_tvt, tw_tvt, tw_gr_cal, sigma
```

`s:e` are absolute row slices into the NPZ/target arrays.

### 3.5 `traj_gr_all_candidates.parquet`

Precomputed per-well trajectory and GR costs for each stored candidate key, e.g.:

```text
full249_oof, full249_lowo, warp35_oof, warp35_lowo,
modelb_v2_oof, modelb_v2_lowo, sg_prop_oof, sg_prop_lowo,
upf_level, upf_sg_modelb, ...
```

Columns: `well`, `candidate`, `traj_cost`, `gr_cost`.  
The repro script maps logical gate names (`full249`, `modelb_v2`, …) onto these keys, then calls `add_support(...)`.

---

## 4. Cost functions and gate mathematics

### 4.1 Trajectory cost `C_traj`

Segment the candidate drift path along MD; compare implied TVT rate vs drilled `−dz/dMD`; penalize persistence jumps, magnitude, and sign disagreement (implementation: `trajectory_cost` in the Scheme2 library).

### 4.2 GR / datum cost `C_gr`

Heel-calibrated affine typewell GR vs observed GR at absolute TVT `last_tvt + candidate`, Cauchy-style:

```text
C_gr = mean log(1 + ((GR − GR_typewell(TVT)) / σ)²)
```

(subsampled every 8 rows + last point).

### 4.3 Support cost `C_support`

Within a multi-candidate pool, penalize isolation from other **families** (median abs distance). PairGate two-candidate runs still go through `add_support`; with two families this term is usually weak / near-zero after z-scoring.

### 4.4 Within-well robust z-score

For each well, across the active candidate pool:

```text
z(C) = (C − median) / max(IQR, ε)
E(c) = 0.5 * z(C_traj) + 1.0 * z(C_gr) + 0.2 * z(C_support)
```

### 4.5 Eligibility + capped move

Anchor `A` = candidate named `full249` (value = warp35). Let `c*` be the best challenger by energy.

```text
margin  = E(A) − E(c*)
top_gap = E(c_(2)) − E(c*)
```

If eligibility holds (`margin`, `gap`, `req_wins`), apply:

```text
d_final = A + α * clip(c* − A, −cap, +cap)
```

else stay on `A`.

| Parameter | EXP2 | EXP1 |
| --- | ---: | ---: |
| α | 0.70 | 1.00 |
| cap (ft) | 6 | 12 |
| margin | 0.75 | 0 |
| top_gap | 0.05 | 0 |
| req_wins | 1 | 1 |
| pool | `{warp35, upf_level, sg_prop, upf_sg_modelb, modelb_v2}` | `{warp35, modelb_v2}` |

---

## 5. CV metric definitions

Let `y` be target drift, `p` prediction, wells contiguous.

### 5.1 Pooled RMSE

```text
RMSE = sqrt( mean_i (p_i − y_i)² )
```

This is the headline number (7.101739 / 6.957119).

### 5.2 Level RMSE

Well-mean error, pooled by row count:

```text
level = sqrt( Σ_w n_w (mean(p)_w − mean(y)_w)² / N )
```

### 5.3 Swing RMSE

Within-well demeaned shape:

```text
swing = sqrt( mean( ((p−mean_w p) − (y−mean_w y))² ) )
```

### 5.4 Mean per-well RMSE

Unweighted average of per-well RMSEs.

### 5.5 Difficulty buckets

Wells stratified by **full249 true LOWO** well RMSE:

```text
good ≤ 5 | mid (5,8] | bad (8,12] | very_bad > 12
```

Bucket tables report mean well RMSE of the route vs warp35 reference, improved/worsened counts, and SSE gain.  
Reference implementation: `bucket_report(...)`.

### 5.6 Protocols

| Protocol | Candidate sources |
| --- | --- |
| **OOF** | All paths from `oof_candidates.npz` (`warp35` blend already stored) |
| **LOWO-proxy** | `lowo_candidates.npz` with UPF keys still OOF proxies |

---

## 6. How to reproduce locally (Plan B)

### 6.1 Environment

```text
Python ≥ 3.10
numpy, pandas, pyarrow (or fastparquet)
```

No GPU required for the gate CV repro (~40–60 s on a workstation for all four protocol runs).

### 6.2 One command

From the unpacked pack root:

```bash
python scripts/reproduce_exp1_exp2.py
# or
python scripts/reproduce_exp1_exp2.py --out /tmp/exp1_exp2_repro
```

The script will:

1. Load `data/*` only (no `/root/rogii` absolute paths);  
2. Run EXP1 OOF + LOWO-proxy;  
3. Run EXP2 OOF + LOWO-proxy;  
4. Compare RMSE to `data/expected_metrics.json` (tol `1e-5`);  
5. Compare predictions to `reference_outputs/*/pred_*.npy` (max abs &lt; `1e-5`);  
6. Write `repro_run/PASS.txt` or exit code 2 on failure.

### 6.3 Golden numbers (must match)

```text
EXP1 / oof         6.9571191792834135
EXP1 / lowo_proxy  6.948708963365923
EXP2 / oof         7.10173859007076
EXP2 / lowo_proxy  7.182615799152263
```

### 6.4 What success looks like

```text
[OK] EXP1_loose_pair_warp35/oof: ...
[OK] EXP2_scheme2_warp35_modelb/oof: ...
[OK] ... max|Δpred|=7.629e-06
[done] ALL CHECKS PASSED
```

Float32 reference preds can differ from float64 gate outputs at ~1e−5; that is expected.

---

## 7. Reference artifacts (already computed)

Under `reference_outputs/EXP{1,2}_*/`:

| File | Description |
| --- | --- |
| `pred_oof.npy` / `pred_lowo_proxy.npy` | float32 drift predictions |
| `costs_*.parquet` | gate costs including support z-scores |
| `diag_*.csv` | per-well `chosen`, `applied`, margins, gaps |
| `per_well_*.csv` | per-well RMSE / SSE vs reference |
| `bucket_*.csv` | difficulty-bucket summary |
| `summary_*.json` | scalar metrics for that protocol |

Use these for audits without re-running the gate.

---

## 8. Online inference (kernels)

Local Plan B does **not** re-train models. Online kernels generate the same candidate families at test time from Kaggle datasets.

### 8.1 EXP2 kernel

Path: `kernels/exp2_scheme2_warp35_modelb/`  
Slug: `yiyu0716/rogii-exp2-scheme2-warp35-modelb-v001`  
Public LB: **6.461** (submission ref `54775344`)

Attach:

```text
yiyu0716/rogii-public-train19-lgb5fold-assets
yiyu0716/rogii-full249-upflevel-lgb5fold-assets-v001
yiyu0716/rogii-public-train19-sgpath-lgb5fold-assets
yiyu0716/rogii-upflevel-sgpath-modelb-assets-v001
yiyu0716/rogii-warp-arm-v001
yiyu0716/rogii-online-common-memberpath-assets-v001
yiyu0716/rogii-modelb-v2-warpsg-assets-v001
```

### 8.2 EXP1 kernel

Path: `kernels/pairgate_warp35_modelb/`  
Slug: `yiyu0716/rogii-modelb-v2-pairgate-warp35-v001`  
Public LB: **6.535** (submission ref `54786658`)

Attach:

```text
yiyu0716/rogii-public-train19-lgb5fold-assets
yiyu0716/rogii-online-common-memberpath-assets-v001
yiyu0716/rogii-modelb-v2-warpsg-assets-v001
yiyu0716/rogii-warp-arm-v001
```

### 8.3 Submit notes (code competition)

1. `kaggle kernels push` does **not** create a competition score by itself.  
2. After COMPLETE, call `competition_submit_code(...)`.  
3. On network/401 errors: check kernel status / submission table / daily quota before retrying.

Optional smoke: set env `ROGII_MAX_TEST_WELLS` to a small positive integer.

---

## 9. Private-safe statement

Local CV and online kernels:

- use pretrained assets + test-visible GR / trajectory / typewell evidence;  
- do not read hidden true TVT at inference;  
- use fixed, pre-registered gate hyperparameters;  
- do not fit secondary selectors on test labels;  
- do not use Public LB feedback to set per-well corrections.

---

## 10. Relationship to earlier “results-only” pack

| Pack | Zip size (approx) | Can re-run gate CV? | Needs full Xy? |
| --- | ---: | --- | --- |
| Results-only teammate pack | ~43 MB | No (preds only) | For metric recompute only |
| **Plan B (this pack)** | **~250–350 MB zip** | **Yes** | **No** |
| Naive full Xy pack | ~3.2 GB zip | Yes | Yes (wasteful) |

---

## 11. Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `row mismatch` | corrupted `targets.parquet` | re-extract pack |
| missing `traj_gr` key | edited mapping | compare keys via `parquet` candidate column |
| RMSE off by ≫1e−5 | wrong NPZ / shuffled rows | verify `N=3783989` and well contiguous blocks |
| `PASS` but pred Δ ~1e−5 | float32 reference | OK if &lt; 1e−5 |
| Want to modify gate params | edit `LOOSE_PAIR` / `SCHEME2` in `reproduce_exp1_exp2.py` | do not overwrite golden expected file unless intentional |

---

## 12. Minimal API map (Scheme2 library)

Important functions in `scripts/scheme2_candidate_pool_experiments_20260716.py`:

| Function | Role |
| --- | --- |
| `well_slices` | iterate `(well_id, start, end)` |
| `trajectory_cost` / `datum_cost` / `support_cost` | cost primitives |
| `add_support` | attach support costs to traj/gr table |
| `zscore_costs` | within-pool robust z |
| `conservative_candidate_gate` | EXP1/EXP2 decision + capped move |
| `diagnose` | pooled / level / swing / mean-per-well RMSE |
| `bucket_report` | difficulty buckets vs reference |

The pack’s `reproduce_exp1_exp2.py` is the supported entry point; the older `warp35_anchor_modelb_experiments_20260717.py` still expects a full `/root/rogii` research tree.

---

## 13. Changelog

| Date | Event |
| --- | --- |
| 2026-07-17 | EXP1/EXP2 local CV + LB submits |
| 2026-07-18 | Plan B slim local repro pack; reproduce script verified PASS |

---

## 14. Citation block for teammates

```text
Anchor:   warp35 = 0.65*full249 + 0.35*WARP
EXP2:     Scheme2 α=0.70 cap=6 margin=0.75 gap=0.05 → OOF 7.101739 / LOWO-proxy 7.182616 / LB 6.461
EXP1:     PairGate α=1 cap=12 margin=0 gap=0         → OOF 6.957119 / LOWO-proxy 6.948709 / LB 6.535
Repro:    python scripts/reproduce_exp1_exp2.py
```
