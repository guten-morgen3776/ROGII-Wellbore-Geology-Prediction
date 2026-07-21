# EXP1 + EXP2 Full Local Repro Pack (Plan B)

**Verified:** `python scripts/reproduce_exp1_exp2.py` → ALL CHECKS PASSED  
**Date:** 2026-07-18

## What you get

A **slim** offline kit to fully re-run the two warp35+ModelB CV baselines without the 2.85 GB feature table:

| Route | OOF | LOWO-proxy | Public LB |
| --- | ---: | ---: | ---: |
| **EXP2** strict Scheme2 | **7.101739** | **7.182616** | **6.461** |
| **EXP1** loose PairGate | **6.957119** | **6.948709** | **6.535** |

## Quick start

```bash
# unpack zip, then:
cd rogii_exp1_exp2_full_local_repro_B_20260718
python scripts/reproduce_exp1_exp2.py
```

Requires: `numpy`, `pandas`, `pyarrow` (or fastparquet). CPU only; ~1 minute.

## Read next

**`docs/TECHNICAL_DOCUMENTATION.md`** — full English technical document (data contracts, gate math, metrics, LOWO-proxy caveats, kernel dataset slugs, troubleshooting).

## Layout

```text
data/                 targets + candidate NPZs + well_caches + traj/GR costs
reference_outputs/    frozen EXP1/EXP2 preds & diagnostics
scripts/reproduce_exp1_exp2.py   ← one-command repro
kernels/              online inference sources
docs/                 detailed technical documentation
```

## Note

Kaggle **model weight** datasets are not bundled (hundreds of MB–GB). They are only required to push the online kernels; local CV repro does not need them.
