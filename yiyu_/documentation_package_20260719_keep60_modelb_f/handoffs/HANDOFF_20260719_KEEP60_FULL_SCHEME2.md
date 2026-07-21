# HANDOFF — keep=60 full Scheme2 pipeline (2026-07-18/19)

## Verdict

**keep=60 完整 Scheme2（EXP2 配方）OOF = 7.082734**  
相对正式主线 **S00 EXP2 7.101739：−0.019**（小幅改进）。

ModelB-v2 本身提升很大（OOF **5.855** vs 旧 **6.415**，−0.56），但 Scheme2 很保守（~78% 井仍锁在 WARP35 锚上），所以终局增益被门控吃掉大部分。

## Pipeline completed

| Stage | Result |
|-------|--------|
| 1 full249 sg+member keep60 | sg_prop RMSE **6.791**; sg 17 / memb 29 cols |
| 2 WARP sg keep60 | warp sg_prop RMSE **7.579** (128 workers) |
| 3 ModelB-v2 5-fold | OOF **5.854847** (329 feats, lgb-jobs=128) |
| 4 traj/gr refresh | modelb_v2_oof + sg_prop_oof recomputed |
| 5 Scheme2 EXP2 OOF | **7.082734** |

Artifacts: `cv/artifacts/keep60_full_scheme2_20260718/`  
Report: `FINAL_REPORT.json`

## Head-to-head vs S00

| Metric | S00 (keep24) | keep60 | Δ |
|--------|-------------:|-------:|--:|
| Scheme2 EXP2 OOF RMSE | **7.101739** | **7.082734** | **−0.019** |
| level / swing | 5.307 / 4.719 | 5.295 / 4.704 | slight ↓ |
| well-mean RMSE | 5.600 | 5.571 | −0.029 |
| applied wells | 178 (23.0%) | 168 (21.7%) | −10 |
| choose modelb_v2 | 38 | **61** | +23 |
| choose sg_prop | 105 | 62 | −43 |
| stay on WARP35 (`full249` slot) | 595 | 605 | +10 |

Direct baselines (no gate):

| Path | RMSE |
|------|-----:|
| ModelB keep60 | **5.855** |
| ModelB S00 (old) | 6.415 |
| sg_prop keep60 | 6.791 |
| WARP35 | 7.363 |
| full249 | 7.877 |

## Decision board

```text
KEEP60 Scheme2 OOF: 7.083  (vs S00 7.102, −0.019)  — mild advance locally
ModelB keep60: 5.855 vs old 6.415  — strong sidecar gain, gated away
Formal submit still S00 LB 6.461 until authorized
NEXT options:
  1) LOWO ModelB+Scheme2 proxy for keep60 (not run yet)
  2) Soften Scheme2 / raise modelb selection share to harvest ModelB gain
  3) Submit keep60 kernel only if user authorizes
Parallelism memory: use up to 128/132 cores (.cursor/rules/hardware-128-cores.mdc)
```

## Note

- Stage2/3 already used **128** workers / lgb-jobs (see `run_stage2plus.log`).
- LOWO ModelB for keep60 **not** rebuilt; Scheme2 LOWO-proxy not re-run.
- Selector for full249 sidecars: ET+LGB (lightgbm via `.python_pkgs`).
