# HANDOFF 20260719 — keep=60 P01 (WARP35 + PairGate + ModelB-v3)

## Recipe
P01 @ keep=60: WARP35-anchor + loose PairGate (α=1, cap=±12, margin=0, gap=0) + ModelB-v3 (exp249-anchor sg+member keep60, WARP sg keep60).

## Results

| metric | value |
|--------|------:|
| **P01 keep60 PairGate OOF** | **6.408145** |
| P01 keep24 baseline | 6.719738 |
| Δ vs P01 | **−0.312** |
| ModelB-v3 keep60 direct OOF | 5.676 |
| keep60 Pair + ModelB-v2 (prior) | 6.496 |
| applied wells | 436 / 773 (56.4%) |
| choices | ModelB-v3:436 / WARP35:337 |

## Artifacts
- Orchestrator: `cv/keep60_p01_modelb_v3_pairgate_20260719.py`
- Out: `cv/artifacts/keep60_p01_modelb_v3_pairgate_20260719/`
- ModelB-v3 OOF: `run_20260719_033014/modelb_v3_exp249_sgmember_warpsg_rel/oof.npy`
- Pair: `P01_pair_warp35_v3_keep60/`
- Report: `FINAL_REPORT.json`

## Notes
- keep=60 confirmed at sg stage (`n_candidates_mean=60.00`).
- Local CV improves vs quarantined P01; PairGate historically can look better locally than on LB vs Scheme2 — still exploratory / private-safe.
- No submit.

## Decision board delta
```text
P01 keep24: 6.720 quarantine
P01 keep60: 6.408 (−0.31 local) — stronger local PairGate; LB risk unchanged
正式主线仍为 S00/EXP2 Scheme2 LB 6.461
```
