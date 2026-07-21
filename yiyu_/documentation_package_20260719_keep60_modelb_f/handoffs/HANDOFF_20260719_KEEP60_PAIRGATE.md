# HANDOFF — keep=60 PairGate (EXP1) OOF (2026-07-19)

## Verdict

**keep60 + WARP35 + loose PairGate OOF = 6.495739**  
远强于旧 EXP1 Pair（6.957）与 keep60 Scheme2（7.083）。

## Recipe

```text
anchor = WARP35 (=0.65*full249+0.35*WARP)
pool   = (WARP35, modelb_v2_keep60)
gate   = PairGate α=1.0, cap=±12, margin=0, gap=0, req_wins=1
```

## Results

| Setting | OOF RMSE | applied | choose modelb |
|---------|---------:|--------:|--------------:|
| S00 Scheme2 keep24 | 7.102 | 178 | 38 |
| keep60 Scheme2 | 7.083 | 168 | 61 |
| EXP1 Pair keep24 + old ModelB | 6.957 | 402 | 402 |
| **keep60 Pair + new ModelB** | **6.496** | **438** | **438** |
| ModelB keep60 direct | 5.855 | — | — |
| WARP35 direct | 7.363 | — | — |

Δ vs EXP1 old Pair: **−0.461**  
Δ vs keep60 Scheme2: **−0.587**  
Δ vs S00 Scheme2: **−0.606**

Artifacts: `cv/artifacts/keep60_full_scheme2_20260718/EXP1_loose_pair_warp35_modelb_keep60/`

## Note

PairGate historically worse on Public LB than Scheme2 (e.g. Pair LB 6.535 vs Scheme2 6.461) despite better local CV — treat as exploratory until user authorizes submit / LOWO check.
