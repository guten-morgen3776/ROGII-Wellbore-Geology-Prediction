# Handoff: warp35-anchor × ModelB-v2 (loose pair-gate + true Scheme2)

Date: 2026-07-17  
Status: local OOF + LOWO-proxy complete  
Artifacts: `/root/rogii/cv/artifacts/warp35_anchor_modelb_20260717/`  
Script: `/root/rogii/cv/warp35_anchor_modelb_experiments_20260717.py`

## Setup

Both experiments keep ModelB-v2 as the challenger path; only the **anchor** changes from raw full249 to:

```text
warp35 = full249 + 0.35 * (WARP - full249)
```

| Exp | Gate | Params | Anchor value | Pool |
|---|---|---|---|---|
| EXP1 | loose pair-gate (7.203 recipe) | α=1.0, cap=12, margin=0, gap=0, w=1 | warp35 | `{anchor, modelb_v2}` |
| EXP2 | true Scheme2 | α=0.70, cap=6, margin=0.75, gap=0.05, w=1 | warp35 | Scheme2 four + `modelb_v2` |

LOWO-proxy: warp35_lowo + modelb_v2_lowo; Scheme2 side candidates `upf_level` / `upf_sg_modelb` remain 5fold OOF proxies; `sg_prop` uses LOWO-anchor rebuild.

## Results

| Route | OOF CV | LOWO-proxy CV | applied (OOF) | notes |
|---|---:|---:|---:|---|
| REF: loose pair full249↔ModelB | **7.192** | 7.103 | 437 | reproduces ~7.203 (Δ≈0.01 impl) |
| **EXP1: loose pair warp35↔ModelB** | **6.957** | **6.949** | 402 | best of the two |
| **EXP2: Scheme2 + ModelB, warp35 anchor** | **7.102** | **7.183** | 178 | ModelB chosen only 38 wells OOF |
| warp35 direct | 7.363 | 7.518 | — | — |
| ModelB-v2 direct | 6.415 | 6.405 | — | — |
| prior E4 (warp35 Scheme2, no ModelB) | 7.138 | 7.271 | 163 | for context |
| prior E1 exact Scheme2 + ModelB (full249 anchor) | 7.653 | — | 141 | for context |

### EXP1 choice (OOF)

```text
stay on warp35-anchor: 371
take ModelB-v2: 402
```

### EXP2 choice (OOF)

```text
stay on warp35-anchor: 595
sg_prop: 105
modelb_v2: 38
upf_level: 19
upf_sg_modelb: 16
```

## Takeaway

1. Swapping the loose pair-gate anchor to warp35 improves OOF **7.19 → 6.96** and LOWO **7.10 → 6.95**.
2. True Scheme2 + ModelB with warp35 anchor lands at **OOF 7.102 / LOWO 7.183** — better than E1-on-full249 (7.65) and slightly better than E4 without ModelB (7.138) on OOF; LOWO is between E4 and EXP1.
3. EXP1 is aggressively open (402 ModelB wells) → strong CV, higher LB risk. EXP2 stays conservative (38 ModelB wells).

## Submission (2026-07-17) — EXP1 loose pair-gate warp35 (CV 6.957)

- Kernel: `yiyu0716/rogii-modelb-v2-pairgate-warp35-v001` v1  
  https://www.kaggle.com/code/yiyu0716/rogii-modelb-v2-pairgate-warp35-v001
- Recipe: same as pairgate CV7.203 online stack; anchor = warp35
- Message: `loose pairgate ModelB-v2 warp35-anchor CV6.957119 private-safe`
- Code: `code/kaggle_kernel_rogii-modelb-v2-pairgate-warp35-v001/`
- Poll log: `cv/artifacts/warp35_anchor_modelb_20260717/submit_pairgate_warp35_poll.log`
- Note: nvidia-kaggle `submit_kernel.py` 401'd with `KAGGLE_API_TOKEN=key`; used `kaggle kernels push` + `competition_submit_code` (yiyu kaggle.json) instead.
