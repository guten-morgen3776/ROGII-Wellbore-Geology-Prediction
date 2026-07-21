# keep=60 ModelB-f matrix — stage CV

## Definitions

- **ModelB-f1**: full249 + full249-anchor sg/member (no warp sg)
- **ModelB-f2**: full249 + warp sg + cross (= prior keep60 ModelB-v2) — reused
- **ModelB-f3**: exp249-anchor + warp sg + cross (= prior keep60 ModelB-v3) — reused
- **full249_warp**: WARP35 = 0.65*full249 + 0.35*WARP
- **exp249**: 0.60*full249 + 0.20*WARP + 0.20*HMM

## Direct OOF

| path | RMSE |
|------|-----:|
| direct/full249 | 7.876971 |
| direct/full249_warp | 7.362776 |
| direct/exp249 | 7.238463 |
| direct/modelb_f1 | 6.452281 |
| direct/modelb_f2 | 5.854847 |
| direct/modelb_f3 | 5.675662 |
| direct/sg_prop_keep60 | 6.791281 |

## Gate matrix (Pair + Scheme2)

| step | cell | gate | anchor | model | RMSE | applied |
|-----:|------|------|--------|-------|-----:|--------:|
| 4 | PAIR_full249_f1 | pair | full249 | modelb_f1 | 7.158829 | 438.0 |
| 4 | SCHEME2_full249_f1 | scheme2 | full249 | modelb_f1 | 7.638971 | 134.0 |
| 5 | PAIR_full249_f2 | pair | full249 | modelb_f2 | 6.816003 | 460.0 |
| 5 | SCHEME2_full249_f2 | scheme2 | full249 | modelb_f2 | 7.667397 | 135.0 |
| 6 | PAIR_full249_f3 | pair | full249 | modelb_f3 | 6.610814 | 468.0 |
| 6 | SCHEME2_full249_f3 | scheme2 | full249 | modelb_f3 | 7.671285 | 134.0 |
| 7 | PAIR_full249_warp_f2 | pair | full249_warp | modelb_f2 | 6.495739 | 438.0 |
| 7 | SCHEME2_full249_warp_f2 | scheme2 | full249_warp | modelb_f2 | 7.082734 | 168.0 |
| 8 | PAIR_full249_warp_f3 | pair | full249_warp | modelb_f3 | 6.408145 | 436.0 |
| 8 | SCHEME2_full249_warp_f3 | scheme2 | full249_warp | modelb_f3 | 7.118002 | 170.0 |
| 9 | PAIR_exp249_f3 | pair | exp249 | modelb_f3 | 6.506689 | 388.0 |
| 9 | SCHEME2_exp249_f3 | scheme2 | exp249 | modelb_f3 | 7.100019 | 110.0 |
