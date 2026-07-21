# HANDOFF 20260719 — keep=60 ModelB-f matrix (f1/f2/f3 + gates)

Artifacts: `cv/artifacts/keep60_modelb_f_matrix_20260719/`  
Script: `cv/keep60_modelb_f_matrix_20260719.py`  
Tables: `STAGE_CV_TABLE.md`, `STAGE_CV_TABLE.csv`, `FINAL_REPORT.json`

## Naming (KEEP=60)

| ID | Recipe | Source |
|----|--------|--------|
| **ModelB-f1** | full249 + full249-anchor sg/member (295 feat) | **newly trained** |
| **ModelB-f2** | full249 + warp sg + cross (329) | reused keep60 ModelB-v2 |
| **ModelB-f3** | exp249-anchor + warp sg + cross (329) | reused keep60 ModelB-v3 |

Aliases: `ASSET_ALIASES.json`. Dataset symlink: `datasets_upload/rogii-modelb-f3-exp249-keep60-warpsg-assets-v001` → keep60 v3 assets.

See `STAGE_CV_TABLE.md` for full CV board.
