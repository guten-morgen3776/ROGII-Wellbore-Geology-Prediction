# ROGII Memberpath + ModelB-v2 Assets Pack (2026-07-18)

This pack bundles two Kaggle datasets used by the ModelB-v2 online stack:

1. **`rogii-online-common-memberpath-assets-v001`** — online sg/member path runtime + selectors  
2. **`rogii-modelb-v2-warpsg-assets-v001`** — final ModelB-v2 5-fold LightGBM weights (329 features)

## Quick start

```bash
unzip rogii_memberpath_modelb_v2_assets_pack_20260718.zip
cd rogii_memberpath_modelb_v2_assets_pack_20260718
```

Read the English technical document:

```text
TECHNICAL_DOCUMENTATION.md
```

File inventory / SHA-256:

```text
PACK_MANIFEST.json
```

## Layout

```text
assets/
  rogii-online-common-memberpath-assets-v001/
  rogii-modelb-v2-warpsg-assets-v001/
```

## One-line roles

| Asset | Role |
|---|---|
| memberpath | Build online `sg_*` / `memb_*` / `warp_sg_*` sidecar features |
| modelb-v2-warpsg | Predict ModelB-v2 challenger drift from the 329-column feature frame |

They are complementary: **A constructs features, B scores them.**
