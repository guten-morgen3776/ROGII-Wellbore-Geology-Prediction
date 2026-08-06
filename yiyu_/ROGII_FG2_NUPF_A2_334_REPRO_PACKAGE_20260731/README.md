# FG2-NUPF-A2 334D Reproduction Package

**Recipe:** `249 full249 + 26 FG2 + 10 nested UPF + 49 nested A2 = 334`  
**Protocol:** `geo_kmeans_5fold + future_only_unknown_segment + private_safe`  
**Canonical pooled RMSE:** **7.071852**

This package ships the **code**, **feature schemas**, **frozen fold models / OOF**, and a **detailed English technical spec** needed to rebuild or audit the FG2-NUPF-A2 334-dimensional LightGBM model. Large nested tensors (`.npy` / `.parquet`) stay on the host and are indexed in `ASSET_MANIFEST.json`.

## Start here

1. **Technical documentation (English):** [`docs/TECHNICAL_SPEC.md`](docs/TECHNICAL_SPEC.md)
2. **Stage-by-stage build order:** [`BUILD_ORDER.md`](BUILD_ORDER.md)
3. **Integrity check:** `python verify_package.py`
4. **Host asset index:** `ASSET_MANIFEST.json`

## Feature blocks

| Block | Dim | Role |
|---|---:|---|
| full249 | 249 | Base tabular features |
| FG2 | 26 | TopMarker + formation-surface consistency |
| Nested UPF | 10 | Deterministic UPF9 + nested full249 comparator |
| Nested A2 | 49 | Distilled full249 / WARP / HMM / STRIDE paths + consensus / physics / windows |

## Layout

```text
code/cv/                 builders & trainers
code/full249_source/     public 249 feature source
code/upf_fg2_deploy/     UPF / FG2 deploy helpers
code/a2_deploy/          A2 deploy helpers
code/warp/               WARP deploy + train trees
protocol/                fold map + feature name lists
frozen_models/           canonical 334 LightGBM fold models
frozen_oof/              canonical OOF vector + protocol JSON
results/                 handoffs + SUMMARY
docs/TECHNICAL_SPEC.md   full English specification
```

## Final training entrypoint

```bash
python code/cv/train_full249_fg2_nestedupf_a2_onefold.py --fold K \
  --upf-root /root/rogii/OOF/upf10_nested_geo5_20260726 \
  --out-root /root/rogii/OOF/<your_exp>
python code/cv/summarize_full249_fg2_nestedupf_a2_geo5.py --root /root/rogii/OOF/<your_exp>
```

Repackager on host: `/root/rogii/cv/build_fg2_nupf_a2_334_repro_package_20260731.py`
