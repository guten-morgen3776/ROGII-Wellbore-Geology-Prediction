# FG2-NUPF-A2 334 — Build Order

All new outputs must land under `/root/rogii/OOF/`. Use the geo5 fold map only.

Assume:

```bash
ROOT=/root/rogii
PKG=$ROOT/OOF/ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731
PY=${PY:-$ROOT/.venv_gbdt/bin/python}
export PYTHONPATH=$PKG/code/cv:$PKG/code/full249_source:$PKG/code/upf_fg2_deploy:$PKG/code/a2_deploy:${PYTHONPATH:-}
```

Prefer `--workers 128` / `--sidecar-jobs 128` on this 132-core host unless a step OOMs.

---

## Stage 1 — full249 geo5 (249)

```bash
$PY $PKG/code/cv/rebuild_full249_geo_kmeans_fold_oof.py
# (or reuse existing OOF/full249_geo5fold_* feature root listed in ASSET_MANIFEST.json)
```

Confirm outer OOF exists and fold SHA matches `protocol/FOLD_SHA256.txt`.

## Stage 2 — FG2 (26)

```bash
$PY $PKG/code/cv/formcoord_standalone_geo5.py
# then per-fold / suite:
$PY $PKG/code/cv/full249_fg2_onefold.py --fold K   # see script --help for exact flags
$PY $PKG/code/cv/summarize_full249_fg2_geo5.py
```

## Stage 3 — HMM path OOF

```bash
$PY $PKG/code/cv/run_hmm_h_oof_geo_kmeans.py
# smoother / emission helpers:
#   exact_hmm_smoother_geo5_20260726.py
#   hmm_h_emission.py
```

Expect `OOF/hmm_exp224/oof.npy` (or update ASSET_MANIFEST path if you write elsewhere).

## Stage 4 — Nested path stacks (full249 / WARP / STRIDE)

```bash
$PY $PKG/code/cv/build_full249_a2_nested_paths_geo5_20260724.py \
  --out-dir $ROOT/OOF/full249_whs_a2_nested_paths_geo5_REPRO \
  --workers 128 --threads-per-job 16

$PY $PKG/code/cv/build_full249_a2_nested_warp_geo5_20260724.py
$PY $PKG/code/cv/build_full249_a2_nested_stride_weights_geo5_20260724.py
$PY $PKG/code/cv/build_full249_a2_nested_path_distill_geo5_20260724.py

# Optional strict WARP geo5 replay:
$PY $PKG/code/cv/replay_final_warp_geo5_checkpoints_20260729.py
$PY $PKG/code/cv/assemble_a2_warp_paths_strict_geo5_20260729.py
```

Required tensors for later stages:

- `full249_nested_by_outer.npy`
- `warp_nested_by_outer.npy`
- `stride_nested_by_outer.npy`

## Stage 5 — Nested A2 sidecars (49)

```bash
$PY $PKG/code/cv/train_full249_whs_a2_nested_geo5_20260724.py \
  --cmd all \
  --path-root $ROOT/OOF/full249_whs_a2_nested_paths_geo5_REPRO \
  --output $ROOT/OOF/full249_whs_a2_nested_geo5_REPRO \
  --sidecar-jobs 128 --threads-per-fold 32
```

Produces `sidecars/a2_sidecar_outer{0..4}.npy`.

## Stage 6 — Nested UPF10

```bash
$PY $PKG/code/cv/build_nested_upf10_geo5.py \
  --out $ROOT/OOF/upf10_nested_geo5_REPRO \
  --nested-full249 $ROOT/OOF/full249_whs_a2_nested_paths_geo5_REPRO/full249_nested_by_outer.npy
```

Produces `upf10_sidecar_outer{0..4}.npy`.

## Stage 7 — Train 285 + 334 per fold

```bash
OUT=$ROOT/OOF/full249_fg2_nestedupf_a2_geo5_REPRO
mkdir -p $OUT/logs
seq 0 4 | xargs -P 5 -I{} bash -c \
  '$PY '"$PKG"'/code/cv/train_full249_fg2_nestedupf_a2_onefold.py \
     --fold "$1" \
     --upf-root '"$ROOT"'/OOF/upf10_nested_geo5_REPRO \
     --out-root '"$OUT"' \
     --threads 25 \
     > '"$OUT"'/logs/fold"$1".log 2>&1' _ {}
```

## Stage 8 — Summarize

```bash
$PY $PKG/code/cv/summarize_full249_fg2_nestedupf_a2_geo5.py --root $OUT
```

Target (canonical assets):

| Variant | Pooled RMSE |
|---|---:|
| FG2_NUPF (285) | 7.704225 |
| FG2_NUPF_A2 (334) | **7.071852** |

## Fast path (reuse frozen host assets)

If `ASSET_MANIFEST.json` paths already exist on this machine, you can skip Stages 1–5 and only re-run Stage 6–8 (or Stage 7–8 if UPF sidecars are already present).

## Deploy assets (optional)

```bash
$PY $PKG/code/cv/build_fg2_nupf_deploy_assets_20260726.py
$PY $PKG/code/cv/build_full249_a2_deploy_caches_20260725.py
```
