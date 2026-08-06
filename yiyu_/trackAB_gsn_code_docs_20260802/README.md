# ROGII Track A / Track B — Code & Docs Pack (2026-08-02)

This zip contains **scripts and documentation only** (no model weights / OOF `.npy` assets).

## Layout
- `docs/HANDOFF_20260802_TRACK_A_TRACK_B_GSN_CV.md` — English handoff: methods + GSN CV changes
- `docs/HANDOFF_20260802_GSN_DIRECT_PATH_SYNTHESIS.md` — Track B GSN direct synthesis handoff
- `docs/gsn-path-two-tracks-20260802.mdc` — Cursor rule memory
- `scripts/` — reproduction scripts (originally under `/root/rogii/cv/`)

## Best formal result (documented)
`gsn* = 0.75 * dual + 0.25 * RCR` inside CV6.10 five-arm postprocess → **6.083359** (vs CV6.10 **6.101265**).

Artifacts on the original machine live under `/root/rogii/OOF/` (not included here).

Protocol: `geo_kmeans_5fold + future_only_unknown_segment + private_safe`
