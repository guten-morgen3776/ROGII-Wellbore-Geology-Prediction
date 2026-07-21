## Overview

For each well, I resample and align the raw typewell–horizontal logs into a multi-channel `(T×H)` heatmap, extract features with a UNet, and predict a `(T×H)` TVT **SDF** field plus a **path segmentation** map.

## Data

The feature map is centered vertically on the TVT at PS. Horizontally, samples are binned with step 24. The final image size is **272×520**.

```python
# Typewell (vertical)
T_SIZE = 272  # typewell image size (resampled to a common TVT scale)
T_H = 128     # typewell history size
T_F = T_SIZE - T_H  # typewell future size

# Horizontal well
H_SIZE_ORIGINAL = 12480  # before binning
H_SIZE_ORI_H = 2240      # history length to keep (orig samples)
H_SIZE_ORI_F = H_SIZE_ORIGINAL - H_SIZE_ORI_H  # future length (orig samples)
H_S = 24                 # horizontal bin step
H_SIZE = H_SIZE_ORIGINAL // H_S  # after binning
H_H = H_SIZE_ORI_H // H_S        # history bins
H_F = H_SIZE - H_H               # future bins
```

### Feature channels

**Typewell**

* `t_gr` (primary matching signal)

**Horizontal**

* `h_gr` (affine-calibrated GR: fit an affine map between `gr_obs` and `gr_simulate` on the history segment)
* PS-relative geometry: `dz, dx, dy, dmd` (features relative to PS work better than raw `dz/dx/dy`)
* Inclination / azimuth: `sin/cos_dip`, `sin/cos_dir` (important; ablation roughly **CV 12 → 10**)

**Derived 2D**

* `gr_diff = t_gr − h_gr` (strong feature, but many **false ridges**)
* Learned GR correlation `(T,H)` (pre-bin GR → descriptor → cosine). Motivation: within a column, `gr_diff` can match the GT value at multiple rows; this channel encodes **local GR waveform correlation** to complement `gr_diff`
* History TVT channels (**not used** — the model overfits history and takes shortcuts)

```python
HORIZONTAL_FEATURES = [
    # ── ch0 GR: affine-calibrated ────────────
    ("gr",          _h_gr_calib),
    # ── trajectory: *_ps (relative to PS) | *_grad (legacy) ────
    ("dz",          _h_dz_ps),
    ("dx",          _h_dx_ps),
    ("dy",          _h_dy_ps),
    # ── dip / azimuth tangents (sin/cos along MD) ────────
    ("sin_dip",     _h_sin_dip),
    ("cos_dip",     _h_cos_dip),
    ("sin_dir",     _h_sin_dir),
    ("cos_dir",     _h_cos_dir),
    ("dmd",         _h_dmd_ps),       # or _h_dmd_grad
]
TYPEWELL_FEATURES = [
    ("gr",        _tw_gr),
]
```

### Labels

* `sdf = clip((h_tvt − t_tvt) / scale)`
* `matched_idx`: per-column nearest-TVT match (currently unused)
* `label`: anti-aliased GT path line for segmentation

```python
label = np.zeros((T, H), dtype=np.float32)
for i in range(H - 1):
    if matched_mask[i] == 0 or matched_mask[i + 1] == 0:
        continue
    cv2.line(
        label,
        (i, matched[i]),
        (i + 1, matched[i + 1]),
        1.0,
        self.config.SEG_LINE_THICKNESS,
        cv2.LINE_AA,
    )
```

### CV split

Cluster wells by `(x, y)` with k-means, then use **StratifiedGroupKFold**. On the LB this beats random k-fold.

## Data augmentation (effective)

### Table of tricks

| Augmentation  | When  | What                                              | Why                                      |
| :------------ | :---- | :------------------------------------------------ | :--------------------------------------- |
| PFE           | train | Pseudo-PS in history (TVT / MD constraints)       | Longer effective future; diverse anchors |
| H-flip        | train | Flip full H axis (masks / labels included)        | Break left–right bias                    |
| Savgol window | train | Random window in `H_GR_FILTER`                    | Robustness to GR smoothing scale         |
| Bin offset    | train | Random in-bin sampling                            | Avoid fixed bin phase                    |
| **GRNoise**   | train | `sim(A)+noise(C)`, future-only; ×`N_SYNTH`        | Transfer realistic noise morphology      |

* **PFE**: randomly move the PS point **backward into history** (large gain). I also tried moving it into the **future** — **no benefit**.

* **Bin offset**: each well call samples a random `offset ∈ [0, 24)`, then bins with step 24 using that offset.

* **Savgol window**: random-window Savitzky–Golay filtering on `h_gr`.

I did not log detailed CV for the items above alone; with them the CV reached **10.2878**.

* **GRNoise** is the main booster. For each well, interpolate typewell GR at GT TVT to get `gr_sim`. Comparing to `gr_obs`, the residual `gr_noise = gr_obs − gr_sim` is **large and structured**, not white noise. I tried a DDPM to synthesize this noise — failed. The simple recipe: for each train well, synthesize `n_synth` copies that keep all other features fixed and only replace future `h_gr` with `h_gr_sim + h_gr_noise` from a random other train well, and add them to training.

With **`N_SYNTH = 4`**, CV went from **~10.28 → ~8.0** (other small tweaks helped, but GRNoise was the main driver).

## Model

### Learned GR Correlation

* Motivation: single-point GR is ambiguous; local waveforms are more discriminative
* `GRDescriptorEncoder`: 1D dilated CNN
* Separate T / H weights (TVT vs MD physical scales differ)
* H path: encode **pre-binning** high-res GR, then pool with the same `H_S` / offset / mean / flip rules as the dataset
* Output: cosine similarity `(B,T,H)` concatenated into the backbone input
* Roughly **−0.2 to −0.3 ft** CV

### Backbone & head

* `UNetResNet` + `ASPP`
* Head: 2 channels → SDF (clamped) + Seg logits
* Dropout2d at ASPP / decoder / deep encoder / head

### Losses

* **SDF**: masked MSE + L1, exponential weight near the zero band; `FUTURE_ONLY`
* **Seg**: BCE (`pos_weight`) + **Focal Tversky** (α / β / γ)
* `loss = λ_sdf · sdf + SEG_LOSS_WEIGHT · seg`
* Current focus: previously α=0.5, β=0.5, γ=1 (standard Dice). With **α=0.1, β=0.9**, some folds improve by **~0.5 ft**; still tuning this trade-off.

### Decoding

* **Argmin**: `t*(h) = argmin_t |sdf|` (currently stronger)
* **Viterbi**: `cost = |sdf| − SEG_VITERBI_WEIGHT · seg_prob` + transition penalty

### Inference

* Val / test: true PS, mean binning, no train-only augmentation
* Online scoring finishes in about **2 minutes**
