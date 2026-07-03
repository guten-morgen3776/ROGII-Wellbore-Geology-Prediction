# ROGII Wellbore Prediction: Anchors, GR Alignment, and Guarded Geosteering

> A validation-driven solution built around last-known TVT anchors, typewell GR alignment, contact checks, and uncertainty gates.

**Project Writeup · Jul 2, 2026**

---

## Overview

This project focused on predicting TVT (True Vertical Thickness) in the hidden evaluation zone of horizontal wells. The central difficulty was not simply finding a signal: the data clearly contains physical signal through typewell GR alignment, geological contacts, and smooth TVT trajectories. The harder problem was deciding when a signal was reliable enough to move away from the very strong last-known-TVT anchor.

Our final approach was built around a conservative geosteering philosophy:

- use the known TVT_input prefix as the safest anchor;
- model the hidden tail as a smooth geological trajectory;
- use typewell GR alignment and contact information as physical evidence;
- apply guarded calibration and postprocessing to avoid overreacting to noisy or ambiguous signals;
- reject changes that improved only a small public artifact but failed validation or physical sanity checks.

This write-up summarizes the EDA, validation design, modeling ideas, negative experiments, and the final lessons that shaped our solution.

---

## 1. Validation Philosophy

The public visible test set contains only three example wells:

- `000d7d20`
- `00bbac68`
- `00e12e8b`

These wells are also present in the training set. Their visible test files contain the same observable horizontal data as train, but without TVT and without formation surface columns. This made the public examples useful for debugging submission format and overlap behavior, but not sufficient as a full validation proxy for hidden reruns.

Therefore, most development relied on train-time simulation:

- For each train well, use the known TVT_input prefix.
- Treat rows where TVT_input is missing as the hidden evaluation tail.
- Predict only that contiguous tail.
- Compare against the true train TVT.

This matched the competition structure much better than random row splits. Random splits would leak strong within-well continuity and overstate performance.

---

## 2. Key Data Insights

### 2.1 The hidden tail is structured, not random

Across all 773 training wells, the missing TVT_input region is exactly one contiguous tail.

| Quantity | Value |
|----------|-------|
| Train wells | 773 |
| Mean well length | 6,587.65 rows |
| Mean hidden-tail length | 4,895.20 rows |
| Median hidden-tail length | 4,840 rows |
| Mean hidden fraction | 73.3% |
| Hidden blocks per well | exactly 1 |

This was one of the most important early observations. The model must predict a long, continuous future trajectory, not isolated rows.

### 2.2 Test schema limits available information

**Train** horizontal files contain:

`MD, X, Y, Z, ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA, TVT, GR, TVT_input`

**Visible test** horizontal files contain only:

`MD, X, Y, Z, GR, TVT_input`

So formation/contact columns are not directly available in test. Any use of surfaces or contacts must come from guarded train-derived or same-well overlap logic, not from assuming hidden test files contain those columns.

### 2.3 TVT is smooth, but not always flat

The global TVT range is wide, roughly 9,245 ft to 12,894 ft. But within the hidden tail of a single well, movement is usually much smaller.

| Tail TVT movement | Value |
|-------------------|-------|
| Mean tail range | 29.41 ft |
| Median tail range | 26.37 ft |
| 95th percentile tail range | 54.42 ft |
| Maximum tail range | 121.84 ft |

This explains why the last-known-TVT baseline is strong. Most wells remain close to the prefix. However, a small number of high-drift wells create large errors if the model never moves.

### 2.4 Horizontal GR is useful but incomplete

Horizontal GR has substantial missingness:

| GR missingness | Mean | Median | Max |
|----------------|------|--------|-----|
| All rows | 29.4% | 27.7% | 80.1% |
| Prefix | 23.6% | 20.3% | 72.5% |
| Hidden tail | 31.5% | 30.3% | 81.2% |

Because GR is the main physical log signal, this missingness made interpolation, smoothing, fallback logic, and uncertainty estimation important.

### 2.5 Typewell GR alignment is physically real

In the known prefix, horizontal GR aligns strongly with typewell GR sampled at the known TVT_input.

| Metric | Value |
|--------|-------|
| Mean prefix GR/typewell correlation | 0.8005 |
| Median correlation | 0.8141 |
| Wells with correlation > 0.5 | 98.97% |
| Wells with negative correlation | 0% |

This confirmed that GR/typewell alignment is a physically meaningful signal, not just a leaderboard artifact.

---

## 3. Baseline Lessons

### 3.1 Flat last-known TVT is strong

The simplest baseline is to hold the last known TVT_input constant throughout the hidden tail.

| Metric | RMSE |
|--------|------|
| Mean RMSE | 12.81 ft |
| Median RMSE | 10.67 ft |
| 95th percentile | 29.01 ft |
| Max | 70.64 ft |

This became the anchor for the entire solution. Any method that moved away from the anchor had to justify that movement.

### 3.2 Naive slope extrapolation fails

A local pre-start slope extrapolation was much worse:

| Metric | RMSE |
|--------|------|
| Mean slope RMSE | 59.33 ft |
| Mean flat RMSE | 12.81 ft |
| Slope beats flat | 13.2% of wells |

Some slope failures exceeded 1000 ft RMSE. This showed that the pre-start TVT trend does not reliably continue into the hidden tail. A physically plausible solution should move smoothly and cautiously, not extrapolate unconstrained slope.

---

## 4. GR Matching: Useful Signal, Difficult Trust Problem

We tested a cheap target-free GR matching baseline. It used hidden horizontal GR and typewell GR to choose a nearby candidate TVT path, with smoothing and a conservative step penalty.

The result was mixed:

| Strategy | Mean RMSE proxy |
|----------|-----------------|
| Always flat | 12.81 |
| Always cheap GR-match | 32.88 |
| Oracle choose min(flat, match) | 11.94 |

The important lesson is the gap between always-match and oracle-match. Cheap GR matching is bad on average, but it helps a small set of high-drift wells substantially. The oracle uses the match path for only about 9.4% of wells, but improves the mean proxy RMSE from 12.81 to 11.94.

Examples where GR matching helped:

| Well | Flat RMSE | GR-match RMSE | Improvement |
|------|-----------|---------------|-------------|
| 86454a6f | 70.25 | 27.29 | +42.96 |
| a959858c | 65.36 | 26.26 | +39.09 |
| 5f4d2a52 | 56.90 | 23.25 | +33.65 |
| 1b1eba53 | 70.63 | 39.94 | +30.69 |

But many wells were badly damaged by naive matching. This became the core uncertainty problem: not "does GR contain signal?", but "when should we trust it?"

---

## 5. Gate and Confidence Experiments

We tested simple observable gates based on:

- hidden-tail length;
- Z span;
- GR missingness;
- prefix GR/typewell correlation;
- combinations of these features.

None beat the flat baseline. The best simple gate still degraded mean RMSE:

| Gate | Match Use | Mean RMSE Proxy |
|------|-----------|-----------------|
| Always flat | 0.0% | 12.812 |
| z>200 & corr>0.82 & nan<0.25 | 4.8% | 13.726 |

We also tested learned gates using Ridge, Random Forest, and HistGradientBoosting models to predict whether GR matching would improve over flat. These also failed to meaningfully identify useful match wells. OOF correlations between predicted improvement and true improvement were very weak, around 0.02 to 0.05 in the final evidence run.

This negative result was important. It showed that static well-level metadata is not enough. Better confidence needs to come from path-level information: PF likelihood, beam disagreement, contact prefix RMSE, calibration residuals, and final movement size.

---

## 6. Modeling Approaches Explored

### 6.1 Anchor residual modeling

The first robust modeling principle was to predict residual movement from the last known TVT_input, not absolute TVT independently.

Motivation:
- TVT is smooth along MD.
- Hidden-tail movement is usually small.
- The last known value is a very strong prior.
- Independent row predictions tend to jitter.

This idea was consistently useful and remained part of the final solution philosophy.

### 6.2 Particle filter and beam-style GR alignment

We reviewed and tested approaches that treat the hidden TVT path as a smooth trajectory through typewell GR space. This is more physically meaningful than row-wise tabular prediction.

The useful components were:
- smooth transition priors;
- GR likelihood against the typewell;
- multiple path stiffness/scale settings;
- PF/beam disagreement as an uncertainty signal;
- conservative blending back toward the anchor.

The lesson was that PF/beam paths are valuable only when guarded. Raw GR matching or overactive alignment can damage stable wells.

### 6.3 Contact and gold prefix calibration

Formation/contact information is physically meaningful. In public overlap wells, same-well contact reconstruction can be extremely accurate when prefix RMSE is near zero.

However, because hidden test files do not directly contain surface columns, contact use must be carefully guarded. We treated contacts as a high-confidence override only when prefix checks passed.

This led to a final style of solution that uses:
- contact/prefix consistency;
- gold calibration profiles;
- public-overlap checks;
- strict fallback behavior when evidence is weak.

### 6.4 Robust projection and smoothing

Several high-performing public-style solutions used smooth projection or smoothing on transformed trajectories, such as low-order projection on structural quantities like TVT + Z.

This is physically meaningful because the target should be a coherent stratigraphic path, not noisy row-level jumps. It also reduces PF/model jitter.

The risk is over-smoothing real formation transitions, so this was used conservatively.

### 6.5 External/model-package tiny blend

We tested a tiny model-package correction.

On a weaker base, it improved LB:

| Base | Result |
|------|--------|
| ROGII v3 Heel-Calibrated Contact Geosteering | 7.261 → 7.218 |

But on the stronger PF + Contact + Gold base, local public-overlap validation worsened:

| Model | Public-overlap RMSE |
|-------|---------------------|
| Before model package | 0.0132 |
| After gated 0.005 blend | 0.0237 |

This was a useful base-dependence lesson. A correction that helps a weaker model can hurt a stronger calibrated/contact base. We rejected it for the final best base.

---

## 7. Negative Experiments and Lessons

Negative results were a major part of development.

**Heel/Affine GR Calibration**

- *Idea:* fit an affine transform between horizontal GR and typewell GR on the known prefix, then apply the correction before PF/beam likelihood.
- *Expected benefit:* improve wells with GR amplitude or offset drift.
- *Result:* LB worsened significantly on the LB7295 base.
- *Lesson:* GR calibration is plausible, but applying it directly inside likelihood can overcorrect and damage an already strong calibrated/contact pipeline.

**Multi-Reference Contact Override**

- *Idea:* instead of using only one formation reference, try ANCC, ASTNU, ASTNL, EGFDU, EGFDL, and BUDA, then select the best by prefix RMSE.
- *Result:* did not improve LB over the base.
- *Lesson:* more contact candidates are not automatically better. Contact override logic must remain strict, and the best public base was already highly optimized.

**Bayesian Forward-Backward Smoother**

- *Idea:* use a full-sequence grid smoother to combine past and future GR constraints.
- *Bug fixed:* a NaN leak was found and corrected.
- *Validation result:*

| Model | RMSE |
|-------|------|
| Last-known baseline | 12.49 |
| Mixed smoother prior | 21.39 |
| Structural prior | 24.09 |

- *Lesson:* the full-sequence smoother overfit noisy GR residuals and underperformed the simple anchor. The theory was elegant, but the dataset favored conservative anchored paths.

**Blend Weight Sweeps**

- *Idea:* test small blend-weight changes such as `PP.w_sub1 = 0.64`.
- *Result:* LB worsened.
- *Lesson:* minor blend tuning alone is not a distinct robust improvement. It is less valuable than improving physical confidence and calibration.

---

## 8. Final Solution Philosophy

The final solution was not a single blind model. It was a guarded stack of physically motivated components.

The main principles were:

**Anchor first** — The last known TVT_input is the safest prior.

**Move only with evidence** — GR/typewell alignment and contacts are useful, but movement must be controlled.

**Treat the output as a trajectory** — TVT should be smooth and physically coherent along MD.

**Use contact/gold calibration when reliable** — Prefix consistency and contact RMSE are stronger confidence indicators than raw metadata.

**Reject unstable improvements** — If a change improved one base but failed overlap validation or LB on the stronger base, it was not adopted.

---

## 9. Uncertainty Estimation

We estimated uncertainty through several practical signals:

| Signal | Interpretation |
|--------|---------------|
| Prefix GR/typewell correlation | Whether the paired logs align in known TVT space |
| GR missingness | Whether hidden-tail GR can support alignment |
| PF/beam disagreement | Whether multiple path estimators agree |
| Contact prefix RMSE | Whether a contact-derived path is trustworthy |
| Model-package vs base difference | Whether an external correction is too far from the physical base |
| Final movement size | Whether postprocessing is making plausible or excessive changes |
| Public-overlap validation | Whether same-well contact/gold behavior is consistent |

The strongest lesson was that uncertainty is asymmetric. Stable wells should usually remain close to the anchor. High-drift wells are where movement is valuable, but also where wrong-branch GR matching can be expensive.

Our final approach therefore preferred conservative confidence gates over aggressive average improvements.

---

## 10. Component Contributions

The following table summarizes how each major idea contributed.

| Component / Idea | Contribution | Adopted? |
|-----------------|--------------|----------|
| Last-known TVT anchor | Strong baseline, mean RMSE around 12.81 | Yes |
| Residual/trajectory framing | Keeps predictions stable and smooth | Yes |
| Typewell GR alignment | Real physical signal, median prefix corr around 0.81 | Yes, guarded |
| Naive slope extrapolation | Failed badly, mean RMSE around 59.33 | No |
| Cheap GR matching | Helped about 9.4% of wells but hurt many | Not directly |
| Oracle flat-vs-match analysis | Showed potential if confidence were solved | Diagnostic |
| Simple metadata gates | Failed to beat flat | No |
| Learned gates | Weak OOF correlation, little useful selection | No |
| Contact/gold calibration | Strong when prefix/contact consistency holds | Yes, guarded |
| Bayesian smoother | Underperformed flat after bug fix | No |
| Model-package tiny blend | Helped weaker base, hurt stronger base | Base-dependent, rejected for best base |
| Robust smoothing/projection | Reduced path jitter and improved physical coherence | Yes, conservative |

---

## 11. Public vs Hidden Risk

The visible public test wells are also present in training. This made public overlap behavior unusually important, but also potentially misleading.

We explicitly checked:

- visible test wells share observable columns with train;
- visible test lacks TVT and surface columns;
- sample submission rows exactly match hidden TVT_input rows;
- contact/gold behavior can dominate visible public examples.

Because of this, we avoided treating public overlap as the only validation signal. The final method was designed to preserve robustness under hidden reruns, where the visible overlap shortcut may not apply.

---

## 12. Conclusion

The most important insight from this competition was that the obvious physical signal is not automatically usable.

Horizontal GR aligns strongly with typewell GR, and formation/contact information is meaningful. But the flat last-known-TVT baseline is already very strong, and naive movement often hurts more wells than it helps.

Our final solution balanced three forces:

- **physical plausibility** through GR/typewell alignment and contact-aware calibration;
- **robustness** through the last-known-TVT anchor and smooth trajectory constraints;
- **uncertainty control** through guarded movement and rejection of unstable experiments.

The negative experiments were as important as the positive ones. They showed where not to trust raw GR matching, slope extrapolation, overactive calibration, or small leaderboard-driven blend changes. The final approach was therefore conservative by design: move only when the evidence is strong, and otherwise respect the anchor.
