# SEGN: Autoregressive Cost-Map View of TVT

**Project Writeup · Jul 7, 2026**
**Public LB: 6.1 RMSE | Team: Vishal Kishore**

---

## 1. Problem Setup

The task is to predict TVT / stratigraphic depth for a horizontal well after the Prediction Start.

**Inputs available:**
- Well path
- Gamma-ray log
- Vertical typewell

Our system is called **SEGN** — **S**tructured **E**nergy **G**eosteering **N**etwork.

SEGN does not directly regress TVT as a single number. Instead, at every measured depth, it builds a **cost map**:

- Candidate TVT values are scored.
- Lower cost means the candidate is more likely.
- The model then decodes a trajectory through the low-cost region.

**Main idea:** SEGN treats TVT prediction as a matching problem, not just a regression problem.

### Mathematical View of SEGN

| Concept | Formula / Quantity | Meaning |
|---------|-------------------|---------|
| Candidate TVT grid | z ∈ Z | At every measured depth, SEGN considers many possible TVT candidates instead of predicting one value directly. |
| Cost map | C_t(z) | Cost assigned to candidate TVT z at depth step t. Lower cost means higher confidence. |
| Posterior over candidates | p_t(z) = exp(−C_t(z)) / Σ_z' exp(−C_t(z')) | Converts the cost map into a probability-like distribution over TVT candidates. |
| Mean decode | z_hat_t = Σ_z p_t(z) · z | Final prediction is the posterior mean. This reduced amplitude shrinkage compared to mode/soft decode. |
| Mode decode | z_hat_t = argmin_z C_t(z) | Picks the single cheapest candidate. This was brittle in self-similar GR sections. |
| RMSE | RMSE = sqrt((1/N) · Σ_i (z_hat_i − z_i)²) | Main error metric used to compare approaches. |
| Anchor-relative offset | Δ_t = z_t − z_anchor | TVT is predicted relative to the last trusted anchor. Wrong anchors cause recursive drift. |
| Predicted offset | Δ_hat_t = z_hat_t − z_anchor | The model predicts movement away from the anchor rather than absolute TVT alone. |
| Gain correction | z_corr_t = z_anchor + g · Δ_hat_t + b | Captures the multiplicative under-scaling problem. Bias alone was not enough. |
| Bias-only correction | z_corr_t = z_hat_t + b | Tests whether the error is only an additive shift. This failed because the error was mostly gain/level related. |
| Affine diagnostic | z_corr_t = α + β · z_hat_t + γ · h_t | Used to test whether remaining error was mostly level, gain, or horizon drift. |
| Entropy | H_t = −Σ_z p_t(z) · log(p_t(z)) | Measures uncertainty of the cost-map distribution. |
| Valley sharpness | sharpness_t ≈ 1 / H_t | Sharp valley means confident evidence; diffuse valley means uncertainty. |
| Decode disagreement | d_t = abs(z_hat_mean_t − z_hat_mode_t) | Large disagreement flags ambiguous or self-similar sections. |

Mathematically, SEGN can be viewed as learning a cost function (C_t(z)) over candidate TVT values rather than directly regressing TVT. The final prediction is decoded from the induced distribution (p_t(z)). This framing made it possible to separate three failure modes: bad evidence, bad decode, and anchor/gain drift.

**The key diagnostic question throughout the campaign was:** Is the error coming from the evidence, or from how we read out the evidence?

---

## 2. How We Evaluated

Numbers are mostly leave-well-out CV RMSE of dTVT in feet. Single-well results are treated as diagnostics, not final proof.

We tracked two validation signals:
- **Local CV**
- **Public leaderboard slice**, around 24% of test data

If a change helped CV but hurt the public slice, we treated it as likely overfitting our validation.

---

## 3. Main Approaches Tried

### 3.1 Summary Table

| # | Approach | Status | Key Result | Main Lesson |
|---|---------|--------|-----------|-------------|
| 0 | Autoregressive framing instead of global sequence alignment | Adopted | Chunked trunk 5.8 vs full-sequence warp 8.0 RMSE | Full alignment suffers from unknown well-level scale |
| 1 | Cost-map evidence-fusion trunk | Kept as core | Shape tracked, but level off by −27 to −35 ft in deep sections | Backbone was right, level calibration was wrong |
| 2 | Per-channel evidence audit | Kept and pruned | 2 of 5 slots actually localised well | Some channels sharpen, others only add coverage |
| 3 | Soft / mode / mean / DP decode | Mean kept | 15.17 → 11.36 RMSE on same trunk | Mean decode recovered amplitude better |
| 4 | Anchor re-basing + previous_delta fix | Shipped | Oracle anchor 2.67–4.70 vs deployed 7.01–13.57 | Anchor drift caused major recursive error |
| 5 | K-hypothesis anchor selection | Built, not shipped | Oracle 3.84, true-anchor 4.13, baseline 8.43 | Mechanism works, but selector training noise mismatch hurt deployment |
| 6 | CRPS distributional loss | Rejected | Deployed score 6.7 → 7.1 | It collapsed fusion onto one channel |
| 7 | Formation-surface + XGBoost | Rejected | Around 12 RMSE vs SEGN around 6.7 | Surface regression discards useful log-matching evidence |
| 8 | External ensemble blend | Kept near floor | 6.965 → 6.516 as SEGN weight increased | SEGN was the decorrelated member |

---

## 4. Why We Used an Autoregressive Framing

Many public-style approaches use full-sequence DP / Viterbi, beam search, optimal transport-style alignment, or global warping of the log. These methods require knowing the right scale of the warp — and in this problem, that scale is not identifiable per well.

**Key finding:** Direction correlation between predicted and true movement was strong (around 0.93–0.97), but the required magnitude multiplier varied heavily (from 1.05× to 6.55×). Local evidence could not reliably choose that multiplier.

**Result:**
- Full-sequence DP / Viterbi decode: ~8.0 RMSE
- Chunked autoregressive trunk: ~5.8 RMSE

So we kept the autoregressive setup.

**Tradeoff:** Autoregression matches the real deployment protocol (only the prefix is known; future TVT must be predicted recursively), but it introduces **anchor drift**: a wrong anchor affects the next features, creating compounding error.

---

## 5. Cost-Map Evidence Fusion

SEGN builds a cost map over candidate TVT values. The model does not guess TVT directly — it searches for a low-cost valley that represents the likely stratigraphic path.

**What worked:**

- On well-supported sections: the cost-map valley aligned with the true curve, and decode was almost free.
- On harder sections: the model tracked the shape correctly, but the whole valley was shifted by around 27–35 ft.

**Main conclusion:** The trunk had learned useful shape evidence. The dominant failure was a level / calibration problem, not a shape problem.

---

## 6. Evidence Channel Audit

We audited the five fusion channels separately.

**Two channels were clearly useful:**
- Bilinear channel: TCN × typewell interaction
- Multi-head cosine matching channel

These produced sharper, better-localised valleys.

**Weaker channels:** Some auxiliary channels were diffuse, striped, and less localised. They still helped with coverage, but not with sharp localisation.

**Lesson:** Not every channel should be trusted equally. Fusion should learn continuous trust instead of using hard rules.

---

## 7. Decode Experiments

**Soft / mode decode:** Soft or modal decode compressed the movement and undershot real peaks. Diagnostic RMSE: 15.17.

**Mean decode:** Switching only the read-out to posterior mean improved the same trunk: 15.17 → 11.36 RMSE. This was a large gain without changing the evidence.

**DP decode (rejected):**
- Produced staircase-like trajectories
- Hard-committed to self-similar wrong evidence
- Scored around 6 ft worse than a flat anchor in a true-cutoff diagnostic

**Final choice:** Mean decode was kept. DP decode was banned, even if it sometimes looked locally attractive.

---

## 8. Anchor Drift and Fixes

**Problem:** Anchor-relative offset coordinates caused long-interval droop. A `previous_delta` train/eval skew made recursive features inconsistent: training saw one kind of feature, inference produced another. Together, they created a feedback loop: wrong anchor → wrong features → worse next prediction → more drift.

**Diagnostic result:**

| Start Condition | RMSE |
|----------------|------|
| Oracle anchor at 0.90 cutoff | 2.67–4.70 |
| Real deployed 0.60 cutoff | 7.01–13.57 |

**Lesson:** A lot of error was not because the evidence trunk was useless — it came from recursive anchor drift.

---

## 9. K-Hypothesis Anchor Selection

**Idea:** Instead of carrying one anchor, carry K possible anchors, then train a selector to choose among them.

**Why it was promising:**

| Condition | RMSE |
|----------|------|
| Oracle K-candidate selection | 3.84 |
| True single-anchor version | 4.13 |
| Baseline | 8.43 |

Surprisingly, oracle K-selection even beat the true single anchor. Multiple candidate anchors can hedge locally.

**Why it was not shipped:** The real selector was better than chance, but it hurt the actual submission. The reason: training-time noise did not match real inference-time anchor errors.

**Status:** Mechanism is valid. Not abandoned. Parked until negative sampling / noise modelling is improved.

---

## 10. CRPS Loss Experiment

**Goal:** Make the cost map more distributionally calibrated.

**Result:** It helped one local diagnostic, but deployed score became worse: 6.7 → 7.1.

**Why it failed — fusion weight collapse:**

| Channel | Before CRPS | After CRPS |
|---------|------------|-----------|
| Costmix channel weight | 37% | 71% |
| Extra MLP channel weight | 21.4% | 5.2% |

CRPS rewarded apparent sharpness but reduced evidence diversity. Rejected.

---

## 11. Formation-Surface + XGBoost

**Idea:** Use geological tops and geometry directly; train a surface-style XGBoost model.

**Result:**
- Formation-surface XGBoost: ~12 RMSE
- SEGN: ~6.7 RMSE

**Lesson:** Surface regression alone was not enough — it discarded the gamma-ray matching evidence. Clean rejection.

---

## 12. External Ensemble Blend

**Setup:** Final blend used SEGN, sp45, and fleongg.

**Result:**

| SEGN Weight | Public Score |
|------------|-------------|
| 0.1 | 6.965 |
| 0.2 | 6.694 |
| 0.3 | 6.570 |
| 0.4 | 6.516 |

Fitted optimum was around 0.38–0.40 SEGN weight. Expected floor: ~6.51.

- sp45 and fleongg were close to each other (~3.2 ft apart)
- SEGN was more different (~3.9–4.3 ft from both)

**Lesson:** SEGN was the only genuinely decorrelated member. Blend helped final score, but it was mostly metric optimisation, not geological insight.

---

## 13. Main Data Insights

### 13.1 The biggest error is level / gain, not shape

| Correction type | Before | After |
|----------------|--------|-------|
| Oracle affine correction (hard-well tail) | 6.24 | 2.44 |
| Bias-only correction | 6.24 | 8.31 |

The error is not a simple additive bias — it is mostly a multiplicative gain / level problem.

**Important limitation:** The required gain was not visible from test-time features. Best available test-time feature correlation with required gain: r = −0.107. This suggests a hard information limit, not just a missing model trick.

### 13.2 Prefix-fit regression showed systematic under-scaling

| Metric | Value |
|--------|-------|
| Slope (predicted vs true offset) | 0.735 |
| Bias | −0.34 ft |
| RMSE | 4.92 |
| Correlation | 0.889 |

The model got direction mostly right but systematically under-scaled movement. Approximate correction implied: ~1.36× scaling needed.

### 13.3 Error is concentrated in hard sections

Easy sections near the anchor are close to solved. Most remaining error occurs in far sections, diverging sections, deep sections, and self-similar gamma-ray intervals. A single global correction does not solve this because the required correction is per-well.

### 13.4 Gamma-ray matching is weaker than it first appears

| Diagnostic | Result |
|-----------|--------|
| GR–typewell NCC top-1 | 12.4%, about 15× random |
| GR–typewell NCC top-5 | Falls to chance |
| GR–typewell W1 top-1 | 3.3%, about 4× random |
| Directional sign agreement | 54.6% vs 50% chance |

Gamma-ray does contain signal, but it is highly self-similar and can easily produce false matches. This explains why hard DP-style commitment fails.

### 13.5 Public slice often disagreed with local CV

Some ideas improved local CV but hurt the board (e.g. CRPS, some neighbour-leaning ideas). When CV and public slice disagreed, we trusted the public slice more. Local validation could be gamed — a change had to survive both validation axes before being trusted.

### 13.6 Per-well routing should be learned, not hand-written

We did not use hand-written well buckets. SEGN's fusion gate learned continuous trust based on valley sharpness, matcher confidence, distance past anchor, and local evidence quality. Clean-log wells naturally leaned on matching channels; noisy wells leaned more on spatial / base priors. Hard if/else routing made results worse.

---

## 14. Physical Interpretation

The cost map is physically meaningful: it represents a distribution over stratigraphic position, and the decoded path should follow a coherent geological surface. This is why DP decode was rejected — it created staircase-like paths that are not geologically plausible.

**What was physically meaningful:**
- Cost-map evidence fusion
- Channel-level matching
- Mean posterior decode
- Anchor drift diagnostics

**What was mostly metric optimisation:**
- External blend with public artifacts
- Some decode tweaks

**Rule followed:** Ship a change only if physics suggested it, or both CV and public slice supported it. Avoid shipping changes based on one isolated local win.

---

## 15. What Moved the Needle

| Change | Before | After | Comment |
|--------|--------|-------|---------|
| Chunked trunk vs full-sequence warp | 8.0 | 5.8 | Autoregressive framing helped |
| Mode decode → mean decode | 15.17 | 11.36 | Read-out only changed |
| Deployed 0.60 cutoff → oracle 0.90 cutoff | 7.01–13.57 | 2.67–4.70 | Anchor drift was major |
| Baseline → oracle K-candidate selector | 8.43 | 3.84 | Selector ceiling was strong |
| Anchor-shift head | 9.35 | 8.87 | Shipped, but ceiling was 3.78 |
| Oracle hard source selection → learned soft weighting | 5.71 | 5.13 | Learned trust beat hard selection |
| External blend, SEGN weight 0.1 → 0.4 | 6.965 | 6.516 | Blend floor near 6.51 |

**Main conclusion:** No single component carried the result. Contributions came from trunk localisation, mean decode, anchor drift fixes, fusion calibration, and external decorrelated blending.

---

## 16. Model Uncertainty

SEGN has two native confidence signals.

### 16.1 Valley sharpness

- **Sharp valley:** model is more confident; evidence is well-localised.
- **Diffuse valley:** model is less confident; multiple TVT candidates look plausible.

### 16.2 Decode disagreement

We compare posterior mean decode against soft / mode decode. Large |mean − soft| indicates harder intervals, which usually appears in deep sections, diverging sections, and self-similar-log regions.

**Important limitation:** These signals show where the model is likely less accurate, but do not reliably show where the model is systematically wrong. The main remaining error — level / gain drift — is mostly invisible to these uncertainty signals.

**CRPS note:** CRPS was our attempt at true distributional calibration. It failed because it collapsed channel diversity. Therefore, we did not present calibrated intervals we could not defend.

---

## 17. Final Takeaways

The main progress came from diagnosing the failure mode precisely. The key distinction was:

- Evidence problem
- Decode problem
- Anchor drift problem
- Level / gain calibration problem

Rejected ideas were still useful because they closed directions cleanly: global alignment, DP decode, CRPS, surface XGBoost.

The remaining open problem is gain / level calibration. This problem now appears well-characterised rather than vague.

---

## 18. Credit to Public Work

Final blend uses two public artifacts: **sp45** and **fleongg**. They were used unmodified at the output level. We make no claim about their internals.

**Our contribution is:**
- Validation protocol
- Evidence-fusion design
- Cost-map diagnostics
- Anchor-drift analysis
- SEGN-specific modelling and interpretation

---

*Author: Vishal Kishore (@kishorevishal)*
