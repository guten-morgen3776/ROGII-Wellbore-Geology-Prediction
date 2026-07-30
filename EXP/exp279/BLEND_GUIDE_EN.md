# Blending the Four Arms — The Full Story, from the Starting Point to exp279

> **Purpose**: the [exp279 README](README.md) assumes you already know the history. This document goes back to
> the starting point — *"let's blend four methods"* — and walks through what was tried, what died, and what
> survived, with the **intent, method, and result** for each idea.
>
> **Audience**: someone who knows the prediction task but not the exp265→exp279 history.
>
> **All numbers** are 773-well honest OOF CV in ft, on the *drift* target (drift = TVT − TVT_input at PS, so
> "do nothing" = flat persistence = **15.9099**), with geo_kmeans 5-fold. Every weight and coefficient is fitted
> **inside the training folds only**.

---

## 1. The Four Arms — what they are

An "arm" = one independently built predictor. There are four.

| Arm | Solo CV | What it is | Character (from the per-well analysis in [exp277](../exp277/README.md)) |
|---|---:|---|---|
| **full249** | **7.954** | GBDT on 249 features | The only arm with a **shallow tail** (p99 = 24.2 ft; only 12.4% of wells worse than persistence — the lowest). No standout speciality, but "never worse than second-best anywhere" |
| **CNN-SDF** | 8.083 | CNN predicting a signed distance field | **The best all-rounder**. Best per-well median (4.12 ft), wins outright on 37.5% of wells |
| **HMM** | 11.044 | Hidden Markov state estimation | **Bimodal**. Its median (4.89) is on par with full249, yet its pooled score is near-worst — the worst 5% of wells account for 52% of its total SSE. ★**The specialist for large-displacement wells** |
| **WARP** | 11.054 | GR waveform matching (time-series warping) | **The quiet-well arm**. Worst median (7.03), but relatively strong where the formation barely moves |

★ Important: **solo ranking and blend value are different things.** WARP beats nobody (it wins only 27% of
head-to-heads against CNN-SDF) yet it stays in the blend. The next section explains why.

---

## 2. Why blend at all — the decorrelation principle

### The principle

If two predictors make **independent** errors, averaging them cancels error. If they make **the same mistake**,
averaging gains nothing. So the value of a blend is determined **not by solo scores but by how uncorrelated the
errors are (decorrelation)**.

### Measured: error correlations across the four arms

|  | full249 | HMM | WARP | CNN-SDF |
|---|---:|---:|---:|---:|
| full249 | — | 0.490 | 0.518 | 0.502 |
| HMM | 0.490 | — | **0.284** | 0.309 |
| WARP | 0.518 | 0.284 | — | 0.442 |
| CNN-SDF | 0.502 | 0.309 | 0.442 | — |

**HMM×WARP stands out at 0.284.** These two are almost independent in how they fail. That is why the
weakest solo arm, WARP, still earns a place: it brings decorrelation.

### Where we got to: exp265 (the current deployed configuration)

Combine the four **convexly** (non-negative weights summing to 1):

```
blend = 0.40·full249 + 0.15·HMM + 0.05·WARP + 0.40·CNN-SDF
```

| | CV |
|---|---:|
| Best single arm (full249) | 7.954 |
| **exp265 convex blend** | **6.8087** |
| Theoretical optimum over convex weights (exhaustive search in [exp275](../exp275/README.md)) | 6.8017 |

→ **−1.15 ft** over the best single arm. The blend already delivers a lot, and the actual public LB was **6.004**.
And the convex weights are already optimal (6.8087 vs the theoretical 6.8017 — essentially no gap).
**There is no room left in the weights.**

---

## 3. "So what now?" — three directions, two of which died

If the convex weights are optimal, the only way forward is to leave the convex frame. Three directions exist:

```
            ┌─ Direction A: make the weighting smarter (go non-linear)   → died (exp276)
  Blending ─┼─ Direction B: vary weights per well / per location         → died (exp277)
            └─ Direction C: transform the finished prediction (post-hoc) → ★ this one was alive
```

### Direction A: non-linear stacking ([exp276](../exp276/README.md))

- **Intent**: instead of a linear combination, let a GBDT *learn* how to mix the four; it should mix smarter.
- **Method**: LGBM meta-learner over 411 columns (4 arms + auxiliary features).
- **Result**: **−0.03 ft** vs the linear blend = noise level. **Not worth adopting.**
  (An initial −0.19 ft appeared, but 85% of it was an artifact of fold misalignment.)

### Direction B: conditioning — vary things per well ([exp277](../exp277/README.md))

- **Intent**: as §1 shows, the arms have specialities (HMM = large displacement, WARP = quiet wells).
  **If we pick the right arm per well**, we should win big.
- **Ceiling check**: if an oracle told us the optimal per-well weights → **3.986** (i.e. **−2.82 ft** from 6.8017).
  The headroom is genuinely huge.
- **Method**: eight conditioning schemes, all validated with honest CV — weights binned by covariates (5 variants),
  LGBM regressing the optimal weights, LGBM classifying the winning arm, and per-fold weight refitting.
- **Result**: **all eight failed to beat the baseline; recovery of the 2.82 ft ceiling was 0.3%.**
  Winner-prediction accuracy was 38.8% (always picking the most common arm already gives 37.5%) =
  **essentially zero information**.
- **Why**: **67% of the 2.82 ft ceiling is correcting a per-well level offset**, and that offset has zero spatial
  correlation (pure nugget). Concretely, regressing the blend's per-well offset on leak-free features gives a
  **correlation of 0.012** — completely unreadable. Distance-based, geography-based, and level-correction
  variants all died the same way.

**These two failures are the starting point of exp279.** Only Direction C remained.

---

## 4. The first find in Direction C — "every arm shrinks by the same amount"

### How it surfaced

In [exp277](../exp277/README.md) we plotted the predictions for 10 wells, and it was visible that **every arm
stays inside the truth**, i.e. biased toward persistence. Quantified: decompose each arm's prediction as
`p = k·y + u` (y = truth, u = the rest); the **shrinkage coefficient k** is:

| | full249 | HMM | WARP | CNN-SDF | **blend** |
|---|---:|---:|---:|---:|---:|
| k | 0.729 | 0.833 | **0.551** | 0.767 | **0.751** |

**All below 1** — everyone predicts more conservatively than the truth (WARP the most conservative, i.e. the
most persistence-like).

### Why blending makes the *over*-shrinkage worse (the decomposition in [exp278](../exp278/README.md))

When you blend convexly:

- the **noise u** cancels thanks to decorrelation → `Var(u)` drops from 59.3 to **30.6, a 48% reduction**
- the **shrinkage k** is merely averaged → `k_b = Σ w_i·k_i = 0.751`, **not reduced at all**

So **the blend gets more accurate while staying just as timid** → a prediction that is under-confident
relative to its own accuracy.

### The prescription: multiply by a global scale c

```
optimal c = k_b·Var(y) / (k_b²·Var(y) + Var(u_b)) = 1.0966   ← theory matches measurement to 4 decimals
```

| | CV |
|---|---:|
| exp265 blend | 6.8087 |
| **× 1.0966** | **6.7049** (−0.104) |

★ **What `c − 1` really is: the decorrelation dividend that a convex blend leaves on the table.**
If the arms were perfectly correlated, the noise would not cancel and c would stay at 1. It exceeds 1
*precisely because* the arms are decorrelated.

⚠ But it **backfires on easy wells.** The optimal c depends on how hard the well is (easy 0.44 / hard 1.20),
so applying 1.0966 everywhere over-inflates the quiet wells (Q1: **+0.404 ft worse** / Q5: −0.652 ft better).

> ※ "Difficulty Q1–Q5" here = quintiles of the RMSE that persistence achieves on each well (i.e. how much the
> formation moved). Q1 = 1.1–6.4 ft (quiet wells) … Q5 = 17.5–70.6 ft (large movers). **Q5 alone accounts for
> 67% of total SSE.** This quantity is computed from the ground truth, so it is **descriptive only** — it can
> never be used as a model input.

---

## 5. How exp279 was designed — "write the prediction down before measuring"

Having found the seam in Direction C, the plan was to **sweep post-processing ideas exhaustively**.

Two design choices:

1. **Split the hypotheses across five viewpoints** (rather than collecting ad-hoc ideas)

   | Viewpoint | The question |
   |---|---|
   | Family extension | Can we add structure **outside** convex+scale (level/swing split, a fifth arm)? |
   | Objective | What should we actually **minimise when choosing weights**? (if we rescale afterwards, the criterion changes) |
   | Preprocessing | What if we fix each arm individually **before** blending? |
   | Conditioning | Can c vary by distance / sign / confidence? (the post-hoc version of Direction B) |
   | Robustification | Does an aggregation that **suppresses** an outlying arm help? |
   | Estimator | What if we change the **estimation method** (OLS, NNLS, …)? |

2. **Write the predictions into the script before running it**
   (top of [blend_hypotheses.py](blend_hypotheses.py)), so that results cannot be retrofitted into
   "well, that's what I expected".

---

## 6. The 13 hypotheses — intent, method, result

Baselines: exp265 = 6.8087, global c = 6.7049.

| # | Hypothesis | Intent (why it might work) | Method | CV | ①Prediction | ②Actually useful? | Was ① right? |
|---|---|---|---|---:|---|---|---|
| **A1** | level/swing split c | Shrinkage should be concentrated in the per-well *level* (67% of the ceiling is level) → give level and shape separate scales | Split prediction into well-mean m and variation s: `c_lv·m + c_sw·s` | 6.7054 | works (★top pick) | **no** | ✗ wrong |
| A2 | per-arm level/swing | More degrees of freedom might help | 8-parameter linear | 6.7148 | no | no | ○ |
| **B** | max-correlation direction + c | If we rescale afterwards, weights should be chosen to **maximise correlation**, not minimise MSE — that is the theoretically correct two-stage setup | maximise cos on the convex simplex → ×c | 6.7198 | works a bit | **no** | ✗ wrong |
| C | per-arm calibration → reweight | HMM alone is over-confident (c\*=0.726), so **fix each arm first**, then mix | scale each arm optimally → refit convex weights | 6.99 / 6.81 | no | no (badly) | ○ |
| D | distance-dependent c | Further from PS = more uncertain → let c vary with distance | c per 6 distance bands | 6.7144 | no | no | ○ |
| E | sign-dependent c | Up-dip and down-dip may behave differently | separate c+ and c− | 6.7034 | no | no (noise level) | ○ |
| F1 | c(\|pred\|×disagreement) | Inflate more where confidence is higher | c per 3×3 bin | 6.6944 | no | barely (−0.010) | △ |
| F2 | c(sign-agreement count) | Inflate more where the arms agree | c per agreement count | 6.7033 | no | no | ○ |
| G1/2 | median / trimmed mean | **Discard** the outlying arm | median of 4 / mean of middle 2 | 6.7664 | no | no | ○ |
| **G3** | **winsorization** | Don't discard the outlier — just **cap how far it can go** | clip each arm to median±τ, then weight with w265 | **6.6625** | no | ★**yes (−0.042)** | ✗ wrong |
| H1-4 | OLS / NNLS / intercept / refit wall | Change the estimation method | various linear regressions | 6.72–6.76 | no | no | ○ |
| **I** | smooth recalibration | Make c a **continuous function instead of bins** | `c1·b + c2·b\|b\|` | **6.6687** | no | ★**yes (−0.036)** | ✗ wrong |
| J | persistence as a 5th arm | Give the blend an explicit way to shrink | convex optimisation over 5 | 6.8955 | no | no (weight = 0) | ○ |

**How to read the columns** (this is what was confusing before, so stated explicitly):

- **②Actually useful** = whether the method is *adoptable*. The bar is "**does it beat the then-best,
  global c = 6.7049?**" Beating exp265 (6.8087) is not enough — if it doesn't reach global c, you would
  just use global c instead, so there is no adoption value.
- **Was ① right?** = whether the prediction matched reality. This says **nothing about whether the method is
  good** — it only scores my own judgement.

### ★ The point of this table — obvious once you see the 2×2

| | **Predicted: works** | **Predicted: doesn't work** |
|---|---|---|
| **Actually worked** | **0** | ★ **2: G3 winsorization / I smooth recalibration** |
| **Actually didn't** | 2: A1 (the top pick) / B | 9 (A2, C, D, E, F1, F2, G1/2, H, J) |

- **Both hypotheses predicted to work (A1, B) whiffed** — and A1 was the leading candidate.
- **Both that actually worked had been predicted to fail.**
- → **A targeted search would never have found them.** Sweeping exhaustively *was itself* the contribution.

### What the two survivors teach

- **G3**: median (discard) loses, winsor (suppress) wins. The difference is **whether the w265 weights are
  preserved**. Equating "robustification" with "take the median" would have missed the seam entirely.
- **I**: for the same idea of conditioning c, **bins die and smooth functions live**. Bins saturate at the edges
  while a polynomial extrapolates — and RMSE is dominated by the large-magnitude rows.

---

## 7. Digging into the two survivors

### ① Where to put the winsor width τ

| τ (ft) | 2 | 3 | 5 | 8 | **12** | 16 | 20 | 30 | 50 | →∞ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CV | 6.7217 | 6.7029 | 6.6723 | 6.6481 | **6.6342** | 6.6374 | 6.6448 | 6.6568 | 6.6889 | 6.7049 |

- Too small (2 ft) and it **destroys signal**, ending up worse than global c. Too large and it clips nothing,
  **returning to global c = 6.7049 as τ→∞** (which doubles as a correctness check on the implementation).
- ★ The fact that the **optimum is interior (12 ft)** is what matters — an optimum at the boundary would just be
  a restatement of "no effect".
- Better still: make the width proportional to each row's uncertainty (**κ·spread with κ=1.25**) instead of a
  fixed τ → 6.6282.

### ② How high can the polynomial degree go

| # of basis terms | 1 (≈ global c) | 2 | **3** | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| CV | 6.6342 | 6.6084 | **6.5860** | 6.5875 | 6.5878 |

**It bottoms out at cubic; 4th and 5th order do not improve** (and the 5th-order coefficients blow up to ±20).
Had it kept improving with degree, that would have been a red flag for "chasing the tail" overfitting —
**it doesn't**, so the fit is healthy.

### ③ The two axes are independent

winsor (−0.071) plus the polynomial (−0.097) gives **−0.127** combined — near-additive, meaning
**they fix different defects** (see §8).

### ④ Refitting dies here too

Refitting the convex weights *after* winsorization gives 6.6738 — **worse than the frozen w265**.
→ The principle "**freeze the direction, learn only the scalar transform**" is now confirmed for the third time.

---

## 8. Why it works — the mechanism

In the language of the [exp278](../exp278/README.md) decomposition `p_i = k_i·y + u_i`, there were three defects:

| Defect | Prescription | Effect |
|---|---|---|
| ① Shrinkage `k_b < 1` (bias) | global scale c | −0.104 |
| ② **Heavy tail of the noise u** (a single arm going far off) | **winsorization** | −0.071 |
| ③ **Optimal c varies with signal-to-noise** | **odd cubic polynomial** (a smooth c(v)) | −0.097 |

**② What winsorization is actually cutting** (share of rows clipped):

| | full249 | HMM | WARP | CNN-SDF |
|---|---:|---:|---:|---:|
| Overall | 2.5% | 9.6% | **11.2%** | 4.7% |
| Hard wells (Q5) only | 4.8% | 14.2% | **21.5%** | 9.3% |

→ What gets clipped is mostly **WARP and HMM running away**. Convex averaging removes only 48% of the noise, so
**when a single arm misses badly, the average cannot absorb it**. Winsorization caps exactly that.

**③ What the polynomial implements**: the effective multiplier `f(v)/v` is `1.11 at v=±5 ft`, `1.06 at ±20 ft`,
`1.17 at ±50 ft` — a smooth c(v) that **inflates larger predictions more**, matching the fact that the optimal c
differs by difficulty (easy 0.44 / hard 1.20).

---

## 9. Results and the menu — what to submit

| Configuration | CV | vs exp265 | Q1 (easy) | Q5 (hard) | Role |
|---|---:|---:|---:|---:|---|
| exp265 convex blend (current) | 6.8087 | — | — | — | baseline (LB 6.004) |
| × global c | 6.7049 | −0.104 | +0.404 | −0.652 | [exp277](../exp277/README.md) |
| **winsor±12 only (no c)** | 6.7446 | −0.064 | **−0.175** | +0.150 | ★ **conservative / public-safe** |
| **winsor±12 → quadratic** | 6.6084 | −0.200 | +0.072 | −0.471 | balanced |
| **κ=1.25·spread → cubic** | **6.5775** | **−0.231** | +0.174 | −0.604 | **best on 773 (champion)** |

Significance (well-level paired bootstrap, n=10000): champion vs exp265 = **95% CI [−0.376, −0.102],
P(improve)=1.000**; vs global c = CI [−0.234, −0.018], P=0.990.

### ⚠ Points for the adoption decision

1. **The public LB is skewed toward quiet wells.** On the 773-well CV, Q5 (hard wells) carries 67% of total SSE,
   which is why pooled improves — but on public, the Q1 side weighs much more. **The champion makes Q1 worse by
   +0.174**, so the −0.231 in CV will not necessarily show up on the LB.
2. That is why **the menu is split**. In particular, **winsor±12 alone (no c) is the only configuration that
   *improves* Q1 (−0.175)**, making it a favourable bet on public.
3. **Recommended submission order**: `winsor±12 only (conservative)` → `winsor±12 → quadratic (balanced)`.
   That isolates "does winsorization transfer?" from "does de-shrinking transfer?", one slot each.
4. **The trade-off**: 307 of 773 wells (40%) get worse (the total damage is 47% of the total gain). In particular
   it hurts **wells where exactly one arm is right** (e.g. wells only HMM gets right) — winsorization cannot tell
   "a lone runaway" from "a lone correct answer".

---

## 10. Implementation (deploy)

No extra training. Given the four arms' test predictions, it is **a few lines in closed form**:

```python
# P = (4, N) arm predictions in drift space, ordered full249 / HMM / WARP / CNN-SDF
W265 = np.array([0.40, 0.15, 0.05, 0.40])

med    = np.median(P, axis=0)
spread = P.std(axis=0)

# ① winsorize: clip each arm to median±1.25·spread, then weighted-average (weights frozen)
v = W265 @ np.clip(P, med - 1.25 * spread, med + 1.25 * spread)

# ② non-linear de-shrink: odd cubic polynomial (coefficients fitted on all 773 wells)
pred = 1.14652 * v - 0.76711e-2 * (v * np.abs(v)) + 1.62944e-4 * v ** 3
# → honest CV 6.5775 (in-sample 6.5600)

# ★ For the conservative option, just these two lines:
# v = W265 @ np.clip(P, med - 12, med + 12)   # honest 6.7446
```

---

## 11. Takeaways — principles from this whole search

1. **The convex weights are already optimal.** There is nothing left to gain by tuning them
   (exhaustively searched in exp275).
2. **Everything of the form "vary it per well" dies.** The ceiling is 2.82 ft, but 67% of it is a per-well offset
   with zero spatial correlation, so it cannot be read leak-free (0.3% recovery).
3. ★ **What lives is post-processing that freezes the direction and learns only a scalar transform.**
   Re-learning the weight direction makes things unstable across folds (coefficient SD 0.025–0.033 versus
   0.012 for the scalar) and always loses. Confirmed three times across exp277 and exp279.
4. ★ **Robust aggregation should "suppress", not "discard".** median loses, winsorization wins — the difference
   is whether the original weight information is preserved.
5. ★ **Condition with a smooth function, not with bins.** Same idea, but bins die and polynomials work.
6. **Nothing came out of the hypotheses I predicted correctly.** Of 13, only the 2 whose predictions were wrong
   turned out to be real levers → there is value in measuring exhaustively; a targeted search would never have
   reached G3 or I.
