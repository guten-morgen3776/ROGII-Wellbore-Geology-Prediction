# [699883] What transformations improve TVT RMSE without breaking TVT scale?

- **OP**: POR160893 | votes 8 | comments 2 | 2026-05-15T16:10
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/699883

## OP 本文

After ~35–40 phases of analogue/retrieval/residual experiments, I think the main unresolved question is no longer “how do we fit GR better?”, but:

What transformations of a strong TVT anchor actually improve hidden TVT RMSE without destroying absolute TVT scale?

A lot of my earlier experiments implicitly assumed:



better GR match -&gt; better TVT

better local sequence analogue -&gt; better submission


But discussion here (especially around inverse problems / priors) suggests this is not necessarily true.

What I’m seeing empirically:



Strong anchor submissions (Phase23D-style smooth constrained solutions) remain surprisingly robust.

Aggressive free-form transformations can catastrophically fail even when pseudo-validation looks good.

Small flatten/compression variants sometimes move LB slightly, but signal is weak.

Preserving global TVT statistics (mean/std/range/drift) seems extremely important.

Local GR resemblance alone does not appear sufficient.


So I’m trying to understand the correct search space.

For those experimenting successfully:



Are you mostly applying:




affine transforms?

local warping?

slope regularization?

residual learning?

monotonicity priors?

MD-domain smoothing?

sequence transplantation?




How tightly are you constraining:




per-well mean?

std/range?

drift?

curvature/roughness?




Has anyone found evidence that:




hidden RMSE rewards smoother geological priors more than local GR fit?

preserving absolute TVT scale matters more than matching local structure?




Most importantly:
If you start from a “good anchor”, what transformations have actually improved LB consistently rather than randomly?


At this point I suspect the competition is largely about learning the correct prior space for TVT, not maximizing GR similarity.

## コメント（全文・投稿順）

### C01 — hengck23 · v3 · 2026-05-15T21:13

code and lesson (lecture notes) https://github.com/geosteering-no/inversion_school_geosteering/tree/main 

 the above answers your questions.

 1) you need to find a solution without GR first (i suggest linear prior, some public code use knn on ancc plane, the lecture suggests piecewise linear or "anything that is geologically correct", the competition host mentions about nearby wells having the same dip)

 2) then fit GR such that the resulting TVT is close to the prior (see lecture slides). Here starsteer patent suggests choosing NCC stretching and windows from some pre-defined "dips" and " large segment sizes", which is a form of constraint too. 

 in short, it is about lowest GR rmse under what constraints?

 the CNN method in the lecture note did not explicitly mnimize GR loss nor do correlation NCC, becuase the loss they minimize is TVT mse 

 The public solution did it slightly differently. instead of using these local results of GR NCC directly (or NCC-based PF/k-beams), these are fed into a model that uses them as features to predict TVT.

### C02 — hengck23 · v2 · 2026-05-15T19:33

You can still use GR for fitting, but the goal should be to fit the geological structure represented by the GR log, not merely the raw GR values. 

 For example, the peaks and valleys in a GR log may carry the most important geological information. They might make up only around 10% of the signal, but matching that 10% correctly can matter more than matching the other 90%.
