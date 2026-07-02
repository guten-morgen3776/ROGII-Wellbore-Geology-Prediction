# [707613] PF baseline got LB 8.863 - any ideas to make it learnable with NN?

- **OP**: NobelK | votes 11 | comments 8 | 2026-06-11T03:15
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/707613

## OP 本文

Hi everyone,

Based on the idea shared in this discussion:
https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/700424#3466070

I implemented a baseline using a Particle Filter (PF), and it achieved a public LB score of 8.863.

However, my current approach is still mostly rule-based / inference-only. It does not really learn from the training data. The PF works surprisingly well because it can sequentially track a plausible TVT trajectory using GR likelihood and physical constraints, but I am not sure how to move from this handcrafted PF approach to a learnable model.

My rough idea is to replace the PF with a Neural Network (NN), or at least make some part of the PF pipeline learnable. For example:



train an NN to directly predict the TVT trajectory

train an NN to predict residual corrections on top of the PF output

train an NN to rank/select PF candidate trajectories

learn the transition / observation model used inside the PF

use something like a differentiable particle filter


But I am not sure which formulation is the most practical for this competition. I tried asking LLMs for implementation ideas, but the answers were honestly too generic and not very actionable.

Does anyone have a smart idea, hint, or direction for turning this PF-style baseline into a trainable NN-based approach?

Also, if there is something important I am overlooking in this problem setup, I would really appreciate any comments.

Thanks!

## コメント（全文・投稿順）

### C01 — Georgy Mamarin · v-2 · 2026-06-23T14:56

On the NN angle — we went down it (CNN, GRU, GBM, even a typewell cross-attention seq2seq) and none beat a well-tuned multi-scale PF on an honest well-grouped CV; the learned models landed ~13-14 vs the PF's ~10. So the win, at least for us, was upstream of the model — measure the generator and scorer first, exactly like hengck23 said.

 On the bad-GR-overlap wells Shrey asked about (most of the error for us too): the GR misfit at the true TVT is flat or even worse than a decoy one bundle away on the worst wells, so no legal test-time trigger separates "converged" from "stuck in a self-similar decoy." That's a ceiling on those wells, not a tuning bug — GR pulls ~16 down to ~10 but can't pin the fine slope where it overlaps.

 I wrote the limits up with a fork-and-go harness for measuring a PF's ceiling (it's on my profile) — happy to run it on your OOF if you share it.

### C02 — Tom · v6 · 2026-06-11T06:36

There are a lot of options you can do:

 
 sub sampling N particles, expand a window then train a network to do N-way classification. This way switching the problem from regression to block-wise inference. 
 recording particle vectors then predicting the offset to calibrate them, impacting the PF process. 
 For each particle step, train a generative models.

### C03 — hengck23 · v4 · 2026-06-11T04:10

first you need to "measure" the performance of your current PF method:

1) probability of generating the "truth trajectory tvt" (or close to it)

e.g. you always get at least 30 "truth trajectory tvt with rmse<10" for 100% of the validation data, given at least 500 particles. 

 you always get at least 3 "truth trajectory tvt with rmse<4" for 90% of the validation data, given at least 500 particles. 

 2) rank error of your scorer.

how good your score correlates to tvt rmse? (gr rmse is not a good correlator of tvt rmse)

 
 then you can decide what to improve. here are the strategies:
1) improve generator probability
2) improve scorer ranking/correlation 
3) if you cannot improve your scorer, then improve your generator so that FP are not generated

### C04 — hengck23 · v1 · 2026-06-11T04:20

" I tried asking LLMs for implementation ideas, but the answers were honestly too generic and not very actionable."

 
 hello chatgpt, here is my current PF performance:

 
 probability of generating the "truth trajectory tvt"
 
 30 "truth trajectory tvt with rmse<10" for 100% of the validation data, given at least 500 particles. 
 3 "truth trajectory tvt with rmse<4" for 50% of the validation data, given at least 500 particles. 
 also i find that only 50% follows the physics constraint under the equation : …. 
 i show you show plots of results 
 
 (1) i want to increase "rmse<4" for 80%, is it feasible?
(2) how to use physics constraint for general improvement?

 waht is the estimate of gain in LB if (1) is achieved. how to test the data if (1) is achivable? ….

### C05 — NobelK · v1 · 2026-06-11T04:33

Thank you so much for the very specific and helpful advice.

 I will re-examine it. Thank you so much.

### C06 — Shrey Gandhi · v0 · 2026-06-12T21:53

Hey hengck, have u tried any strategy to deal with bad GR overlap wells?

### C07 — (deleted) · v-1 · 2026-06-11T07:33

(空 / 削除)

### C08 — (deleted) · v-1 · 2026-06-11T07:34

(空 / 削除)
