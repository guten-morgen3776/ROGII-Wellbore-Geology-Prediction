# [698644] Over fitting on well

- **OP**: ren toda | votes 4 | comments 2 | 2026-05-11T02:35
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/698644

## OP 本文

I'm not sure but , does adding mean tvt or Max tvt and things with cause over fitting by identifying the specific well instead of leaving the relationship.
I think it's medecated my the modern model structure.( e.g. boosting model feature frac) But I wonder how much it effects.

--- Training Stats ---
Total Samples:  5,092,255
Total Wells:    773
Avg Samples/Well: 6,587.65

## コメント（全文・投稿順）

### C01 — yuji y · v1 · 2026-06-12T07:42

The fix for per-well overfitting is to make your validation match the task: you're judged on wells you've never seen , so your CV must hold out entire wells , not random rows.

 
 Use GroupKFold(groups=well_id) ? with random row splits, neighboring points of the same well leak across folds and your CV will look ~2-3 RMSE better than reality. 
 Inside a well the residual (TVT ? heel anchor) is smooth and small; the hard part is the between-well component. If your model memorizes well identity (or features that proxy it), grouped CV will expose it immediately. 
 Quick sanity check: compare your random-split CV vs grouped CV. The gap is the amount of self-deception. 
 
 Minimal grouped-CV starter if useful: https://www.kaggle.com/code/yujiyyy/rogii-honest-groupkfold-baseline

### C02 — Aly Ayman · v-3 · 2026-06-08T20:22

Hello, that's very good questions

 Yes, per-well aggregate features (mean TVT, max TVT, etc.) are a leakage/overfitting risk …. but the mechanism matters.

 There are two distinct problems in your question:

 
 Target leakage (the more serious one) 
 
 If you compute mean_tvt or max_tvt from the full well including the evaluation zone, you're leaking the answer, those statistics are partly made of the values you're trying to predict. At test time you only have TVT for the early (input) portion of the well, so any aggregate must be computed from that visible portion only. If your training features use the whole well but your test features can only use part of it, you also get train/test distribution mismatch on top of the leakage. This is usually a bigger issue than classic overfitting.

 
 Well-identification / memorization (the one you're describing)
Even with no leakage, a per-well constant like "this well's mean TVT ≈ 11,500" lets a powerful model effectively recognize the well and memorize its level, rather than learning the underlying geological relationship. On training data this looks great; on unseen wells it generalizes poorly because each new well has its own level the model has never seen. 
 
 Does the model structure protect you? Partly >>> but don't rely on it.

 You're right that boosting hyperparameters like feature_fraction / colsample_bytree, min_child_samples, and regularization reduce how hard the model leans on any single feature. But they dampen the effect; they don't remove it. If a per-well feature is genuinely predictive on the training folds, the model will still use it column subsampling just means it's not used in every tree.

 The reliable way to measure the effect: validation design.

 This is the key point. Validate by well, not by row. Use GroupKFold (or similar) grouped on the well ID, so entire wells are held out. Then:

 So instead of guessing how much it affects things, you can measure it: run grouped CV with and without the aggregate features and compare. 

 Hope that helps!
