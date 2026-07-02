# [700827] Any Advice on Cross-Validation Strategy?

- **OP**: NobelK | votes 4 | comments 3 | 2026-05-18T06:48
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/700827

## OP 本文

I'm having a lot of difficulty coming up with a reliable cross-validation strategy for this competition.
If anyone has any helpful references, learning materials, or general advice on CV design, I would really appreciate it.
My intuition is that validation design is likely to be one of the most important keys to performing well in this competition.

## コメント（全文・投稿順）

### C01 — PC Jimmmy · v0 · 2026-05-18T17:08

The split I would recommend depends on your use of typewells. A discussion post reported that a number of the typewells were duplicates. 

 That analysis was partially correct (assuming I did not screw up). 

 I have found that there are only 57 unique typewells in the full field. If you called them Supertypes - than you would not want to have the same Supertype in both train and validation - again dependent on how your using typewells to build features.

### C02 — hengck23 · v1 · 2026-05-18T19:42

Since you can see location and number of the hidden test wells from host explanation slides, create similar validation split based on that, mimicking the test distribution

### C03 — PatrickAIForFun · v0 · 2026-05-18T07:07

I would just go with standard Grouped K-Fold CV where the well id is the group. As per my understanding the hidden test set has wells very close to existing wells and also includes some typewells which are already present in the train set, thus there is no real value in trying to group the wells by location or duplicate typewells.
However, if your model is small enough / you can afford it: Leave-One-Well-Out would certainly be the best CV strategy.
