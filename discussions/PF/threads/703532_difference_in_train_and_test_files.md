# [703532] Difference in train and test files

- **OP**: Navya Bhat | votes 1 | comments 2 | 2026-06-01T02:03
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/703532

## OP 本文

Hi organizers / fellow competitors,
I'd like to confirm a structural difference I'm seeing between the train and test files before I build my feature pipeline.
 In the training horizontal-well files, the columns are:
 MD, X, Y, Z, ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA, TVT, GR, TVT_input
 In the test horizontal-well files, the columns are only:
 MD, X, Y, Z, GR, TVT_input
 So the target TVT (expected to be hidden) and the six formation-top columns : ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA appear in train but are absent from
 test.
 My questions:



Is it correct that these 6 formation columns will not be available at inference time, and therefore should be treated as train-only (i.e., not usable
as model input features)?

Or is their absence specific to the provided sample test files, and the actual hidden test set will include them?
I want to make sure I'm not engineering features on columns that won't exist when the notebook is scored. Confirmation would help avoid a train/test
mismatch.
Thanks!

## コメント（全文・投稿順）

### C01 — Tucker Arrants · v1 · 2026-06-01T02:08

Correct, they are training only

### C02 — (deleted) · v-1 · 2026-06-01T09:21

(空 / 削除)
