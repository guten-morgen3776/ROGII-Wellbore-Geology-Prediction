# [702859] Does the submission need gpu quota from my account?

- **OP**: Yield Smarter | votes 2 | comments 1 | 2026-05-27T06:39
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/702859

## OP 本文

Just a quick question, as I blew through my quota in no time with 3 submission without even noticing, or did i do something wrong?

## コメント（全文・投稿順）

### C01 — PatrickAIForFun · v0 · 2026-05-27T07:22

The submission scoring itself does not take GPU quota. However when submitting it does run the submission beforehand on your own quota with the dummy test set to check whether it prodcues a valid submission.csv.
One way to go around this would be to check whether there are more than 3 test cases and only then run the full code, otherwise just submit a dummy submission.
