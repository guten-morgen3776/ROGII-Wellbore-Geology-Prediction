# [703208] Submission timeout after successful Notebook run

- **OP**: wqi876 | votes 0 | comments 1 | 2026-05-29T07:03
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/703208

## OP 本文

Hi everyone,

I'm experiencing a persistent timeout issue when submitting to this competition.
After uploading submission.csv and clicking "Submit", the status shows "Scoring…"
It stays like this for several hours, then eventually shows "Timeout"
I've tried submitting the same file many times at different hours, all resulted in timeout
Thank you!

## コメント（全文・投稿順）

### C01 — PatrickAIForFun · v0 · 2026-05-29T07:13

This is a code submission - you cannot simple upload a submission.csv file. You have to submit your inference code notebook which is then fully rerun on new (and larger) test data. Thus if your code also includes training, this is also rerun and thus might take longer than the 9h maximum.
