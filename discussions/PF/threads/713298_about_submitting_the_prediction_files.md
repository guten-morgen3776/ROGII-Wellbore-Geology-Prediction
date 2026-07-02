# [713298] About submitting the prediction files.

- **OP**: Ankit Bhagavat Raut | votes 1 | comments 1 | 2026-06-24T09:22
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/713298

## OP 本文

Hi all, I have a question regarding the submission process. Do we need to submit all four test files after populating them with our predicted values, or is only a specific file required? Any clarification would be appreciated. Thank you.

## コメント（全文・投稿順）

### C01 — PatrickAIForFun · v0 · 2026-06-24T14:16

You do not need to submit any "submission file". You need to submit a notebook which reads the test files and creates the submission.csv, this notebool is then again run on a new set of test files.
