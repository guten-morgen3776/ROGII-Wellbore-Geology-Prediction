# [703181] Using test_df from my dataset, does it not work??

- **OP**: Moonimonster | votes 2 | comments 2 | 2026-05-29T01:57
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/703181

## OP 本文

Hello, hope y'all enjoying this competition!!
I have small question for those of you having fun with this competition.
I am currently using my train_df, and test_df that are all preprocessed, stored in my dataset.
For some reason, my kaggle notebook works well but when i submit my submission file to score, it crashes with errors saying 'Submission score error', or 'Notebook threw exception'.
I then checked my submission file whether it had different numbers of rows, id, and so on.. but turns out it has really not much of difference from the sample_submission or the ones that was scored successfully.

So  I was wondering if using test_df from my dataset, not from /kaggle/input/competitions/rogii-wellbore-geology-prediction/test causes trouble.
If anyone knows about it, plz help..! I'm also currently dealing with this issue. so i'll keep updating

## コメント（全文・投稿順）

### C01 — Chris Deotte · v3 · 2026-05-29T02:31

We cannot use our local test_df. When we submit our code, all the test data gets replaced with the real test data. This is done so that we cannot look at the test data with our human eyes. Only our submitted code gets access to the real test data. Because of this, our submit code must process the real test data during submit (i.e. we cannot do it ahead of time).

### C02 — Moonimonster · v0 · 2026-05-29T03:04

Yeah that really makes sense!
Thank you!!
