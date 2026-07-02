# [704383] Handling Rolling and Lag features for Testing data

- **OP**: Pratyaksh | votes -1 | comments 7 | 2026-06-04T10:18
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/704383

## OP 本文

I have done my model training but i am puzzled on how to create the rolling and lag features for infrence  or test data . how are you guy doing it

## コメント（全文・投稿順）

### C01 — PatrickAIForFun · v0 · 2026-06-04T10:24

What exactly is your issue there? The test set at inference looks exactly the same as the trainung data (except for the train-only coljmns TVT, ANCC, …, Geology). Thus, the approach you used to generate your training features does work exactly the same on the test files.

### C02 — Pratyaksh · v0 · 2026-06-04T10:33

Maybe I'm misunderstanding something then.

 For example, suppose I create a GR_rolling_20 feature. In training I can choose to drop the first 19 rows (or use min_periods=1 ), but at inference time the test well also starts at row 0 and has no prior history before that point.

 Would you typically compute the first few rows using the available history only (e.g. row 0 uses one sample, row 1 uses two samples, etc.), or is there another convention people usually follow in this competition?

### C03 — PatrickAIForFun · v0 · 2026-06-04T10:45

You only need to predict the TVT starting at the prediction start point (the point where TVT_input becomes NaN). Thus there is always enough history before this point which you can use but do not need to predict. For a visualization also have a look at the image visualizations in the dataset - these do show this start point.

### C04 — Pratyaksh · v0 · 2026-06-04T10:57

idk if we are having a misunderstanding or something but i am talking about test dataset . and how to estimate those feature in test data for submission not even talking about the training or evaluation dataset

### C05 — Chris Deotte · v0 · 2026-06-04T13:11

I don't understand your question

 
 but at inference time the test well also starts at row 0 and has no prior history before that point.

 
 The train data and test data are exactly the same. Whatever you do on train data you do the exact same thing on test data. (with exception that test is missing geological formations and true targets)

### C06 — Pratyaksh · v0 · 2026-06-11T09:52

wait, correct me if i am wrong . Like test data is similar to train data . So we don't need to predict TVT values for whole of test data we need to predict them after the NAN values starts? . If yes this will clear my confusion. I was thinking that we need the predict TVT for every test file from start of the row

### C07 — PatrickAIForFun · v0 · 2026-06-11T10:01

Exactly, you only need to predict tge rows where TVT_input is NaN. The rows before this predictuon start are already given.
