# [703519] GPU vs TPU

- **OP**: parijit | votes 2 | comments 1 | 2026-05-31T22:38
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/703519

## OP 本文

In the description its mentioned about GPU and CPU timing of notebooks. Are we allowed to use TPU as well. I do have the option of using 5ve-8 ?

## コメント（全文・投稿順）

### C01 — Chris Deotte · v5 · 2026-05-31T23:20

You can use whatever accelerator you want to train models and save their model weights. (You can also train and save models offline, i.e. not using Kaggle). But when you make a submission notebook, we load our saved model weights, and then we must infer on either GPU or CPU.
