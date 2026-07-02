# [703344] be careful if you are using transformer and bfloat16

- **OP**: hengck23 | votes 17 | comments 1 | 2026-05-30T05:26
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/703344

## OP 本文

i am puzzled why my CNN works and transformer doesn't.  

in fact, for debug, i make a "copy transformer" where input seq = target tvt.
then i realise it is bfloat16 causing all the problems, even though i have already normalised input by mean,std

below are prediction of "copy transformer"  using bfloat16 and float32.

## コメント（全文・投稿順）

### C01 — water joe · v0 · 2026-06-08T13:01

Could you please tell me why this is the case? The performance of bfloat16 is very poor here.
