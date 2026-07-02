# [700792] What is difference between 'TVT' and 'TVT_input' 

- **OP**: houzeyu2683 | votes 2 | comments 3 | 2026-05-18T05:08
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/700792

## OP 本文

hello, 
I check the test/ folders, I find the XXXXX__horizontal_well.csv in the train/ too.
Then I check the 'TVT_input' and 'TVT' are the same, and there are zero missing value in 'TVT'.
Is it the data-leak because I can copy the 'TVT' from train/.
Or … did I miss somthing?

## コメント（全文・投稿順）

### C01 — PatrickAIForFun · v1 · 2026-05-18T06:30

It is not a data leak - during inference on the actual hidden dataset you will be presented with wells which do not exist in the train set. Thus during inference you want be able to copy TVT and all you have is TVT_input.

### C02 — houzeyu2683 · v0 · 2026-05-18T07:41

Thanks, so the problem is training on a pool of wells, then infer on another wells.

### C03 — PC Jimmmy · v0 · 2026-05-18T05:42

It was a big miss. Read a number of the discussion posts. It can be a tiny bit confusing - it's not a data leak.
