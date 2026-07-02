# [703867] Notebook Timeout run

- **OP**: Savas Papadopoulos | votes 3 | comments 2 | 2026-06-02T12:08
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/703867

## OP 本文

Why does my notebook run out of time if it runs for only a few minutes?

## コメント（全文・投稿順）

### C01 — Chris Deotte · v0 · 2026-06-02T12:40

When we commit our notebook it only infers the 3 fake test wells. When we submit our notebook, the fake wells get replaced with 200 real test wells and our code sees and infers the 200 real test wells. 

 If you want to estimate how long your code takes (during a submit), then have your code infer 200 train wells as an example.

### C02 — Savas Papadopoulos · v1 · 2026-06-03T10:45

Thank you so much, Chris. Regards from Athens, Greece, Savas
