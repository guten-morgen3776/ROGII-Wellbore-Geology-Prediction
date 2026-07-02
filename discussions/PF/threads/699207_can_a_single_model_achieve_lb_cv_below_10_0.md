# [699207] Can a single model achieve LB/CV below 10.0?

- **OP**: NobelK | votes 13 | comments 11 | 2026-05-13T05:11
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/699207

## OP 本文

Hi everyone,

I would like to ask whether it seems possible to achieve a score below 10.0 on the LB or local CV using a single model.

At the moment, my single CatBoost model has plateaued. I am using mostly tabular features with CatBoost, and my local CV and LB are no longer improving much after basic parameter tuning. I suspect that either my validation strategy or feature engineering may be the bottleneck, but I am not sure how to diagnose it.

Since I am still a beginner, I would really appreciate any discussion or exchange of ideas around this topic.

For example, I am interested in hearing about:



whether people have seen single-model scores below 10.0

whether CatBoost alone seems strong enough for this competition

which direction is more promising: feature engineering, validation design, post-processing, or ensembling

common mistakes that may cause a CatBoost baseline to get stuck


I am not asking for anyone’s private solution, but I would be grateful for any general hints, observations, or advice that could help beginners understand where to focus next.

Thanks in advance!

## コメント（全文・投稿順）

### C01 — SpeedSci · v1 · 2026-06-27T14:32

LGB+5Fold，get 7.034

### C02 — Vishal Kishore · v4 · 2026-05-24T10:45

Yeah it is possible, I scored 8.8 with a single dl model approach only. Only matters how you formulate it in your model

### C03 — NobelK · v0 · 2026-05-24T14:26

That's a fantastic score!

 I have a basic question: what does it mean to "formulate it in your model"?

### C04 — Andrew Lukyanenko · v2 · 2026-05-20T09:54

This is definitely possible. I got 9.463 with a single model.

### C05 — NobelK · v0 · 2026-05-20T10:02

9.463 with a single model!? That's amazing!
I'm very interested in your approach.
I've run out of ideas right now…

### C06 — Tom · v1 · 2026-05-17T08:12

Current GBDTs are definitely not a good solution for this challenge. Based on my current EDA, there is still significant room for improvement. Ultimately, it depends on how the problem is reformulated. I'll post some new directions after I understand the data deeper.

### C07 — hengck23 · v1 · 2026-05-17T08:46

my experment results: upper bound 3.5 (due to ambigous annotation). i think a good model is about 4.5. 
GBDTs is ok if the input is good. 

 but problem is not feature engineering, it is problem formulation. It is easier to work with CNN and transformer ( top k path query)

### C08 — NobelK · v1 · 2026-05-17T08:51

I'd like to use CNNs and transformers, but I lack the knowledge to build a model properly.

 I would be grateful if you could share any helpful resources or resources you know of.

### C09 — Tucker Arrants · v2 · 2026-05-13T11:37

Of course, the competition has only been live for a week. I have a simple LGB that scores 9.7 on the leaderboard - nothing fancy, just some feature engineering. I’m sure the final scores will be much lower, maybe around 5 feet, but it is hard to tell. Look at the leaderboard…there are some heavy hitters competing here and it has only just begun - it's going to be a good one.

### C10 — NobelK · v1 · 2026-05-13T12:12

9.7… That's fantastic.

 I still seem to lack the fundamentals, so I'll do my best to catch up.

 Thank you for the helpful information; let's both do our best.

### C11 — Yang Wei Hao · v-1 · 2026-05-13T07:45

i think it must do that
