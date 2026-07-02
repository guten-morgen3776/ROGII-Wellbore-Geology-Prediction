# [704663] Like anyone please tell why my score keeps on varying even though I submit the same notebook?

- **OP**: Debatreya Biswas | votes 8 | comments 6 | 2026-06-05T17:00
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/704663

## OP 本文

like this is is the notebook I am talking about https://www.kaggle.com/code/debatreyabiswas/wellboregeology-prediction-with-koolbox-best-8-188

I submit it 3 times and all the 3 times different scores were given

like first time 8.354

second time 8.188(the best one)

third time 8.438

like is it because of the noise in the data we are using?

like I know the difference is only around 0.2 but when the models in the leaderboard board are only separated by 0.01 in some cases it becomes a huge deal, so it is just luck? Or is there a legit solution to this problem other than hoping for the best

(Sorry, I am new to Kaggle so the question might be stupid)

## コメント（全文・投稿順）

### C01 — Chris Deotte · v3 · 2026-06-05T21:10

Many feature engineering are stochastic in this competition. Feature engineering is the process of us making new columns on the train and test data. So every time we submit our notebook, the train.csv will be different and the test.csv will be different because when we add our features they are different (stochastic) each time.

 (And train.csv affects the trained model and test.csv affects the inference of the model)

### C02 — Debatreya Biswas · v2 · 2026-06-05T21:32

Ok,thank you Sir,

 So,the stochastic is the model randomness,(like for example while making a cake there is a instructions given add a pinch of salt in my code,so whenever I submit it,kaggle add different values to that pinch of salt command everytime leading to different tasting cake,here which is different scores).

 So,Sir,does averaging different randomness values helps,to get a much more stable version of this model?

### C03 — Chris Deotte · v6 · 2026-06-05T22:17

No random is like random. In other tabular data competitions, there are no random features.

 In this competition we do things like particle filter features. To create a new column we literally generate a bunch of random numbers and then compute stuff from those random numbers. So the resultant new columns is a result of randomness. If we were to compute the new column twice it would be different each time.

 This is completely different from making a new column that is the subtraction of two previous columns. That is how most feature engineering is. Most feature engineering is a deterministic formula and if we were to create the new column twice it would have the same values each time.

### C04 — Debatreya Biswas · v2 · 2026-06-05T23:00

Wow,ok understood Sir🤯

 So,everytime we are submitting it is like a full on random roll of dice to generate the new column.

 So, basically there can exist a infinite possible number between my given range of let's say in this case 8.1 to 8.5,right Sir?

### C05 — Chris Deotte · v4 · 2026-06-05T23:04

Yes exactly. A few weeks ago, one could get top 5 on the public LB (not private LB) just submitting the best public notebook like 10 times haha. But not anymore because the people at the top of the leaderboard are doing more than just the best public notebooks at this point.

### C06 — Debatreya Biswas · v1 · 2026-06-05T23:18

Lol 😂 just praying for luck to get the top spot

 Thank,you Sir so much for the explanation and helping me understand it all

 Btw, Sir as you said the people at the top are now doing things differently do you have any hints on topics that I should learn or apply in these models to reach the top of the leaderboard?
