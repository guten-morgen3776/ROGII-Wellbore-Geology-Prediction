# [704273] How much should we trust the LB score?

- **OP**: 寿! | votes 17 | comments 6 | 2026-06-04T04:06
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/704273

## OP 本文

I'm relatively new to this competition, but it seems there's some distribution shift between train and test. My local CV and public RMSE diverge by up to 2 in some cases. On top of that, which one is more optimistic (local vs. public) varies depending on the prediction approach. Methods that rely on specific assumptions or modeling tend to show a larger gap. In my case, a spatial method using offset wells gives CV &lt; LB (public is more pessimistic), while the particle filter approach that's been popular in recent notebooks gives CV &gt; LB (public is more optimistic). 
My thinking is that since the training set has 773 wells and the public test set only has 52, we should trust local CV over the LB, assuming our validation strategy is sound. 
What do you all think?

## コメント（全文・投稿順）

### C01 — Ulrich G. · v1 · 2026-06-04T09:01

I think we could trust, for the time being there is a line-up between CV and LB for me

### C02 — 寿! · v1 · 2026-06-04T12:11

That makes sense. I also feel like there tends to be a trend where LB improves when CV improves, though the ranges seem to be on different scales.

### C03 — Tucker Arrants · v0 · 2026-06-04T15:50

Yes, when I make larger pipeline changes, my CV-LB correlation "resets."

 LB is quite noisy…trust your CV

### C04 — Jack · v2 · 2026-06-04T22:08

(空 / 削除)

### C05 — Tim Krige · v2 · 2026-06-04T11:13

In my opinion, both are important. I think that leaderboard probing is a real risk here, and your comment of trusting local CV therefore has some merit, however, dataleaks are of critical importance. I think an honest take would be to consider estimated confidence scores based on the population size of the test set. I.e., determine the confidence of the local CV being similar or different to the LB score with something like a null hypothesis test. This may help to determine if the lb score is true or fake, but requires honest engineering of the model too.

 Hope this helps!

### C06 — 寿! · v1 · 2026-06-04T12:15

Thank you for the insightful advice! You're right that a statistically-grounded approach seems to be key here.
