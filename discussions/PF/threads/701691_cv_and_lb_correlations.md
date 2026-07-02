# [701691] cv and lb correlations .....

- **OP**: Gaurav Rawat | votes 15 | comments 16 | 2026-05-19T01:24
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/701691

## OP 本文

Was seeing some notebooks getting better in LB based on the cv , So far wanted to check how others have been getting the correlation going for tabular and non tabular models . For me have been using the standard GroupKfold on wells . 

Train Log 




Version
CV RMSE (ft)
LB RMSE (ft)




train_v2.py
31.3871
35.843


train_v2.1.py
14.7065
13.949


v2.2
14.4634
13.777


v2.5
11.9993
12.383


v2.6
11.2693
12.383


v2.7
10.7485
10.606


v2.7.1
10.2486
-


v2.8
10.6543
-


v2.7.2 online
-
10.520


v2.9
10.3256
9.816


v2.10
10.3730
10.384


v2.9.7
10.37
9.585


v2.9.11
10.6
8.739

## コメント（全文・投稿順）

### C01 — Ruby · v6 · 2026-06-08T14:30

recent two experiments:
CV 6.74 LB 6.48
CV 6.22 LB 7.18
I guess it is dominated by some bad cases

### C02 — Tucker Arrants · v4 · 2026-06-08T14:23

LB feels noisy to me. I often observe CV improvements of 0.7 feet or more, leading to regressions in LB. I think some of my submissions were "lucky" e.g. CV around 8 scoring 6.6 on LB.

 Latest results:

 CV 6.7, LB 6.3 -> the "lucky gap" between CV and LB I previously observed (and can be observed on all the public notebooks) is starting to shrink. Think we need to be careful with LB here. Small number of public test set wells and heavy tail problem…

### C03 — Jack · v0 · 2026-06-08T19:34

I'd be questioning where those CV improvements are coming from in relation to past runs - might be insightful. I'm still trying to figure out what the heck you're doing for 2 mins inference.. well, that and orbit wars lol

### C04 — Gaurav Rawat · v0 · 2026-06-08T19:49

I dunno CV strategy needs to be alteare in one I got cv 7.4 but LB is like 9 . maybe need to have cv mixed with hard wells vs easy ones per fold or some custom way

### C05 — Jack · v0 · 2026-06-08T20:10

But how would you define hard vs easy wells? I can think of some more direct ways of balancing folds

### C06 — Tucker Arrants · v6 · 2026-05-29T02:50

Single model NN update:

 CV 8.5, LB 7.5

 Inference in 2 minutes lol

### C07 — Gaurav Rawat · v1 · 2026-05-29T03:31

awesome ya I see NN infer like 2-3 mins .. :) maybe u framed the right Arch .. my cv not going down

### C08 — Gaurav Rawat · v1 · 2026-05-28T17:01

Adding NN experiments now , just baselines now 

 
 CV 14.4 LB 17 
 cv 8 lb 9

### C09 — Tucker Arrants · v6 · 2026-05-19T02:03

With the plain jane GBDT models, CV around 11.00 split on well ID and leaderboard around 9.6

 Large gap, but very stable -> all CV improvements have led to LB improvements (so far).

 A lot of the public notebooks have leakage which leads to a smaller CV-LB gap, but is not as trustworthy.

### C10 — Gaurav Rawat · v1 · 2026-05-19T02:07

feel need to beat the 10 mark in cv to see marked improvements for my experiments . NN so far for me havent been doign that great maybe need to dive deep to design them better .

### C11 — shanzhong8 · v1 · 2026-05-21T05:32

CV 10.7 , LB 9.9

### C12 — Gaurav Rawat · v0 · 2026-05-22T03:03

nice GBDT or NN .. was wondering how much folks are gettign with NN CV

### C13 — shanzhong8 · v2 · 2026-05-23T08:53

Transformer

### C14 — Hassan Gasim · v-3 · 2026-05-20T06:22

Outstanding progress so far. Regarding your note on Neural Networks underperforming: standard MLPs usually struggle with the spatial, sequential nature of wellbore data compared to GBDTs. Since well logs are essentially depth-series data, have you considered a hybrid architecture? Implementing a 1D-CNN or a light Transformer backbone (like TabNet or FT-Transformer) grouped by Well ID can capture the vertical stratigraphy layers much better than vanilla NNs. Looking forward to seeing how your NN experiments evolve once the architecture matches the geological domain!

### C15 — Durga Kumari · v-4 · 2026-05-19T15:09

Interesting that v2.10 had slightly worse CV but matched LB almost perfectly. Usually a good sign the model is generalizing more consistently rather than optimizing fold-specific patterns.

### C16 — YYH · v0 · 2026-06-09T01:26

Are the top-ranked solutions currently all based on physics models combined with machine learning? It seems that some physics models have performed quite well in this competition.It is easy to find numerous hard samples in the dataset that cannot be predicted accurately by conventional physical models, which drives up the RMSE score. I am currently working to address this issue.
