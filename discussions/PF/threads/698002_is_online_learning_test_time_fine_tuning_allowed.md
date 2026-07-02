# [698002] Is online learning / test-time fine-tuning allowed?

- **OP**: Kh0a | votes 22 | comments 5 | 2026-05-08T04:09
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/698002

## OP 本文

With the current evaluation setup, participants can train the model offline and then fine-tune it using the test dataset at submission time by peeking at the actual test dataset. They can only extract the available TVT_input (calibration reference) and other features but can make a solid improvement through domain adaptation.

Specifically, at submission time in a Kaggle notebook:



Load the hidden test data (wellbores + GR, formation parameters, TVT_input)

Fine-tune the pre-trained model using test features as input (self-supervised learning using TVT_input as calibration targets)

Generate final predictions on the adapted model


Is this approach considered allowed under the competition rules? Looking forward to feedback from organizers.

## コメント（全文・投稿順）

### C01 — Tucker Arrants · v2 · 2026-05-14T20:37

Thank you for sharing your augmentation + online training technique. I consistently get about a 0.15 - 0.2 improvement from it. 

 Most recent training run:

 5 fold LGB without -> 9.812

 5 fold LGB, n_aug_splits = 1, online_training = True -> 9.649

 5 fold CatBoost without -> 9.869

 5 fold CatBoost, n_aug_splits = 1, online_training = True -> 9.713

### C02 — Kh0a · v1 · 2026-05-15T02:01

Well done, although i am not sure if this is allowed yet.

### C03 — Kh0a · v2 · 2026-05-08T15:49

I have tested with same training setup:

 online training : 10.953

 no online training : 11.323 

 The features processing idea was from https://www.kaggle.com/code/shinyanagai123/triple-signal-beam-search-dual-pf-lightgbm

### C04 — hengck23 · v0 · 2026-05-16T17:55

it should be allowed. Such methods had been used in previous kaggle competitions before.

it also includes things like

 
 finding statistic like mean, std of test data 
 creating multiple window templates for matching 
 self-supervsied learning or fine-tuning or adaptation etc

### C05 — PC Jimmmy · v0 · 2026-05-16T15:42

Test time learning has been an acceptable method for all the years I have been on kaggle. The only issue I ever had was the compute time limit - in some past competitions my methods were too slow for the compute/time that was available.
