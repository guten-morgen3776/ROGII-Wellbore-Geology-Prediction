# [697500] Coding platform

- **OP**: David Ubuara | votes 2 | comments 3 | 2026-05-06T12:14
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/697500

## OP 本文

Hi everyone, 
Please should I run my code locally on my PC or use the Kaggle Notebook for this competition. And do we have to submit the Notebook here if I run my code locally. Thank you

## コメント（全文・投稿順）

### C01 — Aly Ayman · v1 · 2026-06-08T20:03

Hello David,

 I recommend Develop and train locally on your PC.

 By this you can write clean code in our shared repo (with Git, proper testing, and experiment tracking). Local is much better for actually building things — Kaggle Notebooks are painful for collaboration and iteration.

 And for the final submission:

 
 Train your model locally & you get a model file (e.g. model.pkl) 
 Upload that trained model to Kaggle as a private Dataset 
 Upload our src/ code as another Dataset 
 Write a small inference notebook on Kaggle that loads the model, predicts on the test data, and saves submission.csv 
 Commit And run that notebook then Submit 
 
 This will help you professionaly in the experimentation phase and if you have a team you can do proper team work.

 Wish you all the luck

### C02 — PC Jimmmy · v1 · 2026-05-07T01:31

I am running all training local - I have lots of compute so it makes sense for me. It does require that I save trained models in kaggle datasets for the prediction code.

 The prediction and generation of the submission must be made on kaggle.

### C03 — David Ubuara · v0 · 2026-05-07T10:07

Thank you Jimmmy for that clarification.
