# [697552] Submission time confimation

- **OP**: HarshitKulkarni07 | votes 4 | comments 6 | 2026-05-06T15:05
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/697552

## OP 本文

Have submittted the notebook and the submission.csv file 5hr ago still i m not able to see any public score or any status 
how much time usally does it takes to submit?

## コメント（全文・投稿順）

### C01 — Aly Ayman · v-2 · 2026-06-08T20:17

The most likely cause: the submission didn't actually go through, even if the notebook ran. Worth confirming:

 
 Did you click "Submit to Competition" itself? Committing the notebook is not the same as submitting. After the commit finishes, go to the notebook's Output tab and click the Submit button next to submission.csv. Just running/committing doesn't enter it. 
 Check "My Submissions" on the competition page. If your entry is there, look at its status — it'll show Pending, Scored, or Error. If you don't see it at all, the submission wasn't registered. 
 If it shows an error, the file likely has a format issue — wrong filename, missing id/tvt columns, wrong number of rows, or NaNs in the predictions. Compare against sample_submission.csv. 
 Re-running the notebook on the hidden test set takes time. When you submit, Kaggle re-executes your notebook against the real hidden test data. If your notebook is slow, that rerun has to finish before scoring — but it still shouldn't take 5 hours unless you're near the run-time limit. 
 
 What I'd do: Check My Submissions first. If it's stuck on Pending for hours with no error, try submitting once more from the Output tab. If it errored, the log will tell you which check failed.

 If you can share what status shows under My Submissions, I can help you pin it down. Good luck!

### C02 — Svanik Kolli · v1 · 2026-05-08T18:19

It depends on how long your notebook takes to run. For example, I ran a notebook for 2 hours and 30 minutes; it was submitted 7 hours ago and is still running. However, when I ran a notebook that only took 30 minutes, I got my results within 2 hours. It really depends on the runtime. I would recommend keeping it under 3 hours to avoid a timeout.

### C03 — Andrew Lukyanenko · v0 · 2026-05-07T09:54

My initial submission timed out. After I optimized it, the submissions take 4-5 hours.

### C04 — HarshitKulkarni07 · v0 · 2026-05-07T22:34

It was same for me but now it has been solved the submisssion are now happening fast!!

### C05 — Marco DG · v0 · 2026-05-07T06:58

Same, one of my submisisons timed out after 11h or something

### C06 — HarshitKulkarni07 · v0 · 2026-05-07T22:35

Faced this but now it is solved ! As my second submission was done within few minutes
