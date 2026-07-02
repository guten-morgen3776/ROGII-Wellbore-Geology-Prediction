# [698185] Unable to submit my submission file

- **OP**: Chesang Irine | votes 2 | comments 7 | 2026-05-08T19:37
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/698185

## OP 本文

I have downloaded my CSV file and am ready to submit it, but I’ve noticed that the upload button on the prediction submission page is not active. What should I do in this case? Also, whenever I try the quick option of “Save &amp; Commit,” the submission keeps failing.

## コメント（全文・投稿順）

### C01 — Aly Ayman · v-2 · 2026-06-08T20:15

Direct CSV upload is disabled for this competition by design. Submissions must come from a committed notebook that produces a file named exactly submission.csv . So instead of uploading, you'll submit from a notebook.

 A quick tip: if a full commit keeps failing and you're not sure why, open the failed version and read the log — it usually points to the exact cell that errored.
If you share the error message from the commit log, I'm happy to help narrow it down further. Good luck!

### C02 — Olena Arshynnikova · v0 · 2026-06-09T23:35

I can not submit my submission file (submit button is inactive). My notebook is turned off from the internet, it has a submission file (csv format). When I re-run all cells of my notebook, everything ok. Please explain to me how you could upload your submission file

### C03 — PC Jimmmy · v0 · 2026-06-10T01:16

Save Version - close the notebook. Depending on your code it should be done in a few minutes as it's only predicting on the 3 fake wells. 
 Go back to the notebook - Output tab - IF you only have saved a single file than the submission.csv would be selected and the submit button should be alive. If you happen to have saved any files besides the submission than you would need to click on the submission.csv to activate the button.

### C04 — PatrickAIForFun · v0 · 2026-05-09T14:39

This is a code competition. Thus you must submit the notebook itself and not the csv.
This notebook is then re-run automatically with many more and different files in the test folder -> this ensures the test set stays hidden.

### C05 — PC Jimmmy · v0 · 2026-05-09T00:01

The words "downloaded csv file" - you must generate the csv file in a kaggle notebook. Where did you create the file?

### C06 — Chesang Irine · v0 · 2026-05-09T12:52

from my kaggle notebook…tried saving it many times /saving the version but kept failing so i decided to download from the kaggle output files with intentions of uploading it manually only to realize the upload button is inactive

### C07 — PC Jimmmy · v0 · 2026-05-09T15:28

You cannot upload it manually for this type of competition.

When you run your kaggle notebook does the submission.csv file that was created look similar to what has been shared on all the code notebooks? 

 After I run my notebook I go to the output and select the submission.csv file (I create some extra files so kaggle would not be certain which is my submission). Once I have selected the file and it looks ok - than I hit the Submit to Completion button.
