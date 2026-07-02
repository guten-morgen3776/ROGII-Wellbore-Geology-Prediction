# [697329] Submission Scoring Error — Is the scorer live yet?

- **OP**: Abdessamed Zetroni | votes 10 | comments 31 | 2026-05-05T19:23
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/697329

## OP 本文

Hi, I've been trying to submit but keep getting a "Submission Scoring Error". My submission file matches the sample_submission.csv exactly 14,151 rows, correct id and tvt columns, no NaN values, all IDs verified against the sample.

Since this competition just launched and the leaderboard is empty, I'm wondering if the scorer isn't active yet on Kaggle's side. Can the organizers confirm whether submissions are open and the evaluation script is live?

Thanks

## コメント（全文・投稿順）

### C01 — Ryan Holbrook · v3 · 2026-05-05T22:12

Apologies for the scoring problems. The issue should be resolved now. Please let us know if you continue to have trouble or if anything else comes up.

### C02 — Santiago Maniches · v0 · 2026-05-05T22:27

Thank you! Working on it :)

### C03 — (deleted) · v0 · 2026-05-07T17:45

(空 / 削除)

### C04 — Gideon Adom Boateng · v0 · 2026-05-11T08:49

Still facing scoring issues. My notebook successfully rans and generates the submission.csv but the scorer always fails this is my fifth time and the issue still persists. Kindly help out.

### C05 — parijit · v1 · 2026-05-07T11:26

Hi
I dont see any errors when submitting the file however i have problems during the scoring process. The scoring process is still running and it has been a bit over 4 hours, that the scoring has not been completed. 
The kaggle notebook was completed in 6 hours.

### C06 — Gideon Adom Boateng · v0 · 2026-05-07T12:46

Facing similar issue here

### C07 — Santiago Maniches · v1 · 2026-05-05T21:31

Same situation here. Can you please check? Thank you!

### C08 — inversion · v1 · 2026-05-05T20:22

Investigating . . .

### C09 — takaito · v1 · 2026-05-05T20:00

I also failed to submit it.

### C10 — Chris Deotte · v1 · 2026-05-05T19:56

I agree something seems wrong. I have tried multiple times to get my XGB starter to submit but i keep getting scoring errors. 

 Has anyone tried to just submit the sample submission? If that fails, there is certainly a problem.

 pd.read_csv("sample_submission.csv").to_csv("submission.csv",index=False)
 
 UPDATE: Fixed

### C11 — Chris Deotte · v3 · 2026-05-05T20:06

I tried submitting the sample submission, it failed here 

 Admins, can you fix the LB? Thanks @addisonhoward @inversion @sohiermse 

 UPDATE: Fixed

### C12 — Abdessamed Zetroni · v1 · 2026-05-05T20:08

Thanks for the validation Chris

### C13 — (deleted) · v0 · 2026-06-29T20:50

(空 / 削除)

### C14 — Pavlo Ivanin · v2 · 2026-05-05T21:52

Yes, I also failed to submit

### C15 — Sean · v0 · 2026-05-31T02:07

I am also facing the Submission Scoring Error as of May 30. The column names, row numbers and so on are exactly the same as the sample submission file though. Is there someone who hits the same problem?

### C16 — POR160893 · v0 · 2026-05-08T12:11

Hello again,

 I wanted to provide a more detailed update because I am STILL consistently getting “Submission Scoring Error” despite extensive debugging and validation.

 At this point I do not believe the issue is caused by my actual model predictions.

 I reviewed this entire thread carefully and noticed several important things:

 • Multiple users reported the exact same issue

• Chris Deotte confirmed even the untouched sample submission failed initially

• Kaggle staff acknowledged scorer problems existed

• Other users are still reporting scoring-related issues and stuck submissions

 Because of this, I performed a very extensive set of validation tests on my side.

 Here is everything I have verified:

 SUBMISSION STRUCTURE CHECKS
• Exactly 14,151 rows
• Exactly 2 columns
• Columns are:

 
 id 
 tvt
• Column order matches sample_submission.csv exactly
• ID order matches sample_submission.csv exactly
• No duplicate IDs
• No missing IDs
• No NaN values
• tvt column is numeric float64
• submission.csv successfully written to:
/kaggle/working/submission.csv 
 
 I also wrote validation scripts to compare my submission directly against sample_submission.csv including:
• shape checks
• dtype checks
• missing value checks
• duplicate checks
• ID set checks
• ID order checks
• numeric validity checks
• infinity/NaN checks

 Everything passes.

 Originally I suspected my actual model output (Phase 6 Delta Method) might be causing the issue because it produced only a few unique prediction values.

 However, after further debugging I discovered that EVEN COMPLETELY TRIVIAL submissions still fail.

 I tested all of the following:

 
 Original Phase 6 model submission 
 Simplified/cleaned Phase 6 submission 
 Submission with constant numeric values only 
 Submission generated directly from sample_submission.csv 
 Completely brand-new minimal notebook with only a few lines of code 
 
 Example of the minimal notebook I tested:

 import pandas as pd

 sample = pd.read_csv(
 "/kaggle/input/competitions/rogii-wellbore-geology-prediction/sample_submission.csv"
)

 sub = sample.copy()
sub["tvt"] = 11750.0

 sub.to_csv("/kaggle/working/submission.csv", index=False)

 print(sub.shape)
print(sub.isnull().sum())

 This STILL results in:
“Submission Scoring Error”

 I also confirmed:
• notebook execution completes
• submission.csv exists
• file is readable
• row count is correct
• IDs match perfectly
• no nulls exist

 At this stage, it seems unlikely that my actual model predictions are the root cause.

 Could Kaggle staff or the competition hosts please confirm:

 
 Is the scorer definitely fully operational right now? 
 Have any recent submissions successfully scored? 
 Are there any hidden validation rules beyond the documented CSV format? 
 Is there any known intermittent issue with the leaderboard/scoring backend? 
 
 I’ve now used 11+ submission attempts debugging this and wanted to provide as much technical detail as possible.

 Thanks very much for any clarification.

### C17 — Navneet · v0 · 2026-05-08T07:52

Thanks for the information on Submission Scoring Error @abdessamedzetroni

### C18 — Gideon Adom Boateng · v0 · 2026-05-07T12:45

Same issue here. Code was able to generate the submission.csv but I could not get a score because it failed. Kindly help out

### C19 — POR160893 · v0 · 2026-05-07T11:22

Hi everyone,

 I’m still experiencing persistent “Submission Scoring Error” issues in this competition after making 11 submissions up to this stage and wanted to provide a detailed summary of everything I have tested so far.

 At this point, I no longer think the issue is caused by my actual model predictions, because even extremely simplified submissions are failing.

 Here is everything I have checked:

 • Verified the exact expected submission format using sample_submission.csv
• Confirmed my submission has exactly 14,151 rows and 2 columns
• Confirmed columns are exactly:

 
 id 
 tvt 
 
 • Confirmed column order matches sample_submission.csv exactly
• Confirmed ID order matches sample_submission.csv exactly
• Confirmed all IDs are present with no duplicates
• Confirmed there are no missing values or NaNs
• Confirmed tvt is numeric float64
• Confirmed submission.csv is written to:
/kaggle/working/submission.csv

 I also built validation code to compare my submission against sample_submission.csv directly, including:

 
 shape checks 
 dtype checks 
 duplicate checks 
 missing value checks 
 ID set/order checks 
 numeric validity checks 
 
 Everything passes.

 I originally suspected my Phase 6 Delta Method model predictions might be the issue because the predictions only had a few unique values. However, after further testing, I discovered the same scoring error occurs even when I completely bypass the model.

 I tested all of the following:

 
 Original Phase 6 submission 
 Cleaned Phase 6 submission with simplified float formatting 
 Submission using constant values only 
 Submission created directly from sample_submission.csv 
 Brand new minimal notebook with only a few lines of code 
 
 For example, I tested this extremely minimal notebook:

 import pandas as pd

 sample = pd.read_csv(
"/kaggle/input/competitions/rogii-wellbore-geology-prediction/sample_submission.csv"
)

 sub = sample.copy()
sub["tvt"] = 11750.0

 sub.to_csv("/kaggle/working/submission.csv", index=False)

 This still produces:
“Submission Scoring Error”

 I also confirmed:

 
 the notebook completes successfully 
 submission.csv exists 
 the file is readable 
 row counts are correct 
 there are no nulls 
 
 Additionally, I noticed older discussion threads where multiple users reported the same issue, including failures when submitting the untouched sample_submission.csv itself.

 Because of this, I’m wondering if:

 
 the scorer may still have intermittent issues, 
 hidden validation rules may exist beyond the documented format, 
 or there is some backend evaluation problem still occurring. 
 
 Can Kaggle staff or competition hosts confirm:

 
 that the scorer is fully operational now, 
 whether additional hidden constraints exist for tvt values, 
 and whether anyone has successfully submitted a minimal constant-value submission recently? 
 
 Thanks — I wanted to provide as much debugging detail as possible before continuing to rewrite my pipeline.

### C20 — Ryan Holbrook · v0 · 2026-05-08T11:47

Hi @por160893 ,

 The scoring issue should be fully resolved now; it was only present for a few hours after launch. Have you tried your minimal submission that just submits the sample_submission.csv lately? I imagine it should work. Another option is to copy one of the community notebooks (like this one , say) and try submitting it.

### C21 — POR160893 · v0 · 2026-05-08T13:07

Hi @RyanHolbrook and organizers,

 I am still encountering a submission scoring error even after rebuilding the notebook from scratch and validating the submission file extensively.

 What I tested:

 
 I deleted all previous notebook cells and created a completely clean notebook. 
 I successfully submitted the sample submission earlier using the same notebook workflow. 
 I generated my actual predictions in RStudio locally and uploaded the CSV to Kaggle as a dataset. 
 In the Kaggle Python notebook, I simply load the uploaded CSV and write it directly to /kaggle/working/submission.csv. 
 
 Validation checks completed successfully:

 
 Shape matches sample exactly: (14151, 2) 
 Columns exactly match: id, tvt 
 No missing values 
 No duplicate IDs 
 ID order matches sample submission 
 id dtype = object 
 tvt dtype = float64 
 Output file exists successfully before submission 
 
 Notebook output confirms:

 
 submission.csv is written correctly 
 Kaggle notebook execution completes normally 
 No runtime errors occur 
 
 Example predictions:
text 000d7d20_1442 11749.007289 000d7d20_1443 11749.007289 000d7d20_1444 11749.007289 

 One thing I noticed:

 
 My Phase 6B model currently produces only 4 unique prediction values across all 14,151 rows. 
 However, the values are numeric and valid floats. 
 
 The confusing part is:

 
 the sample submission workflow succeeds, 
 but this actual prediction file still produces a scoring error. 
 
 Could the scorer be rejecting submissions with low prediction variance or certain value ranges?

 Any guidance would be greatly appreciated, because structurally the submission appears fully valid now.

### C22 — Ryan Holbrook · v1 · 2026-05-08T14:47

Hi @por160893 ,

 
 I generated my actual predictions in RStudio locally and uploaded the CSV to Kaggle as a dataset.

 
 In this competition, you need to submit a notebook that creates your submission file. The test set you see on the Data page isn't the actual test set; those are just some examples drawn from the training set. When your submitted notebook is scored, this example data is replaced with the actual hidden test set. Your submissions are failing because you're making predictions on the wrong test data; the prediction ids don't match and there aren't enough of them.

### C23 — Nikita Shevyrev · v0 · 2026-05-07T05:18

Hi everyone,

 I’m trying to understand the submission behavior for this code competition.

 Yesterday I had 5 failed submission attempts. Today I launched a new submission and noticed what looks like two separate processes:

 
 one process running my notebook computation; 
 another one already showing the competition submission as “Scoring…” 
 
 The confusing part is that the notebook is still running and has not produced submission.csv yet, but it already looks like one submission attempt has been used.

 Could someone clarify whether this is expected behavior? Does Kaggle start the scoring/submission process in parallel with the notebook rerun, and does this still count as only one submission attempt?

 @ryanholbrook Sorry to bother you directly, but I wanted to check whether I may have done something wrong on my side or if this is normal for code competitions.

 Thank you!

### C24 — Ryan Holbrook · v0 · 2026-05-08T11:50

There are two runs kicked off when you submit from the notebook editor. One of them is a run on the published data that you see on the Data page. The other is the rerun on the hidden test data; that's the run showing as "Scoring…". These two sessions run in parallel, but only the run on the hidden test set counts against your submission attempts.

 It's also possible to do these separately. You would just commit the notebook normally, and after it's finished, go to the notebook viewer and submit from there. That would kick off the rerun on the hidden test set only.

### C25 — Chattso-GPT (Yasuhito Yanagisawa) · v0 · 2026-05-07T01:16

I couldn’t even submit because of an error lol

### C26 — Chattso-GPT (Yasuhito Yanagisawa) · v0 · 2026-05-07T16:56

I’ve been stuck with this error all day and can’t get anything done… even in other competitions.

### C27 — Ryan Holbrook · v0 · 2026-05-07T17:10

Where are you seeing this error and what were you doing at the time?

### C28 — Chattso-GPT (Yasuhito Yanagisawa) · v0 · 2026-05-07T17:52

I always get this error whenever I try to create or operate a notebook. It’s been happening constantly since yesterday.

### C29 — Ryan Holbrook · v0 · 2026-05-08T17:04

I'm almost wondering if this is an authentication issue or something to do with a stale cache. Maybe try logging out and logging in again, or try logging in under an incognito session and see if that helps.

### C30 — Chattso-GPT (Yasuhito Yanagisawa) · v0 · 2026-05-09T17:07

Re-logging in didn’t help, but using an incognito session fixed it. Thank you very much!

### C31 — Bryce Chambers · v0 · 2026-05-07T00:45

Can we upload just a .csv file? Or is command line only required?
