# [707615] How to submit notebook for csv file

- **OP**: MasonLeSaint | votes 3 | comments 1 | 2026-06-11T03:23
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/707615

## OP 本文

Hi everyone,
I want to ask about how to submit notebook or submission.csv file. I can not select the notebook and choose submit as a image below

## コメント（全文・投稿順）

### C01 — yuji y · v0 · 2026-06-12T07:40

This is a code competition , so you can't upload a CSV directly ? the submission is a notebook. The flow:

 
 Your notebook must be attached to this competition (create it from the competition's Code tab, or add the competition under "Input"). 
 It must write the predictions to /kaggle/working/submission.csv (exact name). 
 Save Version (Save & Run All) and wait until the version finishes successfully ? you submit a completed version , not the editor state. 
 Then either: notebook page Output tab "Submit to Competition", or Submissions page "Submit Prediction" pick the notebook version. 
 
 If the notebook can't be selected / the button is greyed out, it's almost always one of:

 
 the version run failed or is still running (check the version log), 
 no submission.csv in the Output of that version, 
 Internet is ON in notebook settings (must be OFF for this comp), 
 the notebook isn't attached to this competition, 
 you haven't accepted the competition rules. 
 
 Also note the example test/ folder is replaced with the real hidden test set when your notebook is re-run for scoring, so make sure your code discovers wells dynamically (e.g. from sample_submission.csv ) instead of hard-coding the 3 example well ids.
