# [705417] Notebook Threw Exception on submission despite successful local run

- **OP**: Alexander Osorio | votes 2 | comments 4 | 2026-06-10T00:37
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/705417

## OP 本文

My notebook runs successfully (729s, generates submission.csv with 14151 rows) but every submission attempt shows "Notebook Threw Exception". The notebook logs show green checkmarks and correct output. This has happened across 5+ versions. Is there a known issue with submissions for this competition?

## コメント（全文・投稿順）

### C01 — OpPrime · v1 · 2026-06-10T07:45

I would run it cell by cell, also make sure you have not muted warnings so you can see what pops up.

 Then also look at if you are using P100s, and if you are getting a torch sm_60 accelerator error (read and run this to understand the issue if that is your problem).

### C02 — PC Jimmmy · v0 · 2026-06-10T16:04

If you cannot figure it out - best advice- make the notebook public and put a link in this discussion. It's very hard to troubleshoot code you cannot see :)

 Had there been a link it's likely someone as good a Chris could have taken a look and spotted the issue.

### C03 — PC Jimmmy · v0 · 2026-06-10T01:08

More likely issue is that your getting a memory error or shape error when the real test data is used. The 3 fake test wells supplied might not be enough to stress your code. Once the full (200 maybe) set of test wells evaluated there's lots of errors that will show up as exceptions.

### C04 — Chris Deotte · v1 · 2026-06-10T14:56

I agree. Probably a memory error. You can find it my using your inference notebook to infer 200 train wells. That will simulate what your inference notebook does during submit.
