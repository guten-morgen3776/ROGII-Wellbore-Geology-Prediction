# [697507] Test well 000d7d20 also exists in train/  (intentional?)

- **OP**: Maher el Ouahabi | votes 3 | comments 5 | 2026-05-06T12:49
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/697507

## OP 本文

Hi @igorkuvaev @sergeyalyaev,

While exploring the data I noticed that the well_id 000d7d20 appears
both in train/ and in test/. The horizontal trajectory (MD, X, Y, Z)
matches row-for-row across the two folders for all 5,278 rows; the GR
log differs in ~43% of rows (likely intentional noise).

Two questions:



Is the visible test/000d7d20 a duplicate of train/000d7d20 by design
(e.g., a sanity sample for kernel debugging), or is it an accidental
carry-over that will be re-mounted as a new well at hidden-test
scoring time?

The other two visible test wells (00bbac68, 00e12e8b) do not appear
in train/. Is the hidden test set composed of mostly new wells, or
is some overlap with train expected (consistent with synchronous
reruns + held-out split)?


Asking because this directly affects whether the right strategy is to
condition predictions on train/&lt;well_id&gt; existence, or to ignore that
path entirely. Want to make sure we're modeling the right problem.

Thanks!

## コメント（全文・投稿順）

### C01 — Ryan Holbrook · v5 · 2026-05-06T14:00

Hi @maherelouahabi ,

 The wells you see in test/ are are just example data to help you author your submissions. When you submit your notebook, the example test data will be replaced with the actual test data, which does not contain wells in the training set.

### C02 — MasonLeSaint · v0 · 2026-06-12T02:56

Hi @ryanholbrook !
Could you share how many well in the actual test dataset will run? If I know that information I can optimize my scoring code because now I see that scoring time is more than 2 hours but it still doesnt finish. I want to investigate where is problem.
Thank you.

### C03 — MasonLeSaint · v0 · 2026-06-12T03:00

I created some function in .py file, upload it and use it to run notebook. So it is acceptable when I run the submission?

### C04 — Houngnibo Jaouen · v0 · 2026-06-18T14:32

Environ 200 puits

### C05 — lingyu07 · v0 · 2026-05-06T12:51

3 wells :

 000d7d20: 3836 hidden rows

 00bbac68: 6014 hidden rows

 00e12e8b: 4301 hidden rows
