# [702308] Issues with submission format

- **OP**: jpinzon | votes 2 | comments 3 | 2026-05-22T11:57
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/702308

## OP 本文

I am stuck at the submission format. I am not sure why. My file and data looks just like others in the competition and follows the format required in the instructions. Where can I get help for more details on the issue? I also see the file size and number of rows being the same as others.

## コメント（全文・投稿順）

### C01 — jpinzon · v1 · 2026-05-22T11:59

Here is the results from my submission creator : Compiling submission frame in Kaggle format…
✓ Submission shape: (14151, 2)
✓ Sample IDs: ['000d7d20_1442', '000d7d20_1443', '000d7d20_1444']

 ✓ Success! Submission saved to 'submission.csv' in correct Kaggle format

 
 Total predictions: 14151 
 
 First 5 rows of submission:
shape: (5, 2)
┌───────────────┬──────────────┐
│ id ┆ tvt │
│ --- ┆ --- │
│ str ┆ f32 │
╞═══════════════╪══════════════╡
│ 000d7d20_1442 ┆ 12051.21875 │
│ 000d7d20_1443 ┆ 12051.330078 │
│ 000d7d20_1444 ┆ 12051.441406 │
│ 000d7d20_1445 ┆ 12039.623047 │
│ 000d7d20_1446 ┆ 12040.129883

### C02 — jpinzon · v0 · 2026-05-22T12:02

and this is how it looks in the gui: submission.csv(338.43 kB) 
 

 I am using polars instead of pandas to generate the csv

### C03 — Luis Diambra · v-1 · 2026-05-22T15:30

I have the same problem; I got "Submission Scoring Error" with the correct file format in all attempts in the last three days. Very frustrated with the Kaggle competition
