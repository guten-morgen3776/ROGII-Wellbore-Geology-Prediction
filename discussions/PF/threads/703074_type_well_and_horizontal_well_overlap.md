# [703074] Type-well and horizontal well Overlap.

- **OP**: Shrey Gandhi | votes 4 | comments 5 | 2026-05-28T13:19
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/703074

## OP 本文

Looking at other discussions and the YT videos, geo-steering seems to be a GR overlap problem from the typewell to the horizontal well. 

But on looking at the overlaps of the wells, some wells have terrible overlaps. What do the domain experts use here to decide the TVT values?

Specially the segment between 15500 and 16000.
Example:
well pair_id = '000d7d20'

## コメント（全文・投稿順）

### C01 — Chris Deotte · v4 · 2026-05-28T14:53

Well 000d7d20 has great correlation between GR horizontal and vertical well:

### C02 — Shrey Gandhi · v1 · 2026-05-28T15:14

I see your plot is between TVT and GR. 
Also, is vertical well same as typewell or ar these the values before PS.
Great analysis btw, could be used somewhere.

### C03 — Chris Deotte · v1 · 2026-05-28T15:20

What i call "vertical well" is typewell.csv . And what i call "horizontal well" is the TVT before and after PS.

 I make this plot with df.groupby('TVT').GR.mean() applied to the two dataframes, horizontal_well.csv and typewell.csv

### C04 — Shrey Gandhi · v0 · 2026-06-24T09:00

Any geologist, that would like to comment here?

### C05 — really? · v0 · 2026-06-12T13:36

excellent!
