# [697506] Starter guidance needed for this competition

- **OP**: CS2C_URIARTE CLYDI JEAN | votes 3 | comments 2 | 2026-05-06T12:44
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/697506

## OP 本文

Hi, I’m new to this competition and still learning machine learning.

I would like to ask:



Which features are most important in the dataset?

Is there a baseline model we can follow?

Any recommended starting approach for beginners?


Thank you!

## コメント（全文・投稿順）

### C01 — Aly Ayman · v-2 · 2026-06-08T20:08

Hi, and welcome to the competition! These are great questions to start with. Here's how I'd approach each:

 1. Which features are most important? 
 The strongest signal tends to come from the geological context rather than any single raw column. A few that are worth engineering early:

 
 Formation-relative features — the distance from the wellbore's vertical depth (Z) to each formation top (ANCC, ASTNU, … BUDA). These tell the model where the bit sits within the rock column, which is closely tied to the target. 
 The relationship between TVT and Z — TVT correlates strongly with physical depth, but not perfectly. The gap between them (you can think of it as TVT + Z) is where the real difficulty lives, and modeling that gap is often more productive than predicting TVT directly. 
 Gamma Ray (GR) rolling statistics — rolling mean/std over several window sizes capture the rock signature at different scales. GR also has some missing values, so any GR feature should handle gaps gracefully. 
 Typewell correlation — the typewell GR (indexed by TVT) is essentially a reference signature for the geology. Aligning the horizontal GR against it is one of the highest-value directions, though it's a bit more advanced. 
 
 you can also look at this great repo:
 https://github.com/mycarta/rogii-geosteering-toolkit 

 2. Is there a baseline model to follow? 
 A solid, beginner-friendly baseline:
it is recommend you start with LightGBM though we got better results from GRU in the start.
So, you can explore and try freely any suitable model and learn.

 3. Recommended starting approach for beginners? 
 
 Understand the target first. Spend time on EDA — plot a few wells, look at how TVT behaves along the wellbore and how it relates to depth and the formation tops. The competition's PNG visualizations are very helpful for this. 
 Get a full pipeline working before optimizing. A simple model that produces a valid submission.csv is worth more early on than a complex model that doesn't run. 
 Use a careful validation scheme. Avoid random row splits — rows within the same well are highly correlated, so split by well (e.g. GroupKFold grouped on the well) to get an honest estimate of your score.
Iterate. Add one feature group at a time and check whether your cross-validation score improves. 
 
 Hope this helps you get started — good luck, and enjoy the competition!

### C02 — Andrew Lukyanenko · v2 · 2026-05-06T13:57

https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/code check public notebooks.
