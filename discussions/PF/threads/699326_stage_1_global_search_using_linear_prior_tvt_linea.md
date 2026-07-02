# [699326] stage.1 : global search using linear prior tvt = linear(md,z)

- **OP**: hengck23 | votes 23 | comments 5 | 2026-05-13T15:49
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/699326

## OP 本文

Next post: stage.2 iterative local search for refinement

## コメント（全文・投稿順）

### C01 — hengck23 · v5 · 2026-05-14T03:21

this is why prior (constraints) is important.

 lower GR fitting doesn't mean lower T
** it is an inverse problem ! **

 You should learn the 2-parameter prior space using TVT RMSE, not GR RMSE.

 VT.

### C02 — hengck23 · v1 · 2026-05-13T17:03

initalise with fitted line of md,z after PS and also using tvt_input. need to think of a way to make it "smooth"

### C03 — hengck23 · v1 · 2026-05-13T17:12

top to bottom: typewell TVT-GR after PS, typewell TVT-GS, horizontal MD-smoothedGS showing forward and reverse, horizontal MD-smoothedGS showing TVT as color, horizontal TVT-smoothedGS

### C04 — hengck23 · v3 · 2026-05-13T17:21

gemini suggested this but i haven't tried:

### C05 — Franklin Gois · v0 · 2026-06-03T01:37

@hengck23 Thank you!
