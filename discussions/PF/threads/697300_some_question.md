# [697300] Some question

- **OP**: YePing Lin | votes 6 | comments 3 | 2026-05-05T18:18
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/697300

## OP 本文

Hello everyone, may I ask how to perform data augmentation in this kind of competition? Or rather, is data augmentation reasonable (because I'm not sure if it will work)? This is my first time participating in this kind of competition, so I don't know much about it. Thank you to all the experts for your guidance.

## コメント（全文・投稿順）

### C01 — hengck23 · v2 · 2026-05-06T12:01

interpolate nearby wells? you have to imagine you are subsampling from a big 3d geological structure. augmentation here means creating more samples (possibly virtual ones) from this big structure

### C02 — Abdessamed Zetroni · v1 · 2026-05-05T19:25

Data augmentation has limited use here because of the nature of the problem.

 What could work: adding small noise to GR logs, or randomly shortening the known zone during training to simulate different eval lengths.

 What probably won't help: flipping/rotating trajectories (wellbores have a physical direction) or standard image augmentation (this is sequential tabular data, not images).

 The bigger insight for this competition is that TVT barely changes in horizontal wells since the drill is moving laterally through the same formation. Feature engineering around the trajectory and typewell reference will likely matter more than augmentation.

 Good luck!

### C03 — hengck23 · v4 · 2026-05-06T12:06

warp the GR data for both reference and input … like linear elastic transform.

 make aligned pairs reference and input to decide what kinds of noise, deformation to add
