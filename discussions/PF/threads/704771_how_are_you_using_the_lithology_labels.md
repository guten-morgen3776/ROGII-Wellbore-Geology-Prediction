# [704771] How are you using the lithology labels?

- **OP**: yiyu0716 | votes 5 | comments 1 | 2026-06-06T03:06
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/704771

## OP 本文

Hi everyone,

I have been trying to make use of the lithology / Geology labels, but so far I have not found a reliable way to turn them into a clear validation improvement.

They seem useful for understanding the typewell structure and the geological context, but in my experiments they have not yet worked well as direct features or matching signals.

Has anyone found a good way to use these labels? For example, are you using them for segmentation, filtering, alignment, post-processing, or only for visualization / interpretation?

Any suggestions would be appreciated.😀

## コメント（全文・投稿順）

### C01 — Tucker Arrants · v2 · 2026-06-06T05:53

The obvious thing to try is using them as an auxiliary training task, but so far it has provided zero benefit in my pipeline.
