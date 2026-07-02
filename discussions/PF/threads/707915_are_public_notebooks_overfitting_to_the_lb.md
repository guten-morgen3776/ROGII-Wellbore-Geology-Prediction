# [707915] Are Public Notebooks Overfitting to the LB?

- **OP**: k256.dev | votes 3 | comments 6 | 2026-06-12T15:17
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/707915

## OP 本文

Regarding the public notebooks that achieve high scores, do you think they are overfitting to the LB? Personally, I think they are.

In the previous competition I participated in, many notebooks appeared that were only slightly modified versions of the best public notebook, changing things like the random seed or the ensemble weights. As a result, many users ended up experiencing a shake-down.

It looks to me like something similar may be happening in this competition as well.

Strangely, I have not seen any discussion about this yet, so I thought I would raise the question.

I would be happy to hear your thoughts.

thx.

## コメント（全文・投稿順）

### C01 — Georgy Mamarin · v0 · 2026-06-27T08:39

Late to this, but there's a number on it now. pilkwang put one on the seed band: six byte-identical notebooks of his scored 7.201–7.286 on the public board purely from particle-filter reseeding, nothing changed in the code (a wider near-identical set stretches to 7.168). So a ~0.03 gain over a parent could sit inside that band — worth checking whether it's a real method change or just a better seed before trusting it. The useful corollary for your silver/bronze point: you can self-check. Run your model under a few seeds and on a field-grouped hold-out; if the gain doesn't clear the seed band, it probably won't survive the private split. I have a small seed/hold-out check set up for exactly that if it's useful to anyone. This isn't about calling out anyone's score. It just lets you tell a real gain from seed luck before the reveal.

### C02 — hengck23 · v4 · 2026-06-13T04:22

note that some public notebooks may give different results if you submit multiple times due to "random seeding". This is already a warning sign that public/private score may be different

### C03 — ImperfectKitto · v1 · 2026-06-13T14:26

That's true. One should fix seeds for experiments so noise doesn't get mistaken for genuine improvement

### C04 — ImperfectKitto · v2 · 2026-06-12T16:46

For me, every LB improvement was prefaced by CV improvement. And I didn't rely on public notebooks much (or those public solutions blending ideas).

 I would expect that's the case for other LB leaders, so I don't think there's much overfitting

### C05 — k256.dev · v2 · 2026-06-12T17:35

I can imagine that your score is not overfitted. I also agree that prioritizing CV is the most important thing.

 I think the higher-ranking participants, especially those around the gold medal range, are less likely to be overfitting. That was also the case in the previous competition.

 However, I suspect that many participants around the silver/bronze medal range, whose scores are close to those of the public notebooks, are likely overfitting.

### C06 — (deleted) · v-3 · 2026-06-23T14:33

(空 / 削除)
