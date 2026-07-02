# [712037] Stop reforking — where the error actually lives

- **OP**: Georgy Mamarin | votes 15 | comments 23 | 2026-06-22T10:03
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/712037

## OP 本文

Update (v2). Two corrections after a deeper follow-up. First, GR isn't legally unusable — a particle filter does turn it into real signal (~16→10 ft), it just can't pin the fine per-well slope; the honest within-field floor is ~10 ft, and the field-OOF result below stands as the conservative case. Second, I floated that the public board might be leaky (the example test wells are train copies) — that was wrong: the data page says those examples are replaced by the ~200 hidden test wells at scoring (thanks Ioannis M for the catch). No leak; the honest CV is the point.

Most public notebooks here fork one strong pipeline and cluster around ~7.2. Instead of adding another fork, I measured how much of the remaining error is even recoverable from the data we are given — all on held-out wells.



The per-row target reduces to one number per well, a drift slope (the surface is ~99% linear).

That slope is not learnable from the legal features I tried on unseen fields (field-grouped OOF R² below zero, shuffle-controlled).

Why: GR carries real coarse signal (a particle filter gets ~16 ft down to ~10), but it can't pin the fine per-well slope through a legal calibration — a measured degeneracy, not a property to chase.

Plus two traps that look like progress: the CV→LB mirage and seed/refork variance.


It comes with a fork-and-go harness (oracle_ceiling + wall_test): drop in your own OOF to read your ceiling and run the wall test on your features.

Notebook: Stop reforking — where the ROGII error actually lives

If you have found a field-grouped, leak-free signal that predicts the per-well drift, I would genuinely like to see it. I will run the harness on it.

## コメント（全文・投稿順）

### C01 — wharekawa · v-2 · 2026-06-30T10:50

Thanks for the v2 -- the leak retraction caught us too. We'd independently concluded the public board was scored on the three visible example wells, and your correction -- example set != scoring set, ~200 hidden wells, the private rescoring -- straightened us out. Appreciated.

 For what it's worth, our investigation converged on the same corrected picture from a different angle: a from-scratch harness reproduction (we reproduce your 9.07 / 6.59 / 3.00 and the 15.9 null exactly), and the same read that the ~9-10 band is method quality rather than a wall -- the heads at ~5.6 settle it. Convergent confirmation, not just agreement.

 The one thing we'd add, though it may already be implicit in your section 6: a mechanistic read on why cross-well ANCC reconstruction fails leave-field-out. The error we measured (20-160 ft) tracks dip-rate x inter-well spacing -- ~0.035 ft/ft x ~1-5 kft ~35-175 ft -- so it reads as a survey-density limit, not a method one. Your identity in section 3 (TVT = ANCC - Z + b_well) is what makes that clean: with b_well anchor-pinned, the residual is the differential dip the neighbours can't resolve. Thanks again.

### C02 — Georgy Mamarin · v-1 · 2026-06-25T20:09

Update: a couple of things moved since the rewrite, both in the notebook (§5, v7).

 I tested the bimodal-tail hedge pilkwang proposed in the comments: on a worst-decile well, read the mode weight from the two GR-misfit minima and predict the posterior mean instead of committing. It helps where it should. On the ambiguous tail it cuts the datum error from ~5.8 ft (committing) to ~5.1, beating the fixed midpoint.

 The bigger thing: the part I'd called the legal wall turned out not to be one. The datum scan (centred on the true shape, so it isolates the datum) only localizes 8% of the time under a flat-surface calibration, but fit the gain/offset on the known heel instead and it recovers ~80%, essentially the oracle's 82%. The 8% was the calibration, not the data, and Tabish's GR-rotation denoise nudges it to 84%. So the datum is legally pinnable; what's left hard is the per-well shape, not the datum.

 The within-field hold-out is still the open piece, the second and less-pessimistic floor bracket I want. If anyone has one shaped like the real test, I'll run the harness on it.

### C03 — Tucker Arrants · v10 · 2026-06-22T13:53

Public notebooks CV are quite high and they are just overfitting the leaderboard with seed noise. You can get a CV ~5ft with a single model and maybe even under 4ft. No idea what you can do with ensembling, haven't tried yet.

### C04 — Rishikesh Jani · v4 · 2026-06-22T14:33

Sounds just like what happened in the BirdCLEF+ competition towards the end.

### C05 — Georgy Mamarin · v-2 · 2026-06-22T17:38

Good analogy — BirdCLEF+ had the same end-game, where the blends just reshuffle on a noisy private split. That's the seed-variance half of trap #2.

### C06 — Shrey Gandhi · v0 · 2026-06-23T10:03

Hey @rishikeshjani & @georgymamarin , What happened in BirdCLEF+, how can we prevent it? 😁

### C07 — Georgy Mamarin · v-2 · 2026-06-23T12:18

Good question. The short of BirdCLEF+ near the end: the private split was small and noisy, so late blends mostly reshuffled rank by seed luck — public position stopped predicting private, and a lot of high-public teams slid on the final reveal.

 To not repeat it here: trust a hold-out that matches the real test over the public board (a spatial / field-grouped split), check that a gain clears the seed band before you chase it, and don't refork on a fractional public delta. §5 of the notebook lays out both traps (CV→LB mirage + seed/refork variance) with the numbers.

### C08 — Georgy Mamarin · v-1 · 2026-06-22T17:07

Thanks. The seed-noise point is the second trap in the notebook, so good to see it from the top of the board.

 The ~5ft single model is what interests me, because it sits below the per-well line oracle I show (~6.6 ft pooled on train), so it reaches the wiggle, not just the offset and slope. Two questions, since they're the crux:

 
 Is ~5ft pooled row-RMSE or a per-well average? They differ by ~30% here. 
 Does it use anything beyond the well and its typewell — offset wells, spatial structure, external tops? 
 
 I ask because my wall held out whole fields. If the hidden-test wells sit inside the train fields, within-field spatial interpolation is a legal signal my split throws away by design — a hole in my framing rather than a property of the data. If a single model reaches ~5ft legally, I'd like to run the harness on its OOF. That result is more interesting than the wall.

### C09 — Tucker Arrants · v5 · 2026-06-22T17:31

1) ~5ft on pooled per-row RMSE. 

 2) Only uses per well data (no cross well / spatial structure / external tops).

### C10 — (deleted) · v0 · 2026-06-23T02:02

(空 / 削除)

### C11 — Georgy Mamarin · v-1 · 2026-06-23T02:07

Thanks — that's the concrete answer I was hoping for, so I went and tried to reproduce it honestly.

 I set up a per-well holdout (train on some wells, predict the hidden tail of others) and threw my best per-well models at it: a multi-scale GR particle filter, plus a CNN and a GBM with typewell-match features. The particle filter tops out around 10 ft pooled on held-out wells; the learned models did worse, and their residuals correlate ~0.6 with the PF, so blending barely helps. I couldn't get near 5 honestly.

 Two readings and I can't tell which. Either your model does something mine doesn't, or the public test — which looks to me like copies of the train wells — is generous to everyone's LB. I can't rule out the second, so I weight my held-out CV, and that's where the ~10 comes from.

 If your ~5 is a well-grouped held-out CV rather than the LB, it beats the wall and I'd genuinely like to know what a single model does that a particle filter doesn't. If it's the LB, the wall holds and the test is just kind to all of us. Either way I'd rather know than guess.

### C12 — Shrey Gandhi · v-2 · 2026-06-23T10:01

Very interesting converstation.

### C13 — Georgy Mamarin · v-1 · 2026-06-23T12:16

Walking back what I first wrote here. I thought the public board scored on three train-copy wells. It doesn't: the data page is clear those are example wells, replaced by the ~200 hidden test wells at scoring (Ioannis M caught it). So there's no easy 3-well board behind your ~5. On an honest within-field hold-out my best per-well tops out ~10 and I couldn't reach ~5, so I'd read your ~5 as a genuinely better model than mine, not a board artifact. Still keen to see what it does that a particle filter can't, if you ever share the OOF.

### C14 — Ioannis M · v1 · 2026-06-23T12:38

First of all, thanks for your report and the insights you are sharing.
Haven't gone through details but I think there is a misunderstanding: 

 
 
 The public test is three train wells 
 
 …

 So the public scoring set is these three train wells; 

 
 the public test set is not 3 wells, it is 26% of approx 200 test wells (as mentioned in the Overview page)

### C15 — tennogh · v0 · 2026-06-23T12:54

It's just what Claude diagnoses if you let it run freely (same with the 7ft wall). @tuckerarrants already clarified that he was talking about 5ft CV.

### C16 — Georgy Mamarin · v-1 · 2026-06-23T15:17

You're right, thank you — I conflated the example test/ folder (those few train-derived wells) with the actual scoring set. The data page is explicit that the examples get replaced by the ~200 hidden test wells at rerun, so "the public board is three train wells" is just wrong, and I'm retracting it. What survives is the train-only side — the honest within-field CV (~10 ft for my methods) and the per-well drift not coming out of the legal features I tried; the leak explanation for the CV-vs-board gap doesn't hold. Appreciate the catch.

### C17 — Georgy Mamarin · v-1 · 2026-06-23T15:21

Fair hit 😄 — though if you're going to pin it on a model running free, at least guess GPT. The real story is more mundane: I got attached to a nice-looking find and didn't re-read the data description carefully — the example test/ folder is train-derived, and I ran with "the board is leaky" instead of noticing it gets swapped for the real hidden test at scoring. A good reminder to re-read the rules now and then, not just skim them on day one. The train-only parts (oracle ladder, the ~10 honest CV) hold up; the leak framing doesn't, and Tucker's ~5 is his CV, which I'll take at face value. Fixing it now.

### C18 — (deleted) · v0 · 2026-06-24T13:00

(空 / 削除)

### C19 — Cody_Null · v3 · 2026-06-23T15:30

Yeah, seems kaggle is ignoring the problem - at least publicly. https://www.kaggle.com/competitions/birdclef-2026/discussion/704413 I have brought this up many times at this point. No comments from admins despite fair traction.

### C20 — Georgy Mamarin · v-1 · 2026-06-23T17:29

You've been carrying this one longer than most. The BirdCLEF and Santa examples in your thread make it hard to argue with. Fork-farming and the seed-noise reshuffle are the same coin: when a few-thousandths public delta gets forked a thousand times, the board stops ranking method and starts ranking luck. That's the trap I tried to make measurable here — §5 shows a "better" fork usually sits inside the seed band, so the rank movement is mostly noise. It won't fix the farming, but a hold-out that tells you your gain isn't real is one less reason to fork blindly. The platform side is the harder problem, and the silence on it is the frustrating part — you're right to keep raising it.

### C21 — lucian kucera · v0 · 2026-06-22T12:37

The simple reason why public plateus at 7.2 is that most of the solutions are not good, they just randomly blend others notebooks without trrying anything new.

### C22 — Georgy Mamarin · v-1 · 2026-06-22T17:30

Agreed that a lot of the cluster is blends of blends — that's the seed/refork trap in §5, and §6 says re-forking just keeps you there. One nuance: the notebook isn't claiming 7.2 is a fundamental wall. It's a measured negative result on one specific test — can a gradient-boosted model predict the per-well drift slope on held-out fields? No. Tucker's ~5ft is the "something new" you mention; whether that's a legal signal I under-modeled or info from outside the released data is the open question.

### C23 — lucian kucera · v0 · 2026-06-22T18:55

I think i have an idea how to get 5ms i will try that this week, might get even better. But not promossing anything.
