# [714514] What wrong with TVT

- **OP**: Sangram Patil | votes 15 | comments 10 | 2026-06-26T12:56
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/714514

## OP 本文

How are the top players consistently achieving 6.5+ TVT scores? I still can't even reach 8.0. Whenever I achieve a decent validation score, the leaderboard shows a clear domain shift. Sometimes my model also overfits. I'm struggling to figure out what's actually wrong with the TVT target.

So far, I've tried these approaches:

lgb: [Lb: 13.]

https://www.kaggle.com/code/sangrampatil5150/lb-13-741-lightgbm-only-24-features

phy model: [Lb: 8.7]

https://www.kaggle.com/code/sangrampatil5150/lb8-781-rogii-sel15-spread3

2DUnet [Lb: 15.]

https://www.kaggle.com/code/sangrampatil5150/lb-15-481-cnn-sdf-train

1dunet [Lb: 9.130] 1DUnet 

https://www.kaggle.com/code/sangrampatil5150/lb-9-130-1dunet

Imptur Formation Phy [LB: 27.0]

https://www.kaggle.com/code/sangrampatil5150/fork-of-notebookd466c9dfe5

Despite trying these different approaches, I'm still struggling to understand what I'm missing.

Could any of the top players share some insights into what made the biggest difference for them? I'm clearly missing something, and I'd really appreciate any guidance.

## コメント（全文・投稿順）

### C01 — Georgy Mamarin · v2 · 2026-06-29T06:29

Building on Tucker's CV-vs-LB point with one thing that helped me here. I spent a while convinced there was a magic feature I was missing too. What got me unstuck was splitting the error into a recoverable part and an irreducible one.

 Recoverable: a per-well offset plus a slope read off the GR-to-typewell match. That's most of the gap from the ~16 ft flat baseline down toward the ~7 cluster, and it's where a tuned per-well model earns its keep. Irreducible: a heavy tail where ~10% of wells carry ~40% of the squared error, because the GR lines up with the typewell at two stratigraphic positions about one bundle apart, so the datum is a near coin-flip (souldrive's thread has the geology). On those wells, hedging between the two candidates beats committing to either.

 The upside is that the split tells you where your headroom actually is. The tail isn't a feature you're missing, it's geology, so it's fine to leave it hedged and spend your energy on the offset and slope, which is the part that moves.

 One check that helped me separate the two cases: before trusting a "gain," rerun the stochastic part of your pipeline a few times and see whether the delta clears the run-to-run band or just sits inside it (pilkwang put a clean number on that reseed spread in the comments). It's a few lines you can drop into your own pipeline. I also left a small version in a notebook that takes per-well OOF and prints your own oracle ceiling plus a wall test with a shuffled control, if a reference is useful, but the check itself is yours to reimplement. It won't solve a well, but it tells you which kind of error you're staring at.

### C02 — Ryo Takaki · v11 · 2026-06-27T11:34

I’m sure my own LB score may also be overfit to the public LB to some extent, but I still wanted to share my thoughts in case they are helpful to the community.

 I’m also trying to earn my first gold medal, so I don’t want to go into solution-specific details while the competition is still running. But I can at least share some general thoughts on the process.

 When I first joined this competition, I also had many experiments where the CV looked promising but did not transfer to the LB at all. That was pretty frustrating. Over time, after running a large number of experiments every day, I gradually built up a better intuition, and the score started to improve little by little.

 To be honest, even now I still don’t feel like I know the “correct” way to approach this competition. I’m still experimenting and making mistakes. But in the end, I think there is no shortcut: we have to think for ourselves, not blindly trust the analysis from AI agents, carefully interpret the experimental results, come up with the next hypothesis, and keep running that cycle.

 One thing that helped me a lot was using the visualizer shared by Tom. Looking at the actual well data and prediction results with my own eyes was very useful for understanding failure cases and getting ideas for the next experiments. I would strongly recommend using it if you are not already doing so.

 I can’t share concrete solution ideas, but I just wanted to say that many of us are also struggling through trial and error. Let’s keep pushing for the remaining month or so.

### C03 — Sangram Patil · v0 · 2026-06-27T15:58

Thanks @ryotakaki appreciated

### C04 — Tucker Arrants · v11 · 2026-06-26T18:07

When you say your model overfits, how do you mean? If you mean it does not generalize well, that can be solved with augmentation and other regularization (weight decay, stochastic dropout, etc). Overfitting is actually a good starting point for training neural networks. 

 Also, if you have a CV->LB gap above ~3 feet, there is likely something wrong. If LB is 3 feet better than CV, you are probably overfitting the public LB like most of the shared GBDT notebooks. If LB is 3 feet worse than CV, you probably have leakage or an inference bug. (Public notebooks have both CV leakage and overfit the public LB so do not calibrate your expectations on them.) 

 In my experience, CV-LB gap shrinks as your CV gets lower, but the public LB is genuinely noisy due to how small the 
sample size is, so it is never going to be as stable as you'd like - you are locally validating on 773 wells and being scored on 25% of ~200 wells on public LB.

### C05 — Sangram Patil · v1 · 2026-06-27T15:57

Thanks @tuckerarrants

### C06 — Andrey Chankin · v0 · 2026-06-28T18:24

how do you know the quantity of test wells?

### C07 — lightsource<3 · v2 · 2026-06-28T18:30

https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/data 

 
 test/ Contains the evaluation data for about 200 wells.

### C08 — lucian kucera · v0 · 2026-06-27T15:46

Idk i just looked at ur 1dunet [Lb: 9.130] 1DUnet and it looks very, good it imo has good potential.

 I will try improve this architecture. 

 So far what i see u only have: 397941, which might be to little but idk.

 Imo i can take this architecture to below 7.

 I think 1d convolution will be the key in this competition. Also some form of unet.

### C09 — Sangram Patil · v0 · 2026-06-27T15:56

This approach has its limits, and I think I've already reached them. You can try adding more features, but unless you create features that capture everything or derive a formula that can accurately predict the formation column, it won't be very useful anymore. I don't think this approach can be pushed much further.

### C10 — lucian kucera · v0 · 2026-06-27T15:57

idk i will try to create some unet + conv1d aproach lets see how it goes, so far imo the most promissing.
