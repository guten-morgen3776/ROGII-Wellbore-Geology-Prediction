# [711308] Cluster wells by dz offset

- **OP**: Connor Tynan | votes 3 | comments 2 | 2026-06-21T09:58
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/711308

## OP 本文

See: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/699853#3462934

There is an observed relationship between dz / dMD and dTVT / dMD.

For wells with little or no dip behaviour, these quantities are almost perfectly anti-correlated, i.e. corr(dz, dTVT) ≈ -1.

However, this relationship begins to diverge as dip behaviour becomes more significant. A practical mitigation is to fit a least-squares mapping, such that dTVT ≈ a * dz + b, where a and b are estimated by least squares.



If we perform this routine for all wells we can examine the distributions of a and b:



So, we have a multi-modal distribution for B. Interestingly, if we visualise all train wells on the X-Y plane and colour by which peak they're closest to, we observe a pattern:



It is also possible to cluster these wells using X-Y-Z and corresponding B-peak:



I tried clustering test wells by X-Y-Z as well as last-300 TVT, etc., and fitting dz to dTVT using a and b parameters from local wells / cluster. Baseline result was LB ~ 12.8.

## コメント（全文・投稿順）

### C01 — Georgy Mamarin · v-2 · 2026-06-30T11:29

This is a clean way to surface the structure — fitting dTVT ≈ a*dz + b per well and then looking at where b lives is a nice move, and the X-Y pattern in the b-peaks looks like real signal to me, not an artifact.

 Here's why I think it behaves that way, from some train-side measurements. The TVT level is strongly coherent in space: a well's last-known TVT predicts its nearest neighbour's at correlation ~0.98 (on 265 wells). That's the signal your X-Y clustering of b is picking up — neighbours share a base surface. But the thing you actually have to predict on the tail, the in-zone drift (the dip away from flat), has nearest-neighbour correlation near zero — structureless from one well to the next. So a cluster hands you the offset but not the dip, which I'd guess is why the cluster-transfer lands around your ~12.8 rather than down with the GR-matching heads: it pins the level and misses the slope.

 On your second point — "GR too noisy to establish a relationship between clustered wells" — I think it's worse than noise, and more interesting. GR(TVT) is self-similar here: the Eagle Ford is rhythmically bedded (souldrive's ±15 ft datum thread has the Milankovitch story), so the horizontal GR lines up with the typewell at two positions about one bundle apart. I measured that even an oracle registration allowed to see the true eval GR recovers the eval slope at essentially zero correlation, and souldrive found from the cost side that when there's a second minimum, the margin between the two carries no information about which is right (r ≈ +0.05). So denoising won't rescue it — the ambiguity is structural, not sensor noise.

 If it's useful, I worked the level-vs-drift split and the bimodal datum out in more detail here: Stop reforking . Your a,b decomposition and my offset-vs-dip split feel like the same cut from two directions.

### C02 — Connor Tynan · v0 · 2026-06-21T10:03

If we simulate h_GR using TVT and typewell ( https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/699853#3465106 ) we can visualise how simulated h_GR varies by cluster:

 

 GR is too noisy to establish whether there is any meaningful relationship between clustered wells.
