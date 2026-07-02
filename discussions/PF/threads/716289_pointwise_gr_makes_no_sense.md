# [716289] Pointwise GR Makes No Sense

- **OP**: Rajul_Y | votes 1 | comments 0 | 2026-06-30T10:34
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/716289

## OP 本文

I am trying to understand the right framing for using only the horizontal well + its typewell, there is this recurring claim that a strong model can get around ~5 ft pooled row-RMSE using only per-well information, but a ~5 ft result seems to require recovering some of the local wiggle too. For those finding strong per-well-only signal, is the useful object closer to a constrained sequence-alignment / path-likelihood problem than a direct rowwise GR misfit?
When you use the known prefix, do you think of it mostly as:
TVT/O as an anchor,
GR amplitude/offset calibration region,
A local template to fuse with the typewell.
Is denoising horizontal GR materially useful downstream, or mostly cosmetic?
Is the main failure mode of naive GR matching aliasing, or is it the physical path prior being wrong?

No comments

## コメント（全文・投稿順）
