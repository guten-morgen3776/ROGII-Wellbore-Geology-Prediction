# hengck23 の PF / inversion 関連投稿 全抽出

全 140 投稿 / 18 トピック。各コメントを投稿順に列挙。


## [699853] multi-trajectory prediction (MTP) with deep CNN for welllog inversion  — hengck23 57件

**[OP] 2026-05-15T13:49 · v53**

(OP本文は threads/ を参照)

**[C] 2026-05-15T14:25 · v5**

code and lesson (lecture notes)
 https://github.com/geosteering-no/inversion_school_geosteering/tree/main

**[C] 2026-05-16T08:33 · v4**

i make some plots. i think the formulation is not the issue. the issue is that the data is really noisy. It is difficult for human to match if we only see a window segment of vertical and horizontal GR signals.

**[C] 2026-05-16T10:10 · v1**

another example

**[C] 2026-05-17T08:52 · v5**

results is good at least for short-term forecast of 8 future interval steps. (each interval uses average of 32 GR values).
here are validation resuits. black is truth, orange is probability weighted average, red are top 8 paths (shade = probability)

 maybe top 6 is enough, becuase the last 2 never get activated

**[C] 2026-05-17T09:37 · v5**

try a longer horizon of future steps=16, history=9. as expected, prediction starts to diverge. but good news is that the truth path is still predicted as a lower score candiate, eg top-6 solution …. maybe it can be saved.

**[C] 2026-05-17T14:22 · v6**

example notebook
 https://www.kaggle.com/code/hengck23/cnn-mtp-example?scriptVersionId=320093395

**[C] 2026-05-18T06:58 · v1**

learning distance fields

**[C] 2026-05-18T08:06 · v3**

Take-home message: mathematical correlation versus machine-learned correlation.

 So anything that is imperfect can be made perfect by learning. eg, we have our DTW needs to take care of reverse indexing. Although i found a paper on drop-DTW (dropping invalid segments), it didn't work well because of noise. maybe i should learn the dropping and wraping i instead (of using DP)

 

 

 ROGII used another kind of feature image

**[C] 2026-05-18T08:41 · v2**

cnn should be very good to capture these micro box patterns (pairs of 2d signal). these are just like 2d tokens. But i need to recreate ROGII segment endpoints annotations.

**[C] 2026-05-20T12:39 · v4**

what you get if you use unet and do "blood vessel" segmentation

 validtation
 

 
training
 

 def forward(self, typewell, horizontal, hint):

 #todo raw signal channel
 B,T = typewell.shape
 B,H = horizontal.shape

 image = torch.concat([
 typewell.reshape(B,1,T,1).expand(B,1,T,H),
 horizontal.reshape(B,1,1,H).expand(B,1,T,H),
 hint, #input tvt
 ], dim=1)

**[C] 2026-05-20T12:47 · v1**

i am surprised that some results are perfect and it is bidirectional and needs not to be continuous (e.g. match can happen in the middle of image and propagate out)

**[C] 2026-05-20T15:53 · v2**

I am surprised there is no multiple paths. I only use bce loss. Some paths diverted from the truth with high confidence. It means that if we use gr information, we can very similar train labels that “diverge” from the validation labels. I have no ideas how to correct these

**[C] 2026-05-22T02:24 · v4**

one challenge of the competition is to find good representation. Here is using cnn + sdf (signed distance function)

**[C] 2026-05-22T04:19 · v5**

@tom99763 

 demo inference and training code are up:

 https://www.kaggle.com/code/hengck23/cnn-sdf-example 

 https://www.kaggle.com/datasets/hengck23/hengck23-rogii-cnn-mtp-demo (training py file)

**[C] 2026-05-22T04:32 · v1**

The fact that CNN can detect micro 2d pattern makes me think that the data are probably synthetic or the signal modelling in geology is really good?

**[C] 2026-05-22T04:36 · v1**

i am thinking of predicting the geology plane, eg ANCC = tvt -z instead. such planes are more linear and benefit from sdf (natural smoothness and planar regularisation from ground truth!)

**[C] 2026-05-22T14:54 · v2**

instead of

 mistfit_gr = t_gr-h_gr
 
 use

 mistfit_gr = t_gr- interpolate( h_tvt-well_z, h_tvt, h_gr)
 
 maybe you can see a linear zero line (matched gr)

**[C] 2026-05-22T15:41 · v3**

i tried some toy data

**[C] 2026-05-22T15:58 · v2**

So the pf, k-beam, dp, viterbi etc searches are just detecting lines or multi ple lines hypothesis.

 But there is an issue, ancc plane anchoring means the range of tvt is very small if the geological plane is horizontal, ie no gr pattern to match. Need to modify the anchoring

**[C] 2026-05-22T23:54 · v6**

update on cnn+sdf:

 
 some backbone and decoder architecture are better 
 augmention using flip + different stretch improve results 
 time to spend on generator to generate more possible train data: create path --> sample from typewell --> add oise (actually we can do it in test-time or better still offline since, we have the hidden testwell location in host slides)

**[C] 2026-05-24T14:09 · v1**

how about let GR = concate (gr values, location values). then each GR value is diiferent. correlation is match of values and distance

**[C] 2026-05-24T23:53 · v1**

The problem of geosteering is actually "move the wellbore between the target top and bottom geology region." Hence, here the inversion is localised, where is the wellbore within the layers? You can estimate the limits first

**[C] 2026-05-25T00:19 · v1**

check 10a1281a.png in the train dataset 

 

 the reference TW GR signal for matching is only "so short". many of the horziontal GR "windows" are not useful at all except for the peaks

**[C] 2026-05-25T05:22 · v3**

i can do some fast match from visual inspection if i segment the direction of the well
 

 
 look for highest and lowest point 
 check neighbourhood values from that point 
 then you can find large segment and you can almost get find min/max of well tvt 
 
 
 it seems to me the logic is:

 
 if you are lost, continue to move in a direction when you find a prominent GR pattern (usually high or low values), so that you can reset to a known position. 
 then back track to where you are lost.

**[C] 2026-05-25T10:38 · v5**

i suddenly have a cheat method.

 1) you are at typewell location s at PS. 

 2) we are not interested in tracinig the well trajetory. rather we are interested in detecting the max and min offset values, where TW_GR( a*tvt + offset) can be matched in horizontal well. 

 3) so we can create many templates of TW_GR(a*tvt + offset) with different values a and scale. 

 4) once we have this, just predict trajectory = (max tvt + min tvt)/2. if you do this correctly, you get rmse about 8.5

**[C] 2026-05-25T11:16 · v5**

i discover a hack!

 

 first fig: dz

second fig: dtvt

why? annotation leak! (that is how starsteer works)

**[C] 2026-05-25T12:05 · v1**

maybe just prediction dtvt = a(dz)*dz. i.e. your network predict dtvt and use both local dtvt loss and global cumsum tvt loss

**[C] 2026-05-25T12:42 · v3**

i plot dz and dtvt on the same plot. they are the same scale !!!! maybe competition will reset

**[C] 2026-05-25T12:50 · v3**

h_tvt = h["TVT"].values
 h_z = h["Z"].values
 h_md = h["MD"].values
 h_dtvt = np.gradient(h_tvt)
 h_dz = np.gradient(h_z)

 plt.plot(h_md, -h_dz)
 plt.plot(h_md, h_dtvt)
 plt.axvline(x=h_md[h_ps], color='red', alpha=1)
 #plt.plot(dz_smooth)
 plt.show()

**[C] 2026-05-25T13:10 · v1**

h_dtvt = np.gradient(h_tvt)
 h_dz = np.gradient(h_z)

 H_unknown = len(h_tvt) - h_ps
 truth_tvt = h_tvt[h_ps:]
 ##---
 #find offset
 offset = h_dtvt[h_ps-500:]+h_dz[h_ps-500:]
 offset = np.median(offset) #use ML to learn offset

 predict_dtvt = -h_dz[h_ps:]+offset
 predict_tvt = np.zeros((H_unknown,))
 predict_tvt[0] = h_tvt[h_ps]
 for i in range(1, H_unknown):
 predict_tvt[i] = predict_tvt[i-1] + predict_dtvt[i]
 #
 print(len(predict_tvt), len(truth_tvt)) #additional point at h_ps
 rmse = np.sqrt(np.nanmean((predict_tvt - truth_tvt)**2))

 plt.plot(predict_tvt, label=f"predict_tvt {rmse:0.2f}")
 plt.plot(h_tvt[h_ps:], label="h_tvt")

**[C] 2026-05-25T13:24 · v1**

i think the offset could be fixed values. my experiments seems to suggest they are limited to set of values

**[C] 2026-05-26T02:06 · v0**

Just need a classifier to choose global offset

**[C] 2026-05-26T15:24 · v0**

The first try should be :

 1) given current location s
2) given a list of offset = -0.1 to 1.0
3) given a list of future location s1 = 25,50,75, 100, ... 300
4) compute tvt rmse for each candidate pair (offset,s1) above : tvt rmse = rmse (true tvt[s0:s1], tvt derived from dz and offset)
5) train a regressor : score = model( h_gr_smooth[s0:s1], sampled gr using dz and offset, aux input)
6) score from (5) must correlate with tvt rmse from (4). or at least the min point should coincide

**[C] 2026-05-26T15:30 · v0**

brute force search is 12.18 for one fold

 t = pd.read_csv(f"{KAGGLE_DIR}/train/{sample_id}__typewell.csv")
 h = pd.read_csv(f"{KAGGLE_DIR}/train/{sample_id}__horizontal_well.csv")
 h_ps = int(np.flatnonzero(h["TVT_input"].notna().values)[-1])

 h_gr_filled = h["GR"].interpolate().bfill().ffill().values
 h_gr_smooth = savgol_filter(h_gr_filled, 100, 3)
 h_tvt = h["TVT"].values
 h_z = h["Z"].values
 h_md = h["MD"].values
 h_ancc = h["ANCC"].values
 h_dtvt = np.gradient(h_tvt)
 h_dz = np.gradient(h_z)
 h_dancc = np.gradient(h_ancc) #ground truth offset

 span = [100] # let's try one
 offset = np.linspace(-0.8, 0.8, 201) # covers 90% of cases

 rmse_tvt = []
 rmse_gr = [] 
 rmse_tvt_score = np.zeros((len(span), len(offset)))
 rmse_gr_score = np.zeros((len(span), len(offset)))

 predict = []
 s0=h_ps
 while s0<len(h_tvt):
 best_tvt = None
 best_tvt_rmse = np.inf
 best_gr = None
 best_gr_rmse = np.inf
 for si, sp in enumerate(span):
 s1 = s0+sp
 s1 = min(s1,len(h_tvt))
 for j in range(len(offset)):

 sm_tvt = last + (h_dz[s0:s1]-offset[j]).cumsum()
 sm_gr = np.interp(sm_tvt, t["TVT"].values, t["GR"].values)
 r_tvt = do_rmse(sm_tvt,h_tvt[s0:s1])
 r_gr = do_rmse(sm_gr,h_gr_smooth[s0:s1]) #- si*0.5

 rmse_gr_score[si,j] = r_gr
 rmse_tvt_score[si,j] = r_tvt
 if r_gr<best_gr_rmse:
 best_gr_rmse = r_gr
 best_gr = [s0,s1,sp,j,offset[j], r_tvt]

 if r_tvt < best_tvt_rmse:
 best_tvt_rmse = r_tvt
 best_tvt = [s0, s1, sp, j, offset[j], r_gr]

 rmse_tvt.append(best_tvt_rmse)
 rmse_gr.append(best_gr_rmse)

 # plt.imshow(np.hstack([stats.zscore(rmse_tvt_score),stats.zscore(rmse_gr_score)]))
 # plt.waitforbuttonpress()

 s0, s1,_, j, _, r_tvt = best_gr
 s1 = int(0.8*s0+0.2*s1) #back track ... don't trust it
 if s0==s1: s1=s0+1 

 p_gr = last + (h_dz[s0:s1]-offset[j]).cumsum()
 predict.append(p_gr)
 print(s0, s1-s0, offset[j], r_tvt, best_gr_rmse)
 s0=s1

 predict = np.concatenate(predict)
 r = do_rmse(predict,truth)
 print('***',r) #rmse for one
 all.append(r)

print("-------------------------------------")
print(np.mean(all)) #12.18 (not the same as lb metric with mean over all rows (not sample wise)
exit(0)

**[C] 2026-05-26T15:34 · v2**

there is a mxiture/DP transformer that chatgpt recommend:

 Lattice Deduction Transformers
 https://arxiv.org/html/2605.08605v1 

 class RogiiLatticeTransformer(nn.Module):
 """
 Simple lattice transformer for trajectory prediction.

 Input:
 h_seg: (B, S, L) horizontal GR split into S segments, each length L
 t_gr_bins: (B, N, L) typewell/reference GR windows for each TVT bin
 alive: (B, S, N) current lattice candidates, 1=alive, 0=removed

 Output:
 keep_logits: (B, S, N) logits saying whether candidate TVT bin should remain alive
 move_logits: (B, S-1, A) optional movement logits between segments
 """

**[C] 2026-05-29T03:11 · v2**

Not direct nor obvious answer. Still needs some clever hack to work. But does make getting answer easier.

**[C] 2026-06-01T02:29 · v2**

effects of hacks 

 no GR features are used.

input only use x,y,z,dz,dtvt history, tvt history 

 

 left: validation, right: train

red: predict, blackL ground truth

(do note the scale of the y axis when interpreting results) 

 predict task: dtvt

history = 256, future horizon = 1024 (2048 shows smiliar results)

model: just normal transformer 

 there are some dift, if i can solve those using GR, maybe good results.

i am thinking of estimate dift = oberserved GR - interp(predict tvt, typewell_tvt, typewell_gr) at some fixed intervals/anchors (maybe CNN is useful here)

**[C] 2026-06-01T02:34 · v0**

seq = torch.cat([
 h_dtvt_history.reshape(B,H,1),
 h_tvt_mask.reshape(B,H,1),
 h_dz.reshape(B,H,1),
 h_x.reshape(B,H,1),
 h_y.reshape(B,H,1),
 h_cos.reshape(B,H,1),
 h_sin.reshape(B,H,1),
 ], dim=2)
 #print(seq.shape)

 seq = self.to_seq(seq) #project to dmodel
 h_idx = torch.arange(H, device=device)

 seq = seq + self.h_idx_emb(h_idx).reshape(1,H,-1) #pos encode
 seq = torch.concat([
 self.cls.reshape(1,1,-1).repeat(B,1,1),
 seq,
 ], dim=1)

 padding_mask = h_padding>0.5 #convert to bool (B,H)
 padding_mask = F.pad(padding_mask, (1,0), value=False) # add cls (B,1+H)
 hidden = self.tx_encoder(seq, src_key_padding_mask=padding_mask)#src_key_padding_mask include cls
 cls, hidden = hidden[:,0], hidden[:,1:]

 dtrajectory = self.dtrajectory(hidden)
 dtrajectory = dtrajectory.permute(0,2,1) + h_dtvt_history.permute(0,2,1) #B,K,H

**[C] 2026-06-01T05:29 · v3**

transformer MTP of the previous post. I just need a good verifier

**[C] 2026-06-01T12:16 · v0**

The best way is to make a model that can recover h tvt from h gr = interp( h tvt, tw gr, tw tvt). This is perfect correlation but has multiple fp matches. If that works, you can introduce gausssian noise, offset noise, scale noise, simplifcation noise, etc as

**[C] 2026-06-01T12:18 · v0**

My feeling is that we need to train a ranker or scorer rather than rely on generic correlation

**[C] 2026-06-01T14:15 · v0**

we do not need to match all GR. we have good dtvt estimate. we just need a few anchor points to push the whole tvt curve to correct the pace.

**[C] 2026-06-02T15:30 · v3**

@sleep3r 

 my suggestion is that you start with the native PF method from https://www.kaggle.com/code/sunnywu27/rogii-wellbore-tvt-physical-model 

 then replace the likelihood scorer with a learned local CNN one

 #initialisation
 # tvt = geo_z - z + bias
 # geo_z+bias = tvt + z
 w = np.ones(num_particle) / num_particle
 pos = last_tvt + last_z + 2.0 * rng.standard_normal(num_particle)
 vel = last_vel + 0.01 * rng.standard_normal(num_particle)

 cum_log_likelihood = 0.0
 output = h['TVT_input'].values
 for i in range(h_ps+1, len(h)):
 dm = h_md[i] - h_md[i-1]

 #create particle
 vel = 0.998 * vel + 0.002 * rng.standard_normal(num_particle) #chnage this to torch tensor
 pos = pos + vel*dm + 0.005 * rng.standard_normal(num_particle)

 tvt = pos - h_z[i]
 tvt = np.clip(tvt, t_tvt[0] - 100, t_tvt[-1] + 100)
 pos = tvt + h_z[i]

 #---

 ##--- change this to CNN learned likelhood score ---------------
 #gr = np.interp(tvt, t_tvt, t_gr)
 #gr_error = gr - h_gr[i]
 #gr_std = 30
 #gr_likelihood = np.exp(-0.5 * np.minimum((gr_error / gr_std) ** 2, 600.))
 ##--- change this to CNN learned likelhood score ---------------
 #e.g.
 t_win_gr = extract a window from t_gr (refrence well)
 h_win_gr = extract a window from h_gr (horizontal well)
 gr_likelihood = net(t_win_gr, h_win_gr)

 image = torch.cat((t_win_gr.unsqueze(1), h_win_gr.unsqueze(2)), dim=0)
 feature = cnn(image)
 --> learn to match sdf = t_win_tvt - h_win_tvt

 likelihood = gr_likelihood
 likelihood = np.maximum(likelihood, 1e-300)
 avg = float((w * likelihood).sum())
 cum_log_likelihood += np.log(max(avg, 1e-300))

 #updte weight
 w = w * likelihood
 if w.sum() == 0:
 w = np.ones(num_particle) / num_particle
 else:
 w = w / w.sum()

 #resample
 effective = 1.0 / np.sum(w ** 2)
 if effective< 0.5 * num_particle:
 idx = rng.choice(num_particle, size=num_particle, replace=True, p=w)
 pos = pos[idx] + 0.1 * rng.standard_normal(num_particle)
 vel = vel[idx] + 0.001 * rng.standard_normal(num_particle)
 w = np.ones(num_particle) / num_particle

 #prediction
 predict = (w*pos).sum() - h_z[i]
 output[i] = predict

**[C] 2026-06-02T19:30 · v1**

Cnn does improve on specific cases and but general cases.

**[C] 2026-06-02T23:54 · v0**

examples of different methods

CNN+sdf (using gr) : global gr waveform pattern

 

 transformer on dz (not using gr) : dz prior

 

 PF on single value GR : local gr match based on local stste (velocity + pos)

**[C] 2026-06-03T07:12 · v2**

The PF code uses lookup geo plane for training wells. what if we model the geo surface using grid interpolation? a validation rmse of 11.09 (non optimized)

**[C] 2026-06-03T11:50 · v0**

Try better offset adjustment. Plot the graphs. Validation rmse should be near 11. Use the tvt input, geo predict and given well z near ps to determine best offset

**[C] 2026-06-03T12:17 · v0**

maybe this is helpful

**[C] 2026-06-03T13:33 · v0**

i show the same solution in two different visualisations. 
z prior is much stronger than gr prior.

**[C] 2026-06-03T13:39 · v0**

eg, it is "easy" to correct this error?

 the initial offset before PS tells a lot about the distance between well z and geo z

**[C] 2026-06-04T11:04 · v1**

plot of tvt max - tvt min verus tvt length

**[C] 2026-06-07T07:25 · v1**

CNN+SDF +MTP: 

 
 top3 prob path and last one is mean of top4+5 
 
 for the first time, we have correct prediction inside the top 3. 
input is 512 window of h tvt (compression=2) and 64 window of t tvt 

 #add features-------------------------------------
 history = (
 t_tvt.reshape(B, 1, 1, T).expand(B, 1, H, T)
 - h_tvt_history.reshape(B, 1, H, 1).expand(B, 1, H, T)
 )
 mask = h_tvt_mask.reshape(B, 1, H, 1).expand(B, 1, H, T)
 history = history*mask

 #-----------------------------------------

 image = torch.concat([
 t_gr.reshape(B,1,1,T).expand(B,1,H,T),
 h_gr.reshape(B,1,H,1).expand(B,1,H,T),
 t_gr.reshape(B,1,1,T).expand(B,1,H,T)-h_gr.reshape(B,1,H,1).expand(B,1,H,T),
 history,
 mask,
 ], dim=1)
 image = self.norm(image)
 feature = self.backbone(image)
 
 `

 no x,y,z information. so i am sure the CNN is learning something useful from the gr data.
my transformer cannot learn from gr which i don't know why (i suspect it is a normalisation issue?)

**[C] 2026-06-07T07:29 · v0**

results of training mixture

 

 i think it has to be a mixture model because I can see the prediction hopping around a few modes

**[C] 2026-06-07T15:03 · v2**

validation results for full length tvt (by probing, all hidden test well has kength <12_000). h tvt window = 384, h tvt window 768 (at compression =16) 

 you can see sdf is bending correctly, i.e. it indeed learned the steering. the magic is adding well dip tangent feature (sin and cos of dmd/dz) and well direction tagent feature (sin and cos of dx/dy, i.e. geology dip) + gr heatmap

**[C] 2026-06-07T23:28 · v0**

@tom99763 

 they are less primitive after plotting at the recovered TVT

sdf = t_tvt - h_tvt, hence h_tvt = t_tvt - sdf for sdf.abs()<2 

 instead of generating more K per model, it is better to save a few models at different iterations and run them at inference

 

 different iteration

**[C] 2026-06-08T10:14 · v1**

i think rmse error is some how biased (e.g. increases with length due to error accumulation. post processing your results may help)


## [697431] besides regression, also dwt (time warping)!   — hengck23 25件

**[OP] 2026-05-06T03:38 · v39**

(OP本文は threads/ を参照)

**[C] 2026-05-06T03:51 · v2**

https://github.com/luthfigeo/DTW-Stratigraphic-Correlation/blob/main/DTW.ipynb

**[C] 2026-05-06T10:59 · v3**

the trick to winning is to "somehow" reconstruct the "3d geological site" using the train AND test data, since the wells are in the same "site"

**[C] 2026-05-06T11:01 · v2**

forward model?

 hfile = "0a57a29c__horizontal_well.csv"
tfile = "0a57a29c__typewell.csv"
h = pd.read_csv(f"{KAGGLE_DIR}/train/{hfile}")
tw = pd.read_csv(f"{KAGGLE_DIR}/train/{tfile}")
tw_tvt = tw["TVT"].values
tw_gr = tw["GR"].values
h_tvt = h["TVT"].values
h_gr = h["GR"].values
query_gr = np.interp(
 h_tvt,
 tw_tvt,
 tw_gr,
)

**[C] 2026-05-07T04:52 · v1**

piece-wise fitting DTW.

 model predict (start,end, dTVT/dMD slope) for each segment.

 but i think the original DP in cost matrix is better 

 

 

 
 When the drill moves a long distance in MD / XYZ, it may still stay inside almost the same geological position. 
 That makes alignment hard because there is little “geological movement” to match

**[C] 2026-05-07T11:46 · v3**

It is not the normal dtw. The index can be reversed depending if the drillhead is travelling upwards or downward. The noise is quite large, maybe you need to restrict to local search.

 The host post had a YouTube video link on rogii geosteer, that will clear things up

**[C] 2026-05-07T12:32 · v0**

@evgeny000

**[C] 2026-05-07T13:09 · v3**

You should think of it like that: reference vertical typewell has gr that encodes the geologic location called tvt. We are in horizontal well with unknown location. We want to know what is our tvt. But we have signal gr. We need to move up or down to have generate enough gr signal signature for matching reference gr to guess the tvt. Tvt is location relative to the geology layer we want to be.

**[C] 2026-05-08T04:46 · v2**

plot in 3d and it is a folding problem

**[C] 2026-05-09T05:43 · v1**

plot of md vs dTVT

 

 

 this tells you how the ground truth is created … reverse engineering?

**[C] 2026-05-09T07:49 · v3**

why is dy constant? synthetic data????

**[C] 2026-05-09T18:17 · v2**

deep net logit: horizontal md length x location of reference (each location is a class)

 

 training iterations of the transformer:

 
 it figures out the best way is to grow from PS? I actually expect it to find anchor points first

**[C] 2026-05-16T01:43 · v2**

related:

 related:
 https://github.com/hhschumann/LWD_inversion 

"This project aims to use gamma ray loging while drilling (LWD) measurements to invert for the position of a geologic interval relative to the wellbore"

**[C] 2026-05-16T01:58 · v3**

Real-time forward modeling and inversion of logging-while-drilling electromagnetic measurements in horizontal wells

**[C] 2026-05-16T02:07 · v1**

https://www.rogii.com/blog/starsteer-geoassist-enhanced-eagle-ford-reservoir 
ROGII implemented StarSteer's ML-based GeoAssist to automate geosteering.

 which parts are the most and least confident? what are ML looking at?

**[C] 2026-05-16T02:20 · v1**

where are the typewells? how is the global dip related to the xy slant horizontal drill path?

**[C] 2026-05-16T02:28 · v1**

their heatmap looks very good (heatmap is some similarity between horizontal GR and reference geology?)

 

 https://www.rogii.com/blog/the-hidden-cost-of-switching-between-geoscience-tools 

how wells are planned

**[C] 2026-05-16T18:34 · v1**

neighbour can help! e,g, they tell you the range of horizontal tvt

**[C] 2026-05-17T02:21 · v5**

issue is not physics modeling. you can verify your results with forward differentiable model:

 error = observed GR - generated GR = typwell GR (torch inteploated tvt as lookup index)
 
 issue is inverse problem. many possible solutions and we have to learn the data "preferred solution" and not the best solution.

 it is like given 2 points A,B on map, predict how to get from A to B. there are some rules, but not strictly followed …

**[C] 2026-05-17T10:00 · v2**

Someone should probe the hidden typewell to see if they are offset copies of train. I think some are. If they are, you have free geology infotmation copied from train

**[C] 2026-05-17T12:06 · v1**

you can check the host competition PPT. he shows the hidden test well location

**[C] 2026-05-17T12:07 · v1**

"apart from the geology labels of the typewell, this does not provide much more information" you are wrong.
the model now become tvt = model(shared type well, known tvt, full tvt of neighbours (include site geology and gr) )

**[C] 2026-05-17T21:14 · v4**

suddenly, i think of folding protein solution: alphafold. here we are essentially folding the horizontal GR signal. each possible trajectory is a confomer. typewell and neigbhours GR are "binding sites". Let's called it alphaSteer

**[C] 2026-05-18T14:00 · v8**

surprise surprise surprise
there are only 69 unique typewells in train data

**[C] 2026-05-18T20:03 · v1**

data augmentation


## [702474] ML to learn generator for forward simulation  — hengck23 19件

**[OP] 2026-05-24T01:56 · v26**

(OP本文は threads/ を参照)

**[C] 2026-06-08T06:31 · v1**

any advice from geological experts on how to generate a synthetic gr log?

**[C] 2026-06-08T07:21 · v1**

you actually have both forward and backward physics models!

**[C] 2026-06-08T20:19 · v1**

i did an interesting experiment:

1) train a model with train set and validation set. i identify an validation example E with high rmse error (e.g. greater than 30)

2) repeat with train=train+E. now E appears both in train and validatiion. i note that it needs 60 epoches for the rsme results of E to be the same in train and validation error

3) repeat with train=train+E but do not use observation GR. instead use h_gr = interpd(h_tvt). I see that the validation results of E is better than (1) but worse than (2). 

 conclude: you can simulate GR using interpd and there will be improvement

 i also compare (2) and (3) to see how other validation samples are affected with introduction of "OOD simluted GR". whether using simulated GR is good for building local specific model or generalised model. instead of just looking at final error, i count the number of times the error is better in the training iteration progress

 

 

 simulating tvt is puassible.
We do have approximate geo_z and geo_dz from kriging.

a supers shortcut is train a unet scorer: 
unet( true observed GR, simulated GR from simulated TVT, typewell)

**[C] 2026-06-08T20:34 · v0**

easy snap-in code for experiment:

 def __getitem__(self, idx):
 sample_id = self.sample_id[idx] 
 if self.cache.get(sample_id) is None:
 load_one(sample_id, self.cache)

 t, h = self.cache[sample_id]
 t = t.copy()
 h = h.copy()

 if (sample_id == "81bf5923") & (self.mode=="train"):

 # put your augmentation here!!!
 #if (np.random.rand() < 0.5) & len(h)>300:
 #t["GR"].values[:] *= np.random.uniform(0.9, 1.1, size=len(t)) # t_seg_tvt = t_seg_tvt * np.random.uniform(0.95, 1.05, size=len(t_seg_tvt))
 #h["GR"].values[:] *= np.random.uniform(0.92, 1.08, size=len(h)) # t_seg_tvt = t_seg_tvt * np.random.uniform(0.95, 1.05, size=len(t_seg_tvt))

 h_tvt = h["TVT"].values
 h_z = h["Z"].values
 h_gr = h["GR_smooth"].values
 h_ps = int(np.flatnonzero(h["TVT_input"].notna().values)[-1])
 h_geo_z = h["EGFDL"].values
 h_geo_tvt = h_tvt - h_geo_z + h_z
 noise = h_gr-np.interp(h_tvt, t["TVT"].values, t["GR"].values)

 #create synthetic
 #sretch = np.random.uniform(0.9, 1.1) #-1.2 #
 #if np.random.rand() < 0.5: sretch = -sretch 
 #h_tvt[h_ps+1:] = - (h_tvt[h_ps+1:] - h_tvt[h_ps]) + h_tvt[h_ps]
 #h_tvt[h_ps+1:] = (h_tvt[h_ps+1:] - h_tvt[h_ps])*sretch + h_tvt[h_ps]
 #h_z[h_ps+1:] = h_geo_tvt[h_ps+1:] + h_geo_z[h_ps+1:] - h_tvt[h_ps+1:]

 #swap observation GR with simulated one
 h_gr[h_ps + 1:] = np.interp(h_tvt[h_ps+1:], t["TVT"].values, t["GR"].values) 
 ## if you want to smulate noise: h_gr[h_ps + 1:] = h_gr[h_ps + 1:] +noise[h_ps + 1:]

 h["GR_smooth"].values[:] = h_gr
 h["TVT"].values[:] = h_tvt
 h["Z"].values[:] = h_z

 #-------------------------------------------
 h = divide_by_s(h, s = H_S)

 t_tvt = t["TVT"].values
 t_gr = t["GR"].values

 h_tvt = h["TVT"].values
 h_z = h["Z"].values
 h_x = h["X"].values
 h_y = h["Y"].values
 h_md = h["MD"].values
 h_gr = h["GR_smooth"].values
 h_geo_z = h["EGFDL"].values

 h_dtvt = np.gradient(h_tvt, 1)
 h_dz = np.gradient(h_z, 1)

 h_ps = int(np.flatnonzero(h["TVT_input"].notna().values)[-1]) 
 t_ps = np.abs(t_tvt - h_tvt[h_ps]).argmin()

 # -(geo_tvt-tvt) = geo_z-z
 h_geo_tvt = h_tvt[:h_ps] - h_geo_z[:h_ps] + h_z[:h_ps]

 # crop --> (derived) --> normalised --> pad -->history
 # ...

**[C] 2026-06-09T10:59 · v1**

i make a unet to predict sdf. the training data are actually validation samples with simulated TVT (by samping) and simulated GR (by interp). Then the trained model is tested on actual GR(form csv) and measured against the truth TVT (from csv)

 

 sampling tvt for training

red: all train tvt (later i use x1.5 to create more candidate tvts so that we have larger tvt max- tvt min range)

black: sample truth tvt 

 

 example of top sampled tvt and truth tvt

**[C] 2026-06-09T21:03 · v1**

Thanks. this is the power of CNN. global optimization. and the power of training 

 i think you can get better results with dz constraint (i.e. physics modeling). i am still figuring out physics-constrained SDF CNN 

 try recover tvt from inverting sdf and train with loss = rmse( recover tvt , truth tvt). maybe further improve.

 the largest rmse error has OOD trajectory (usually largest tvt max min range). Augmentation can take care of that?

**[C] 2026-06-09T21:11 · v1**

using linear to model geological plane: oracle validation (using best-fitted geo plane) 4.8203103565376715 (expected lb = 4.8203103565376715+2)

 search range

 best_rmse =1e100
 best = None
 for offset in range(-125,125):
 for y in range(0,25):
 L = len(h_geo_z[h_ps:])
 candidate = np.linspace(0, 1, L) *y*L/300 + offset+h_z[h_ps]
 rmse = np.sqrt(np.mean((h_geo_z[h_ps:]-candidate)**2))

 if best_rmse>rmse:
 best_rmse = rmse
 best = candidate
 
 next step: train sdf on simulated TVT,GR on geo plane z candidate, nonlinear (or piecewise linear model of geo plane z)

 

 true geo z plane distribution

**[C] 2026-06-10T01:22 · v1**

my experiment on physics constrained simulation. Again no training data, just simulate tvt and gr from validation data as training set.

 at first i though the search space was large, but then we need to constrain the end. The poorest PF results are the OOD trajectory with largest min-max range, aka geology formation thickness (i.e. OOD from the common noise range). these OOD are solved easily here!

 one important lesson learned:

 
 combining dip of geology plane z, dip of well z, length of well z (dm), dz dtvt relation, and train data prior, the tvt is more constrained than we think.
 
 most of the time, the deep net is making predictions based on memorising the trajectory. The GR only provides "a little push" in steering the prediction. (or only small part of the GR provides good information)
 
 
 sampling

 last_tvt = h_tvt[h_ps]
 is_ok=False
 for trial in range(500):
 offset = np.random.uniform(-125,125)
 y = np.random.uniform(-25,25)
 L = len(h_geo_z[h_ps:])
 candidate_geo_z = np.linspace(0, 1, L) * y * L / 300 + offset + h_z[h_ps]
 candidate_tvt = h_geo_tvt[h_ps] + candidate_geo_z - h_z[h_ps:]

 is_ok = (
 (candidate_tvt>t_ps_min).all()
 & (candidate_tvt<t_ps_max).all()
 & ( np.abs(candidate_tvt[:30]-last_tvt)<3).all()
 )

 if is_ok:
 break

 if not is_ok:
 #default
 candidate_tvt =np.ones(len(h_geo_z[h_ps:]))*h_tvt[h_ps]

 #------------
 h_tvt[h_ps + 1:] = candidate_tvt[1:]
 h_gr[h_ps + 1:] = np.interp(h_tvt[h_ps + 1:], t["TVT"].values, t["GR"].values)
 #------------

**[C] 2026-06-10T06:35 · v3**

i thought the samples may be confusing one another. so i did another example to simulate only one sample per net.

 

 

 this is probably the limit when no noise modeling is used.

**[C] 2026-06-11T01:40 · v2**

physics-based particle generation:

 #piecewise modeling -------------------------
 xk = np.array([0, 250, 500, 750, 1000], dtype=float) #5 control points
 yk = np.random.uniform(0, 20, (300,5)).cumsum(-1) * dip_direction #300 particles, example parameters ... not the best, please improve
 yk[:,0] = 0
 change = np.stack([
 np.interp(np.arange(1000), xk, yk[i]) for i in range(yk.shape[0])
 ])

 #modeling eqn: h_geo_dtvt-h_dtvt = -(h_geo_dz-h_dz)
 candidate_tvt = last_h_geo_tvt + last_h_geo_z + change - h_seg_z[None,:] #last values computed from before PS

 rmse = np.sqrt(np.mean((h_seg_tvt[None,:]- candidate_tvt) ** 2,-1))
 best_k = np.argmin(rmse)

 #plot -------------------------

 #rmse
 ax[2].hist(rmse, bins=30, label="rmse distribution")
 ax[2].legend()

 #best
 ax[1].plot(idx, h_seg_tvt, color="black", alpha=1, linewidth=1)
 ax[1].plot(h_tvt[h_ps-500:], color="black", alpha=1, linewidth=1, linestyle="--")
 ax[1].plot(idx,candidate_tvt[best_k], color="red", alpha=0.3, linewidth=5, label=rmse[best_k])
 ax[1].legend()

 #particles
 ax[0].plot(idx,candidate_tvt.T, color="red", alpha=0.1, linewidth=1)
 ax[0].plot(idx, h_seg_tvt, color="black", alpha=1, linewidth=1, label=rmse.mean())
 ax[0].plot(h_tvt[h_ps-500:], color="black", alpha=1, linewidth=1, linestyle="--")
 ax[0].legend()

 plt.waitforbuttonpress()
 continue

**[C] 2026-06-11T10:05 · v0**

output space parameterisation 
 "The linear plane oracle gets down to 4.82 ft on validation," 

 this is easy to model the geological plane but difficult to score (the interpd GR may not match the observed csv GR well) 

 hence piecewise linear is better. 

 you can actually do the following experiments (either simulation or prediction) to verify. assume we are training a scorer or tvt predictor etc with tvt rmse loss:

 1) baseline: train/valid = use observation gr from csv

2) train/valid = use interp gr from observed tvt

3) train/valid = use interp gr from tvt derived from true geo plane from csv

4) train/valid = use interp gr from tvt derived from linear fitted geo plane

5) train/valid = use interp gr from tvt derived from piecewise linear fitted geo plane with control points 100,200,500 ft apart …

 in all our experiments, my target is MAX rmse error and rmse distribution. I intend to find a strong prior. once you have a rough prediction, it is easy to improve rmse once you increase the resolution of your prediction. 

 
 augmenation 
 in my experiments (2), i can show good generalisation for simulated gr using interp for train and validation. However if train is simulated and validation is observed, results degrade. Hence i need to model the noise = observed - simulated. i am using diffsion to learn the noise modeling now and will present results later. 

 the algorithm debug stage should be:
1) one single example fitting(i,e aka simulation) for one net (this remove label error/problem from different samples) 
2) multiple examples fitting in one network (check is there inter sample label problem)
3) nornmal validation and train set training. single modeling verus mixture modeling 

 
 so far:
1) augmentation can reduce MAX rmse error (up to the limits of noise)
2) augmentation + noise modeling should drive validation rmse to oracle rmse

**[C] 2026-06-11T11:12 · v0**

1d unet diffuser (PDDM) 

 let observed gr = simulated gr + noise. simulated gr = inter(tvt candates, typewell gr and tvt). noise = observed gr - simulated gr. Then noise model is noise = DPPM( simulated gr ) and simulated gr + noise is augmentation and used for training scorer or predictor. results:

 top: black=simulated gr, red = observed gr from csv (smoothed) 
2nd row: red = observed noise =observed gr - simulated gr, orange = generated noise from DPPM

next row: black=simulated gr, orange = observed gr + generated noise

**[C] 2026-06-11T17:50 · v1**

i realise that both projections "from typewell to horizontal GR" and "from horizontal to typewell GR" have different information to score the goodness of a candidate TVT.

**[C] 2026-06-11T18:46 · v2**

plot from public-code PF results. high rmse run can be identified as "unordered, headless" plan

**[C] 2026-06-11T20:10 · v0**

chatgpt has an interesting solution

**[C] 2026-06-12T08:59 · v1**

experiment on learning likelihood with and without noise modeling

**[C] 2026-06-14T04:51 · v3**

this is the magic to get lb below 7.0 (? or !)

 @tom99763 i can give below results only 10 epoch of training

**[C] 2026-06-14T07:54 · v0**

you can also think of it as anchoring on well z, with additional z-to-geo-plane gap prior. anchoring at geo or wellz works if you can ensure that max rmse is within a good value


## [700424] Share an UI visualizer   — hengck23 18件

**[C] 2026-05-17T15:26 · v3**

U can add following to cnn feature:

 
 Self correlation, good for identifying moving reverse 
 Neighbouring well correlation

**[C] 2026-05-17T15:33 · v4**

Normal dtw assume monotonic seq and cannot match reverse index, so be careful if you use it.

**[C] 2026-05-18T05:09 · v3**

one of the few competitions left that humans must do the problem definition first before applying agent optimization

**[C] 2026-05-18T12:01 · v2**

maybe this is useful for 
you: https://www.youtube.com/watch?v=fEf6i2A0jdo 

 https://www.youtube.com/watch?v=vQDbKR3NAlM 

 check the lecture from 00 to 05 etc

**[C] 2026-05-18T13:23 · v3**

", but I don't see how a CNN would fit into this" . put your prior in the loss: 

 loss = regression loss + classification loss + "too different from the prior loss" 

 if you use probability:

too different from the prior loss = P( solution not drawn from prior disturibution) 

 if you assume Gaussian, then it is related to "distance from prior solution"

 
 similarly, if you use physics or geology equations (as prior), then it is
loss = regression loss + classification loss + "much much the solution follows physics equations" 

 
 if there is prior or physics, maybe predict residual is easier: solution = residual + prior

**[C] 2026-05-18T14:06 · v2**

i have a suggestion for you. use seq transformer to learn segments (span of md of similar dip) and output as:

 segmentation output:
1111222222333333333333334444444444444444455666666666666666

auxilarly ouput
dip
xxxyyyzzzz

DTW
etc ....

tvt
 
 actually segmenting should be the first step

 you can measure the goodness of each segment by GR fitting or DTW, so it is a "physics model"

 ask chatgpt to make segmentation ground truth by considering gradients (-1,0,+1) of tvt and link them up (or a very slow method called monotonic regression on gradient)

 
 note, the segmntation results is not unqiue. so we can have top-k segmentation prediction

**[C] 2026-05-18T20:11 · v5**

https://youtu.be/VgzFt7xknGo?si=rwz9Kv2oi3ZwniBE 

 time 27:50 shows (results? or the infrence process?) ROGII automatic alignment and segmentation

**[C] 2026-05-19T06:32 · v2**

Azimuthal LWD Data Interpretation for UBCTDGeosteering Using a Physics-Informed Neural Network
 https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6000576 

 

 "stay / steer_up / steer_down" this could be signed dip (-1,0,+1)

**[C] 2026-05-19T11:17 · v3**

If you consider just gr fitting aline, transformer is clearly better. Current notebook has better results because it is a fusion of multiple methods.

 You should analyse 1. Comparison with last value baseline( and public plane fitting baseline) 2. Normalised rmse ( ie divided by std if signal) 3. Error coming from well that is not sharing common vertical well? There are only about 69 unique vertical wells.

 If baseline is better than the worst cases, constraint to baseline should help

**[C] 2026-05-19T13:11 · v1**

you can try to add the following to the transformer as features, it should improve results by 1~2

 
 shared common typewell id 
 x,y,z, amz, inc 
 plane z sampled from fitted geology plane ancc, buda , etc …. 
 different sommon filter 
 drop segment in training 
 
 in alphafold there is MSA template matching to guide protein folding. in theory all neighbour wells can be used as template and input to transformer

**[C] 2026-05-20T00:44 · v1**

if you can set some equations on

 forward GR = F.interpolate (predict_tvt, typewell_tvt, typewell_GR)

besides l2 loss, how to compare forward GR and observation horizontal GR

or 

forward geological formation = func(TVT, ...)

**[C] 2026-05-20T18:23 · v0**

in the typewell GR domain would be better?

**[C] 2026-05-23T03:18 · v2**

i have a slightly different but similar idea:

 treat it like a RL game:

input solution
while some stop condition not meet:
- analyse and select a segment
- push the segment up or down
- accept if action produce better results, else reject
- repeat

such methods benefit from large data
 
 for me, since CNN+SDF can give end-to-end solution and can fit train data, my next plan is:

 
 massive train data by sythetic generator 
 hierachy/iterative approcale to improve resoution 
 
 
 i treat normal and wraped as a kind of TTA for esembling (and also augmentation for training) and different have different warping template

**[C] 2026-06-03T23:52 · v5**

the public notebook (recent lb 8.63) uses meta-heuristics to decide k-beam or pf. this means some information is embedded at "whole well level", e.g. len of csv, min and max of well z, etc…

 problem of PF is that it is local and sequential (error accumulation):

p(s_t|s_t-1).

 how about:
p(s_t|distribution up to s_t-1). 

 or even 
p(s_t|distribution exluding to s_t). 

 

 

 

 reference:
Introducing DiffusionBlocks: Block-wise Neural Network Training via Diffusion Interpretation

 http://pub.sakana.ai/diffusionblocks

**[C] 2026-06-09T21:31 · v2**

"you're scoring that competition, or just regressing its shadow." 

 within one column, SDF actually ranks all (typewell, horizontal) matches and gives results in "distance form". that is why it is so powerful. 

 looks like regression, but we are actually doing ranking

**[C] 2026-06-10T05:14 · v4**

Nice work getting an SDF baseline running.

 One caution: “matches CV–LB” is useful but not a litmus test, but it is not enough to prove the implementation is correct.
e.g. A wrong local CV and a wrong LB submission can still have a similar gap.

 I would suggest checking the pipeline in stages:

 1) start with baseline submission = last tvt value: local CV =12, LB=15 (we now LB is about +2 worse than local)

2) any learning model must perform better than local cv 12 if it is correct becuase if there is no better solution it sould predict null which leads to 12

3) to check correct modeling:

a) overfit train (this is upper bound if there is no generalisation error). SDF should easily gets to 8

b) generalise validation to train. without augmentation, SDF should easily get 11+. you probably can reduce it to 9/10 with augmentation.

c) submit to LB and try to keep gap. CV/LB consistent or less than 2

**[C] 2026-06-13T03:26 · v4**

i have a feeling that the interpretation is different for different wells (hence it is mixture mode). It is not a "optimization/prediction" problem but rather predicting the geologist preference for this particular well interpretation. My experiments show that per well model generally performs better but it is too slow to run as submission.

**[C] 2026-06-13T20:24 · v3**

if you are predicting trajectories, here is an alternative formulation. very much like onion layering of the Vesuvius Challenge - Surface Detection.

 each value (or segment, e.g peak or valley) of the typewell GR is a trajectory.


## [699326] stage.1 : global search using linear prior tvt = linear(md,z)  — hengck23 5件

**[OP] 2026-05-13T15:49 · v23**

(OP本文は threads/ を参照)

**[C] 2026-05-13T17:03 · v1**

initalise with fitted line of md,z after PS and also using tvt_input. need to think of a way to make it "smooth"

**[C] 2026-05-13T17:12 · v1**

top to bottom: typewell TVT-GR after PS, typewell TVT-GS, horizontal MD-smoothedGS showing forward and reverse, horizontal MD-smoothedGS showing TVT as color, horizontal TVT-smoothedGS

**[C] 2026-05-13T17:21 · v3**

gemini suggested this but i haven't tried:

**[C] 2026-05-14T03:21 · v5**

this is why prior (constraints) is important.

 lower GR fitting doesn't mean lower T
** it is an inverse problem ! **

 You should learn the 2-parameter prior space using TVT RMSE, not GR RMSE.

 VT.


## [697300] Some question  — hengck23 2件

**[C] 2026-05-06T12:01 · v2**

interpolate nearby wells? you have to imagine you are subsampling from a big 3d geological structure. augmentation here means creating more samples (possibly virtual ones) from this big structure

**[C] 2026-05-06T12:06 · v4**

warp the GR data for both reference and input … like linear elastic transform.

 make aligned pairs reference and input to decide what kinds of noise, deformation to add


## [699883] What transformations improve TVT RMSE without breaking TVT scale?  — hengck23 2件

**[C] 2026-05-15T19:33 · v2**

You can still use GR for fitting, but the goal should be to fit the geological structure represented by the GR log, not merely the raw GR values. 

 For example, the peaks and valleys in a GR log may carry the most important geological information. They might make up only around 10% of the signal, but matching that 10% correctly can matter more than matching the other 90%.

**[C] 2026-05-15T21:13 · v3**

code and lesson (lecture notes) https://github.com/geosteering-no/inversion_school_geosteering/tree/main 

 the above answers your questions.

 1) you need to find a solution without GR first (i suggest linear prior, some public code use knn on ancc plane, the lecture suggests piecewise linear or "anything that is geologically correct", the competition host mentions about nearby wells having the same dip)

 2) then fit GR such that the resulting TVT is close to the prior (see lecture slides). Here starsteer patent suggests choosing NCC stretching and windows from some pre-defined "dips" and " large segment sizes", which is a form of constraint too. 

 in short, it is about lowest GR rmse under what constraints?

 the CNN method in the lecture note did not explicitly mnimize GR loss nor do correlation NCC, becuase the loss they minimize is TVT mse 

 The public solution did it slightly differently. instead of using these local results of GR NCC directly (or NCC-based PF/k-beams), these are fed into a model that uses them as features to predict TVT.


## [707613] PF baseline got LB 8.863 - any ideas to make it learnable with NN?  — hengck23 2件

**[C] 2026-06-11T04:10 · v4**

first you need to "measure" the performance of your current PF method:

1) probability of generating the "truth trajectory tvt" (or close to it)

e.g. you always get at least 30 "truth trajectory tvt with rmse<10" for 100% of the validation data, given at least 500 particles. 

 you always get at least 3 "truth trajectory tvt with rmse<4" for 90% of the validation data, given at least 500 particles. 

 2) rank error of your scorer.

how good your score correlates to tvt rmse? (gr rmse is not a good correlator of tvt rmse)

 
 then you can decide what to improve. here are the strategies:
1) improve generator probability
2) improve scorer ranking/correlation 
3) if you cannot improve your scorer, then improve your generator so that FP are not generated

**[C] 2026-06-11T04:20 · v1**

" I tried asking LLMs for implementation ideas, but the answers were honestly too generic and not very actionable."

 
 hello chatgpt, here is my current PF performance:

 
 probability of generating the "truth trajectory tvt"
 
 30 "truth trajectory tvt with rmse<10" for 100% of the validation data, given at least 500 particles. 
 3 "truth trajectory tvt with rmse<4" for 50% of the validation data, given at least 500 particles. 
 also i find that only 50% follows the physics constraint under the equation : …. 
 i show you show plots of results 
 
 (1) i want to increase "rmse<4" for 80%, is it feasible?
(2) how to use physics constraint for general improvement?

 waht is the estimate of gain in LB if (1) is achieved. how to test the data if (1) is achivable? ….


## [697857] Is 'Geology' feature included in actual test set?  — hengck23 1件

**[C] 2026-05-08T16:45 · v1**

not given. It could be that the ground truth is "derived from them."


## [698002] Is online learning / test-time fine-tuning allowed?  — hengck23 1件

**[C] 2026-05-16T17:55 · v0**

it should be allowed. Such methods had been used in previous kaggle competitions before.

it also includes things like

 
 finding statistic like mean, std of test data 
 creating multiple window templates for matching 
 self-supervsied learning or fine-tuning or adaptation etc


## [698282] Defintion of tvt  — hengck23 1件

**[C] 2026-05-12T03:08 · v-1**

this is chatgpt interpretation (from https://github.com/rogii-com/Python-SDK/tree/examples/tvt_rop_heatmap )

 XYZ = real spatial trajectory
GR = real log along trajectory
TVT = interpreted coordinate tied to linked typewell/interpretation


## [699207] Can a single model achieve LB/CV below 10.0?  — hengck23 1件

**[C] 2026-05-17T08:46 · v1**

my experment results: upper bound 3.5 (due to ambigous annotation). i think a good model is about 4.5. 
GBDTs is ok if the input is good. 

 but problem is not feature engineering, it is problem formulation. It is easier to work with CNN and transformer ( top k path query)


## [699289] Paradigm Shift: Why pure Tabular Models might be hitting a wall (Spatial & Sequential Context)  — hengck23 1件

**[C] 2026-05-13T22:32 · v11**

Check rogii patent on its product startsteer. Its viterbi/ beam search includes using dip equation

US20190106974A1 — “Systems and methods for horizontal well geosteering”

US20230019126A1 — “Methods for Assisted and Automated Horizontal Well Geosteering” 

 
 select big segment size. 
 select dip range. 
 select big segment. 
 select basic algorithm. 
 run through segment with identified dip. 
 calculate accuracy by K-value. 
 select best algorithm / best K-value. 
 repeat over segment sizes and dip ranges. 
 
 for segment_size in choices:
 for dip_model in choices:
 for algorithm in choices:
 project lateral log into TVT
 compare with typewell log
 score by similarity K
choose best-scoring interpretation
 
 These are the same as shown in the YouTube video the competition host introduced. The state transversal is not point by point but rather in hierarchical order: match big segments first, then reiterating by breaking big segments to smaller ones to increase matching accuracy


## [700827] Any Advice on Cross-Validation Strategy?  — hengck23 1件

**[C] 2026-05-18T19:42 · v1**

Since you can see location and number of the hidden test wells from host explanation slides, create similar validation split based on that, mimicking the test distribution


## [702449] Does anyone randomly get really bad LB score (686)?  — hengck23 1件

**[C] 2026-05-24T01:53 · v0**

did you predict unusually high values like NaN or very large numerics?


## [703344] be careful if you are using transformer and bfloat16  — hengck23 1件

**[OP] 2026-05-30T05:26 · v17**

(OP本文は threads/ を参照)


## [707915] Are Public Notebooks Overfitting to the LB?  — hengck23 1件

**[C] 2026-06-13T04:22 · v4**

note that some public notebooks may give different results if you submit multiple times due to "random seeding". This is already a warning sign that public/private score may be different


## [708167] Formation Columns Are Derived from Typewell, Not Independent 3D Surfaces  — hengck23 1件

**[C] 2026-06-14T09:41 · v1**

I wonder is the data real or synthetic?
