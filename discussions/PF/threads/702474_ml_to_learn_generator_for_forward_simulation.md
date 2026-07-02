# [702474] ML to learn generator for forward simulation

- **OP**: hengck23 | votes 26 | comments 27 | 2026-05-24T01:56
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/702474

## OP 本文

I ask chatgpt to code ML to learn generator for forward simulation (eg for augmentation or verification of solution goodness). He suggested two conditional CVAE, one for trajetory and another for GR. here are the results







not good enough yet but a good initial generator considered that i did not write any code  

the more important thing is to plot the trajectories in latent space for train and validation (and also probe hidden test)

then see if "generated train+train" covers validation (and hidden test)

## コメント（全文・投稿順）

### C01 — hengck23 · v3 · 2026-06-14T04:51

this is the magic to get lb below 7.0 (? or !)

 @tom99763 i can give below results only 10 epoch of training

### C02 — Rishikesh Jani · v0 · 2026-06-14T18:37

Nice. I experimented with krige prior a few different ways but not like this. Yours is a cleaner formulation than what I tried. My experiments regressed by 1-2 RMSE even though validation (also true + noise) looked great. Maybe the net just averaged out the noise and over-trusted the prior. Curious if you see a val -> real krige gap.

### C03 — Rishikesh Jani · v1 · 2026-06-13T15:05

This is an incredible thread. Thanks!

### C04 — SpeedSci · v0 · 2026-06-13T19:26

I'm also very much in favor.

### C05 — hengck23 · v1 · 2026-06-12T08:59

experiment on learning likelihood with and without noise modeling

### C06 — hengck23 · v1 · 2026-06-11T17:50

i realise that both projections "from typewell to horizontal GR" and "from horizontal to typewell GR" have different information to score the goodness of a candidate TVT.

### C07 — hengck23 · v2 · 2026-06-11T18:46

plot from public-code PF results. high rmse run can be identified as "unordered, headless" plan

### C08 — hengck23 · v0 · 2026-06-11T20:10

chatgpt has an interesting solution

### C09 — Tom · v1 · 2026-06-12T02:41

well, when you posted this I was just working on this solution. Literally the same.

### C10 — hengck23 · v1 · 2026-06-10T01:22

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

### C11 — hengck23 · v3 · 2026-06-10T06:35

i thought the samples may be confusing one another. so i did another example to simulate only one sample per net.

 

 

 this is probably the limit when no noise modeling is used.

### C12 — hengck23 · v2 · 2026-06-11T01:40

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

### C13 — hengck23 · v1 · 2026-06-09T21:11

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

### C14 — Philippe Lonjoux · v0 · 2026-06-11T09:36

Thanks for sharing the full thread — it was genuinely insightful to follow the progression from CVAE to piecewise-linear planes, and then to the linear-plane oracle. The point about GR only giving a slight directional push really shifted how I’m thinking about the problem.

 I had two questions I’ve been mulling over, in case you or others exploring this have thoughts:

 First, about horizon limits. The linear plane oracle gets down to 4.82 ft on validation, and the piecewise-linear version clearly adds flexibility for more complex geology. But where do you expect this approach to start breaking down? For example, with very long laterals, wells that cross formation tops, or areas with strong local dip variability? Also, when you look at train-set validation, does the optimal-plane RMSE show a long tail? And if so, do those harder wells share any common traits?

 Second, on data augmentation. This may be a naive idea, but since the plane search generates physically consistent (TVT, GR) candidates with known RMSE to ground truth, could it also be used as a data augmenter? For instance: sample plane parameters → generate TVT → derive GR via typewell interpolation → train a model on these synthetic pairs. Your code snippets seem to point in that direction. Have you tried running this end-to-end, and if so, was the main limitation the gap between synthetic and real GR noise?

 Thanks again for putting this together — it’s been very helpful.

### C15 — hengck23 · v0 · 2026-06-11T10:05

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

### C16 — Philippe Lonjoux · v0 · 2026-06-11T11:52

Thanks for the detailed reply — this clarifies a lot, especially the experiment breakdown and the focus on max RMSE as a way to enforce a strong prior.

 Quick follow-up on the noise modelling: have you seen simpler residual approaches (e.g., observed GR minus interpolated GR) recover part of the sim-to-real gap, or does it really require something like diffusion to get close to oracle performance? I’m trying to gauge whether augmentation is already useful on its own, or mostly once the noise model is in place.

### C17 — hengck23 · v1 · 2026-06-09T10:59

i make a unet to predict sdf. the training data are actually validation samples with simulated TVT (by samping) and simulated GR (by interp). Then the trained model is tested on actual GR(form csv) and measured against the truth TVT (from csv)

 

 sampling tvt for training

red: all train tvt (later i use x1.5 to create more candidate tvts so that we have larger tvt max- tvt min range)

black: sample truth tvt 

 

 example of top sampled tvt and truth tvt

### C18 — Tom · v4 · 2026-06-09T11:49

Share my results:

### C19 — hengck23 · v1 · 2026-06-09T21:03

Thanks. this is the power of CNN. global optimization. and the power of training 

 i think you can get better results with dz constraint (i.e. physics modeling). i am still figuring out physics-constrained SDF CNN 

 try recover tvt from inverting sdf and train with loss = rmse( recover tvt , truth tvt). maybe further improve.

 the largest rmse error has OOD trajectory (usually largest tvt max min range). Augmentation can take care of that?

### C20 — hengck23 · v1 · 2026-06-08T20:19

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

### C21 — hengck23 · v0 · 2026-06-08T20:34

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

### C22 — hengck23 · v1 · 2026-06-08T07:21

you actually have both forward and backward physics models!

### C23 — Kuni05 · v0 · 2026-06-08T23:56

Hi！ I have read your idea in other discussion, but backward model is little useful in my model (Using the public LB as a reference), very small improvements even the RMSE increased. But in local test data（the 3 wellbores） is significant. So how do you think about it? (Thanks and waiting for your reply)

### C24 — hengck23 · v1 · 2026-06-08T06:31

any advice from geological experts on how to generate a synthetic gr log?

### C25 — MT · v0 · 2026-06-14T20:02

@hengck23 I'd love to meet you in person one day and see how that brilliant mind works up close! Thank you; your contributions are always top-notch!

### C26 — hengck23 · v0 · 2026-06-14T07:54

you can also think of it as anchoring on well z, with additional z-to-geo-plane gap prior. anchoring at geo or wellz works if you can ensure that max rmse is within a good value

### C27 — hengck23 · v0 · 2026-06-11T11:12

1d unet diffuser (PDDM) 

 let observed gr = simulated gr + noise. simulated gr = inter(tvt candates, typewell gr and tvt). noise = observed gr - simulated gr. Then noise model is noise = DPPM( simulated gr ) and simulated gr + noise is augmentation and used for training scorer or predictor. results:

 top: black=simulated gr, red = observed gr from csv (smoothed) 
2nd row: red = observed noise =observed gr - simulated gr, orange = generated noise from DPPM

next row: black=simulated gr, orange = observed gr + generated noise
