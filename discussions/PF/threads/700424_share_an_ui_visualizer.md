# [700424] Share an UI visualizer 

- **OP**: Tom | votes 77 | comments 63 | 2026-05-17T12:47
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/700424

## OP 本文

Feel free to use it: https://github.com/tom99763/rogii-viewer  

And some EDA &amp; directions in attachments. I suggest people to read glossary.html first to clarify some confused definition. 

I really like this explaination about TVT:

Analogy: TVT is the “floor number” in a geological building

Imagine the geology as a completed high-rise building, where each floor represents a different rock layer (ANCC, Austin Chalk, Eagle Ford, Buda, etc.).

Typewell = the elevator shaft: it goes vertically from the top floor to the basement, recording “the GR at this layer is X” as it passes through each floor.
Horizontal well = a person walking inside the building:  moving along the hallway of a certain floor, sometimes going up or down between floors.
TVT = which floor is this person currently on?


Update GR Mismatch Visualizer

## コメント（全文・投稿順）

### C01 — Tom · v2 · 2026-06-12T12:59

Even though this was 5 years ago, I try seasonal trends again.

 https://www.kaggle.com/code/tom99763/tensorflow-probability-inference?kernelSessionId=79007085

### C02 — Tom · v0 · 2026-06-12T15:12

(空 / 削除)

### C03 — hengck23 · v4 · 2026-06-13T03:26

i have a feeling that the interpretation is different for different wells (hence it is mixture mode). It is not a "optimization/prediction" problem but rather predicting the geologist preference for this particular well interpretation. My experiments show that per well model generally performs better but it is too slow to run as submission.

### C04 — hengck23 · v3 · 2026-06-13T20:24

if you are predicting trajectories, here is an alternative formulation. very much like onion layering of the Vesuvius Challenge - Surface Detection.

 each value (or segment, e.g peak or valley) of the typewell GR is a trajectory.

### C05 — hengck23 · v5 · 2026-06-03T23:52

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

### C06 — Tom · v5 · 2026-06-03T12:58

Explaination about current trick and physical meaning in attachment

 And is it possible to do point sampling instead and making model predicting point connections. Just initial thoughts.

### C07 — Tom · v5 · 2026-05-27T13:06

Working on Neural SDE now. I discover that forward-stepping curriculum can make it start to learn.
This is really badass.

### C08 — Tom · v3 · 2026-05-23T05:48

Share another approach: curvature integration with teacher forcing warm start

### C09 — Tom · v3 · 2026-05-23T01:45

Sharing a diffeomorphic warping approach from my vesiuvius challenge solution. (Warp from a flat line instead

### C10 — Tom · v1 · 2026-05-23T02:03

So, building on Giba’s last-value baseline , a promising next step is to predict the direction at each MD position using sign(x), and then iteratively refine the correction magnitude over N steps.

### C11 — Tom · v2 · 2026-05-23T02:08

(空 / 削除)

### C12 — hengck23 · v2 · 2026-05-23T03:18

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

### C13 — Tom · v2 · 2026-05-23T11:40

Now I develop a piecewise correction model by defining multiple pieces using two split points, t1 and t2, along md.

 A piece is defined as:

 $$
piece =
sign(correction_{t1}^{oof} - model_{t1}^{oof})
\times
sign(correction_{t2}^{oof} - model_{t2}^{oof})=-1
$$

 The idea is to partition the space according to whether the correction directions are consistent between the two split points.

 If the correction direction or magnitude inside a piece is incorrect, the model learns an adjustment term of the form:

 $$
sign(\alpha)\cdot |\alpha|
$$

 Here, sign(alpha) controls the correction direction, while |alpha| controls the correction magnitude.

 This allows the model to learn localized residual corrections in a piecewise manner.

### C14 — Tom · v4 · 2026-05-23T14:01

Probabilistic modeling is shining (No GBDT, finish in 20min)

### C15 — Tucker Arrants · v8 · 2026-05-23T19:00

~1.2 ft behind you with simple UNet model. No physics constraints yet.

 Pre-training on synthetic wells gave a decent boost…

### C16 — Sangram Patil · v2 · 2026-06-06T17:22

How are you using the 2D U-Net? My input is [B, C, H, W] and the output is [B, H, W] , but the model isn't performing well. I can't get the FT score below 14 no matter what I try. Do you have any suggestions?

### C17 — Tucker Arrants · v1 · 2026-06-08T02:15

Your output has the right shape. Ask yourself what each of the H rows along a single column is competing to be and whether you're scoring that competition, or just regressing its shadow.

 Look at what you're not feeding it that you already have. Review what Hengck is doing for a concrete example.

### C18 — hengck23 · v2 · 2026-06-09T21:31

"you're scoring that competition, or just regressing its shadow." 

 within one column, SDF actually ranks all (typewell, horizontal) matches and gives results in "distance form". that is why it is so powerful. 

 looks like regression, but we are actually doing ranking

### C19 — Sangram Patil · v2 · 2026-06-10T05:00

Thanks, guys, @tuckerarrants and @hengck23 . I'm still confused about most parts, so I've been using Claude and Gemini to help me understand them. At least I managed to build an SDF baseline that matches the CV-LB.

 https://www.kaggle.com/code/sangrampatil5150/lb-15-41-cnn-sdf-train 

 If you have any suggestions for improving the current pipeline, it would be a huge help. Thanks!

### C20 — hengck23 · v4 · 2026-06-10T05:14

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

### C21 — Tucker Arrants · v3 · 2026-06-10T05:40

Good start - keep trying and lean on the LLMs. It took me a little to get mine running, but it will give you a very good understanding of the problem / data once you do. I think there are a lot of approaches for this competition, so enjoy and be creative with your modeling.

### C22 — hengck23 · v5 · 2026-05-18T20:11

https://youtu.be/VgzFt7xknGo?si=rwz9Kv2oi3ZwniBE 

 time 27:50 shows (results? or the infrence process?) ROGII automatic alignment and segmentation

### C23 — Tom · v3 · 2026-05-21T16:35

about fourier formation perspective on this problem

### C24 — Tom · v3 · 2026-05-20T15:13

On DTW inverse problem in the wavelet domain

### C25 — hengck23 · v0 · 2026-05-20T18:23

in the typewell GR domain would be better?

### C26 — Gaurav Rawat · v0 · 2026-05-23T15:10

Did dtw work for you

### C27 — Tom · v3 · 2026-05-19T11:04

Update: 

 Baysian Physical-informed SegFormer got very good result. (0.94 cv score)

 
 
 
 Fold 
 baseline (077o) 
 soft_seg input (077q) 
 Δ q-o 
 bpinn (077bpinn) ⭐⭐ 
 Δ bpinn-q 
 
 
 
 
 1 
 9.45 
 9.18 
 −0.27 
 9.18 
 −0.00 
 
 
 2 
 10.73 
 10.43 
 −0.30 
 9.79 
 −0.64 ★ 
 
 
 3 
 9.44 
 8.68 
 −0.76 ★ 
 8.45 
 −0.23 ★ 
 
 
 4 
 11.39 
 10.48 
 −0.91 ★ 
 10.13 
 −0.35 ★ 
 
 
 5 
 10.45 
 9.58 
 −0.87 ★ 
 9.35 
 −0.23 ★ 
 
 
 Overall 
 10.32 
 9.70 
 −0.63 
 9.40 ⭐⭐ 
 −0.30 
 
 
 LB 
 10.576 ✓ 
 TBD 
 – 
 TBD 
 – 
 
 
 
 It can formulate measurement equations to constrain the neural network through probabilistic modeling. I believe this could push the limits of GBDTs.

### C28 — hengck23 · v3 · 2026-05-19T11:17

If you consider just gr fitting aline, transformer is clearly better. Current notebook has better results because it is a fusion of multiple methods.

 You should analyse 1. Comparison with last value baseline( and public plane fitting baseline) 2. Normalised rmse ( ie divided by std if signal) 3. Error coming from well that is not sharing common vertical well? There are only about 69 unique vertical wells.

 If baseline is better than the worst cases, constraint to baseline should help

### C29 — hengck23 · v1 · 2026-05-19T13:11

you can try to add the following to the transformer as features, it should improve results by 1~2

 
 shared common typewell id 
 x,y,z, amz, inc 
 plane z sampled from fitted geology plane ancc, buda , etc …. 
 different sommon filter 
 drop segment in training 
 
 in alphafold there is MSA template matching to guide protein folding. in theory all neighbour wells can be used as template and input to transformer

### C30 — Simon Beck · v0 · 2026-06-21T08:23

@hengck23 now this is gold. i shoulde try it. thx

### C31 — NobelK · v0 · 2026-05-21T18:08

That's amazing!!
How is this learning being done?
I'm very curious about the details.

### C32 — Tom · v4 · 2026-05-18T09:11

I made a NN-based approach with some probabilistic modeling similar to @jeroencottaar Yale/UNC-CH solution. I haven't submitted yet but it seems a good direction.

### C33 — PatrickAIForFun · v3 · 2026-05-18T12:54

When you say similar to Jeroen's solution, do you mean you actually modelled a prior and are optimizing the TVT math to minimize some measruement of mismatch between the TVTs? If yes, this is highly interesting, but I don't see how a CNN would fit into this.
What am I missing or are you willing to share more?

### C34 — Tom · v4 · 2026-05-18T13:16

Yes, I’ve actually built few priors and have been working on minimizing several measurements. I’ll release it once I have more completed experiments and the full map is built.

### C35 — hengck23 · v3 · 2026-05-18T13:23

", but I don't see how a CNN would fit into this" . put your prior in the loss: 

 loss = regression loss + classification loss + "too different from the prior loss" 

 if you use probability:

too different from the prior loss = P( solution not drawn from prior disturibution) 

 if you assume Gaussian, then it is related to "distance from prior solution"

 
 similarly, if you use physics or geology equations (as prior), then it is
loss = regression loss + classification loss + "much much the solution follows physics equations" 

 
 if there is prior or physics, maybe predict residual is easier: solution = residual + prior

### C36 — Tom · v1 · 2026-05-18T13:36

I use this package: https://docs.pyro.ai/en/stable/

### C37 — hengck23 · v3 · 2026-05-17T15:26

U can add following to cnn feature:

 
 Self correlation, good for identifying moving reverse 
 Neighbouring well correlation

### C38 — Tom · v3 · 2026-05-17T13:37

This plot seems showing a hidden insight

### C39 — hengck23 · v4 · 2026-05-17T15:33

Normal dtw assume monotonic seq and cannot match reverse index, so be careful if you use it.

### C40 — Tom · v2 · 2026-05-22T00:55

single bpinn reach 9.+ lb

### C41 — Gaurav Rawat · v1 · 2026-05-22T03:25

Super what CV you getting ?

### C42 — Tom · v0 · 2026-05-22T03:36

9.62 cv score

### C43 — Gaurav Rawat · v0 · 2026-05-22T21:20

ahh awesome cv GBDTs are bit worse ,,,

### C44 — Tom · v2 · 2026-05-19T07:53

Soft input segment worked. Just reach 0.97 overall CV with SegFormer. 

 
 
 
 Fold 
 baseline 
 soft_seg input 
 Δ 
 
 
 
 
 1 
 9.45 
 9.18 
 −0.27 
 
 
 2 
 10.73 
 10.43 
 −0.30 
 
 
 3 
 9.44 
 8.68 
 −0.76 ★ 
 
 
 4 
 11.39 
 10.48 
 −0.91 ★ 
 
 
 5 
 10.45 
 9.58 
 −0.87 ★ 
 
 
 Overall 
 10.32 
 9.70 ⭐ 
 −0.63 
 
 
 LB 
 10.576 
 ?

### C45 — hengck23 · v2 · 2026-05-19T06:32

Azimuthal LWD Data Interpretation for UBCTDGeosteering Using a Physics-Informed Neural Network
 https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6000576 

 

 "stay / steer_up / steer_down" this could be signed dip (-1,0,+1)

### C46 — Tom · v1 · 2026-05-19T07:01

I think there's a opportunity to add some physical constraint in each segments for special behavior. Like controlling the curvature.

### C47 — Tom · v1 · 2026-05-19T07:30

(空 / 削除)

### C48 — hengck23 · v1 · 2026-05-20T00:44

if you can set some equations on

 forward GR = F.interpolate (predict_tvt, typewell_tvt, typewell_GR)

besides l2 loss, how to compare forward GR and observation horizontal GR

or 

forward geological formation = func(TVT, ...)

### C49 — hengck23 · v2 · 2026-05-18T14:06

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

### C50 — Tom · v4 · 2026-05-19T05:47

This is what a casual segformer can achieve for me now

### C51 — Mohit · v0 · 2026-05-19T19:17

even that much is good

### C52 — Gaurav Rawat · v0 · 2026-05-20T02:00

Thats great

### C53 — hengck23 · v2 · 2026-05-18T12:01

maybe this is useful for 
you: https://www.youtube.com/watch?v=fEf6i2A0jdo 

 https://www.youtube.com/watch?v=vQDbKR3NAlM 

 check the lecture from 00 to 05 etc

### C54 — Gaurav Rawat · v2 · 2026-05-18T00:48

love the eda via claude here very nice to understand the comp ..

### C55 — Tom · v3 · 2026-05-18T01:51

This comp is really complicated. There are many details haven't been coveraged

### C56 — hengck23 · v3 · 2026-05-18T05:09

one of the few competitions left that humans must do the problem definition first before applying agent optimization

### C57 — Tom · v1 · 2026-05-18T05:30

Turning "plan mode" in Claude and carefully define the problem by myself worked well for me.

### C58 — Tom · v3 · 2026-05-18T06:12

Workflow (every new experiment):

 
 Restate the geological problem
(physical reality + constraints + signals) 
 Abstract it into a mathematical problem
(alignment? inpainting? inverse problem? assignment? consensus?) 
 Map each domain concept to a model component 
 Explore multiple reasonable formulations in parallel 
 Only implement after the formulation is finalized

### C59 — Gaurav Rawat · v0 · 2026-05-18T14:21

I try to do nowadays grill me for it to also grill before advising ..

### C60 — Durga Kumari · v-1 · 2026-05-18T15:06

This is incredibly helpful, especially the TVT analogy.

### C61 — Mohit · v-1 · 2026-05-18T14:20

Great work out there also how is nn aproach used here?

### C62 — Navneet · v-1 · 2026-05-18T07:57

Cool UI visualizer @tom99763

### C63 — (deleted) · v0 · 2026-05-17T19:12

(空 / 削除)
