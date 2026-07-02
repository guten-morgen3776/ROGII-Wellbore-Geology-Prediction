# [697431] besides regression, also dwt (time warping)! 

- **OP**: hengck23 | votes 39 | comments 36 | 2026-05-06T03:38
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/697431

## OP 本文

related to geosteering. Here, given a strip of MD-GR of the horizontal well, "stretch and fold" it so that it matches the TVT-GR reference of the typewell







but, since the test and train locations are pretty close, pure regression might just also work

## コメント（全文・投稿順）

### C01 — hengck23 · v8 · 2026-05-18T14:00

surprise surprise surprise
there are only 69 unique typewells in train data

### C02 — hengck23 · v1 · 2026-05-24T13:53

(空 / 削除)

### C03 — hengck23 · v4 · 2026-05-17T21:14

suddenly, i think of folding protein solution: alphafold. here we are essentially folding the horizontal GR signal. each possible trajectory is a confomer. typewell and neigbhours GR are "binding sites". Let's called it alphaSteer

### C04 — hengck23 · v3 · 2026-05-16T01:58

Real-time forward modeling and inversion of logging-while-drilling electromagnetic measurements in horizontal wells

### C05 — hengck23 · v1 · 2026-05-18T20:03

data augmentation

### C06 — Tom · v1 · 2026-05-17T02:13

Any Physics-informed ML approaches discovered? @hengck23

### C07 — hengck23 · v5 · 2026-05-17T02:21

issue is not physics modeling. you can verify your results with forward differentiable model:

 error = observed GR - generated GR = typwell GR (torch inteploated tvt as lookup index)
 
 issue is inverse problem. many possible solutions and we have to learn the data "preferred solution" and not the best solution.

 it is like given 2 points A,B on map, predict how to get from A to B. there are some rules, but not strictly followed …

### C08 — hengck23 · v1 · 2026-05-16T18:34

neighbour can help! e,g, they tell you the range of horizontal tvt

### C09 — PatrickAIForFun · v1 · 2026-05-16T19:58

You are showing/comparing the typewell logs, correct? If yes, then this is expected an has already been found (although not shifted matches, but exact matches): https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/698449

### C10 — PC Jimmmy · v1 · 2026-05-26T15:42

If you look for shifted matches I found only 57 type wells in the entire field.

### C11 — hengck23 · v1 · 2026-05-16T02:07

https://www.rogii.com/blog/starsteer-geoassist-enhanced-eagle-ford-reservoir 
ROGII implemented StarSteer's ML-based GeoAssist to automate geosteering.

 which parts are the most and least confident? what are ML looking at?

### C12 — hengck23 · v1 · 2026-05-16T02:20

where are the typewells? how is the global dip related to the xy slant horizontal drill path?

### C13 — hengck23 · v1 · 2026-05-16T02:28

their heatmap looks very good (heatmap is some similarity between horizontal GR and reference geology?)

 

 https://www.rogii.com/blog/the-hidden-cost-of-switching-between-geoscience-tools 

how wells are planned

### C14 — hengck23 · v2 · 2026-05-17T10:00

Someone should probe the hidden typewell to see if they are offset copies of train. I think some are. If they are, you have free geology infotmation copied from train

### C15 — PatrickAIForFun · v1 · 2026-05-17T11:41

I can neither confirm nor deny with full certainty, however based on my observations and testing it also seems very likely that the hidden test set shares some typewells with the public training set.
However, apart from the geology labels of the typewell, this does not provide much more information. Furthermore ,in a real world application these topsets for the typewell would also most likely be available. Thus, this does not compromise the general goal of the competition in my opinion.

 @igorakuvaev is this intended/known?

### C16 — hengck23 · v1 · 2026-05-17T12:06

you can check the host competition PPT. he shows the hidden test well location

### C17 — hengck23 · v1 · 2026-05-17T12:07

"apart from the geology labels of the typewell, this does not provide much more information" you are wrong.
the model now become tvt = model(shared type well, known tvt, full tvt of neighbours (include site geology and gr) )

### C18 — Tom · v2 · 2026-05-17T13:47

With these information and referencing the typewells, you can even build a very strong transformer or GNN to encode them

### C19 — PC Jimmmy · v0 · 2026-05-26T15:40

hengck23 

 When you checked the ppt did you end up with 45 test well paths?

### C20 — hengck23 · v2 · 2026-05-16T01:43

related:

 related:
 https://github.com/hhschumann/LWD_inversion 

"This project aims to use gamma ray loging while drilling (LWD) measurements to invert for the position of a geologic interval relative to the wellbore"

### C21 — hengck23 · v2 · 2026-05-08T04:46

plot in 3d and it is a folding problem

### C22 — hengck23 · v1 · 2026-05-08T04:47

(空 / 削除)

### C23 — hengck23 · v2 · 2026-05-06T11:01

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

### C24 — hengck23 · v2 · 2026-05-06T03:51

https://github.com/luthfigeo/DTW-Stratigraphic-Correlation/blob/main/DTW.ipynb

### C25 — hengck23 · v3 · 2026-05-06T10:59

the trick to winning is to "somehow" reconstruct the "3d geological site" using the train AND test data, since the wells are in the same "site"

### C26 — hengck23 · v3 · 2026-05-06T10:51

(空 / 削除)

### C27 — hengck23 · v2 · 2026-05-09T18:17

deep net logit: horizontal md length x location of reference (each location is a class)

 

 training iterations of the transformer:

 
 it figures out the best way is to grow from PS? I actually expect it to find anchor points first

### C28 — hengck23 · v1 · 2026-05-09T05:43

plot of md vs dTVT

 

 

 this tells you how the ground truth is created … reverse engineering?

### C29 — hengck23 · v3 · 2026-05-09T07:49

why is dy constant? synthetic data????

### C30 — hengck23 · v1 · 2026-05-07T04:52

piece-wise fitting DTW.

 model predict (start,end, dTVT/dMD slope) for each segment.

 but i think the original DP in cost matrix is better 

 

 

 
 When the drill moves a long distance in MD / XYZ, it may still stay inside almost the same geological position. 
 That makes alignment hard because there is little “geological movement” to match

### C31 — eugene · v0 · 2026-05-07T10:59

Do I understand you method correct? 
You move a window along the hw_gr, after ps point. For each window, you find the closest window on tw_gr with DTW. Then you look at which TVT is closest to the window on tw_gr -> this TVT is predict ? I did that way, but it totaly not worked for me 🤔

### C32 — hengck23 · v3 · 2026-05-07T11:46

It is not the normal dtw. The index can be reversed depending if the drillhead is travelling upwards or downward. The noise is quite large, maybe you need to restrict to local search.

 The host post had a YouTube video link on rogii geosteer, that will clear things up

### C33 — hengck23 · v0 · 2026-05-07T12:32

@evgeny000

### C34 — eugene · v0 · 2026-05-07T13:01

Thanks for the explanation! I still don't fully understand the data yet 😬, I hope it will be more clear after watching the video you mentioned. As far as I understand, you don't use tw data? 

 The most confusing part to me the tw data. The TVT in the tw data is a monotonous straight line, although as far as I understand, when different layers intersect during drilling, the thickness of the different layers changes, and the TVT should be fluctuate 🤔

### C35 — hengck23 · v3 · 2026-05-07T13:09

You should think of it like that: reference vertical typewell has gr that encodes the geologic location called tvt. We are in horizontal well with unknown location. We want to know what is our tvt. But we have signal gr. We need to move up or down to have generate enough gr signal signature for matching reference gr to guess the tvt. Tvt is location relative to the geology layer we want to be.

### C36 — Navneet · v-1 · 2026-05-10T05:38

Cool info on geosteering @hengck23
