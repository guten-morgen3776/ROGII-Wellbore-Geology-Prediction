# [704839] When will Typewell data generated?

- **OP**: doteeee | votes 5 | comments 5 | 2026-06-06T14:27
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/704839

## OP 本文

I understood, logs from Horizontal well got generated from while drilling. As the drill starts vertically and move horizontally, we can get information regarding geological formation across.
Logs generated -&gt; coordinate(x,y,z)  and GR , TVT 

But  i am not able to understand when will Typewell information will get generated. Require some clarification regarding this, to understand if GR, TVT from typewell can be better used relate to TVT of horizontal well.

Thanks

## コメント（全文・投稿順）

### C01 — PC Jimmmy · v4 · 2026-06-06T16:22

Vertical type wells exist before the drilling starts - so full data set should be present at test when the scoring run starts. 

 There are a limited number of different vertical holes in the train data - I have found that 57 wells can represent all the typewells for the 773 horizontals. Would not be surprising to me that the test wells will use these existing verticals, but have made no attempts to confirm that. As I found the 57 number it was also apparent that the vertical hole locations will not be a consistent distance or direction from the horizontal well, so TVT quality will vary with that distance variation.

### C02 — doteeee · v0 · 2026-06-06T17:30

thanks, @pcjimmmy . so the typewell are the vertical drilling happened somewhere near to horizontal well even before work starts to estimate the geology. is my understanding correct?

### C03 — PC Jimmmy · v3 · 2026-06-07T02:05

Yes - some of them also would be capable of oil or gas if the layer thick enough or perhaps some lease issues preventing the folks from going horizontal, but generally low ROI to drill them. So my finding only 57 unique seems reasonable, and probably on the high side. I think the host has mentioned in a post someone that some might be synthetic (not the word he used).

### C04 — PC Jimmmy · v3 · 2026-06-07T02:11

"pseudo-typewells" is the term used rather than synthetic.

### C05 — doteeee · v0 · 2026-06-07T04:02

thank @pcjimmmy , will go through refered post
