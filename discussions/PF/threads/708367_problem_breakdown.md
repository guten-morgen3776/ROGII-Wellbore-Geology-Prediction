# [708367] Problem Breakdown

- **OP**: Tabish Shah Mohsin | votes 25 | comments 28 | 2026-06-15T09:39
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/708367

## OP 本文

Original source: zacchaeus



Modern drilling is a remote-controlled, blindfolded 3D underground navigation. Modern rigs use steerable drill bits.

A "horizontal well" starts by drilling vertically, but then gets curved and is maintained horizontally into the most oil yielding layer. Keeping the TVT constant. (Z may change)

Hence an L-Profile., also called as a Horizontal Well. Video on Profiles.

Data is such that the layers including the ground surface are exactly parallel surfaces.


Almost parallel planes.

Goal: Maintaining TVT to be constant. (Geosteering)

Current Objective: Making a model for predicting current TVT.

The Drill Bit has a Gamma Ray (GR) tool/sensor. Different rocks naturally emit different amounts of radiation (Gamma Rays).


For example, "Shale" (which holds oil) emits high gamma rays, while "Limestone" emits low gamma rays.

A type well csv, is basically a lookup where GR vs TVT is mapped for a place.


As found later, many wells share the sub sequence of a common type well.

Everything meassured from sea level is -ve.

## コメント（全文・投稿順）

### C01 — Rahul Mishra · v-1 · 2026-06-30T04:31

It's helpful but if someone can share their analysis code for a deeper understanding, that'd be great.

### C02 — Georgy Mamarin · v0 · 2026-06-30T12:11

The thing that helped me most here was splitting the error into two parts before modeling anything. There's a recoverable part: a per-well offset (pinned at the heel) plus a piecewise dip you read off the typewell by matching GR — that's most wells, and it gets you a long way. Then there's an irreducible part: on a minority of wells the datum is bimodal (the rhythmic bedding lets the GR line up at two depths a bundle apart), and there the best you can do is hedge, not commit. Tabish's breakdown above — the typewell-as-lookup and the piecewise "parallel jagged lines" — is exactly where that recoverable/irreducible split falls out.

 I worked it through end to end with the measurement cells left visible if you want to audit each step: where the ROGII error is recoverable vs irreducible .

### C03 — Rahul Mishra · v0 · 2026-06-30T13:18

Thanks George, I'll surely look into it and comment again incase I needed your sharp analysis.

### C04 — Georgy Mamarin · v0 · 2026-06-27T08:43

Following up on the GR-rotation thread above (Shrey's catch that the sensor rotates, and MY0705's point that the FFT rotation frequency is a denoising lever). I tested whether the denoise actually helps downstream. It does, but only a little: on a datum-localization check (does the GR/typewell misfit put its global minimum at the true TVT?), a plain rolling-median low-pass on GR (a crude stand-in for a proper rotation notch) moves localization from ~80% to ~84%. So MY0705's noise-reduction point shows up in the numbers, not just in theory. I haven't run a real FFT notch; it might do a bit more, or that +4 points may be most of what's there. The GR/typewell + piecewise-dip framing is what the rest of this rests on.

### C05 — Shrey Gandhi · v5 · 2026-06-17T15:34

And I think the GR sensor is rotating too.

### C06 — Tabish Shah Mohsin · v4 · 2026-06-17T16:54

I would really like to understand and verify this. What specific observations made you believe that it could be rotating?

 Edit: You seem to be exactly right!

### C07 — MY0705 · v2 · 2026-06-19T02:06

Indeed, we can see that the values ​​are higher at low frequencies! If there is a layer with a high GR value below, and the upper layer is also high, the GR value will increase each time the GR rotates, and this will be reflected as the frequency of the sensor's rotation. This might possibly be useful for noise reduction in the GR.

### C08 — Shrey Gandhi · v0 · 2026-06-19T02:49

@tabishmohsin This is a good plot. How did you produce it?

### C09 — Tabish Shah Mohsin · v1 · 2026-06-19T08:22

The exact code @shreygandhi :

 import numpy as np
from scipy.fft import fft, fftfreq

valid_gr = hw['GR'].interpolate().values 

N = len(valid_gr)
spacing = 0.10

yf = fft(valid_gr)
xf = fftfreq(N, spacing)[:N//2]

plt.figure(figsize=(10, 4))
plt.plot(xf[10:], np.abs(yf[10:N//2])) 
plt.title("FFT of Gamma Ray Signal")
plt.xlabel("Frequency (Cycles per Foot)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.show()

### C10 — Simon Beck · v0 · 2026-06-18T23:32

@shreygandhi this is very powerful insight. Thx.

### C11 — Shrey Gandhi · v0 · 2026-06-19T02:44

Is it? How did you use it?

### C12 — CoreyJamesLevinson · v1 · 2026-06-20T20:03

Can you help me understand? If we are given the well path X, Y, Z then why do we even need to predict TVT? Can't we just track it based on the difference of the Z-value from the last known Z-value and from that measure TVT? Or is it because the thickness of the target layer changes as we drill through it?

### C13 — PatrickAIForFun · v3 · 2026-06-21T04:23

TVT is somewhat of a misnomer here because it is not the "thickness" of a layer but rather the vertical distance to some geology layer border which is set as the reference. This competitions data assumes that then all layers beneath are parallel and constant thickness per well. Thus the goal is more or less to predict the geological layer strucutre/dip.

### C14 — Tabish Shah Mohsin · v3 · 2026-06-17T16:44

Simply Submitting the last available input TVT gives 15.883 on L eader B oard.

### C15 — Tabish Shah Mohsin · v3 · 2026-06-16T15:36

Data Inconsistencies:

 
 
 
 Well Names 
 Reason 
 Remark 
 
 
 
 
 059c8f24, 14ab73fb, eba6605e 
 Δ TVT is abrupt 
 Single row in each TW 
 
 
 1b1eba53, d7eb0be8, 81bf5923, 4c2208f5, 03a935ae, 727a3a10, a8ed028a 
 Empty ANCC 
 Whole column in HW 
 
 
 9dfff011 
 Empty EGFDL 
 Whole Column in HW 
 
 
 03a935ae, 1b1eba53, 4c2208f5, 4f3eb9e9, 727a3a10, 78a4a386, 81bf5923, a8ed028a, d7eb0be8, 5d7198fd, 6e9ccd38 
 Missing ANCC 
 in TW 
 
 
 86454a6f 
 Missing ANCC, ASTNU 
 in TW 
 
 
 0bbf5e67, 2cee0cba, 353e5502, 4f4ac5ce, 5aef5c6c, 5eae34a8, 99529c45, a87433c9, d60430e6, d00e7eb9, d90aa14c 
 Missing BUDA 
 in TW

### C16 — Reda Mountassir · v1 · 2026-06-17T14:54

Thanks for sharing this explanation, it really helped!

### C17 — Tabish Shah Mohsin · v0 · 2026-06-17T16:42

You're welcome, glad I could help.

### C18 — Tabish Shah Mohsin · v3 · 2026-06-15T09:40

Provided:

 
 Type Well: A master map of gamma-ray signals vs TVT. 
 GR - Gamma Ray : Gamma Ray signal values sensed from the drill bit. 
 WELLNAME - Unique identifier for the well. 
 MD - Measured Depth (ft): Total length of all the pipe currently in the hole (Curve's Perimeter). 
 X , Y , Z - Treat them as standard 3D Cartesian coordinates (ft). (Global Reference) 
 ANCC , ASTNU , ASTNL , EGFDU , EGFDL , BUDA - Predicted depth of different types of layers. 
 For the XYZ at what depth is the depth of the directly above ANCC : Check the value of ANCC for that row. 
 Only in the training data. 
 TVT_input - Some initial values of TVT. 
 
 To Predict:

 
 TVT : True Vertical Thickness 
 Vertical: Along Gravity. 
 A loosely used term in the oil industry. Doesn't mean this. 
 Here, it means the depth of the drill bit from the ground surface. 
 Know that ground surface isn't perpendicular to Z. 
 
 Nothing to do with TVT but a video on horizontal well.

### C19 — Evdilos_Ikaria · v2 · 2026-06-17T04:13

You made perfectly clear what TVT means.!!

### C20 — Tabish Shah Mohsin · v0 · 2026-06-17T16:43

Happy to clarify!

### C21 — Tabish Shah Mohsin · v1 · 2026-06-15T10:00

Type wells are divided into distinct groups, all of which are subsequences derived from a single master sequence.

### C22 — Andrey Chankin · v1 · 2026-06-17T21:09

hi @tabishmohsin , could you explain how did you find it?

### C23 — Tabish Shah Mohsin · v4 · 2026-06-18T05:05

The ks are same for these wells. Meaning if you get |ASTNL| + TVT - |Z| for a hw csv, you can see it to have the same value for the expression for the entirety of that hw. This value repeats over these wells.

 Also you can do sequence/signal matching in tw to obtain this. You can also consider that TVTs have different intervals in tw.

### C24 — Andrey Chankin · v2 · 2026-06-18T20:29

The ks are same for these wells. Meaning if you get |ASTNL| + TVT - |Z| for a hw csv, you can see it to have the same value for the expression for the entirety of that hw. This value repeats over these wells.

 Also you can do sequence/signal matching in tw to obtain this. You can also consider that TVTs have different intervals in tw.

 
 do you mind sharing the code?

### C25 — Tabish Shah Mohsin · v0 · 2026-06-19T08:34

The code might not be worth sharing, I used an LLM to produce it. I wrote that comment just to include it for those who are just starting and would like to read what I have been able to make out of the problem.
Moreover others have reported in their discussions that they have been able to reduce type wells in less than 72 classes.

 Thank You for the comment!

### C26 — Tabish Shah Mohsin · v2 · 2026-06-19T09:40

It was also found that the png files share the name of the type wells and there are about 57 such type wells.

### C27 — Tabish Shah Mohsin · v0 · 2026-06-16T15:28

Host's confirmation for "pseudo-typewells." 

 You can find a bunch more confirmations here.

### C28 — (deleted) · v0 · 2026-06-23T11:59

(空 / 削除)
