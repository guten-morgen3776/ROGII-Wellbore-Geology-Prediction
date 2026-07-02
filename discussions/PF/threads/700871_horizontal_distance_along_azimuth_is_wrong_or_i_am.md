# [700871] Horizontal distance along azimuth is wrong, or I am wrong?

- **OP**: Dmitry Stadnik | votes 5 | comments 3 | 2026-05-18T09:37
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/700871

## OP 本文

I have 2 questions:



Why is it in meters on png and pptx while every other length/depth is in ft?

I'm trying to calculate departure (horizontal distance, D) from MD (measured depth) and TD (true depth).
The formula I'm using is:
D = sqrt(MD ^ 2 - TD ^ 2).
For the well 000d7d20 I see that D is in range 7000-14000 ft, while on png it's in range 0-5000 m (lower left chart). This is impossible: 5000 m is 16404.2 ft, which is very close to MDmax (total measured depth) of that well (16744 ft) - if that would be the case the well should go horizontal right from the surface.
Is my calculation incorrect?


The first image is my chart, the 2nd is the one from provided png.

## コメント（全文・投稿順）

### C01 — Dmitry Stadnik · v1 · 2026-05-19T05:10

My calculation was indeed wrong - the departure (horizontal projection of well's trajectory) must be calculated as cumulative sum of departures at each datapoint:

 well_data['dMD'] = well_data['MD'].diff() 

 well_data['dZ'] = well_data['Z'].diff() 

 well_data['dDeparture'] = np.sqrt(well_data['dMD'] ** 2 - well_data['dZ'] ** 2) 

 well_data['departure'] = well_data['dDeparture'].cumsum() 

 With that calculation I get proper number 5000 for the well, and I assume the units m were in png and pptx by mistake.

### C02 — konwarsky · v0 · 2026-06-13T12:58

Could you please explain the azimuth angle calculation given the data.
I am unable to get the exact 86.5 Degree single number.

### C03 — (deleted) · v0 · 2026-05-18T15:50

(空 / 削除)
