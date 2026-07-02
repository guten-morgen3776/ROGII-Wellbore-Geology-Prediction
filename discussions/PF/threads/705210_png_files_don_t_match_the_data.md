# [705210] PNG files don't match the data

- **OP**: MichaelB | votes 15 | comments 12 | 2026-06-09T02:41
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/705210

## OP 本文

Others have observed that the PNG (and PPTX) show meters instead of feet (https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/700871 and https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/703534) but that's not the only difference I'm seeing.

1) The PNG files show 57 unique Typewell numbers, but there are actually 752 unique {well}__typewell.csv files in train. To take just one example, wells 0dd99dc5 and 028d7b28  have typewell.csv files of lengths 1992 and 1774 respectively (and different values in them), but their PNGs both show Typewell20001. Most of the images showing the same typewell are not in fact the same typewell in the data. Additionally, 21 wells shown as having different typewells in the PNGs actually have duplicate typewell.csv files in the data. Total mismatch.

2) The "TVT plot (last 200 FT)" in the PNGs do not in fact correspond to the last 200 feet (or the last 200 rows, or anything else I can make sense of) in the well data we've been given. For example, for well 101a1281a the provided chart goes from like 11070 to 11270. Or for well 0a57a29c, the provided chart goes from 11015 to 11210 instead of 11195.40.

3) The charts show different values than what we have. I wrote some code to extract all the structured data from the PNG files (including Typewell and Azimuth), and duplicate the PNG visualizations as best I could. To take just one example, compare the attached image for well 0a57a29c with the 0a57a29c.png we've been provided. Ignoring minor cosmetic differences (fonts, legend placement, the omitted "GR range: 0-200" label) there are still differences. For example, the TVT plot in the original PNG we were given keeps going beyond the data in our 0a57a29c__horizontal_well.png, and the GR values for the horizontal well in the last 200 ft plot don't seem to line up either. The initial dips in the Well Path Projection chart are not quite the same (I'm using the same formula for Horizontal Distance that Dmitry Stadnik computed in https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/700871)

4) All the PNGs show "GR range: 0-200" but 2047 GR values in the provided horizontal well data files are &gt; 200.

## コメント（全文・投稿順）

### C01 — PC Jimmmy · v4 · 2026-06-09T15:21

Did you look at data values for the two wells in your first comment - 0dd99dc5 and 028d7b28 - I am betting that with a little lag (109 feet or so) you can see they are the same hole. 

 I also wrote some code - I found I could fit all 773 typewells into the 57 listed on the presentation pages but did have some small gaps on over couple of dozen that might make them look unique. (and one with a huge gap that I accepted - 20028)

 I chose to stack all 27 files that claimed 20001 and than remove duplicates to get to my 20001 typewell.

### C02 — PC Jimmmy · v2 · 2026-06-09T15:48

(空 / 削除)

### C03 — PC Jimmmy · v0 · 2026-06-09T16:58

(空 / 削除)

### C04 — PC Jimmmy · v1 · 2026-06-09T17:07

If you plot the wells that tie to 20001 you might start getting nervous about the value of the type well depending on it's location. For sure in the upper right corner of the plot there would be ZERO economic reasons to drill multiple type wells in that tight bunching of horizontals.

 The couple of wells in the lower left would seem to benefit from a type well. 

 I actually think that 57 typewells are more than what the real world drilling saw for this field and that a decent number of the typewells were created for this data set.

### C05 — PC Jimmmy · v0 · 2026-06-09T17:11

(空 / 削除)

### C06 — PC Jimmmy · v2 · 2026-06-09T17:13

This is my personal favorite - no way in heck that all these wells were drilled using the 20016 typewell. IMO most would have been drilled using data from an older adjacent horizontal.

 The piece of missing data I would love to have is the start and end date of drilling for each of the 773 wells along with the typewell drill dates.

### C07 — MichaelB · v1 · 2026-06-09T20:11

Thanks, these are good insights. I'll dig in more. I was just doing a naive comparison.

 
 I actually think that 57 typewells are more than what the real world drilling saw for this field and that a decent number of the typewells were created for this data set.

 
 I agree there's likely some synthetic data here. For example, just plotting the overall post-PS TVT lag-1 differences (clipped) generates a perfectly symmetric Laplacian distribution, way cleaner than I'd expect from real data.

### C08 — Igor Kuvaev · v5 · 2026-06-10T00:40

Great discussion, guys!

 All of the data is real-there's no synthetic data here.

 The selection of the type well for lateral steering is somewhat subjective and depends on the geologist. To make the competition easier for participants, we decided to keep it as originally chosen by the geologist during the well's steering process.

### C09 — Sandy · v2 · 2026-06-10T13:01

Why do you say that it's not possible to drill multiple horizontal wells using a specific typewell?
In my limited knowledge, a typewell could be an exploratory well (I'm not aware of the actual details of the wells in this acreage) drilled, analysed using LWD tools, coring etc. If it holds value, developmental wells are drilled relying on the data provided by the vertical well for target fomation. Multiple Horizontal wells could be drilled the same well. The rig can be skidded and then the process could be repeated.
Of course the more you drill, the more data you get about the geology of the field which can further increase the yield from the field.
In my humble opinion, it looks perfectly valid.

### C10 — (deleted) · v0 · 2026-06-11T15:17

(空 / 削除)

### C11 — OpPrime · v1 · 2026-06-09T08:49

Good to know others are looking at the problem from the same lens, we started rendering from real data to avoid this.

### C12 — Navneet · v-2 · 2026-06-11T08:08

Thanks for the PNG files info @brundage
