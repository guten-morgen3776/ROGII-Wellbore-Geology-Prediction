# [698282] Defintion of tvt

- **OP**: Moonimonster | votes 19 | comments 13 | 2026-05-09T06:29
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/698282

## OP 本文

Hope y'all enjoying this competition!

I was wondering what you all defined this 'tvt', the target.
It seams like it means just literal 'depth' as described in typewell.
but I don't really think it is true meaning of tvt.. I searched up on internet, and I found out it means thickness of 'something'., but I'm not really sure what 'something' is in this competition.

Pretty sure, it would mean something more than 'depth', cause.. what would be the meaning of finding tvt where we have z right? 
I'm still working on this issue.
Hope some of you can share ideas about it. Thank you!

## コメント（全文・投稿順）

### C01 — Tom · v24 · 2026-05-17T02:46

Here are some cheetsheets I made. Hope this can help you understand.

### C02 — Moonimonster · v0 · 2026-05-19T06:40

Thank you!!😀

### C03 — PatrickAIForFun · v2 · 2026-05-09T11:14

Please correct me if I am wrong here.
Based on my EDA and other discussions it seems that TVT in this case is the vertical distance to a virtual/imaginery reference line. This aligns somewhat with the usual notion of it being the vertical thickness measured from the upper part of a geological layer. The position of thie virtual 0 TVT layer is not known to us and varies per well and location but it follows the general geological structure. This is furthermore supported by the fact that ANCC - Z = TVT + , where some offset is a constant per well -> meaning that the TVT reference perfectly follows the geological structure and that the thickness of the uppermost layer (between TVT=0 and ANCC) is a fixed constant per well.
My believe is, that TVT=0 is referencing the ground level which is tilted in the same way as the geological structure.

 These are all just suspicions and I am no domain expert nor did I do extensive EDA -> please correct me if I am wrong and discuss your thoughts.

### C04 — Igor Kuvaev · v5 · 2026-05-10T04:02

PatrickAIForFun
you are correct - TVT is vertical distance to a virtual/imaginery reference line
TVT=0 is referencing the ground level - this may not be the case. 
Most importantly TVT in the lateral corresponds to certain TVT in the typewell (for given lateral-typewell pair).
Lateral XYZ are correct - so laterals have a true spatial representation, while typewell is a vertical definition of the geology (GR values)

### C05 — Evdilos_Ikaria · v0 · 2026-05-10T15:34

Is it possible to give us a small sketch of TVT , Z in a horizontal drill
Thanks

### C06 — PatrickAIForFun · v0 · 2026-05-11T19:24

Dear @igorakuvaev 
Thank you for the info and confirmation - this helps a lot.
A quick follow up question:
Are the TVT scales aligned across lateral and typewells? I.e. would it also be possible to steer a well against another nearby well instead of the linked typewell and get the correct TVT values (e.g. in a multi-steering setting)?
My first EDA regarding this is a bit suspicious:

 
 Plotting the TVT level from the topsets of given typewells across the full site does seem to make sense and follow the general stratigraphic dip. 
 Calculating where the virtual TVT=0 would be in Z space by calculating TVT + Z for each position and plotting these seems to show some discrepancies / offsets between wells which are not using the same typewell.
(See attached two images for this) 
 
 Is this as expected or is multi-well steering not really an option here due to mismatched offsets between the TVT scales?

### C07 — Igor Kuvaev · v3 · 2026-05-14T06:10

TVT is not aligned between different wells, it is only aligned between well and typewell

### C08 — Dmitry Stadnik · v0 · 2026-05-18T11:13

are well and typewell different physical wells drilled close to each other?

### C09 — Brian Lynch · v0 · 2026-05-24T17:59

This conflicts with what I’ve found online, but of course as the host what you say should be taken as truth for the competition!

### C10 — hengck23 · v-1 · 2026-05-12T03:08

this is chatgpt interpretation (from https://github.com/rogii-com/Python-SDK/tree/examples/tvt_rop_heatmap )

 XYZ = real spatial trajectory
GR = real log along trajectory
TVT = interpreted coordinate tied to linked typewell/interpretation

### C11 — Moonimonster · v0 · 2026-05-12T05:51

Thank you for sharing! 😀

### C12 — PC Jimmmy · v0 · 2026-05-09T15:32

Using one of the AI's to help with coding I realized that it was confused about the meaning of tvt also :)

 A general meaning could be that it was the thickness of the geological layer. That's the assumption that the AI was using to write some code for me that was not working.

 For us, not's not the correct definition, but rather its the distance from current drill bit point up.

### C13 — Moonimonster · v0 · 2026-05-11T23:44

Thank you for sharing your idea!😀
