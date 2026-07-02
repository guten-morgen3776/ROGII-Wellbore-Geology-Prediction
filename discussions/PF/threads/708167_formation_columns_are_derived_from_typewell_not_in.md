# [708167] Formation Columns Are Derived from Typewell, Not Independent 3D Surfaces

- **OP**: franticXu | votes 22 | comments 9 | 2026-06-14T04:10
- URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/708167

## OP 本文

Formation Columns Are Derived from Typewell, Not Independent 3D Surfaces

While exploring the data, I found that the 6 formation columns (ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA) in the horizontal well CSVs are not independently modeled 3D structural surfaces. They are derived from the typewell's Geology TVT intervals + the parallel formation assumption. Here's the evidence.



1. Layer Thickness Is Constant Along Each Well

For each well, I computed the difference between adjacent formation columns:

geo_d = [ANCC-ASTNU, ASTNU-ASTNL, ASTNL-EGFDU, EGFDU-EGFDL, EGFDL-BUDA]


Result: layer thickness is nearly constant along every well's trajectory, with variation ≤ 0.01 ft — which is just rounding noise from the 2-decimal-place precision of the original data.




Layer Pair
Example Well Mean (ft)
Std Along Well (ft)




ANCC → ASTNU
145.04
8.9e-13


ASTNU → ASTNL
88.96
8.7e-13


ASTNL → EGFDU
122.70
7.3e-13


EGFDU → EGFDL
51.70
8.7e-13


EGFDL → BUDA
109.71
8.5e-13




This means all 6 formation surfaces share the same structural shape, offset by constant thicknesses — the parallel formation assumption.

=



2. hw Layer Thickness ≈ tw Layer Thickness (97.5% of Wells)

I compared the typewell's Geology TVT intervals with the horizontal well's formation column differences:

tw thickness = typewell top_TVT - bottom_TVT for each formation
hw thickness = mean(horizontal_well[col_a] - horizontal_well[col_b])


Result: for 754 out of 773 wells (97.5%), the two are essentially identical (difference &lt; 1 ft).

This is the key evidence: the formation columns are not independent spatial models — they are derived from the typewell's TVT boundaries using the parallel assumption.



3. 7 Anomalous Wells: Typewell ANCC Upper Boundary Is Truncated

7 wells show large discrepancies (&gt; 10 ft) specifically in the ANCC-ASTNU layer:




well_id
tw ANCC-ASTNU (ft)
hw ANCC-ASTNU (ft)
Diff (ft)




fa16d114
129.0
243.8
+114.8


aee6393a
126.5
190.1
+63.6


5138a660
101.3
156.2
+55.0


d5df0ff5
102.0
146.3
+44.3


c1d046f4
107.5
134.4
+26.9


28f4eda9
223.5
243.8
+20.3


56b00794
128.9
134.4
+12.6




Key observations:



Only ANCC (the shallowest formation) is affected; ASTNU and below match perfectly

Wells in the same geological area share identical ASTNU-BUDA boundaries, but differ in ANCC upper boundary

Root cause: incomplete ANCC labeling in some typewells — the ANCC top surface is truncated


For example, wells fa16d114 and 28f4eda9 have identical ASTNU-BUDA boundaries, but different ANCC upper limits (10627 vs 10533 TVT), while the hw reports ANCC-ASTNU = 243.8 ft for both — the true regional thickness.



4. What TVT Actually Means Here

TVT in this dataset is not the traditional "True Vertical Thickness" of a single formation layer. Instead:



It is a cumulative vertical distance from a reference point (similar to TVD)

At each step: TVT[i] = TVT[i-1] + |ΔZ_vertical|

In the horizontal section: vertical component ≈ 0 → TVT barely changes

The parallel formation assumption is the prerequisite: only when layers are parallel does vertical distance correctly represent how much formation has been traversed




5. Implications for Modeling




Low information content: The 6 formation columns ≈ 1 base surface + 5 constant offsets. The effective degrees of freedom is 1, not 6.


Test wells lack formation columns: Since they are derived from typewell data, test wells don't have them. Spatial interpolation from neighboring training wells is needed.


The real challenge: Cross-regional structural variation (different base surface shapes at different locations), not intra-well formation identification.


Practical simplification: If you can predict one formation depth for a test well, the other 5 follow from regional thickness statistics.




Summary




Finding
Evidence




Formation surfaces are parallel
Layer thickness std &lt; 0.01 ft along each well


Formation columns derived from typewell
97.5% of wells: tw thickness = hw thickness


TVT = cumulative vertical distance
Horizontal section TVT ≈ constant (vertical component ≈ 0)


7 wells have truncated ANCC
Only ANCC-ASTNU affected; deeper layers match perfectly


6 columns = 1 degree of freedom
All surfaces share one base shape with constant offsets




Hope this helps with your modeling strategy. Happy to discuss further!

## コメント（全文・投稿順）

### C01 — Georgy Mamarin · v0 · 2026-06-24T01:39

Your 1-DoF result quietly underpins how I framed the whole task — once the six columns collapse to one surface plus constant offsets, predicting TVT is just reading that surface along the lateral, and "get one depth, the rest follow" falls right out. I leaned on it (and credited you) in a limits writeup I just put up. The follow-on I keep hitting: that surface is recoverable down to the offset and the dominant dip, but a minority of wells go bimodal where the GR matches the typewell at two positions about a bundle apart — and that's where most of my residual error ends up. Thanks for laying the structure out so cleanly.

### C02 — hengck23 · v1 · 2026-06-14T09:41

I wonder is the data real or synthetic?

### C03 — franticXu · v0 · 2026-06-15T05:47

It's all true; you can conduct the experiment yourself—just subtract the TVT values of different layers in the HW to obtain the result.

### C04 — Tabish Shah Mohsin · v0 · 2026-06-16T15:34

It seems that they might have interpreted the layers including the ground surface to be exact parallel rugged surfaces, mirroring every contour and depression.

### C05 — Mattias Fagerlund · v1 · 2026-06-14T06:29

Nice research. There are a also 7 wells that have ANCC entirely absent** (the column exists but is all-NaN / blank in the
CSV).

### C06 — Tabish Shah Mohsin · v3 · 2026-06-16T15:36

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

### C07 — konwarsky · v0 · 2026-06-20T07:44

Thanks for sharing this observation. Can we assume that all the wells (horizontal) in the train and test data would be from the same neighborhood (X-Y space)

### C08 — Alchemist · v0 · 2026-06-16T02:47

Interesting. But is the layer data of any help, given that it's not accessible in the test set ?

### C09 — franticXu · v0 · 2026-06-16T08:33

The purpose of my analysis of this part is to understand the structure information of the data. Because if the stratum information is independent, then it should be predicted. But obviously it is not. It is obtained by translating tw along x, y, and z. The subsequent direction should be focused on this set of data: md, x, y, z + hw_tvt_, hw_gr + tw_tvt, tw_gr. Through tw_gr + tw_tvt, we can learn the cross-sectional stratification and thereby narrow the scope (this part should be included in the pattern matching module of the gr information). My English is not good. This is machine translation. Please forgive me.
