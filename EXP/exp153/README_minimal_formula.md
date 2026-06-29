# exp153 — minimal-sufficient global formula (simplify the heavy pipeline)

## 目的
重いスタック(stack 8.15 / HGB 10.41)を **小さなグローバル線形式**で近似し、複雑さが
実際に何を買っているかを定量化。exp116(12.15)を上回る clean formula を探す。
honest 773 group-CV(persistence sanity 15.9099)。**ensemble禁止。**

## 結論(数式)
最良 clean global formula(honest CV **11.935**):

    dTVT = 0.56·(b_pred80·dN − dz) + 0.66·likpf_level + 0.19·idw_level

- `dz = Z_eval − Z_PS`(既知)、`dN = MD_eval − MD_PS`(既知)
- `b_pred80` = 近傍planar-dip投影(exp116, leak-free)
- `likpf_level` = likpf(128-seed GR-matching PF)honest OOFの井別平均(leak-free, exp143)
- `idw_level` = 近傍井levelのIDW(leak-free, corr0.16=弱い)

純粋1係数clean式(exp116)= `0.57·(b_pred80·dN − dz)` で **12.17**(12.15を再現)。

## 発見
1. **式ギャップの正体=per-well LEVEL OFFSET**。残差をlevel⊕withinに分解:
   - formula 12.17 = level **9.45** ⊕ within 7.67
   - HGB    10.41 = level 8.06 ⊕ within 6.58
   - stack   8.15 = level 6.37 ⊕ within 5.08
   within残差はdN無相関(−0.02)=dip項はよく較正済。重いモデルの優位はlevel側が主。

2. **dip推定が(level以外の)全ギャップを支配**。同じ1係数式で
   b_pred80(近傍, rmse_b 0.0044)→12.17 / b_am1(**自井oracle**, rmse_b 0)→**7.36(重いstack超え)**。
   近傍dipは単純推定器(idw/plane/planeq, K=8..150)中で既に最良(planeq K150で12.04の微改善のみ)。
   `b_pre`(自pre-PSビルドdip)はcorr0.94でも絶対精度2.7倍悪く式では15.94(persistence以下)=
   式がdNでdip誤差を増幅するため使えない。

3. **level offsetはclean covariateから不可約**(exp105/106/141/151と整合):
   IDW level corr0.156→12.10 / group corr0.08→無効 / likpf level corr**0.215**→11.99(唯一の−0.18) /
   **TRUE level oracle→8.34**(=level offsetを知れば単純式で重いstackに並ぶ)。

## 転移
best vs exp116 diffuse screen: median per-well −0.06、421/773改善、worst5/20/50除外で利得生存
(−0.18/−0.19/−0.11)=diffuse=転移良好(thin-tail非該当)。exp116はLB−CV≈−0.16実績で1:1転移。

## スクリプト
exp153_setup / exp153_fit_formula / exp153_dip_is_the_gap / exp153_better_dip /
exp153_what_heavy_buys / exp153_level_term / exp153_best_formula / exp153_figure。
図: exp153_formula_gap.png。
