# exp152 — NEW-ORTHOGONAL-ARM detour family

## 結論サマリ
現在の最良ブレンド `proj_aug ⊕ u2net_ks`(in-sample 7.977 / nested-CV 7.941)に **第3アーム**を足す価値を、
(1) オラクル headroom の解析式、(2) 既存OOF実測、(3) 残差解剖、(4) leak-free level-arm 実測 で評価。

### 1. オラクル headroom (解析)
第3アーム(standalone RMSE=R, 現ブレンド残差との二次モーメント相関=ρ)を凸ブレンドした床:
- **break-even ρ\* = r_cur/R**(R≥r_cur)。ρ がこれ以上なら利得ゼロ。
- 意味ある利得(−0.08ft, 床≤7.90)には R=10.4 で **ρ≤0.66**, R=8.6 で **ρ≤0.85** が必要。
- 精度(R)より **直交性(ρ)が支配的**。R=10.4の弱いアームでもρ=0.6なら床7.81(−0.17)、ρ=0.84なら利得0。

### 2. 既存アーム実測(全て NO-GO)
| arm | R | res-corr ρ | break-even | nested 3-arm Δ |
|---|---|---|---|---|
| u2net_ks (CNN) | 8.579 | 0.930 | 0.930 | (現ブレンド片腕) |
| hgb_likpf | 9.536 | 0.850 | 0.837 | +0.024 |
| lgbm019_well (LightGBM!) | 9.747 | 0.814 | 0.818 | +0.0018(ノイズ) |
| hgb_top50 / 076 / 072 / 141 | 10.4-11.0 | 0.77-0.79 | 0.76-0.77 | +0.005〜+0.008 |
| exp102 pos回帰 | =hgb_top50 (corr0.997) | — | — | 0(同部分空間) |

GBDT族(HGB/LightGBM/特徴刈り/fold差/pos再表現)は全て **proj_aug の部分空間内**(ρ 0.77-0.85)で、
honest nested-CV 利得ゼロ〜微負。**別ライブラリ(LightGBM)でも直交性は買えない**(同特徴・同target → 同残差)。
exp093「直交性天井」を再確認。

### 3. 残差解剖(headroom の所在)
現ブレンド残差 = **between-well レベルオフセット 60.2%(RMSE 6.19)** + within-well shape 39.8%(RMSE 5.03)。
- proj_aug↔u2net 残差相関: total 0.834 / **between 0.860** / within 0.800 → 両アームは同じレベル誤差を犯す。
- within-RMSE は既に 5.03 で両アーム(5.08/5.66)を下回る = within はほぼ床。
- **headroom は between(レベル)に集中**。レベルを完全に当てる arm のオラクル床 = 5.03(−2.95ft)。
  exp105 の悲観 R²=0.16 でも実現すれば −0.39ft(→7.58)で、どのGBDT変種より大きい。

### 4. proposed level-arm を実測 → NO-GO
exp105 の leak-free per-well 32特徴で、現ブレンドの per-well between残差(レベル誤差, std6.07ft)を
group-KFold honest 予測:
- **OOS R² = −0.079**(平均予測より悪い)、corr 0.084。**レベル誤差は leak-free で予測不能**。
- 補正(alpha sweep)の最良 −0.018ft@alpha0.2 は単なる縮約。**diffuse_screen = THIN_TAIL**
  (median_perwell +0.0016=悪化, excl50 gain −0.005)。非転移。
- exp105/106/141/151 と整合: レベルオフセットは irreducible。headroom はあるが届く特徴が無い。

## 最高EVの提案アーム(訓練要・ローカル不可)
between(レベル)は leak-free 不可と実証されたので、唯一の合理的新アーム候補は **within(shape)を別経路で読む系列モデル**だが、
within は既に床(5.03)で u2net と within-ρ≈0.8 が見込まれ break-even を超えにくい。

- **TCN/Transformer on GR系列**(exp129 honest設計): U2Net と同じ GR 系列を読む CNN/seq 族 → within残差が
  u2net と高相関(推定ρ 0.75-0.85)。R を 9 まで上げてもρが break-even(R=9で0.886)を超える公算大 → **EV LOW**。
- **FT-Transformer/TabNet on tabular**: 特徴が GBDT と同一 → 残差は GBDT 部分空間(ρ≈0.8)→ **EV LOW**(別ライブラリ実証済の延長)。
- **kNN in learned embedding / spatial group-datum 回帰**: between を狙う設計だが §4 で between が leak-free 不可と実測
  → **EV LOW/NONE**。
- 唯一わずかに残るのは「U2Net とは独立に GR を読む**非CNN系**(例: 学習 GR-warping/registration を明示組込んだ
  Transformer)」だが、exp073/122/134 で GR 単独 level registration の床(11.7API/facies nugget)が既出 → headroom 薄い。

**総括**: 第3アームの理論 headroom は between に 2.95ft 存在するが、それは leak-free irreducible で
どの実モデル族も break-even ρ を切れない。新アーム detour は **全候補 EV LOW**。
現実的な出荷物は **既存 7.94-7.98 ブレンドの提出**であり、新アーム訓練に GPU を投じる EV は低い。
