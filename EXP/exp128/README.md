# exp128 — 「後から選ぶ」価値関数の研究(ビーム候補の選択)

## 動機(ユーザ依頼)

exp127 で「常時ビームの真のボトルネックは select(残した候補から真経路を選ぶ価値関数)」と判明
(総GR尤度は発散経路を選好し効かない)。本 exp は **経路の外の独立情報(UK/HGB/blend)で PF候補を選ぶ
価値関数** を設計・評価する。狙い=「他手法はそこそこ・PFはできる所でめっちゃできる」を、そこそこ予測器を
価値関数にして PF の精度を回収する。

## 方法

- `build_candidates.py`: 全773井で K=16 のPF候補経路(seed-beam, `exp127/beam.run_seeds`)を ΔTVT 空間で生成
  (exp124 `arms.npz` の target/uk/hgb と同空間, leak-free OOF)。候補ごとに gr_ll・独立予測器との一致(agree_uk/hgb/med)・
  滑らかさ等 + 真への RMSE(label)を記録。
- `eval_select.py`: 各井の候補に選択戦略を適用し **pooled RMSE(全3.78M点)** を比較:
  - `ensemble_lw`(尤度加重=現行PFアーム) / `best_of_K`(真に最近傍=oracle天井) /
    `closest_{uk,hgb,med,winner}`(独立予測器に最も近い候補) / `soft_*`(一致度加重平均) /
    `learned_rank`(候補特徴→rmse回帰, well-CV/fold, leak-free)。
  - 参照単体: uk / hgb / median(uk,hgb) / e116 / **winner=exp124 deployed blend OOF(~8.06)**。

## 結果(全773井 pooled RMSE, ΔTVT)

| 戦略 | pooled RMSE |
|---|---|
| **best_of_K(oracle天井=保持できれば)** | **7.80** |
| **ref winner = exp124 blend(現行最良)** | **8.06** |
| closest_winner(blendに最近の候補を選択) | 9.48 |
| soft_winner | 9.71 |
| ref median(uk,hgb) | 9.68 |
| closest_med / soft_med / learned_rank | 10.18 / 10.11 / 10.33 |
| ensemble_lw(現行PFアーム) | 11.09 |
| ref e116 | 12.15 |

層別(big-miss=ens>15 が97井 / good 676井, mean per-well RMSE):
- **good**: PF ensemble 5.74 ≈ closest_winner 5.66 ≈ blend 5.34 / bestK 4.48 → PFの精度は本物だが blend が既に同等。
- **big-miss**: **ref median(uk,hgb) 11.34 が最良**(blend 12.73 / best-of-K 14.67 / closest 17.5)→
  発散井では PF候補は best-of-K でも劣り、**pf を含まない median(uk,hgb) が最も頑健**。

## 結論

1. **★選択は参照予測器の精度で頭打ちし、参照自身より僅かに悪い**(fig b: closest_winner 9.48 > winner 8.06 /
   closest_med 10.18 > med 9.68, per-well でも大半が対角線上)。**「候補を参照に最も近いもので選ぶ」は
   参照の誤差を継承+選択ノイズが乗るため、最良の参照予測器を超えられない**。真に近い候補を選ぶには
   候補より正確な参照(≈真値)が要るが、それが在れば選択するまでもない。
2. **oracle 天井(best_of_K 7.80)が既に deployed blend(8.06)を僅かしか上回らない**。
   = 「ビーム候補を完璧に選べた」としても現行比 **−0.26ft(pooled)で、しかも実現不能**。
   実現可能な選択器は全て blend(8.06)以上(9.5〜11)に着地。
3. **∴「後から選ぶ価値関数」によるビーム選択は スコアレバーにならない**。発散の弱点は per-well では実在するが、
   **pooled では deployed gated blend(exp124)が既に oracle path-選択の天井近傍で吸収済**
   (発散PFアームを井ごとに down-weight する gate が、path-選択と同等以上の仕事をしている)。
4. **PF候補の質も big-miss では不足**(独立16seedの best-of-K 14.67 > median 11.34)。専用MHTビームで候補を
   良化しても、(1)の参照頭打ちは候補品質に依らず効く=**選択側の壁は候補を良くしても消えない**。

### 副産物(actionable, ただし価値関数でなく gate の話)
- **big-miss井では median(uk,hgb)(pf無, 11.34)が blend(pf込, 12.73)に勝つ** → exp124 の gate は
  「発散予測の井で pf を더強く外す/uk・hgb 寄りにする」余地。これは [[exp124-blend-search-joint-hgb-gate]] の
  gate 改良(発散検知=[[exp125-pf-cloud-concentration-asymmetric-confidence]]/[[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]])で、本 exp の path-選択とは別レバー。

> 注意/規模: 全773井 pooled(3.78M点)。候補=独立16seed×200粒子(専用MHTでなく seed-beam)。参照 uk/hgb/winner は
> exp124 の leak-free OOF。learned_rank は fold で well-CV。best_of_K/ref は oracle/既存OOF=絶対指標でなく天井把握用。
> 関連: [[exp127-beam-keep-easy-select-is-bottleneck]](select がボトルネック)/[[exp098-hgb-motion-pf-gr-hurts-good-prior]]
> (良い事前に PF は害)/[[exp093-blend-orthogonality-ceiling]](blend 直交性天井)。
