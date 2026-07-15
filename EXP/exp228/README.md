# exp228 — raw WARP はどういう時に当たり / どういう時に大外すか(per-well 誤差解剖)

[[exp207-ema-nonlever-and-undertraining]] の **raw WARP(100ep 収束, standalone honest OOF 11.3089)**
を 773 井の honest 5-fold OOF([exp207/oof_raw.npz](../exp207/oof_raw.npz))で per-well 分解し、
「当たる井 / 大外す井」の素性を定量化した。素材は全て wid 順一致(検証済): raw WARP OOF /
純GR15ch 特徴([exp204/gr_features_cache.pkl](../exp204/gr_features_cache.pkl))/ PF base([exp201/blend_cache.npz](../exp201/blend_cache.npz))。
`analyze_raw_warp.py` 一発、出力 `metrics.json` / `wells.csv` / `fig1-4*.png`。

## 結論(3行)

1. **大外しの正体は「レベル offset(井固有 nugget)」で、shape 追従ではない**。全 SSE の **66%** が
   per-well 定数 offset、34% だけが shape。offset を oracle 除去すると **6.61ft**(≒[[exp154]] 線形床6.70)まで落ちる
   = WARP は地層の**形はほぼ床まで追えているが、絶対レベルを当てられない**。
2. **offset の中身は under-warp(persistence 事前への縮み)**。大逸脱井ほど予測がアンカー近傍に留まり、
   worst10% は真の最大逸脱 37.9ft に対し予測逸脱 11.7ft(bias 中央 **−5.27ft=系統的 under-predict**)。
3. **当たる井 = 中程度で滑らかに動く地層(offset≈0)。大外す井 = 大変位を追い切れず巨大 offset を残す井**。
   断層・長さ・傾斜・GR ばらつきは副次的(相関 0.04〜0.22)。**主軸は「TVT がどれだけ大きく動くか」**。

## 主要数値

| 指標 | 値 |
|---|---|
| pooled RMSE | **11.309**(flat 15.910 / PF 10.725)|
| SSE のうち offset(bias)成分 | **66%**(offset pooled 9.17 / shape pooled 6.61)|
| flat persistence に勝つ井 | 73% | PF に勝つ井 | 38% |
| テール集中 | worst10井=SSE 17% / worst77井(10%)=**51.5%** / worst155(20%)=68% |
| per-well RMSE 分位 | q25 4.83 / 中央 7.64 / q75 11.15 / q90 **17.18** |

### per-well RMSE を上げる素性(Spearman ρ, `fig2`/`fig4`)
- 強い(=これが大きいほど外す): `tvt_range` 0.42 / `max_exc`(最大逸脱)0.41 / `flat_rmse`(非平坦度)0.40 /
  `tvt_std` 0.37 / `total_variation` 0.37。**すべて「TVT がどれだけ動くか」の言い換え**。
- 弱い/無関係: `n_fault` 0.14 / `max_step`(断層強度)0.17 / `n`(長さ)0.22 / `dip_abs`(傾斜)**0.05** /
  `gr_std` 0.12。→ **断層・傾斜・GR形状・長さは大外しの主因ではない**。

## 「当たる井」vs「大外す井」プロファイル(`fig3` 中央/右, `fig1`)

| | best 四分位(rmse 中央 3.61)| worst 十分位(rmse 中央 21.53)|
|---|---|---|
| 非平坦度 flat_rmse | 7.86 | **22.5** |
| 最大逸脱 max_exc | 15.7 | **37.9** |
| \|offset(bias)\| | **1.74** | **18.35**(bias −5.27=under)|
| shape RMSE | 2.96 | 9.76 |
| PF RMSE(同井)| 4.38 | **7.76**(PF 圧勝)|
| flat 比改善 | **+3.73** | −0.07(flat と同等)|
| 断層数 中央 | 0 | 0 |

- **当たる井**: 中程度に動く(max_exc 15.7)が滑らかで、WARP が offset≈0 で追随。flat を +3.7ft 上回り、
  PF すら +0.6ft 上回る(=ブレンドで WARP が主役になれる井)。
- **大外す井**: 大変位(max_exc 37.9)を追い切れず、予測がアンカー近傍に縮み **18ft の定数 offset**。
  結果 flat と同等(改善 −0.07)まで劣化し、**PF が 7.76 で圧勝**(WARP 21.5)。断層は中央 0=断層のせいではない。

### 非平坦度帯での flat 比(`fig3` 右)
- **ほぼ平坦井(flat_rmse<4, 40井)では WARP はむしろ有害**(改善 **−1.09**)。flat が既に正解の井に
  余計な wiggle を足す。→ WARP の価値は平坦井には無い。
- **大変位井(flat_rmse≥12, 319井)で真価**: flat を **+8.23ft** 改善(WARP 9.47 vs flat 17.34)。
  ただし PF には依然 −2.39 負け(大逸脱の絶対レベルは PF が上)。

### under-warp(縮み)の直接証拠(`fig3` 中央)
- `warp_amt ≈ 0.27·max_exc + 4.0`(傾き ≪ 1)。予測は真の逸脱の 1/4 しか動かない。
- worst10% の underwarp 中央 **−30.3ft**、bias 中央 −5.27(逸脱方向へ足りない)。
  = cumsum-from-anchor + persistence 微小初期化([warp_model.py](../exp204/warp_model.py#L50)) の
  **良い事前が、大変位井では過剰な縮み**として裏目に出る。offset 支配井(\|bias\|>shape)は全体の **51%**。

### 断層・PF 比較(脱相関の源)
- 断層井(\|ΔTVT\|>2/step が1つ以上, 123井=16%)は rmse 10.83 vs 非断層 8.77、SSE の 22.9%。
  副次的因子ではあるが主軸ではない(WARP は断層で flat を上回れない: gain 相関 −0.04)。
- **WARP が PF に勝つ 293井(38%)は幾何で綺麗に切れない**(勝: flat_rmse 10.0/max_exc 19.6/断層率17%,
  負: 10.9/21.1/15% とほぼ同分布)。= WARP>PF は「系統的 regime を WARP が握る」のではなく
  **失敗 draw が PF と別方向にランダムに散る**ため。これがブレンド −1.60([[exp207]])が効く機序と整合
  (PF 族床 corr0.88 を割る異手法性は特定 regime 占有でなく脱相関に由来)。

## 含意

- **改善レバーは shape でなく「井別レベル offset」**。WARP の shape 追従は既に 6.61ft(≒線形床)まで来ており、
  ここを削っても効果は薄い。効くのは大変位井の under-warp 是正(縮みの緩和)だが、これは
  [[exp089-shrink-not-the-cap]]/[[exp153-approximation-formula-ceiling]] の通り**井別 offset は空間 pure-nugget で
  leak-free 推定不能**という既知の壁と同じ場所に当たる公算が高い(本 exp は分析のみ、施策は未実施)。
- **WARP の deploy 価値は standalone でなく脱相関ブレンド**という [[exp207]] の結論を機序面から裏付け:
  当たる井(offset≈0 で滑らかに動く)と PF が当たる井が一致せず、失敗 draw が別方向に散るため
  凸ブレンドが安全に効く([[exp213-warp-arm-diversity-blend]]/[[exp222-swap-improved-arms-into-exp213]] で採用済)。

## 実坑井の予測可視化(`fig5`/`fig6`, `plot_well_predictions.py`)

代表6井の TVT 曲線(真値/raw WARP/PF/flat, 横軸=アンカーからの MD, 縦軸反転=深い側が下):
- **当たり(2c0c4a4e, RMSE1.4)**: 大きく上下する構造(最大~15ft)を wiggle 単位で追随、PF(2.7)より滑らか。GR が構造と連動する井では WARP が最良。
- **大外し(a959858c, RMSE52.5, bias−51.6)**: 真は序盤で ~65ft 急降下 → WARP は初動で少し下げるが **persistence 事前に引かれてアンカー近傍へ戻り**、以降ずっと 50ft 上に浮く(under-warp の教科書例)。PF は 2.7 で追随。GR に急降下の手掛かりが乏しく under-commit。
- **ほぼ平坦(ed6436d6, flat1.6→WARP12.7)**: 真はアンカー近傍で平坦なのに WARP が MD1000 で **架空の7ft ステップ**を出して自滅。平坦井では flat が正解で WARP は有害。
- **断層井(ccedb12b)**: 不連続ステップを含むが WARP6.9 が PF13.3 に勝つ(この井では PF が発散)。
- **WARP>PF(efe96181, WARP8.0 vs PF55.9)**: 真は ~35ft 上昇、WARP は追随するが **PF は逆方向へ発散** = 脱相関の実例(ブレンドが効く理由)。
- **中程度(739a914f, RMSE7.6)**: 大きな段差を捉えるが僅かに offset/遅れ。

`fig6` は当たり井・大外し井に GR(緑)を重ねた版:当たり井は GR と構造が連動、大外し井は急降下期に GR が無反応で under-warp する様子が見える。

## 剛体シフト整合: 「大外し井も形は追えている(平行移動でピッタリ)」の定量化(`fig7`, `align_shift_analysis.py`)

ユーザ観察「大外し井でも形は綺麗、水平移動で合いそう」の検証。各井で raw WARP を剛体移動
(縦=定数 TVT offset / 横=MD ラグ)して真値に最適整合し残差を測った。

| 集合 | pooled raw | 縦シフト後 | +横ラグ | offset が誤差の(中央)|
|---|---|---|---|---|
| 全773井 | 11.31 | **6.61** | 6.32 | 51.5% |
| worst77井(SSE上位10%)| 23.88 | **11.52** | 10.90 | **78.1%** |
| 大変位井(max_exc>25, 264井)| 14.42 | 8.25 | 7.83 | 50.3% |

- **ズレはほぼ純粋に"縦(レベル)"**: 縦シフトで worst tail が 23.9→11.5 と半減、横ラグを足しても −0.6 だけ
  = 位相/MD ラグ成分は僅少。個別大外し井は **offset が誤差の 87〜97%**(a959858c 52.5→9.6/f0188a48 44.9→11.2/
  fb03ae90 40.7→11.4 等, `fig7`)。例外 84c3b497 は 68%(形自体もズレる)。
- 機序: 多くの大外し井は「1つの早い変位を under-warp で取り逃がし→以降は平行に正しく追う」ため定数シフトに見える。
- ★**「シフトで直る」≠「直せる」**: この offset は井固有 nugget(空間 pure-nugget)で [[exp029-variogram-nugget-sill]]/
  [[exp153-approximation-formula-ceiling]]/[[exp208-typewell-ref-term-localization-real-but-unrealizable]] の通り
  **leak-free 推定不能**。縦シフトは真値を使う oracle。符号は系統的(under-warp)だが de-shrink は [[exp089-shrink-not-the-cap]]
  で net 改善なし(平坦井の架空ステップ悪化で相殺)。early-move 取り逃がしは [[exp151-nonfault-divergence-is-underdetermination-plus-motion]]/
  [[exp154-problem-is-path-integral-extrapolation]] の壁。→ **WARP の伸びしろは shape でなく既知 irreducible の level 側**。

## 追加実験: 平滑微分特徴(exp050 §9)を足した WARP の honest A/B(ユーザ依頼)

ユーザ想起「[[exp050]] §9 で微分量は少し平滑化してから相関が強くなる」を受け、**元の純GR15ch は完全に残し、
GR を σ≈6-8ft ガウシアン平滑してから微分した3ch を *追加*** した 18ch WARP を exp207 と同一設定で学習・honest CV。

- 追加3ch: `gr_d1_s6`(σ6の1階勾配)/ `gr_d1_s8`(σ8=exp050 WHEN-AUC ピーク)/ `gr_d2_s8`(σ8の2階勾配)。
- clean A/B: exp207 `train_ema` を import(損失=RMSE・seed・fold・100ep・batch8・lmax2560・lr1e-3・decay0.999・
  EMA harness すべて同一)、**唯一の差=特徴18ch**。`build_smoothed_features.py`(★元15chが exp204 と bit一致 maxΔ=0
  検証済)+ `run228.py`(exp216 解析ハーネス再利用=exp207 既知値11.3089/blend−1.60 を再現確認済)。

### ★結果(5-fold honest OOF, flat=15.9099✓, bootstrap B=3000)

| | standalone CV | PF corr | PF×WARP blend | 判定 |
|---|---|---|---|---|
| exp207 raw(baseline)| 11.3089 | 0.378 | −1.596(9.129)| — |
| **+平滑微分3ch(raw)** | **11.3733(Δ+0.064)** | 0.394 | **−1.537**(9.188)| CI[−0.40,+0.52] **P(改善)0.39=wash〜微負** |
| +平滑微分3ch(EMA)| 12.0542(Δ+0.75)| 0.393 | −1.280 | P0.003 で有意悪([[exp207]] EMA非レバー再現)|

**🔴 NO-GO(net 改善なし)**。standalone は wash(僅かに悪)、blend は corr↑(0.378→0.394=脱相関減)で −1.60→−1.54 と僅かに劣化。

### 機序: 帯別再配分でほぼ相殺(exp050 追試 × exp228 前半の合流)

| 難易度帯(baseline flat rmse)| 井数 | baseline | +平滑微分 | Δ |
|---|---|---|---|---|
| [0,8) 易・ほぼ平坦 | 407(53%)| 5.35 | 7.08 | **+1.73(悪化)** |
| [8,12) | 201 | 9.75 | 10.20 | +0.45 |
| [12,18) 動く | 98 | 14.46 | 12.13 | **−2.33(改善)** |
| [18+) 大変位 | 67 | 25.43 | 24.65 | −0.78(改善)|

- **平滑微分は exp050 §9 どおり「動く井の WHEN 検出」を実際に強める**(中〜難帯を −2.33/−0.78 と本物で改善)。
- だがその"動け"信号が本 exp 前半の「**平坦井では WARP が有害(架空ステップ, fig5③)**」を悪化させ、易・平坦帯を +1.73 劣化。
  pooled は井数の多い易帯(53%)支配で **改善と劣化が相殺 → 差引 +0.06(wash)**。
- ★これは exp050 の但し書き①「**平滑化は実効スケールの選び方であって新レバーでない/AUC天井0.70**」を honest CV で追試裏付け、
  かつ [[exp216-mse-loss-nogo]] と**同じ「帯別再配分で net wash〜微負」パターンの再現**(易井潰し・中難度改善・pooled 不動)。
- 律速は [[exp228-raw-warp-error-is-level-offset]] の通り **shape でなく level offset**なので、WHEN 検出を強める特徴では pooled は動かない
  (WARP の伸びしろは平滑微分の外)。次の一手があるとすれば「平滑微分を平坦井で発火させない」だが、これはゲート追加のため未実施(要ユーザ判断)。

図: `fig_exp216_smooth_raw.png`(blend sweep + bootstrap Δ)。OOF `oof_smooth_raw.npz`/`oof_smooth_ema.npz`、
特徴 `gr_features_smooth_cache.pkl`、`build_smoothed_features.py` / `run228.py` / `train_full.log`。

## 図
- `fig1_distribution_tail.png` … per-well RMSE 分布 + テール集中(worst77井=SSE 51.5%)
- `fig2_error_drivers.png` … RMSE を上げる素性6つの散布(非平坦度/最大逸脱/長さ/断層/傾斜/wander)
- `fig3_bias_shrink_gain.png` … ★offset vs shape 分解 / under-warp(warp量 vs 逸脱量)/ 非平坦度帯別 flat 比
- `fig4_correlations.png` … 全素性の ρ(RMSE)と ρ(flat比改善)
- `fig5_well_predictions.png` … ★実坑井6例の TVT 予測曲線(真値/WARP/PF/flat)
- `fig6_well_gr_context.png` … 当たり井 vs 大外し井 に GR を重ねた版
- `fig7_shift_alignment.png` … ★大外し6井を縦シフトだけで整合(offsetが誤差の87-97%)

## ファイル
- `analyze_raw_warp.py` … per-well 解剖(誤差分解 + 相関 + good/bad プロファイル + 4 図)
- `metrics.json` / `wells.csv` … 集計値 / 井別テーブル(施策の再利用用)
