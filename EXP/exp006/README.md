# exp006 — 空間特徴の representation アブレーション(点群平面 vs NB median点平面)

> exp005 で「点群平面(exp004, 単体12.29)≫ NB の `FormationPlaneKNN`(各井1median点平面, 単体18+)」と判明。
> ただし *standalone RMSE ≠ ensemble 利得*。本 exp は **GBDT スタッキング(坑井単位 GroupKFold OOF)で
> 空間特徴の representation を入れ替えてアブレーション**し、点群平面が ensemble に乗るかを確定する。
> 実装: [`exp006_spatial_stack.py`](exp006_spatial_stack.py)。前提知見: [`../exp005/README.md`](../exp005/README.md)。

## 手法

各坑井の評価ゾーン各点に、ΔTVT = TVT − PSアンカー を target とした特徴を構築:

- **CHEAP**(非空間 18本): md_since, frac, z, dz, dxy, dzdmd, GR統計, slope(既知ゾーン), known/eval長 など。
- **NB平面**(NBPLANE): `predict_nbstyle`(各井1median点平面, NB_K=10, 全6地層)の結合 ΔTVT + 地層別 ΔTVT + best_knerr。
- **DenseANCC**(DENSE): 公開NB の `DenseANCCImputer` を忠実移植(各井60点ダウンサンプル, K=20, 1/(d+ε) IDW, self除外)。
- **点群平面**(CLOUDPLANE): `predict_fast`(各井~256点群に距離重み平面, K=3, 全6地層 = exp004, 単体12.29)の結合 + 地層別 + best_knerr。

GBDT = LightGBM(CPU), **坑井単位 GroupKFold(5)** の OOF。指標 = OOF pooled RMSE(ΔTVT 上 = TVT 上 = 競技指標)。
honest 監視として **自然 nbr≥960ft の周辺坑井**(test 相当)でも pooled を併記(exp005 §A)。
eval点は **stride=6** でダウンサンプル(相対アブレーションのため; 全630,988行)。

リーク制御: 空間特徴は self 除外の全 train reference(NB と同一)。アンカー/校正は既知ゾーン TVT_input のみ。
target=ΔTVT。GroupKFold で坑井の評価行は train/val をまたがない。

## 結果(全773坑井, stride=6, 630,988行, flat=ΔTVT0 15.9056)

> ★公平な基準は **A1_nb_rich**(=実 NB が GBDT に渡す FormationPlaneKNN 特徴一式: tvtF/tvtFw/tvtF50×6,
> frm_rmse×6, form統計, knn_dist + DenseANCC)。A1_nb_full は更に結合予測子も足した最強NB流(保守基準)。
> (当初の A1_nb_thin=8本平面特徴は **A1-FAIRNESS 検証で「ハンデ」と判明** → rich/full に修正, §敵対的検証)

| ablation | 構成 | #feat | OOF pooled | honest(nbr≥960) |
|---|---|---|---|---|
| A0_cheap | CHEAP のみ(非空間) | 18 | 15.4372 | 16.8186 |
| A1_nb_thin | CHEAP + NB平面(簡略8本) + Dense | 30 | 12.1626 | 13.7786 |
| **A1_nb_rich** | CHEAP + **NB平面フル**(実NB相当) + Dense | 50 | 12.2020 | 13.9556 |
| A1_nb_full | CHEAP + NB平面フル+結合 + Dense(最強NB流) | 58 | 12.0794 | 13.8276 |
| A2_cloud | CHEAP + 点群平面のみ | 26 | 11.9765 | 13.2435 |
| A3_cloud_dense | CHEAP + 点群平面 + Dense(median→点群 置換) | 30 | **11.3308** | 12.6816 |
| **A4_rich_all** | CHEAP + NB平面フル + Dense + **点群平面** | 58 | **11.2451** | **12.4892** |
| A4_full_all | CHEAP + 最強NB流 + 点群平面 | 66 | 11.2646 | 12.5032 |

## 結論

1. **点群平面の強さ(単体12.29)は ensemble にも乗る(検証 STACK-GAIN confirmed, シード/fold頑健)。**
   公平な cloud 上積み利得:
   - **忠実基準** A1_nb_rich 12.20 → A4_rich_all 11.25 = **−0.96ft**(honest **−1.47ft**)
   - **保守基準** A1_nb_full 12.08 → A4_full_all 11.26 = **−0.81ft**(honest −1.32ft)
   → どちらでも **pooled ~−0.8〜−1.0ft / 周辺坑井 ~−1.3〜−1.5ft の確かな利得**。
2. **median点平面を点群平面に置換(A3, 特徴数はむしろ減 30本)で 11.33** = A4 にほぼ並ぶ。
   点群平面が強すぎて **NB の median点平面特徴は冗長化**。DenseANCC とは相補(A3<A1)。
3. **周辺坑井(honest=自然nbr≥960, test/LB に効く)で利得がさらに大きい**(−1.3〜−1.5ft)
   = **test 条件でこそ点群平面が効く** → LB への転移が期待できる側。

→ **公開NB への高レバレッジ改善が確定**: `FormationPlaneKNN`(median点平面)を **点群ベース多地層平面**(exp004)に
   置換 or 併存させる。[[rogii-key-lever-offset-well]] の主役レバーを NB に正しく実装する。

### caveat(過大主張しないために)
- 本 exp は **局所スタッキング proxy**(LightGBM 1本 + 空間/cheap 特徴のみ)。公開NB の full pipeline
  (beam/dtw/pf/ncc/テンプレ差分 + LGB×3+CatBoost×3 + hill climbing + 後処理)ではない。
  **絶対値(11.2)は NB スコアではない**。意味があるのは **アブレーション差分**(空間 representation だけを変えた clean な比較)。
- **公平な基準が重要**(検証で判明): 利得は基準の強さで −0.8〜−1.0 と振れる。レンジで報告する。
- GR系(beam/dtw/pf)が点群平面の情報を一部先取りしている可能性はあるが、それらは「脇役(GRマッチ)」、
  点群平面は「主役(空間構造)」で相補的(docs §8)。利得は概ね残るはず。最終確認は **NB 本体への移植**(次)。
- stride=6 は相対比較のため(差分は保存; 検証で 3/5/10-fold・シード3種で頑健と確認)。同一 LightGBM params を全 ablation で使用。
- 利得の大きさは少数の高誤差坑井に集中(検証: 上位50坑井で SSE 削減の ~93%; 約34%の坑井は微悪化)。
  ただし競技指標は pooled なので、これは正当な利得(中央値方向も改善側)。

## 使い方
```bash
python EXP/exp006/exp006_spatial_stack.py --cache --stride 6   # 全773坑井(features.parquet にキャッシュ)
python EXP/exp006/exp006_spatial_stack.py --limit 120 --stride 12  # 動作確認
```
結果は [`results.csv`](results.csv) / ログ [`run_full.log`](run_full.log)。

## 敵対的検証(独立スケプティック3体, reject 前提・実コード再実行)

| 主張 | 判定 | 内容 |
|---|---|---|
| **STACK-GAIN**(点群上積みで ~1ft 改善) | ✅ **confirmed (0.9)** | シード{42,7,123}・fold{3,5,10}で頑健(pooled delta std~0.015)。機構も確認: corr(cloud_comb,target)=0.69 vs corr(nb_comb,target)=0.29。honest 利得が常に pooled 利得を上回る(周辺で効く)。利得は少数高誤差坑井に集中 |
| **NO-LEAK** | ✅ **confirmed (0.93)** | eval-zone TVT を +1000 破壊しても全特徴列が不変(target のみ変化)。self は cloud/dense/nb 全てで除外。GroupKFold で坑井が train/val をまたがない |
| ~~**A1-FAIRNESS**(当初 A1 は公平)~~ | ❌ **refuted (0.78)** | 当初 A1(NB平面8本)は実NB の ~20本(tvtF/tvtFw/tvtF50×6, frm_rmse×6, form統計, knn_dist)を**省いたハンデ版**。→ **忠実な NB フルブロック(NBRICH)を実装し A1_nb_rich/full を追加**(本表反映)。利得は当初 −1.0 → 公平基準で **−0.8〜−1.0** に修正(方向は不変, 上積みは生存) |

教訓: **アブレーションは「省略された側」を最強の忠実版で組まないと利得を過大評価する。** 検証が無ければ
cloud 利得を −1.0 と過大報告していた(真値は公平基準で −0.8〜−1.0)。リーク・頑健性は clean。

## 次

- **公開NB 本体への移植**: `FormationPlaneKNN` を点群ベース多地層平面(exp004 ロジック)に置換 + DenseANCC 併存。
  NB の build_well に点群平面特徴(tvtF_cloud_*)を追加し、Kaggle 上(GPU)で full pipeline の CV/LB を測る。
- honest 監視は本 exp と同じ「自然 nbr 周辺帯」で。hill-climbing/後処理は fold-aware OOF で過学習点検。
