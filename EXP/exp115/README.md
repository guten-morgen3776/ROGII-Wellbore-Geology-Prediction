# exp115 — データ作成の裏側の意図(地質コンパートメント vs 行政分割、飛地、mislink)

> 依頼(2点): ① 一部の坑道は『別の typewell の方が良くマッチ』する → 作成者の解釈/意図があるか?
> ② 空間的に明らかに逸脱しているのに割当 typewell がマッチ → 地層が**飛地(exclave)的**に同傾向で
> 広がっている可能性? こうした **データ作成の裏側の意図**を分析したい。

[exp113](../exp113/README.md)(割当=地質フィールド所属, 非凸)/[exp114](../exp114/README.md)(逸脱坑道もGR-TVT良マッチ)の続き。
本 exp は「逸脱」「mislink」「飛地」の正体を **GR-TVT マッチ + typewell の Geology(formation)ラベル**で解剖する。

## TL;DR(意図: 割当は**地質コンパートメント**に基づく。空間でなく地質で紐付けている)

- **空間逸脱坑道(最近傍坑井が別group)79本の内訳**: **compartment 47 / administrative 26 / mislink 6**。
  - **compartment(47)**: 別フィールドの坑道に囲まれているのに、遠い割当 typewell の方が GR-TVT で圧倒的に良くマッチ
    (corr 0.836 vs 局所 0.630)。= **同じ場所・同じ深さでも地質が違い、作成者は地質に従って紐付けた**(飛地/区画的)。
  - administrative(26): 割当と局所が同程度にマッチ = 地質的に区別しづらい(隣接の似た区画/操業境界)。
  - mislink(6): 局所の方が良い。
- **exp113 の『operator/lease 残差』(相互ペア)は実は地質的に区別可能**: 全 10 相互ペアの 19/20 方向で
  自分の typewell が相手より良くマッチ(平均 +0.143、coverage≥0.9 に限っても **99%** が自分勝ち=被覆率の人工物でない)。
- **直接の地質証拠(typewell の Geology 列)**: 相互ペアの typewell は同じ TVT で**別 formation**。
  TVT を best-shift して formation 系列が揃うか見ると、**7/10 ペアは同層序を別深度**(76–98%一致=構造位置/datum差)、
  **3/10(1-7, 9-26, 28-36)は別層序パッケージ**(15–58%=真に別の地層)。いずれも非・行政的=**地質構造**。
- **literal な飛地(exclave)も実在**: group 20・32 は空間的に **15,000–18,000ft 分離**した2塊を持ち、
  両塊とも同じ typewell に corr 0.72–0.90 でマッチ = **同地質が飛地的に広がる**(ユーザ仮説を実証)。
- **mislink 6本は構造化**(ランダム誤りでない): 2本は grp30(相互ペアで唯一 grp0 と地質が近い曖昧な区画)、
  1本は grp44(singleton, GR がノイジー)、3本は marginal(割当も corr 0.75–0.78 で十分妥当)。

→ **データ作成者の意図 = 各坑道に『自分が属する地質コンパートメント(フィールド)の参照垂直井』を割り当てる**。
紐付けは**空間距離でなく地質(formation 系列・構造位置・GR facies)で決まる**。だから(a)最近傍 typewell でない、
(b)空間逸脱でも遠い typewell が合う、(c)飛地が生じる。exp113 の非幾何残差は **operator/lease でなく地質区画**が主因。

## 図

- [fig_deviating_map.png](fig_deviating_map.png) — 空間逸脱坑道の分類(compartment/administrative/mislink)。
- [fig_reciprocal_geology.png](fig_reciprocal_geology.png) — 相互ペアの地質区別性(19/20 方向で自分の typewell が勝つ)。
- [fig_geology_evidence.png](fig_geology_evidence.png) — ★直接証拠: 相互ペア typewell は同 TVT で別 formation・別 GR形状。
- [fig_exclave_groups.png](fig_exclave_groups.png) — group 20・32 の空間分離2塊が同 typewell にマッチ(飛地)。
- [fig_mislink_detail.png](fig_mislink_detail.png) — mislink 6本の GR-TVT 深掘り。

## 中心の判別テスト(compartment vs administrative)

空間逸脱坑道(最近傍坑井が別group=local)について `match(well, assigned)` vs `match(well, local)` を best-lag GR-TVT corr で比較:
- assigned ≫ local(gap>0.10)→ **compartment**(同位置でも地質が違う=作成者は地質に従う)
- assigned ≈ local(|gap|≤0.05–0.10)→ **administrative**(同一地質を分割)
- assigned < local → **mislink 候補**

corr は scale/offset 不変なので GR 校正差ではなく**GR形状(層序)**の一致を測る。被覆率(coverage)も両者 median 1.0 で対等。

## 数値の要点

| 検証 | 結果 |
|---|---|
| 逸脱坑道 compartment/administrative/mislink | 47 / 26 / 6 |
| compartment の corr: 割当 vs 局所 | 0.836 vs 0.630 |
| 相互ペア 自>相手 の方向割合 | 19/20(平均 +0.143) |
| 相互ペア 自>相手(partner被覆≥0.9 限定) | 99%(n=380) |
| 相互ペア formation: best-shift で揃う(同層序別深度) | 7/10 |
| 相互ペア formation: shift でも揃わない(別層序) | 3/10(1-7, 9-26, 28-36) |
| 空間 exclave group(分離2塊) | 20, 32(両塊 corr 0.72–0.90) |
| mislink 候補 | 6/773(2本 grp30 曖昧区画 + 1本 singleton + 3本 marginal) |

## 再現

```bash
python3 EXP/exp115/analyze_intent.py        # compartment/administrative/mislink分類, 相互ペア, exclave検出
python3 EXP/exp115/viz_intent.py            # fig_deviating_map/reciprocal_geology/exclave_groups/mislink_detail
python3 EXP/exp115/viz_geology_evidence.py  # ★Geologyラベル証拠 + datum-shift確認
```

## 敵対的検証(workflow: verify-geological-compartment-claim)— 3/3 confirmed

独立3エージェントが中心主張「割当は地質コンパートメント(非・行政的)」を検証し、**全員 geological_confirmed**:

- **circularity 完全解消**: group typewell を「その坑道自身の typewell を除外」して再構築しても gap=**0.519**(self>partner 99.4%, 20/20方向)。
  **inflation = 0.00000(厳密)** — group 内の typewell ファイルは全て1本のマスター曲線のバイト同一スライスなので leave-own-out は数学的に no-op。
  self-match は per-well リークでなく**真の group 共有参照**。typewell は最も浅い lateral より 12–26ft 浅くまで延び、horizontal GR の再索引でない独立測定と確認。
- **self は全54group中で最良マッチ**(argmax 95%, top-3 100%)= 相手だけでなく全 group に対して自分の typewell が最良。
- **NULL検定(決定的)**: 同位置ペア内で A/B ラベルをシャッフルすると gap が **0.014±0.007 に崩壊(z=23.3, p~0)**、40回中0回が実測 0.17 に届かず。
  = 行政的(空間クラスタ+任意割当)では再現不能な**地質情報**を割当が持つ。
- **best-lag 過学習を反証**: lag0 にすると gap は**むしろ拡大**(0.637)、held-out 区間でも 0.375(92% self勝ち)。partner に affine 校正+lag を与えても 4.46 API 劣る。
- **コンパートメントの正体=断層境界の構造区画**: formation-top オフセットは**コヒーレント**(per-marker std 1.7–13ft / 平均 75–495ft = std/|mean| 0.01–0.06)=実在の断層落差(中央 |throw|~163–372ft)。
  gap の 73% は datum(構造)で除去可、**27% は最適 datum 後も残る GR形状(facies)差**。一部は真に別層序(group34 等)。

→ exp115 の結論は**多経路で裏付けられた**: 同位置・同深さの別 group は **同じ地域層序が断層で~100–500ft ずれた構造区画**(+一部 facies/別層序)で、行政分割ではない。

## 正直な留保

operator/lease のメタデータはデータに無いため、「地質コンパートメント」と「地質境界に沿った operator/lease」を
完全には分離できない(操業権はしばしば地質区画に沿う)。**確実に言えるのは、割当が geology(formation 系列・構造位置・
GR facies)を確かに追っている**こと=空間逸脱・飛地は**実在の地下構造**の反映で、雑な紐付けではない。

## 結論

ユーザの2つの問いへの答え:
1. **『別 typewell の方が良くマッチ』する坑道(mislink 6本=0.8%)はランダム誤りでなく、地質的に曖昧な境界**
   (grp30↔grp0 のような地質が近い区画、ノイジー singleton)に集中。作成者の地質ベース紐付けと整合し、矛盾しない。
2. **空間逸脱でも typewell が合うのは『地質コンパートメント/飛地』が実在するから**。同じ map 位置・同じ深さでも
   別フィールドは別 formation/構造位置/facies を持ち、坑道は自分の地質区画の参照井に正しく紐付く。literal な飛地
   (group 20・32)も実在。**裏側の意図 = 空間でなく地質で typewell を紐付ける**。
