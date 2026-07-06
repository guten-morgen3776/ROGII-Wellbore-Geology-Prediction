# exp189 — UK近傍の leak-free 井選択/重み付け: oracle(exp188)にどこまで迫れるか

> 依頼(ユーザ): exp188 で UK近傍選択の oracle ceiling(支配軸=井選択、単独6.75、候補は最近傍~12本)が判明。
> 「**最近傍~12候補からの井選択/重み付け**」を **leak-free** でどこまで oracle に近づけられるかを、
> ありとあらゆる方法で徹底的に探索する。

実装: [uklib.py](uklib.py)(exp188検証済コア転記+共分散形UK) / [compute189.py](compute189.py)(規則バッテリー,
全773で5.8分) / [learned.py](learned.py)(学習型, typewell-group 5-fold OOF) / [analyze189.py](analyze189.py)。

**検算(全pass)**: base dist_k4=**10.6414** / pool12=**10.8740**(=exp188 prefix_K12) /
最近傍単独=**13.7599**(=exp188 prefix_K1) 全て厳密一致、het_a0=pool12(共分散形等価)。
レビュー3視点(leak-freeness/忠実性/bookkeeping)で確定バグゼロ(leak-free性は行単位で検証済)。

## TL;DR — **全滅。leak-free 選択/重み付けは oracle 利得(−3.9ft)の 0% しか回収できない**

**42手法(規則36+学習5+対照)の全てが base 10.6414 を上回れない。** 最良の代替でも pool12/hetero の
+0.23〜+0.25(bootstrap 95%CI が正=有意に悪化)。選択色の強い手法ほど壊滅的(argmin単一 18.6-19.8 は
**random単一 18.0 より悪い**)。機序: **「どの井が正しいか」の情報は pre-PS 区間に存在しない**
(スコアのランク力 ρ~0.2 は距離rank単体の 0.26 に劣り、argmin一致率 12-17% vs random 8.3%)。
= exp188 の警告(oracle 利得は pure-nugget offset の宝くじ)を定量確定。**動的近傍選択の路線はここで closed**。

## ladder(pooled 全773, 代表)

| 手法 | pooled | Δ vs base |
|---|---|---|
| oracle: exp188 井greedy(参照) | 6.7529 | −3.89 |
| **oracle: 12候補内 単一井(o12_single)** | **8.0835** | **−2.56** |
| **base dist_k4(現行)** | **10.6414** | **0** |
| pool12 / hetero-nugget α0.5(最良α) | 10.8740 / 10.8885 | +0.23 / +0.25 |
| swap(top4最悪knerr↔圏外最良knerr) | 11.1514 | +0.51 |
| 学習top3(HGB OOF) ← 学習型最良 | 11.6602 | +1.02 |
| top4 by backtest / by knerr | 12.3712 / 12.5135 | +1.7 / +1.9 |
| random 4本(対照) | 13.0984 | +2.46 |
| 最近傍単独(rank0) | 13.7599 | +3.12 |
| median(12arm) / 学習argmin単一 | 13.7982 / 14.2760 | +3.2 / +3.6 |
| flat(persistence) | 15.9099 | +5.27 |
| greedy leak-free(knerr鏡像) | 17.8383 | +7.20 |
| **random 単一(対照)** | **18.0097** | +7.37 |
| argmin knerr 単一 / argmin backtest 単一 | 18.5909 / 19.4201 | **+8.0 / +8.8(randomより悪い)** |

全手法(hetスイープ/cmb重み結合20種/gate/mix含む)は [summary.txt](summary.txt)・[exp189_well.csv](exp189_well.csv)。
図: [fig_ladder.png](fig_ladder.png) / [fig_diag.png](fig_diag.png)。

## 何を試したか(全て全773 honest)

1. **スコア選択**: pre-PS knerr 変種(全pre-PS/lateral限定(incl≥85)/PS手前1000・2000ft窓/残差slope/std)の
   argmin単一・top-m(2,3,4)・swap。※スコアは damp 前 raw 予測で計測(damp 後は判別力が消える=初回smokeで発見)。
2. **backtest選択**: 既知lateral末尾 25%/50%(適応カット)を擬似PSで隠しハーネス完全再現で外挿検証→argmin/top-m。
3. **greedy leak-free 鏡像**: exp188 greedy の目的関数を truth→pre-PS lateral RMSE / backtest に置換。
4. **最終予測レベル重み結合**(12arm): 1/(knerr+1)^γ(γ=1..8)/softmax(−s/T)(T=0.25..2)/top-m等重/
   median/trimmed/逆分散 — 20変種。
5. **hetero-nugget kriging**: 共分散形UK(γ形と等価変換を実証)で τ=α·(knerr−min) を対角注入、α=0.5..4。
6. **学習型**(typewell-group 5-fold OOF, HGB): 特徴=スコア群+幾何+候補信頼度(train-fold内) →
   argmin/top2/top3/softmax、kn_latソート位置別グローバル重み(NNLS)。
7. **gate/mix**: backtest margin で rule↔base スイッチ、base と50%混合。random 対照(単一/4本)。

## なぜ全滅か(機序・診断)

- **leak-free スコアに情報がほぼ無い**: per-well Spearman ρ(スコア→真のarm品質) は knerr=0.20/backtest=0.16
  (図左)。**距離rank単体の 0.26 にすら勝てず**、学習HGB(全特徴+候補信頼度)でも 0.27 = 距離と同等。
  argmin一致率 12-17%(random 8.3%)。分布は井ごとに ±1 まで広がる(逆相関井も大量)= 平均的に微弱・
  井単位で信頼不能。
- **選択は「外すと壊滅」の非対称**: 単一arm の典型品質は悪く(random単一18.0)、微弱な信号での選択は
  pooling(4井)の頑健性を捨てるだけ。selection regret median 3.9ft/mean 7.5ft(図右)。
- **backtest(デプロイ相似形)も無力**: 擬似PS外挿の成績は本番外挿の成績を予測しない
  (=[[exp094]]/[[exp182]] の prefix較正失敗と同根: prefix と eval で外挿レジームが違い、かつ eval 側の
  挙動は井固有 offset 抽選で決まる)。
- **oracle 利得の正体の確定**: exp188 の −3.9ft(井選択軸)は、post-PS の面挙動=井固有 offset
  (pure-nugget √c0≈8ft, [[exp029]]/[[exp153]])に「たまたま合う」井を真値で当てる宝くじであり、
  pre-PS のどの観測量にも写っていない。exp029(bestK学習不能)→exp108(NNLS重みtie)→exp127/128(PF選択の壁)
  →**exp189(12候補leak-free選択 0%回収)** で系譜が閉じた。

## 結論と含意

1. **UK の動的近傍選択/重み付けは NO-GO(closed)**。距離順 top4 + knerr form重み + damp(現行 base)が、
   pre-PS から到達可能な情報での実質最適。
2. exp188 の oracle ladder は「情報が面データに存在する」ことは示したが、その鍵(井固有offset)は
   **ターゲット井の post-PS を見ない限り読めない**。UK arm の改善余地は選択でなく、offset を外から与える
   別情報源(例: [[exp047]] test-peer の PS点参照=LB系)か、アンサンブル([[exp152]])に限られる。
3. 副産物: (a) damp 後の final でスコアを測ると判別力が消える(damp が arm 差を anchor に吸収)、
   (b) 共分散形UK+hetero-nugget の実装は健全(α=0 で γ形一致)だが knerr ベースの重みは単調悪化、
   (c) backtest カットは絶対ftでなく lateral 長比(25/50%)にしないと中央値~700ft の lateral で成立しない。

## 補足図: 個別坑道の近傍選択パターン([viz_patterns.py](viz_patterns.py))

> ユーザ依頼: いくつかの坑道で現行 exp117(dist4)より良くなる近傍選択を個別に可視化。
> oracle / そこそこ良くなる / ちょっと良くなる の3段階。計13坑道を4枚に。

各対象井で候補選択(距離prefix K / greedy / 単一井)を UK 評価し、改善量 delta で
oracle(最大) / そこそこ(~50%) / ちょっと(~15%)を抽出して地図化(重複回避)。灰=候補井(最近傍16)、
灰点線○=現行dist4選択、色=採用井(rN=距離rank)、黒=ターゲット既知、赤=評価ゾーン、★=PS点。

**[fig_patterns.png](fig_patterns.png)** (大改善2+中改善2)

| 井 | base | oracle | そこそこ | ちょっと |
|---|---|---|---|---|
| 91db7070(大・複数本) | 25.54 | greedy5本 rank[9,15,8,10,14]=**6.19** | K=12=18.15 | K=8=22.90 |
| d543916f(大・単一遠井) | 23.58 | greedy1本 rank[9]=**4.44** | 単一rank3=9.78 | K=3=21.81 |
| 1a518997(中・近遠混合) | 8.19 | greedy4本 rank[0,9,15,12]=**3.74** | K=16=6.32 | K=6=7.47 |
| 47222616(中・複数本) | 9.94 | greedy2本 rank[3,11]=**5.49** | 単一rank7=7.97 | K=16=9.38 |

**[fig_patterns2.png](fig_patterns2.png)** (大改善・選択多様)

| 井 | base | oracle | そこそこ | ちょっと |
|---|---|---|---|---|
| 8382f4b6(複数本・全遠井) | 22.42 | greedy3本 rank[10,13,12]=**4.61** | 単一rank7=13.24 | 単一rank3=19.50 |
| a8ed028a(単一遠井) | 22.67 | greedy1本 rank[14]=**5.80** | K=1=19.30 | K=2=19.55 |
| 9a95e33f(複数本) | 24.80 | greedy2本 rank[3,11]=**9.87** | 単一rank6=15.42 | K=3=24.63 |

**[fig_patterns3.png](fig_patterns3.png)** (大〜中改善)

| 井 | base | oracle | そこそこ | ちょっと |
|---|---|---|---|---|
| bb682ebd(複数本・遠井) | 18.03 | greedy2本 rank[11,9]=**4.20** | 単一rank7=8.17 | 単一rank2=15.89 |
| 09ec2ca9(複数本・近遠混合) | 9.98 | K=16=**5.44** | 単一rank6=7.51 | K=6=8.97 |
| 0a57a29c(単一遠井) | 7.52 | greedy1本 rank[11]=**3.27** | 単一rank5=5.25 | K=12=6.83 |

**[fig_patterns4.png](fig_patterns4.png)** (中〜小改善・近い井も)

| 井 | base | oracle | そこそこ | ちょっと |
|---|---|---|---|---|
| 11d0f5ac(複数本・近め) | 7.17 | greedy2本 rank[1,5]=**2.91** | greedy1本 rank[1]=4.80 | 単一rank5=6.64 |
| 14ad5efb(単一rank7) | 7.56 | greedy1本 rank[7]=**3.80** | 単一rank1=5.78 | K=3=6.81 |
| 044af7d1(小改善・単一rank8) | 8.06 | greedy1本 rank[8]=**5.10** | 単一rank3=6.32 | K=10=7.52 |

**図が示す構造(exp189 本文の視覚的裏付け)**:
- **oracle が選ぶ井は現行dist4選択(灰点線○)から空間的に大きく外れる**(91db7070/d543916f が顕著:
  rank9・15 の井は距離top4でなく、評価ゾーン(赤)とも別方向)。= 「近さ」でなく**井固有offset の一致**で
  選ばれている。この井を pre-PS 情報で当てられないのが exp189 の全滅の理由。
- **「ちょっと〜そこそこ」の安全な改善は距離Kの微調整**(K=6〜16)に留まり利得も小さい(−0.6〜−7)。
  一方 **oracle の大利得(−4〜−19)は距離無関係の特定井を要する**。この落差=「漸近できる範囲」と
  「oracle」の間のギャップが視覚化されている。

## 補足図2: 縦断面(断面距離 × Z)([viz_section.py](viz_section.py))

> ユーザ依頼: 上から見た図(平面)だけでなく Z軸を縦軸に取った図も。坑道は上から見ると概ね線分なので、
> その主方向(heel→toe)を横軸に切り出す。

section 方向 û = ターゲット評価ゾーン XY の第一主成分(PS基準・toe向き正)。全点(ターゲット+選択近傍井)を
û に投影 s を横軸・Z を縦軸(評価ゾーン帯にズーム、垂直ビルド区間はクリップ)。同じ13坑道を
[fig_section.png](fig_section.png)〜[fig_section4.png](fig_section4.png) に(平面図と1対1対応)。

**この断面図が offset 一致の正体を直接見せる**(TVT ≈ EGFDL−Z+C [[exp116-tvt-egfdl-z-identity]] なので Z帯の並び= TVT レジームの並び):
- **d543916f**(fig_section 2段目): oracle の rank9 井(青)は **ターゲット評価ゾーン(赤)と Z がほぼ完全に重なる**
  → 23.58→4.44。一方「ちょっと」の K=3(近傍3井)は評価ゾーンより深い側にずれる → 21.81。
  **近い井(距離top)は違う Z帯にあり、正解は距離順で選ばれない遠方の Z一致井**、が一目で分かる。
- **91db7070**(1段目): oracle 井(r8/r9/r15)は評価ゾーン Z帯に乗るが、「そこそこ」K=12 が拾う近傍井群は
  **系統的に評価ゾーンより浅い側**に固まる(だから K を増やしても 18.15 止まり)。
- **47222616/1a518997**(3〜4段目): 大 K(K=16)は候補井が **バラバラの Z帯**に散り評価ゾーンから外れる。
- 断面で見ると「距離での近さ」と「Z(=TVT レジーム)の一致」が別物であることが視覚的に確定する。
  oracle は後者を真値で選んでおり(pre-PS では読めない)、これが exp189 本文=leak-free 選択 0% 回収の理由。

## 再現

```bash
PY=EXP/exp008/.venv/bin/python
$PY -u EXP/exp189/compute189.py --procs 8    # 規則バッテリー(全773, ~6分) -> exp189_well.csv/_arm_feats.csv/_arms.npz
$PY -u EXP/exp189/learned.py --procs 8       # 学習型(OOF) -> exp189_learned.csv
$PY -u EXP/exp189/analyze189.py              # ladder/診断図 + summary.txt
$PY -u EXP/exp189/viz_patterns.py            # 個別坑道の選択パターン(平面) -> fig_patterns[2-4].png
$PY -u EXP/exp189/viz_section.py             # 個別坑道の縦断面(断面距離×Z) -> fig_section[2-4].png
```

## 一行サマリ

最近傍12候補からの leak-free 井選択/重み付けを42手法(スコア/backtest/greedy鏡像/hetero-kriging/学習OOF/gate)で
全773探索した結果、**全手法が base 10.6414 に勝てず oracle 利得の回収率 0%**(argmin選択は random より悪い)。
ランク力は距離(ρ0.26)>あらゆるpre-PS信号(≤0.25)で、oracle の井選択利得=post-PS offset 抽選と確定。
**UK 動的近傍選択の路線は closed**([[exp029]][[exp108]][[exp127]][[exp128]][[exp188]] の系譜完結)。
