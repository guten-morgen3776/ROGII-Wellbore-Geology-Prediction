# exp118 — typewell の「切り出す深さ」はどう決まるか

> 問い(ユーザ): 同じ垂直井から異なる深さで切り出して typewell を作るとあるが、**切り出す深さはどう決めている**のか。
> PS 以降の区間はほぼ平坦だから、**PS の深さ周辺を切り出している**のか?

前提([exp112](../exp112/README.md)): group 内で typewell スライスは **下端 tw_max が完全共通**(master 垂直井の底)、
**上端 tw_min のみ可変**。→ 「切り出す深さ」の本質 = 各 well のスライス**上端 tw_min** が何で決まるか。

## 答え:**PS 周辺ではない。スライスは well の『heel(最浅)→ group 共通の底』全区間を覆う**

- **スライス上端 tw_min ≈ well の最浅 TVT(≒ heel/着地点)**。残差 `tw_min−tvt_min`= mean **−5.8ft** / std **56ft** / corr **0.996**
  (上端は well 最浅のわずか ~6ft 上に余白)。heel_tvt でも同じ(corr 0.996)。
- **PS 深さは規定子でない**: `tw_min−ps_tvt`= mean **−722ft** / std 179ft / corr 0.960。**上端は PS より約 720ft 浅い**。
  → PS は**スライス上端から 82% 位置(深部)**で、中央でも切り出し基準でもない。
- **スライス下端 tw_max(group 内共通)= master 垂直井の底**。`tw_max−(group内最深well)`= **+94ft**(std 31)
  =「フィールドで最も深く掘られた地質 + ~94ft 余白」を全 well が共有。
- **被覆**: tw_min ≤ well最浅=**99%** / tw_max ≥ well最深=**100%** / PS は [tw_min,tw_max] 内=**100%**。

つまり、typewell は **その水平坑井が縦断する全 TVT 区間**(build/着地の heel=最浅から、ターゲット帯=最深の下まで)を
覆うように切り出されている。可変な上端は **各 well が着地する最浅深度**を追い、下端は **フィールド共通の master 底**で固定。

## なぜ PS 周辺でないか(機序)

typewell は geosteering の**参照ログ**で、坑井の GR を**全点で**type log に対応づけて縦位置を決めるため、
坑井が通る TVT を漏れなく覆う必要がある。eval ゾーン(PS以降)は確かに平坦(TVT≈一定≈PS)だが、
**既知(PS前)区間は heel から ~720ft 降下して着地**しており、その降下区間も覆わねばならない。だから切り出しは
PS 周辺の狭い窓でなく、**heel→共通底の広い窓**(中央値 ~880ft span)になる。PS はその深部(82%)に位置する。

ユーザの直感「eval が平坦だから PS 周辺を切る」は、eval だけ見れば自然だが、**typewell は eval でなく坑井全体
(特に PS 前の降下区間)を覆う**ために広く切られている、というのが実データの答え。

## 補足: eval 区間の TVT は未知だが、切り出しは「既知の最浅」で決まる(ユーザ指摘)

> 指摘: eval 区間の TVT は未知のはず(train では既知だが)。上の `tvt_min` は eval を含む全区間の最浅では?

検証 → **well の最浅 TVT は 100% の井で『既知(PS前)区間』にある**(`full_min==known_min`=100%、
`known_min≤eval_min`=100%、eval が既知最浅より浅くなる井=**0**)。eval 区間は heel より中央 **+732ft 深い**=
深部の平坦帯で、最浅にはなり得ない。

| スライス上端 tw_min の規定子 | mean / std | corr |
|---|---|---|
| **既知区間の最浅 TVT(=heel/着地, 推論時に既知)** | −5.8 / 56 ft | **0.996** |
| eval 区間の最浅 TVT(推論時は未知) | −709 / 179 ft | 0.960 |

→ 切り出し上端は **坑井の『既知側の最浅 TVT(heel/着地点)』** で決まる。eval の未知 TVT は深部にあり最浅にならないので
**切り出しに関与しない**。本 exp の結論は**既知情報のみで成立**しており、eval の未知性に依存しない(`tvt_min` は偶然でなく
構造的に `known_min` と一致)。

### 上端と下端は非対称(下端は既知から切らない / eval が PS より深くてもはみ出さない)(ユーザ指摘2)

> 指摘: 上端も下端も既知区間 TVT で切っている? eval の一番深い位置が PS より深かったら TVT は typewell から外れるのでは?

- **上端 tw_min** = per-well・**既知**(heel/着地, corr0.996)。
- **下端 tw_max** = **group 共通の master 底**(group内ばらつき=**0.0ft**)。**per-well の既知 TVT からは切られていない**。
  各坑井の既知最深(≈PS)より平均 **+156ft 深い**。
- **eval は PS より深く潜る**: 87% の坑井で(中央 +13ft, 最大 +99ft)、既知最深より深くなるのも 72%。
  → もし下端を各坑井の既知最深で切っていたら eval は大半はみ出していた。
- **だが下端が深い master 底なので eval 最深を 100% の坑井で覆う**(はみ出し=**0/773**, 余白 median 142ft / min 3ft)。

機序: master 底 =「フィールド最深 well(eval含む)+ ~94ft」=フィールド内のどの eval drift も覆う深さに固定。
**設計の非対称性**: 上端=各坑井の heel にタイトに切る / 下端=未知の eval drift を見越した group 共通の深い master 底。
→ eval が PS より深くても typewell からはみ出さない。

## 図

- [fig_slice_top.png](fig_slice_top.png) — 上端 tw_min は **well 最浅 TVT で規定**(corr0.996, 左)/ **PS では規定されない**(右)。
- [fig_slice_ladder.png](fig_slice_ladder.png) — 代表16坑井の梯子図: typewell スライス(青)が well 区間(橙)を heel(緑)
  から共通底まで覆い、PS(赤▽)は深部にある。

## 数値の要点

| 量 | 規定子 | 残差 mean / std | corr |
|---|---|---|---|
| スライス上端 tw_min | **well 最浅 TVT(≒heel)** | −5.8 / 56 ft | **0.996** |
| 〃 | PS TVT | −722 / 179 ft | 0.960 |
| スライス下端 tw_max(group共通) | group内最深well + 余白 | +94 / 31 ft | — |
| PS のスライス内位置 | — | 上端から **82%**(深部) | — |

## 再現

```bash
python3 EXP/exp118/analyze_cut.py   # cut_table.csv, fig_slice_top.png, fig_slice_ladder.png
```

## 結論

typewell の切り出し深さは **PS 周辺ではなく、坑井が縦断する全区間(heel の最浅 → フィールド共通の master 底)を
覆う**ように決まる。可変なのは**上端=各坑井の最浅 TVT(着地深度)**、下端は **group 共通の master 底**で固定
(=[exp112](../exp112/README.md) の common-bottom datum)。PS はスライス深部(82%)に位置し、切り出し基準ではない。
