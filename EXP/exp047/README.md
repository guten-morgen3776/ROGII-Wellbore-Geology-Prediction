# exp047 — test-peer 既知ゾーン増強(test井同士を互いのオフセット井にする)

> **施策**: 提出(test予測)時、参照点群は train 773井のみ([exp029](../exp029/README.md) の
> `run_submit`)だが、hidden test の各井には **PS点までの既知 `TVT_input` が入力として与えられる**。
> code competition なのでカーネル内で全 test 井を同時に読める → 「test井Aの既知ゾーン」を
> 「test井Bの参照点群」に加えるのは**ターゲット(評価ゾーンTVT)を一切使わないリークフリーの増強**。
>
> **狙い**: 支配誤差は外挿域に集中(h>500ft で MAE×1.5, [exp029](../exp029/README.md))、CV≫LB の主因も
> 飛地/エッジ外挿([[rogii-exp010-edge-extrap]])。test井が train 被覆の薄い領域に固まっていれば、
> **最近傍の実データが test ピアになり外挿距離そのものを縮める**。「同じデータで近傍数を増やす」
> (exp029で否定)ではなく**新しい実測点を足す**=推定改善カテゴリ(K3→4 で CV−0.22→LB−0.19 のほぼ
> 等倍転移を実証した唯一のカテゴリ)。

## 仕組みの直感的解説(Q&A) — はじめに読むと理解が早い

施策の中身を口頭で噛み砕いた補足。式の詳細は後続セクション、実装は
[exp047_submit.py](exp047_submit.py) の `predict_well` / `build_test_peer_reference` 参照。

### Q1. PS以降は `TVT` がわからないのに、どうやって補完しているの?

**A. 隠されているのは TVT という"ラベル"だけで、坑跡の幾何 `X,Y,Z` は評価ゾーンも含めて全行わかっている**。
ここが全ての出発点。物理構造を `TVT = −Z + form_f(X,Y) + b_f` に分解すると:

- `−Z`(坑跡の深さ): 評価ゾーンも**完全に既知**(引き伸ばしでなく実測)。
- `form_f(X,Y)`(地層面): 自井ではわからない → 近傍オフセット井から**クリギングで空間補間**。
- `b_f`(井ごとの鉛直定数): 後述のアンカーで**相殺されるので求めなくてよい**。

予測は PS点(最後の既知点=`aidx`)の実測 `anchor` を起点に
`p = anchor + base − base[aidx]`(`base = −Z + form_f`)。
PS点では `p=anchor` にピタリ合い、評価ゾーンでは「PS点からの `base` の変化分」だけ動く。
自信がない遠方・既知ゾーン当てはまりが悪い地層では `damp·exp(−dist/blend_l)` で
**persistence(横引き=`anchor` 一定)へ回帰**([[rogii-key-lever-offset-well]])。

### Q2. それって「推定した地層面を test の座標まで引き伸ばした」ってこと?

**A. ほぼそうだが、引き伸ばすのは TVT 全体でなく `form_f` の "傾き・形状" だけ**。
`base[aidx]` を引くので面の**絶対高さは使わず**、「PS点から評価ゾーンへ進むと面がどれだけ
傾く/うねるか」という勾配情報のみを外挿する。イメージは「**PS点に画鋲を刺し、オフセット井が
示す地層面の傾きに沿って線を伸ばす**」。test の `X,Y` が周囲オフセット井の凸包の外側だと
"外挿" になり、ここで dip 過外挿(overshoot)が起きるのが最悪井の根本原因
([[rogii-exp028-rawuk-rootcause]])。**exp047 の狙いは「引き伸ばす距離を物理的に縮める」こと**。

### Q3. peer点って test の既知の点のこと?

**A. yes。「自分以外の test井(B,C..)の、PS までの既知ゾーンの点」**。各 peer 点から使うのは
`X,Y,Z,TVT_input`(既知ゾーン)+ typewell `GR`(geomatch用)だけ。**どの test井の評価ゾーン
(`TVT_input=NaN`=答え)も一切触らない**ので、Bの既知ゾーンをAの参照に足すのはリークフリー。
これが成立するのは code competition で**カーネル内で全 test井を同時に読める**から。

### Q4. train からわかることしか使わないなら意味あるの?(=循環では?)

**A. 循環ではない。train から借りるのはスカラ1個(`b_f`)だけで、面の中身は peer の新規実測**。
peer点の面の値は `form_f = TVT_input + Z − b_f` で:

- `TVT_input + Z` = その test井が実際に掘って観測した値 = **train に存在しない新しい実測点**
  (しかも train 被覆が薄い領域にある)。
- `b_f` = train donor から借りた鉛直オフセット定数 = **プロファイル全体を一律上下シフトするだけ**。

測量のたとえ: train=既知ベンチマークのある地図、peer=未測量地帯を貫く**新しい測量トラバース**
(高度計のゼロ点だけ未知)、geomatch(b_f)=近くの train ベンチマークから**基準標高1個を借りて
ゼロ合わせ**。ゼロを借りてもトラバース各点は本物の新規測定。これが「同じデータで近傍K増やす
(=新情報ゼロ・LB非転移 [[rogii-exp029-interp-extrap-k]])」でなく「新しい実測点を足す
(=推定改善カテゴリ・CV−0.22→LB−0.19 等倍転移を実証した唯一のカテゴリ)」である理由。

### Q5. 「レベル情報が価値を担う(形状のみは害)」の "レベル情報" って何?

**A. 地層面の絶対的な高さ(鉛直基準)= `b_f` のこと**。「形状・勾配」と対になる概念。

- 形状・勾配 = 「Xに1000ft進むと面が5ft上がる」相対的な傾き。
- レベル = 「そもそもこの面は TVT=11373 の高さにある」絶対基準。

**なぜ Q1ではレベル不要なのに peer点ではレベルが効くのか**(一見矛盾):
- ターゲット井の自分の予測 → PS点の実測 `anchor` という**自前の基準点**があるので b_f は相殺(Q1)。
- peer点を train 点群に**混ぜて**クリギングに使う時 → peer点はターゲットのアンカーと無関係に
  train点と一緒くたに補間される。**間違った高さに置くと train点との"段差"を本物の地形と誤解し、
  面を不自然に傾ける=偽の勾配を注入**する。これが levelfree(+2.26害)/vraw(形状のみ+0.63害)の正体。
- geomatch は typewell GR 厳密マッチで donor の b_f を oracle級(誤差 median 0.000ft)で復元 →
  peer点が正しい高さに載り −1.43ft の利得。**レベル情報=測量トラバースを正しい基準面に登録すること**。

### Q6. 結局どういう時に有効/無効/有害?

| 状況 | 結果 | 理由 |
|---|---|---|
| **有効**: test井が train疎領域にクラスタ(`spatial`) | **−1.43ft** [CI −2.10,−0.80], P=1.000 | 外挿だった所に近傍実測点 → 外挿距離が縮み面推定改善 |
| ├ peer が train最近傍の2倍以上近い(532井) | −1.35ft | |
| ├ 1〜2倍(137井) | −0.17ft | |
| └ peer の方が遠い(56井) | ±0 | 距離ゲートが遮断 |
| **無効だが無害**: test井が train被覆に散在(`random`) | +0.02ft [CIゼロ跨ぎ] | 元々外挿距離が短く新点の価値ゼロ |
| **無効だが無害**: geomatch 失敗 | C0 に grace degrade | peer スキップ |
| ❌ **有害(素朴実装・修正済)**: 対等競合 / レベルフリー / 距離無視 | +4.13 / +2.26 / +0.21 | augment政策・geomatch・距離ゲートで各々回避 |

→ **片側ベット(下振れ≈0・上振れ−1.4×希釈率)**。実利得は実 test の空間配置次第で、
提出ログ `[SCENARIO]` ブロック(geomatch一致率/peer採用率/距離比/|Δpred|)で実測する。
`|Δpred|≈0` なら散在寄り→LB は exp029(12.005)同等のはず。

## test に無い情報の壁と2ルート(経緯)

test の horizontal は `MD,X,Y,Z,GR,TVT_input` のみ・typewell は `TVT,GR` のみで、
**train が持つ地層面標高6列(ANCC..BUDA)も typewell Geology も無い**。よって「トップ点をそのまま追加」は不可。
ただし物理構造 `TVT = −Z + form_f(X,Y) + b_f`(形を変えると `form_f = TVT + Z − b_f`, b_f=その井のTVT座標系での
地層トップfのTVT値; 実データで検算済: 000d7d20 1行目 TVT+Z=1977.45, b_ANCC≈11373=typewell TVT帯)から:

- **Route A(levelfree, test実行可能)**: peer の既知ゾーンから `v = TVT_input + Z` を作ると、各地層面と
  「井ごとの定数1個(b_f)」しか違わない。定数は **train-only UK 面への median offset で自己校正**して除去し、
  オフセット除去済み点を点群に追加。レベル情報は足せないが、ターゲット予測は `anchor + base − base[aidx]`
  で面レベルが元々相殺される設計なので、欲しいのは**勾配・形状情報だけ**(支配誤差=面勾配ズレ
  [[rogii-exp027-error-trend]]/dip過外挿 [[rogii-exp028-rawuk-rootcause]])。
- **Route B(typewell dedup で geology 復元)**: test typewell の GR を ~54-57 ユニーク型井
  ([[rogii-typewell-dedup]])にマッチングし datum shift を推定 → Geology 境界を移送 → b_f 確定で絶対値つき復元。
  Route A で不足する場合のみ実装。

## 検証設計(擬似testバッチCV)

773井をバッチに分割し、バッチ B 内の各井 w を「test井」として予測:

- **参照 = バッチ外の井(フル軌跡) ± バッチ内ピア B\{w}(既知ゾーンのみ)**。
- バッチ分割2方式で実テストの空間配置の不確実性を挟み撃ち:
  - `spatial`: 井median座標の KMeans(k=16, ~48井/バッチ ≈ public 52井)= 「testが train疎領域に固まっている」シナリオ
  - `random`: 同サイズランダム = 「testが train被覆に散在」シナリオ(利得~0・無害性の確認)
- 条件: **C0**=peerなし(現行提出の模擬) / **C1**=oracle peer(train FORMS列をそのまま=情報上限・test不可)
  / **C2**=levelfree peer(Route A・test実行可能)
- 機構・パラメータは [exp029_offset_uk_k4.py](../exp029/exp029_offset_uk_k4.py) と**完全同一**
  (K=4, UK, 凍結 `partA_variogram.json` 同梱コピー, damp/cap/blend 据え置き)。peer は K=4 近傍選択で
  train 井と対等に競合(別枠で足さない=有効Kを変えない)。

### 事前登録の判定基準

1. **R0 パリティ**(バッチ無し, 全772他井参照): pooled = **10.641**(exp029一致)± 0.01 必須。flat pooled = **15.9099** 必須(集計検算)。
2. **キルテスト**: spatial の ΔRMSE(C1−C0) が **−0.05ft 未満の利得なら死**(最有利シナリオ+情報上限で出ない利得は実テストで出ない)。
3. 生存時: C2 が C1 の利得の相当部分を保持するか(Route B の要否判断)、random で **C2−C0 ≤ +0.02**(無害性)。
4. 最終採否は本線 gated stack への寄与と実LB([[rogii-exp010-edge-extrap]] CV≫LB、public 単独採否禁止)。

```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp047/exp047_peer_aug.py --scheme none --procs 9                     # R0 パリティ(期待10.641)
$PY EXP/exp047/exp047_peer_aug.py --scheme spatial --peer none    --procs 9  # C0
$PY EXP/exp047/exp047_peer_aug.py --scheme spatial --peer oracle  --procs 9  # C1 キルテスト
$PY EXP/exp047/exp047_peer_aug.py --scheme spatial --peer levelfree --procs 9 # C2
$PY EXP/exp047/exp047_peer_aug.py --scheme random  --peer none/oracle/levelfree ...
$PY EXP/exp047/exp047_analyze.py                                              # 集計+図
```

## 結果(full 773 × 19 ラン)

**R0 パリティ合格**: pooled 10.6414 = exp029 の 10.641、flat 15.9099 = exp001(全ランで一致)→ ハーネスは公式CVと同一集計。

### 最終スコア表(pooled RMSE; − は C0 比改善)

| 形態 | spatial(クラスタ, C0=19.045) | random(散在, C0=10.731) | test実行可否 |
|---|---|---|---|
| v1 oracle **compete** | 23.179 (**+4.13** 押し出し害) | 10.730 (±0) | — |
| v1 levelfree compete | 25.349 (+6.30) | 10.709 (−0.02) | — |
| v2 oracle **augment** | 17.580 (−1.47) | 10.942 (+0.21 ゲート無し害) | ✗(FORMS列) |
| v2 levelfree augment | 21.303 (**+2.26** 校正ノイズ害) | 10.955 (+0.22) | ○だが有害 |
| v3 vraw+bias-dummy, gate1.0 | 19.672 (+0.63 形状のみ=害) | 10.747 (+0.02) | ○だが無益 |
| v3 oracle, gate1.0 | 17.581 (−1.46) | 10.783 (+0.05) | ✗(=天井) |
| **v4 geomatch, gate1.0** | **17.557 (−1.49)** | 10.784 (+0.05) | **○** |
| **v4 geomatch, gate0.5 ★推奨** | **17.611 (−1.43)** | **10.753 (+0.02)** | **○** |

### paired bootstrap(井単位, 95%CI)

- **spatial: geomatch g0.5 − C0 = −1.434 [−2.10, −0.80], P(改善)=1.000** — クラスタシナリオで頑健な利得
- **random: geomatch g0.5 − C0 = +0.022 [−0.014, +0.066], P(改善)=0.149** — 散在シナリオで統計的にゼロ(無害)
- **geomatch − oracle = −0.02 [−0.55, +0.48]** — b_f 復元は**オラクルと区別不能**
- vraw − oracle = +2.09 [+1.48, +2.74] — **peer の価値はレベル情報が担う**(形状のみは害)

### 知見(設計に効いた3つの失敗と修正)

1. **押し出し害(v1)**: peer を K=4 近傍選択で train と対等競合させると、クラスタでは 722/773 井で
   K枠全てが peer 化 → 点群が「既知ゾーンだけの狭い片側 footprint」に縮退 → 1次トレンドの
   評価ゾーン方向過外挿が増幅(exp028 dip-overshoot の peer 版)+既知ゾーン同士の重なりで knerr が
   良く見え damp が過信。→ **augment 政策**(train K=4 不変の錨+peer は別枠・別キャップ)で −1.47 に反転。
2. **校正ノイズ害(Route A)**: レベル定数 b_f を train-UK 面への median offset で自己校正すると、
   面が狂っている場所ほど校正誤差が peer ごとにバラバラ=**偽勾配の注入**で +2.26 害。
   bias-dummy UK(重み和ゼロでレベル遮断)でも +0.63 害 → **レベルフリー系は全滅**。
   oracle(真レベル)との分解で「効くのはレベル、形状のみは害」を実証。
3. **遠距離 peer 害**: augment が距離無視で peer を足すと random 配置で +0.21 害(遠い既知ゾーン
   クラスタがトレンドを傾ける)。→ **距離ゲート**(K番目 train 近傍距離×0.5 より近い peer のみ)で
   +0.02(CI ゼロ跨ぎ)まで消失、spatial の利得は −1.43 と 96% 維持。

### Route B (geomatch) の精度

- 恒等式 `form_f = TVT + Z − b_f` は **std < 0.007ft で厳密**(b_f = typewell Geology の地層f上端TVT)。
- typewell は完全一致でなく**窓偽装が支配的**(698/752 GR完全一致グループが他の厳密部分列)→
  GR float64 **バイト厳密部分列検索**で donor 同定+シフトΔ推定(誤マッチ実質ゼロ)。
- LOO 検証(773井): **一致 760/773 (98.3%)、|b復元誤差| median 0.000ft / p99 0.01ft / max 4.4ft** = oracle 級。
- ★ただし spatial バッチでは一致率 57%(438/773; 0/31 のバッチも)= **テッセレーション**
  ([[rogii-exp026-typewell-tessellation]])で typewell マスターが地域局所的なため、クラスタごと抜くと
  donor も消える。一致失敗 peer はスキップ(=C0 に grace degrade)なので害はない。
  実テストでの一致率は不明だが、**カーネル内でログ出力すれば提出時に実測可能**。

### 機構の確認(deploy形 geomatch g0.5, spatial)

| 層 | n | per-well Δrmse mean |
|---|---|---|
| peer が train 最近傍の2倍以上近い | 532 | **−1.353** |
| 1〜2倍 | 137 | −0.167 |
| peer の方が遠い | 56 | +0.029 (≈0) |

→ ゲート設計どおり「**効く場所(peerが近い)だけで効き、効かない場所では何もしない**」。

## 結論と採否

- **機構は実証**: test井ピア既知ゾーン増強は、(a) augment政策 (b) geomatch b_f復元 (c) 距離ゲート の
  3点セットで「クラスタシナリオ −1.43(P=1.000)/散在シナリオ ±0」の**片側ベットに整形できた**。
- **実LBへの期待値はテスト空間配置に依存**(2シナリオで挟み撃ち)。exp010(CV≫LB の主因=飛地/エッジ
  外挿)は test が spatial 寄りであることを示唆するが、実テストでは train 773 が常に参照に残るため
  シミュレーションの C0 悪化も peer 利得も**上振れ側の見積もり**。実利得はこの間のどこか。
- リスク構造が良い(下振れ ≈0・上振れ −1.4×希釈率)ので、**次手 = run_submit への組込み+1提出での試金石**。
  提出時に geomatch 一致率・ゲート通過 peer 数をログし、実テストの「シナリオ位置」を観測する。
  本採用は gated stack([[rogii-exp041-gated-combiner]])経由の効果確認後(public 単独採否禁止)。

## 提出スクリプト([exp047_submit.py](exp047_submit.py))

exp029 提出パスにデプロイ形(geomatch + augment + gate0.5)を組み込んだ self-contained 提出スクリプト。

- **検証済**: `--no-peer` 出力が exp029 `--mode submit` と**ビット一致**。ローカル3井サンプル(互いに
  16k〜29kft 離れ)では geomatch 3/3 一致・**ゲートが全 peer を正しく除外**し peer 版も exp029 とビット一致
  =「peer が遠ければ何もしない」を実機確認。
- **出力**: `submission.csv`(peer版=提出用) / `--also-nopeer` で `submission_nopeer.csv`(対照) /
  `exp047_submit_diag.csv`(per-well: gated peer 数・距離比・|Δpred|)。
- **ログ末尾の `[SCENARIO]` ブロック**が実testの空間配置の観測値(geomatch一致率 / peer採用率 /
  dist比 / |Δpred|)。**|Δpred|≈0 なら LB は exp029(12.005)と同等のはず** — ΔLB はこのブロックと
  突き合わせて解釈する(これが提出の主目的=シナリオ測定)。

Kaggle 実行: `exp047_submit.py` と `partA_variogram.json` を dataset として添付(JSON は
`/kaggle/input/*/partA_variogram.json` も自動探索。不在なら exp029 と同一手順で再fitにフォールバック)。
データセット dir は `train/*__horizontal_well.csv` の glob で自動検出。

```bash
python exp047_submit.py --also-nopeer      # 提出用 + 対照 + 診断CSV
```

## 一行サマリ

test井同士を互いのオフセット井にする増強は、素朴版(対等競合/レベルフリー)は全て有害だが、
**augment+距離ゲート+typewell厳密マッチb_f復元(geomatch)で「クラスタ配置なら−1.4ft・散在なら±0」の
片側ベットに整形できる**(oracle と区別不能の復元精度)。価値は test の空間配置次第 — 提出試金石で観測する。

## 生成物

| file | 役割 |
|---|---|
| `exp047_peer_aug.py` | 本体(exp029 K=4 UK 忠実コピー + バッチCV + peer増強4モード×2政策×距離ゲート + geomatch) |
| `partA_variogram.json` | exp029 と同一の凍結バリオグラム(コピー) |
| `exp047_results.json` | 全 19 run の pooled 結果 |
| `exp047_perwell_*.csv` | per-well 診断(rmse, 近傍内peer数, 最近傍距離 train/peer) |
| `exp047_analyze.py` | 集計・bootstrap CI・図 |
| `exp047_report.txt` | 最終数値レポート |
| `fig1_peer_aug.png` | 条件別 pooled RMSE / peer近接度×per-well利得 |
| `run_all.sh` `run_aug.sh` `run_v3.sh` `run_v4.sh` | 各版のフルラン・スクリプト |
| `full_run*.log` | 実行ログ(geomatch バッチ別一致率を含む) |
