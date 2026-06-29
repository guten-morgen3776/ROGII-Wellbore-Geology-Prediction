# exp161 — offset-UK の上限確認: exp117(group) ⊕ exp047(peer) を合体

> 依頼(ユーザ): 現状の **UK(offset-Universal-Kriging)系の上限**を確認したい。CV/LB で最良は
> [exp117](../exp117/README.md)(距離K=4近傍 + 同 typewell-group 最近傍 train を1本『追加』)。
> さらに [exp047](../exp047/README.md) では **test の PS 以前の既知点**を参照に足すと LB が向上する
> (geomatch + augment + 距離ゲート)。**これらを合体**して上限を測る。

exp117 と exp047 はどちらも [exp029](../exp029/README.md) offset-UK K=4 から分岐した兄弟で、
README/メモ上「**加法的に組合せ可能**」とされていた。exp161 はこれを実装し、**全773 honest CV で
2レバーの寄与を分解**+合体 LB 測定用の提出 NB を作る。

## TL;DR(結論: 2レバーを合体しても offset-UK の上限は下がらない)

- **全773 LOO honest CV(唯一信頼できる物差し, CLAUDE.md鉄則)**: base **10.6414**(=exp029)→ +group **10.6217**
  (**−0.0196**, exp117 と bit 一致, 発火 19境界井)。peer は LOO では構造上測れない(クラスタ前提)。
- **spatial(クラスタ=peer の本領, C0=19.045。ただし exp047 が「CV≫LB で信頼できる物差しでない」と実証済)**:
  - peer 単独 **−1.434**(=exp047 deploy 17.611 と bit 一致)が最良。
  - group 単独 −0.131(spatial holdout では境界井が増え 64井発火)。
  - **両方 −1.334 = sub-additive、かつ peer 単独より +0.0995 悪化**(個別Δの和 −1.565 ≫ 実Δ −1.334)。
- **random(散在=無害性確認, C0=10.731)**: peer **+0.022**(=exp047, 軽微な害)、group −0.003(中立)、
  両方 +0.020 ≈ peer。
- → **2レバーは clean に stack しない**(spatial では group が peer の上で害、random では peer が支配)。
  honest CV の上限は依然 group の **−0.02ft(noise規模)**で、peer の価値は clustered 限定・CV≫LB
  (exp047 の実LBは −0.16 = 52井ノイズ内)。**offset-UK 系はこの2レバーでも上限に張り付いている。**
- **提出 NB**: 両レバーが共に発火しない test 井は **exp029 と bit 一致**(リーク無・保守設計)。
- **★LB 実測(2026-06-29)= 12.112 = 4手法中 最悪**(base 12.005 すら下回る)。honest CV の反加法予測を LB が追認。
  詳細は下記「★LB 実測」節。

## parity(ハーネス健全性 — 全部 bit 一致)

| config | exp161 | 参照 | 一致 |
|---|---|---|---|
| `none / group=0 / peer=none` | **10.6414** | exp029 10.6414 | ✓ bit 一致 |
| flat persistence | **15.9099** | exp001 15.9099 | ✓(集計=公式773CV) |
| `none / group=1 / peer=none` | **10.6217**(19井発火) | exp117 augment_k4_a1 10.6217(19井) | ✓ bit 一致 |
| `spatial / group=0 / peer=none`(C0) | **19.0450** | exp047 spatial C0 19.045 | ✓ |
| `spatial / group=0 / peer=geomatch` | **17.6113** | exp047 v4 geomatch g0.5 17.611(−1.43) | ✓ bit 一致 |

→ ハーネスは exp029 / exp117 / exp047 の3基準を全て数値再現。集計は公式773 CV と同一(flat=15.9099 検算)。

## 結果マトリクス(全773 honest, [matrix_results.csv](matrix_results.csv))

| scheme | peer | group | pooled | Δ vs その scheme の C0 | 発火 peer井 | 発火 group井 |
|---|---|---|---|---|---|---|
| **none(全773 LOO)** | none | 0 | **10.6414** | — | 0 | 0 |
| **none(全773 LOO)** | none | 1 | **10.6217** | **−0.0196** | 0 | 19 |
| spatial | none | 0 | 19.0450 | 0(C0) | 0 | 0 |
| spatial | none | 1 | 18.9138 | −0.1312 | 0 | 64 |
| spatial | geomatch | 0 | **17.6113** | **−1.4337** | 583 | 0 |
| spatial | geomatch | 1 | **17.7108** | −1.3342 | 583 | 64 |
| spatial | oracle | 0 | 17.6989 | −1.3461 | 758 | 0 |
| spatial | oracle | 1 | 17.7964 | −1.2486 | 758 | 64 |
| random | none | 0 | 10.7307 | 0(C0) | 0 | 0 |
| random | none | 1 | 10.7276 | −0.0031 | 0 | 21 |
| random | geomatch | 0 | 10.7530 | +0.0222 | 80 | 0 |
| random | geomatch | 1 | 10.7503 | +0.0196 | 80 | 21 |

図: [fig_matrix.png](fig_matrix.png) — (1)全773 LOO honest CV / (2)spatial シナリオ(peer/group/oracle) /
(3)random シナリオ(無害性)。

## なぜ 2レバーは stack しないのか(機序)

1. **物差しが別**: group の利得(−0.02)は**全773 LOO で測れる坑井固有の境界補正**(19井)。peer の利得は
   **クラスタ配置でのみ顕在化する外挿距離短縮**(LOO では peer が存在しない)。両者は同じ CV 軸に乗らない。
2. **spatial で group が peer の上で害(+0.0995)**: spatial holdout は同group最近傍を遠くへ追いやり group 発火を
   増やす(19→64井)が、**peer 既知ゾーン点が既に良い局所制御点を供給している所**に、**遠い同group train 井**
   (=劣る制御点, exp117 §機序②と同じ理由)を加えると面が逆に引かれて overshoot 気味になる。peer ありの面に
   group の追加制御点は冗長〜有害。
3. **random で peer が支配**: 散在配置では peer は exp047 同様 +0.02 の軽微害、group は −0.003 で中立、合体は
   peer の符号に従う。
4. **oracle(情報上限)でも spatial は 17.70(g0)/17.80(g1)** で geomatch(17.61)と同等〜やや下。peer の真レベルを
   与えても spatial pooled は伸びず=**peer の天井も clustered シナリオの外挿短縮分に律速**(exp047 §「効くのは
   レベル」と整合、ただし pooled では geomatch≈oracle)。

→ **「上限」は offset-UK の構造で決まっており、group も peer も(単独でも合体でも)honest CV を 10.6 から
有意に押し下げない。** これは [exp104](../exp104/README.md)〜[exp110](../exp110/README.md)(面側レバー打ち止め)
/ [exp153](../exp153/README.md)(近似式の天井 11.9)/ [exp154](../exp154/README.md)(問題=経路積分外挿)と整合。

## 合体の挙動(提出 NB との関係)

- group 利得は **19/773(LOO)〜64(spatial)境界井**に律速。peer 利得は **clustered な近接 test 井**に律速。
  実 test(public 52井, おそらく pad クラスタ)で**両方が同時に当たる井は更に少数**=合体の上振れは薄い。
- exp047 の核心教訓「**peer は CV(spatial)で利得に見えても LB では符号反転〜noise内**(CV≫LB)」が効くので、
  合体 CV(spatial 17.71)を採否判断に使ってはならない。**合体の実価値は LB でのみ判定可能** → 提出 NB を用意。

## 提出ノートブック([submission_exp161_combined.ipynb](submission_exp161_combined.ipynb))

生成元 [make_submission_nb.py](make_submission_nb.py)。self-contained(凍結 variogram + train grouping を埋込,
geomatch donor は train typewell から計算、ネット不要)。先頭セルにアタッチ必須表(コンペデータのみ・追加 dataset 不要)。

**保守設計(ユーザ要件「同group/donor 不明なら exp029 と同挙動」)**:
- group: test typewell を train group プロファイルへ best-lag 照合(RMSE<2.0, overlap≥200ft)。照合不可 → grp=−1 →
  同group追加なし。
- peer: typewell GR を train donor へ float64 バイト厳密部分列マッチ → b_f+Δ 復元 → 距離ゲート(K番目train×0.5)。
  donor 不一致 or ゲート外 → peer 追加なし。
- **両方非発火の井は exp029 と bit 一致**(NB 内 `[PARITY]` で検算)。

**ローカル検証(3井 sample, 全 pass)**:
- group 照合 54群構築・geomatch donor 3/3 一致。3井は密領域 & 16-29k ft 離れ → **group 追加0・peer ゲート全除外**
  (= exp117/exp047 のローカル挙動と一致)。
- **両レバー非発火井の `|Δ vs exp029|` = 0.000000**(ユーザ要件厳守)。
- 出力 `submission.csv` = 14,151 行(sample_submission と同 id・欠損なし)。

## 再現

```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp161/exp161_combined.py --matrix --procs 8     # 全12 config honest CV(parity含む)→ matrix_results.csv(~13分)
$PY EXP/exp161/plot_matrix.py                            # fig_matrix.png
$PY EXP/exp161/make_submission_nb.py                     # submission_exp161_combined.ipynb 生成
# 単発: $PY EXP/exp161/exp161_combined.py --scheme none --peer none --group 0 --procs 8  # parity 10.6414
```

## 検証(多エージェント敵対監査ワークフロー)

3次元を並列に敵対監査(各 0 medium+ findings = **全クリーン**):

- **leak-free**: CONFIRMED CLEAN。peer/group/donor 経路は既知ゾーン `TVT_input`・`Z`・`X/Y`・typewell `GR/TVT`・
  train 由来 `b_f` のみを消費。oracle は既知ゾーンの FORMS のみ読み**提出 NB には不在**。各井は自分を近傍/peer から
  除外、CV バッチ井は真 FORMS 点群を完全除去してから既知ゾーン peer を再構成。
- **parity-combination**: ソース精査+**全773 経験的 bit-parity** で確認。`max|exp161_g0 − exp029|=0.000e+00`、
  `max|exp161_g1 − exp117_augment_k4_a1|=0.000e+00`(かつ発火 19井一致)、peer ブロックは exp047 と
  `max diff=0.000e+00`(per-well `n_peer_gated` 一致)。直交性: group は peer を一度も追加せず(0違反)、
  `nbw_t∩nbw_p=∅`(二重計上0)、`d_gate` は純距離K集合 `ord_t` 由来で group 追加に不変(26井で相互作用を実検証)。
- **kaggle-NB**: Deployment-correct。14,151行 submission.csv が sample と完全一致、VGM は exp029 resid_fit と
  byte 一致、self-contained(コンペデータ以外 attach 不要)、path/fallback 堅牢、numba 不使用。nit のみ
  (nbformat cell-id 欠落=Kaggle 許容 / no-peer 対照の 2x 予測オーバヘッド=9h 内で無害)。

→ **実装は leak-free・bit-parity・Kaggle-deployable**。CV 数値と提出 NB は信頼できる。

> 監査が挙げた honest な留保(リークではない): group の CV(−0.02)は **canonical な grp ラベル**を使うが、
> 提出 NB は test の group を **typewell-GR 照合で再導出**する(照合 RMSE<2.0 を満たす井のみ発火)。よって
> group-augment の CV はやや楽観の可能性があり、**信頼できる下限は `scheme=none` の parity(10.6414/10.6217)**。
> peer は元々 LB でしか判定できない(exp047)ので、合体の実価値は提出 LB で確認する。


## ★LB 実測(2026-06-29): 合体は逆噴射 +1.49 — なぜ両単体の改善が合わせると消えるのか

提出 `submission_exp161_combined.ipynb` → **public LB = 12.112**。**4手法中で最悪**(base 12.005 すら下回る):

| 手法 | LB | base 比 |
|---|---|---|
| base(exp029) | 12.005 | — |
| +group(exp117) | 11.523 | **−0.482**(改善) |
| +peer(exp047 凍結) | 11.844 | **−0.161**(改善) |
| **+both(exp161)** | **12.112** | **+0.107**(悪化) |

「両方とも単体では改善のはずなのに合わせると悪化」を **deployment-faithful 実測**(小クラスタ hold-out=健全レジーム、
[verify_interaction.py](verify_interaction.py) / [fig_interaction.png](fig_interaction.png))で検証。結論は当初の「group×peer の
反加法(同一 UK 面での衝突)」説より**単純**だった: **主犯は peer が健全井を overshoot で壊すこと。group はほぼ中立。both≈peer。**

### ① 決定論なので noise/seed ではない(前回framingの訂正)
UK は決定論的(シード無)で public 52井は全提出で**固定の同じ52井**。だから exp117(11.523)vs exp161(12.112)の差は
draw 違いでなく**同一52井上の決定論的事実**。⚠以前「noise/favorable draw」と書いたのは誤り(±1.6 は public→private 代表性の
話で同一52井比較には効かない)。MSE(=RMSE², 坑井別 SSE に線形)で見ると both 146.70 は base 144.12 すら超え、別坑井なら
厳密加法のはずの 128.94 を **+17.76 上回る** → 確かに「両発火坑井での衝突」が public に存在する。だが**それが何由来かは実測が要る**。

### ② 実測=健全度で層別(LB は健全レジーム; CV 全体は破綻井に支配され逆を示す罠)
773 を小クラスタ hold-out して 4条件を測り、**base RMSE で層別**(健全=base 小 が deployment/LB に相当):

| base層 | n | base | +group | +peer | **+both** | peer効果 | both効果 |
|---|---|---|---|---|---|---|---|
| 極健全 0–7 | 222 | 5.23 | 5.32 | 8.12 | 7.99 | **+2.89** | **+2.76** |
| 健全 7–10 | 157 | 8.42 | 8.35 | 9.38 | 9.16 | **+0.96** | **+0.74** |
| 可 10–15 | 162 | 12.35 | 12.37 | 12.84 | 12.74 | +0.48 | +0.39 |
| 破綻 15+ | 232 | 27.46 | 27.46 | 24.34 | 24.26 | **−3.12** | **−3.20** |

- **健全井(=deployment の多数派)では peer が +0.7〜+2.9ft 害**、破綻井では −3.2 救済。これは [exp047](../exp047/README.md) の
  「peer は健全井を壊し holdout の破綻井だけ救う(CV≫LB の正体)」を**合体について実測で再確認**。
- **group はほぼ中立**(全層 ±0.1)。**both ≈ peer**(健全層で both すら peer より僅かに良い=group は peer の上で害を足さない)。
  → 当初の「group が peer の上で害(同一面衝突)」説は**実測で支持されず**。主役は peer 単独。
- ⚠**CV 全体 pooled は both 15.96 < base 17.10(synergy −3.27)で LB と逆**。理由=hold-out は近傍井を消し全坑井を破綻させる
  (base 17.10≫健全 10.6)→ peer が救済に見える regime。**deployment は train 773 全残存で健全**ゆえ逆。**CV では原理的に
  再現できない**(peer の参照に使う近傍井を消さねば peer を作れない=健全井に peer を足す状況が CV に存在しない)。

### ③ 機序: peer の片側雲が健全な UK 面を overshoot させる
- 健全井は base/+group が真面に密着(eval ゾーンで truth に重なる, [fig_interaction.png](fig_interaction.png) 上段 黒≈灰≈青)。
- そこへ peer=**片側=ヒール側の既知ゾーン点**を足すと UK 1次面の dip が片側へ過外挿し、eval ゾーンで真から離れる
  ([exp028](../exp028/README.md) overshoot)。drift=max|pred−anchor| が健全両発火井で base 14→both 17(個別 9d5e14d4 36→64ft)。
- 実例(健全→peer/both で崩壊): 9d5e14d4 base3.6/grp3.7/**peer16.4/both16.8**、a9c9b150 7.5/9.8/**11.1/17.4**、
  ce55ba43 7.5/7.7/**22.8**/15.8。いずれも **base/group は真に密着、peer/both が overshoot**。

**訂正(ユーザの「ちゃんと実測で」要求に応えた結果)**: 当初の「group×peer が同一面で衝突する反加法」は LB 算術からの過剰解釈
だった。実測は**より単純**: **peer が健全井(deployment 多数派)を overshoot で壊し、group は中立、合体は実質 peer に等しい**。
public の +0.75「interaction」項は、少数の両発火坑井+±1.6 代表性ノイズの産物で、773-CV では robust に再現しない
(層別でも group は peer の上で中立〜微改善)。**両レバーとも robust な改善ではなく**(group=CV中立で public −0.48 は favorable draw、
peer=健全井で害)、合体は組み合わせるべき robust 利得が無かった、が実測の結論。

## 結論・採否

- **UK の上限は確認できた**: exp117(group, honest CV −0.02)と exp047(peer, clustered限定・LB −0.16=noise内)を
  合体しても、**honest CV は 10.62 から下がらず、spatial では合体が peer 単独より僅かに悪化**(sub-additive)。
  offset-UK 系は2レバーを足しても**上限に張り付いている**。
- **採否**: 🔴 **NO-GO(LB で確定)**。合体 **LB 12.112 = 4手法中 最悪**。**実測の主因 = peer が deployment の多数派(健全井)を
  overshoot で壊す**(健全層で +0.7〜+2.9ft, group は中立, both≈peer)= [exp047](../exp047/README.md) の「peer は健全井を壊す」を
  合体で再確認。group は CV 中立(public −0.48 は favorable draw)、peer は健全井で害 → **組み合わせるべき robust 利得が無い**。
- **教訓**: ①**peer 系の利得は CV(holdout=破綻井 regime)で救済に見えるが、deployment(健全井)では害**=peer は LB でしか判定
  できない(exp047 の核心、今回 deployment-faithful 層別で実測)。②individual LB「改善」が ±1.6 内なら robust でない。
  ③多様性は**同一推定器の入力を二重に弄る**のでなく**別モデルの凸ブレンド**で取れ(誤差≤max で破滅井を新生しない,
  [exp152](../exp152/README.md) LB 8.160)。④**LB 算術の「interaction」だけで機序を断定せず実測せよ**(当初の「同一面衝突」説は
  実測で peer 単独主因に訂正)。
- **本線は依然 NB/stack(LB 8.4 帯, [exp119](../exp119/README.md))/ 多様性ブレンド([exp152](../exp152/README.md) 8.160)**。
  offset-UK 単体系の精緻化はここで完全に一区切り。
