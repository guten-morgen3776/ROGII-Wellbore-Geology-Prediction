# exp033 — 各 base 予測子の 773井 leak-free CV と強み/弱みの定量分析(PF/offset 以外の改善余地の発掘)

> 目的: 単一手法の深掘りでなく**全体の底上げ**。PF と offset井KNN は深掘り済みなので、
> **それ以外(GR系 beam/sc/dtw・メタ特徴・後処理・結合器)に realizable な改善余地があるか**を、
> まず各手法を 773井 leak-free CV で計測し、強み/弱みを定量化して判定する。
> 関連: [docs/public_notebook_analysis.md](../../docs/public_notebook_analysis.md), [[rogii-exp028-rawuk-rootcause]], [[rogii-exp019-stack]]。

## 手法と監査

- 公開NB の base 予測子は **ラベルを使わないアルゴリズム的予測器**(GBDTスタックは別層)。
  - GR系(beam/dtw/sc/pf): 自井の既知GR + typewell のみ参照 → 構造的に leak なし。
  - offset系(tvtF/dense/cloud): self_wid 除外の LOO → leak なし。
- → `exp008/features.pkl`(3.59GB, 773井フル)から各列をそのまま取り出せば **再ビルド無しで leak-free CV** になる。
- **集計監査(2点で確証)**: flat persistence pooled = **15.9099**(exp001 一致=ハーネス集計が公式773CVと同一)、
  cloud_comb pooled = **12.2919**(exp004 一致=offset の leak-free 再現)。
- スクリプト: `extract_method_preds.py`(抽出)→ `analyze_methods.py`(精度/多様性/oracle/regime)
  → `stack_realizability.py`(realizable 判定)→ `postproc_smoothing.py`(後処理レバー)。
  数値は [results.md](results.md) と各 CSV。

---

## 1. 各手法の精度(773井 pooled RMSE, leak-free)

| 手法(family最良) | pooled | clip±100 | best-shrink | per-well中央 | flat勝率 | 壊滅井率 |
|---|---|---|---|---|---|---|
| **cloud_comb**(offset, tamed) | **12.29** | 12.29 | 12.27 | 8.31 | 78% | 0% |
| pf_ancc(PF) | 14.82 | 14.82 | 13.55 | 8.17 | 63% | 0% |
| **beam_mean**(GR, bounded) | **15.77** | 15.77 | 15.75 | 10.03 | 54% | 0% |
| flat persistence | 15.91 | — | — | 10.67 | — | 0% |
| tvt_dense50(offset, untamed) | 20.0 | 17.6 | **13.27** | 8.42 | 60% | 0.5% |
| tvtF/form(offset plane, untamed) | 46–58 | 32–35 | 15.4 | 17–19 | 24–28% | 3–4% |
| hyb(beam+sc) | 117 | 71 | 15.9 | 107 | 0% | 58% |
| sc_cons(自己参照NCC) | 193 | 79 | 15.9 | 177 | 0% | 94% |
| dtw_r200(DTW) | 248 | 87 | 15.9 | 234 | 0% | 97% |

**構造的に2クラスに割れる(これが最大の発見)**:
- **tamed/anchored** 予測子は competitive: `cloud_comb 12.29 > pf_ancc 14.82 > beam_mean 15.77 ≳ flat`。
- **raw/untamed** 予測子は壊滅(sc 193 / dtw 248 / NB自身の平面 tvtF 47 / dense 20)。
  原因は **絶対参照への外挿に cap/damp が無いこと**:
  - dtw は typewell TVT(数百〜数千ft レンジ)へ直接マップ → 誤マッチで全レンジに飛ぶ。
  - sc は自井既知ゾーン TVT へマップ → 同様に発散。
  - tvtF/dense は平面/点群を外挿 → overshoot([[rogii-exp028-rawuk-rootcause]] と同一機序)。
  - **cloud_comb は tvtF と同じ平面機構**だが drift-cap(100ft)+per-well damp+距離ブレンドで tamed。
    **taming だけで pooled −35ft**。→ *offset を効かせたのは機構でなく taming*。
  - beam だけは構造的に有界(アンカーから ±2セル/step)→ 壊滅しないが flat 同然。

> `best-shrink` = 最良 global 縮小 c\* 後の pooled。dense は raw 20→shrink **13.27** と核信号が強い(tail が殺している)。
> 一方 sc/dtw/tvtF は shrink しても ≈flat(15.4–15.9)= 単純縮小では核を取り出せない。

---

## 2. family 別 強み/弱み(定量)

| family | 強み | 弱み(定量) |
|---|---|---|
| **offset cloud** | 単体最良12.29・全 regime で勝者・flat勝率78% | 縁(近傍>1700ft)で15.0に劣化(但し他より良い) |
| **PF(ancc)** | per-well中央8.17が最小(典型井で最強)・**アンカー近傍 md<980ft で cloud に勝つ(6.10<6.50)** | 重テール(p95=29)・遠外挿で degrade |
| **beam(GR)** | 有界で壊滅ゼロ・bounded | **flat と per-well RMSE 相関0.94**=実質「flat+微小ゆらぎ」。どの regime でも勝者にならない |
| **sc/dtw(GR)** | **他系統と完全直交**(per-well相関0.00–0.11, 残差相関0.03–0.11) | 単体壊滅(94–97%が壊滅井)・shrinkしても≈flat |
| **offset dense/plane(生)** | 核信号は強い(dense shrink13.3) | cap/damp 欠如で生は壊滅。tamed cloud と機構が違い diverse(残差相関0.32) |

**多様性の核**: 強い2信号 **PF ⊥ offset(残差相関0.49)** が唯一の有効な直交ペア([[rogii-exp019-stack]] の 9.51 の正体)。
beam は flat に張り付き(冗長)、sc/dtw は直交だが下記の通り信号が realizable でない。

---

## 3. oracle の床と「realizable か」の決定的テスト

oracle(正解を見て best を選べた時)では床が下がるが、それが **GBDT で leak-free に取り出せるか**は別。

| 集合 | oracle(井別) | 解釈 |
|---|---|---|
| PF+offset | 9.41 | exp019 の領域 |
| +beam | 9.12 (−0.30) | beam に井別レスキュー *余地* |
| +sc/dtw | 9.07 (−0.05) | sc/dtw の井別寄与はほぼ無 |
| +他offset(dense/plane) | 7.03 (−2.0) | 余地の本体は offset 内多様性側 |

### 決定的テスト(`stack_realizability.py`, 井GroupKFold honest stack)

| 構成 | OOF pooled |
|---|---|
| A) CORE = PF+offset+幾何メタ | 10.4724 |
| B) CORE + GR系(beam/sc/dtw+不一致メタ) | 10.4131 |
| C) GR系のみ | 15.6785 |

- **GR系の realizable 寄与 = −0.059 ft**(oracle の −0.30〜−0.35 の約8割は非realizable)。
- GR系単体stack(15.68)は flat(15.91)を −0.23 しか超えない。
- レスキュー井(GR が PF+offset を1ft超改善, 162/773)と非レスキュー井は **メタが区別不能**
  (knn_dist 1259 vs 1273 / pfx_rmse 14.3 vs 14.2 / known_len 1654 vs 1703 …)→ GBDTが gate を学習できない。
  → [[rogii-exp028-rawuk-rootcause]] / [[rogii-exp031-common-factors]] と同型(レスキューは存在するが検出不能)。

### 後処理(per-well 平滑, `postproc_smoothing.py`)

base に依存しない全体レバーだが、cloud_comb は −0.0000、stack OOF でも mean101 で **−0.02 ft** 止まり
(予測は既に滑らか, 残差ノイズは平滑で消えない)。

---

## 4. 結論 — PF/offset 以外に realizable な底上げ余地は乏しい

実測で確定した範囲:

| レバー(PF/offset 以外) | realizable 利得 | 判定 |
|---|---|---|
| GR系(beam/sc/dtw)を予測子/特徴として追加 | **−0.06 ft** | ✗ ほぼ無し(直交だが検出不能) |
| メタ特徴(不一致/不確実性, B に同梱) | ~0 | ✗ |
| 後処理 per-well 平滑 | **−0.02 ft** | ✗ |
| GR系の単体精緻化 | 天井 ≈flat | ✗(beam有界=flat / sc/dtw=cap無しで発散) |

**底上げは GR base 予測子からは来ない。** 公開NB が GR系を多数積むのは「直交特徴の保険」であり、
PF+offset が揃った stack には realizable な上積みをほぼ生まない(=DWT-NB 10.40 が PF⊥KNN blend 9.51 に
負ける[[rogii-exp019-stack]]事実と整合)。

### realizable 余地が残るのは(いずれも PF/offset に密着)

1. **結合器(combiner)= 最有望**。本exp の素朴GBDT CORE は 10.47 だが、これは features.pkl の弱い `pf_ancc`(14.82)を
   使ったため。exp019 の **強PF(exp011, 11.08)⊥ KNN の 2スカラ blend = 9.51 / gated-GBDT 9.40**。
   → 上積みは「新base追加」でなく **強い PF と offset の blend/gating の質**にある。
   具体レバー: regime 分析が示す **md_since<980ft で PF, それ以遠で offset** の handoff(現状はglobal blend)。
2. **offset内の tamed 多様化(offset寄りだが未実施)**: DenseANCC(IDW点群, cloud平面とは別機構, 残差相関0.32)に
   cloud_comb と同じ cap/damp を与えれば shrink床13.3 → blend材料になり得る。exp006/007 は平面だけを tamed 化し
   **dense点群は未 taming**=唯一の未開拓 offset 変種。

### やらない(本exp で否定)

- beam/sc/dtw の単体改良・特徴追加(realizable −0.06)。
- per-well 平滑などの汎用後処理(−0.02)。
- sc/dtw の「直交性」を当てにした gate 設計(レスキュー井が特徴で識別不能)。

> 一言: **「強い base を増やす」フェーズは終わっている。残りは PF と offset の“質と結合”**。
> GR系は保険として stack に置く以上の価値はない(realizable に測って −0.06ft)。
