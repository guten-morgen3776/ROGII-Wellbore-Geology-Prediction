# exp045 — CNN-SDF 再評価考察 → 列方向ランキング損失の実装

## 施策

[exp043](../exp043/README.md)（CNN-SDF 学習版, CV 15.05 / LB 15.585）に関連して観測した
**Kaggle ディスカッションのやり取り**（Tucker Arrants **2位** / hengck23 / Sangram Patil 投稿者）を精読し、
そこから得た知見（会話の解読 + 既存結論「CNN-SDF 天井 ≈ persistence」の再評価）を **§0–§5 / TL;DR** に考察。
その**最有力レバー（§3-A 列方向ランキング損失）を実機実装**したのが下記 **★実装**（[exp044](../exp044/lb-cnn-sdf-train-exp044-refined.ipynb) ベース、データ拡張は除外）。

> 題材ノートブック = [`lb-15-481-cnn-sdf-train-earlystop.ipynb`](../exp043/lb-15-481-cnn-sdf-train-earlystop.ipynb)（作者 Sangram Patil）。
> 解説は [exp043/EXPLAINER.md](../exp043/EXPLAINER.md) / [LOSS_ANALYSIS.md](../exp043/LOSS_ANALYSIS.md) に既出、本 exp はその上に立つ。

---

## ★実装 — 列方向ランキング損失（[lb-cnn-sdf-train-exp045-rankloss.ipynb](lb-cnn-sdf-train-exp045-rankloss.ipynb)）

**何をしたか**: [exp044 NB](../exp044/lb-cnn-sdf-train-exp044-refined.ipynb) をベースに、(1) **exp044 のデータ拡張を全除外**
（PS-offset jitter / 水平・型井 GR ノイズ / GR-affine。exp043 の水平フリップは baseline として温存）、
(2) hengck/Tucker の「場（影）を回帰するな、列の*競争*を採点せよ」を **`do_rank_loss`** として実装し、
`sdf_loss = do_masked_hybrid_loss + RANK_W·do_rank_loss` で加算。`RANK_W=0` で **exp044 完全パリティ**。

**損失設計**（CE / soft-argmin / hybrid-margin の3案を独立設計させ敵対統合 → **CE コアを採択**）:
- **コア = 列ごとクロスエントロピー**。各列 j で行ロジット `−|sdf|/τ` を行方向 softmax、真ゼロ交差行
  `matched_idx[j]` 上の **狭ガウス soft ラベル**（σ=2 行 ≈ ±1ft, 量子化頑健）への CE。勾配 `p−q` が
  **decoy 谷を埋め真の谷を深める**＝エイリアス下で「ブレ」でなく **commit**（等深 decoy の CE = ln2 を実測確認）。
- **採択理由**: soft-argmin は**対称エイリアスで幽霊解**（谷の中間 TVT＝両層とも外す）を自認、CE は decoy を
  能動抑制し最小ノブ・最頑健。margin は CE に追加可能だが mis-scale で発散リスク → **既定 OFF のアブレーションレバー**化。
- **教師信号**: dataset が既に計算していた `matched_idx`/`matched_mask`（真交差が型井クロップ内 & 実列）を
  batch に export。SDF ターゲットと**同格の teacher**でリーク無し（検証クリーン）。
- **add-on（既定 OFF）**: `RANK_MARGIN_W`（top-k 遠 decoy ヒンジ）/ `RANK_SA_W`（soft-argmin 期待TVT Huber, 幽霊注意）。
- **数値安全**: 全 fp32・`log_softmax`・有限 −1e4 マスク（fp16/autocast 安全）・padded 行/無効列をマスク。

**検証**（[exp042 venv](../exp042/.venv) で実機）:
- **smoke-test 14/14 PASS**（[_build/smoke_test.py](_build/smoke_test.py)）: parity@RANK_W=0 / active@0.2 で損失変化&勾配密度0.89 /
  padded 行は確率0 / 全列無効→有限0 / **等深 decoy CE=0.6932≈ln2** / full GeoSteerNet forward / 後述ハードニングの回帰。
- **4レンズ敵対検証**（[_build/designs.json](_build/designs.json) と同 workflow）: **リーク=clean**（teacher のみ、CNN 入力21chは
  exp044 とバイト同一、history は PS-only マスク）・**parity/aug除去=clean**（AUG_* 実行参照ゼロ・flip 温存・matched_mask flip整合）・
  **decode/推論=clean**（推論は loss 分岐を通らず、検証者が **3 sample 井で end-to-end 推論→14151行 submission.csv 生成**を確認）。
- **修正した唯一の実所見（minor）**: `matched_mask` が型井行有効性を含まず、稀に argmin が edge-pad 行を指すと
  **one-hot CE 経路で損失爆発**（~9988）。実データ prevalence **0/278694** だが防御的に `do_rank_loss` で
  `col_w *= t_mask.gather(idx)` を追加（soft ラベルでは no-op）→ 回帰テスト追加で 0 化を確認。

**設定（headline = CE-only）**: `RANK_W=0.2, RANK_TAU=0.2, RANK_LABEL_SIGMA=2.0`、add-on OFF（[config.py](_build/config.py) exp045 block）。
- ⚠️ **shipped default は `RANK_W=0.2`（=ON）**＝NB は既定で exp044 を**再現しない**（パリティは「RANK_W=0 のとき」厳密）。
- **アブレーション ladder**: `RANK_W ∈ {0(parity), 0.1, 0.2, 1.0}` → +margin → +evalzone。**クリーン比較は `ABLATION_FIXED_EPOCHS=12`**（underfit 交絡分離）。
- ⚠️ 記録される `Val Loss (SDF)` は RANK_W>0 で rank 項を含むため設定間で非可比（**選択は val_RMSE**、これは Viterbi 軌跡で損失定義に不依存）。

**天井と判定軸（honest）**: ランキング損失は **GR エイリアスの壁を破れない**（exp031/036/037）。期待利得は控えめ・
raw CV では no-go もありうる。**採否は raw CV でなく honest 773-CV OOF 残差の 対 lin2(8.618) 直交性**
（exp034/041 結合器不変性・exp038 taming↔diversity）。本 NB は **scored future 列に重みを置ける**ので exp043 の
「SDF-MSE↓でも val_RMSE 床に張り付く」乖離を直接突くが、ティア突破は別問題。

**次手**: Kaggle で `ABLATION_FIXED_EPOCHS=12` の {RANK_W=0 vs 0.2} 2点 → 効けば 4fold×seed → **OOF を作り既存スタックとの残差直交性で go/no-go**。

**実装ファイル**: [lb-cnn-sdf-train-exp045-rankloss.ipynb](lb-cnn-sdf-train-exp045-rankloss.ipynb)（提出 NB）/
[_build/](_build/)（config・dataset・model・train の改修ソース＝NB セルとバイト一致, smoke_test.py, designs.json, build_nb.py）/
[_base/](_base/)（exp044 NB セル抽出＝差分参照用）。

---

## 0. 元になったやり取り（要約）

| 発言者 | 立場 | 要旨 |
|---|---|---|
| **Tucker Arrants** | **2位**（1位から約 1.2ft 差） | 「**simple UNet・physics 制約なし**で 1.2ft 後ろ。**合成井プリトレで decent boost**」 |
| Tucker → Sangram | — | 「出力 shape は正しい。**1 列内の H 行が *何を競っているか*、その競争を採点しているか、それとも *影を回帰* しているだけか**を自問せよ。**持っているのに食わせていないもの**を見ろ。hengck の例を見よ」 |
| **hengck23** | 139位（SDF 手法の発案者） | 「1 列内で **SDF は全 (typewell, horizontal) マッチを順位付けして *距離形* で返す。だから強力。回帰に見えて実はランキング**」 |
| Sangram | 735位（投稿者） | 「Claude/Gemini に教わって **CV-LB が一致する SDF baseline** を作れた（LB 15.41）。改善案ある？」 |
| **hengck23** | — | 「**CV-LB 一致は litmus test ではない**（誤った CV と誤った LB が似た gap を持つこともある）。段階検証せよ ↓」 |
| Tucker | — | 「良いスタート。LLM に頼って試行を続けろ。アプローチは多様、創造的に」 |

**hengck23 の段階検証ラダー**（最も具体的に効く部分）:
1. baseline = last tvt 値（persistence）: **local CV = 12, LB = 15**（= LB は local より約 +2 悪い）。
2. 学習モデルが正しいなら **local CV 12 を必ず下回る**べき（無ければ null=persistence を出して 12 になるだけ）。
3. 正しいモデリングの確認:
   - **(a) train を overfit** → 汎化誤差ゼロの上限。SDF は **楽に 8** に届くべき。
   - **(b) val へ汎化** → aug なしで **11+**、aug ありで **9/10** に下げられる。
   - **(c) LB 提出して gap を保つ** → CV/LB が一致 or gap < 2。

---

## 1. ★最大の収穫 — exp043「天井 ≈ persistence」結論が *測定アーティファクト* の疑い

exp042/exp043 は「CNN-SDF は GR 相関ファミリーで天井 ≈ persistence(15.9)/PF(11.08)、空間スタック(8.6)には遠い」と
**確定済みのように**結論した。だがこの会話はそれに正面から疑問符を投げる:

- **Tucker(2位)が「physics なし simple UNet」で 1 位の 1.2ft 後ろ**。素朴な UNet が 2 位に居る事実は、
  「CNN 系は persistence 床で頭打ち」という像と**矛盾**する。
- hengck23 のラダー: 正しい SDF は overfit で **8**、汎化で **9/10**。
- 一方あなたが測った NB は **CV 15.05、かつ 4epoch で train loss 0.36→0.22 が下げ止まらず underfit**
  （[LOSS_ANALYSIS.md](../exp043/LOSS_ANALYSIS.md) §2: 全 fold val SDF loss が ep4 最小＝伸びしろ残存）。

→ **exp043 §10 の「全部洗練しても ≈persistence」は、未学習＋（後述）CV 枠の違う実装を測った値**であり、
手法の真の天井ではない公算が高い。「aliasing 壁で洗練では破れない」は**早計**かもしれない。
（exp044 の early-stop NB で underfit には既に着手済み。会話はその **先**のレバーを示す。）

> **★追補（exp043 early-stop 実行後）**: `EPOCHS 4→20`+patience5 を実行 → Average CV 15.05→**15.041 で横ばい**
> （train loss も val SDF loss も降下継続なのに val RMSE は persistence 床で頭打ち）。**＝この「測定アーティファクト」
> 疑いのうち *underfit 枝* は否定**。意味するのは「目的関数（画素 SDF-MSE）↓でもタスク指標（Viterbi 軌跡 RMSE）が
> 改善しない＝両者の構造的乖離」で、これは **hengck の『影を回帰しているだけ』説と完全に整合**し、むしろ
> **§3-(A) ランキング損失を強く後押し**する。生きている枝は **(A) ランキング損失 / §2 CV 枠較正**の 2 本。

## 2. ★較正の鍵 — hengck「persistence CV=12」 vs 当方 honest 773-CV「15.91」

一番見落としやすく、一番重要な点。

| | persistence local CV | persistence LB |
|---|---|---|
| 当方 honest 773-CV（pooled per-1ft, exp001） | **15.91**（公式 773 と一致） | ~15 台 |
| hengck23 のフレーム | **12** | 15 |

**LB(~15) はほぼ一致するのに local CV が 3〜4ft 食い違う。** これは hengck が
**per-column / per-well 平均 / 小 split** のいずれか＝**楽観フレーム**（まさに CLAUDE.md・
[exp043 EXPLAINER §8](../exp043/EXPLAINER.md) が警告する「列単位 RMSE はブロック内分散が消えて楽観」）で
測っているということ。

**重大な含意**: hengck の目標値「8 / 9 / 10」は全部この楽観フレームの数字。honest 枠(+3〜4ft)に翻訳すると:

| hengck の主張（楽観枠） | honest 773 枠への翻訳（粗推定 +3〜4ft） | 当方ベースラインとの位置 |
|---|---|---|
| overfit train = 8 | ~11〜12 | PF(11.08) 級 |
| 汎化 aug あり = 9/10 | ~12〜14 | PF〜cloud-plane(12.29) 級 |

→ **較正してもなお「正しい SDF」は PF〜cloud-plane 級で、空間スタック(8.6) には届かない**という
**保守読み**がまだ成立する。一方で「実装が underfit/バグで本当は 8.6 競合」という**楽観読み**も否定できない。
**両者を分ける唯一の決定変数 = hengck の CV フレームのオフセット。** これを測らずにどちらにも倒せない。

→ **最優先アクション: persistence を「honest 773-pooled」と「hengck 流（per-column/per-well）」の両方で測り
オフセットを確定**。これだけで hengck の全数字が honest 枠に翻訳でき、「CNN-SDF を追う価値があるか」がほぼ決まる。

## 3. 技術レバー2つ（exp042/exp043 が拾えていない、実装可能な改善）

### (A) ランキング損失 —「競争を採点しているか、影を回帰しているか」

- hengck の確認: *「1 列内で SDF は全マッチを順位付けして距離形で返す…回帰に見えて実はランキング」*。
- あなたの NB の損失は `MSE + 0.5·L1 + ゼロ交差重み`（[exp043 EXPLAINER §6](../exp043/EXPLAINER.md)）。
  ゼロ交差重みは近いが、**依然として SDF 場を MSE 回帰している＝「影の回帰」**。Tucker が指すギャップはここ。
- **実装案**: 各列の SDF を `softmax(−|sdf|)` でゼロ交差行の確率に変換し、真マッチ行への
  **cross-entropy / margin-ranking loss** を足す（または soft-argmin を直接 TVT に当てる）。
  **予測を決める量（列の勝者）を直接最適化**する。exp044 で「focal/曲線 band は不採用」としたが、
  この**列方向ランキング損失は別物**（場の重み付けでなく、列内の*競争構造*を採点）であり、未検討の軸。

### (B)「持っているのに食わせていないもの」の honest な読み = hengck の多チャネル構成

- Tucker のこの一言は **735位の Sangram（FT 14 を切れない初心者）への汎用ヒント**で、直後に
  **「hengck のやっていることを見よ」と例示先を指している**。会話には **X,Y / 空間 / 座標 / offset-well への
  言及は一切ない**。
- したがって honest な読みは「**hengck の多チャネル SDF が使う追加入力（井内ジオメトリ勾配・history SDF・
  座標 CoordConv・多スケール GR）を食わせろ**」。これは **exp043 の 21ch（[EXPLAINER §3](../exp043/EXPLAINER.md)）が
  既に大半を実装済み**＝**当方パイプラインではこの示唆はほぼ消化済み**。残る確認は「提供データのうち
  本当に未投入のチャネルが無いか」だけ（＝当方にとって新規性は小さい）。
- ⚠️ **混同の訂正（自戒）**: 本 exp の初稿は「持っているのに食わせていない＝オフセット井 X,Y 空間構造」と読み、
  「空間を CNN に融合せよ」と書いたが、**これは会話からは導けない当方の投影**（当方リポジトリ独自の主役レバー
  [[rogii-key-lever-offset-well]] を Tucker の汎用ヒントに勝手に重ねたもの）。**スレッドは空間融合を示唆していない。**
  オフセット井 X,Y 融合は本スレッドとは無関係な別アイデアであり、ここ（会話の読解）には混ぜない。

## 4. 副次的に拾える具体策

- **合成井プリトレ**（Tucker:「decent boost」）: 層状モデルを通る軌跡から GR ログを合成して CNN を事前学習
  → 実データ fine-tune。ユニーク型井 ~54（[[rogii-typewell-dedup]]）という小データ問題に直接効く。
- **underfit 対策は着手済**: exp043 early-stop NB（4→20epoch）＋ exp044 リファイン NB。会話はその**先**の
  ランキング損失（§3-A）を示す位置づけ。

## 5. 方法論の共鳴 — hengck「CV-LB 一致は正しさの証明でない」

> *「A wrong local CV and a wrong LB submission can still have a similar gap.」*

これは当方が **de-damp 非転移**（[exp024](../exp024/README.md)/[exp027](../exp027/README.md): CV−1.0 でも
LB+0.13 改悪）で痛い目を見た教訓そのもの。CV 改善 ≠ LB 改善という独立確認。Sangram が「CV-LB 一致」で
安心しかけている所に、ちょうど当方の持つ懐疑が刺さる。**今回の CNN-SDF 検証でも「CV を詰める」でなく
「honest OOF が既存アームと脱相関か」を判定軸にすべき**（exp044 と同じガードレール）。

---

## ★結論（TL;DR）

1. **exp043「天井 ≈ persistence」は早計の疑い。** 2位が simple UNet、hengck が「正しい SDF は overfit 8 /
   汎化 9/10」と言う。当初の容疑は underfit ＋ CV 枠違いだったが、**exp043 early-stop 実行で underfit 枝は否定**
   （CV 15.05→15.041 横ばい・SDF-MSE↓でもタスク RMSE 不変）。残る容疑は **目的関数とタスクの乖離（→ A）** と
   **CV 枠の楽観（→ §2 較正）**。
2. **決定変数は hengck の CV フレームのオフセット。** persistence を両枠で測れば全数字が honest に翻訳でき、
   「PF 級の多様性アーム」か「スタック競合の別ティア」かが決まる。**較正前にどちらにも倒すな。**
3. **会話由来の実装レバーは (A) のみ**: **列方向ランキング損失**（softmax/CE で *競争を採点*、現状は
   ゼロ交差重みでも場を MSE 回帰＝「影の回帰」）。(B)「持っているのに食わせていない」は hengck の多チャネル構成を
   指し、exp043 の 21ch で**ほぼ消化済み**（＝当方では新規性小）。※「オフセット井 X,Y 融合」は会話からは
   導けない当方の投影だったので除去（§3-B 訂正）。
4. 補助: **合成井プリトレ**（小データ対策、Tucker「decent boost」）。
5. **判定軸は CV でなく honest 773-CV OOF の残差直交性**（既存スタックと相関高なら寄与 0 = exp034/exp041
   結合器不変性 / exp038 taming↔diversity）。

## 推奨アクション（1本の較正実験）

[exp042](../exp042/README.md) の honest harness `cnn_sdf_cv.py` を土台に:

1. **フレーム較正**: persistence を honest 773-pooled と hengck 流（per-column/per-well）の両方で測りオフセット確定。
2. **能力上限の確認**: 1 バッチ overfit → 自前枠で ~8 相当に届くか（届かなければ実装バグ）。
3. **会話由来レバーの投入**: 列方向ランキング損失（§3-A）を追加（＋提供データに未投入チャネルが無いか確認）。
4. **判定**: honest 773-CV OOF を作り、**既存スタック（lin2 8.618 / gated 8.396）との残差直交性**を測る。

これで「CNN-SDF は PF 級の多様性アームに留まる」のか「ランキング損失＋適正な学習で別ティアに届く」のかが、
初めて honest に決着する。**現 exp043 の結論は前者で確定済みのように書かれているが、根拠が薄い**
——というのがこのスレッドから得られる最大の収穫。

## 状態

🟡 **考察 + ランキング損失の実装・ローカル検証 完了（Kaggle 実行は未）**。会話由来の最有力レバー（§3-A）を
[lb-cnn-sdf-train-exp045-rankloss.ipynb](lb-cnn-sdf-train-exp045-rankloss.ipynb) に実装（★実装節参照）。smoke-test 14/14 +
4レンズ敵対検証クリーン（minor 1件修正済）。**次手 = Kaggle で `ABLATION_FIXED_EPOCHS=12` の {RANK_W=0 vs 0.2}
→ OOF 残差の対 lin2(8.618) 直交性で go/no-go**。なお §2 の CV 枠較正（persistence を両フレームで測る）も独立に有効で、
hengck の数字を honest 枠へ翻訳する最安手として残存。

関連: [exp042](../exp042/README.md)（CNN-SDF 移植・honest harness）/ [exp043](../exp043/README.md)（学習版精読）/
[exp044](../exp044/README.md)（学習側リファイン計画）/ [exp034](../exp034/README.md)・[exp041](../exp041/README.md)（結合器不変性=判定軸）。
メモリ: [[rogii-exp031-pf-hardness]]（aliasing 壁）/ [[rogii-typewell-dedup]]（型井 ~54 小データ）。
