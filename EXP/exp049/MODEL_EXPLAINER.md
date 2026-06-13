# exp049 v1b — モデル構造・入力特徴の解説

idea.md の構想を実装した **factorized bi-encoder** モデル([exp049_v1b_cv.py](exp049_v1b_cv.py))の
構造と入力を図解する。設計思想・実証結果は [README](README.md)（§0 factorization / §9 probe / §10 v1a）参照。

---

## 0. 一言でいうと

**型井 GR と水平坑井 GR の2本だけ**を入力に、それぞれを独立した 1D-CNN（型井枝 `f`・水平枝 `g`）で
埋め込み、その**内積でコストボリューム** `C(i,j) = −f(i)·g(j)/τ` を作る。学習は「列ごとの競争を採点する」
InfoNCE、推論は PS（既知層）に錨を打った Viterbi。**X,Y,Z 座標も地層列(ANCC等)も history チャンネルも使わない**
——純粋な GR-only の尤度場モデル。狙いは正解を当てることより、**GR エイリアス（似た谷が複数）を保存**して
後段の空間事前(Step6)に渡すこと。

---

## 1. パイプライン全体

![pipeline](explainer_pipeline.png)

- **入力**は型井 CSV と水平坑井 CSV の **GR だけ**を取り出して前処理する。
- 型井は 0.5ft/行にリサンプルし PS 層 ±64ft を切り出して `t_gr (T=256,)`。
- 水平は 12ft/列に平均し「履歴64列 + 評価704列」で `h_gr (H=768,)`。
- 2本を**別々の重みのエンコーダ** `f`,`g` に通し、**相手の軸を一切見ずに**埋め込む（＝分解 factorization）。
- 埋め込みの内積が **コストボリューム**（型井深度 i × 水平位置 j の場、谷が複数立つ）。
- **学習時**だけ、この場に列 InfoNCE 損失をかける（教師 `matched_idx`）。
- **推論時**は場の上を anchored Viterbi が走り、型井行の経路 → TVT → 1ft 評価行へ写像。
- **leak-free**: 推論は「GR2本 → cost → PS錨 Viterbi」のみで、評価ゾーンの真 TVT は入力に一切入らない。

---

## 2. 入力特徴（実井の例）

![inputs](explainer_inputs.png)

中央が**相関パネル**（生 GR 差² `log(1+(h_gr−t_gr)²)` の例。学習 bi-encoder はこの場を尖鋭化する）。
左が型井 GR（`f` の入力, 縦）、上が水平 GR（`g` の入力, 横）。白線が真の軌跡（教師 `matched_idx`）、
シアン点が Viterbi の錨（PS 既知層）。**明るい谷が複数並ぶ＝GR エイリアス**で、これを潰さず保存するのが設計の肝。

| 名前 | 形 | 由来 / 前処理 | 役割 |
|---|---|---|---|
| `t_gr` | (T=256,) | 型井 GR。0.5ft/行リサンプル、PS 時点 TVT に最も近い型井深度を中心に ±64ft 切出し。学習時は**坑内 z 正規化** | **`f` の入力（唯一）** |
| `h_gr` | (H=768,) | 水平 GR。savgol 平滑→12ft/列ブロック平均。履歴 H_H=64 列 + 評価 H_F=704 列。学習時 z 正規化 | **`g` の入力（唯一）** |
| `t_mask`,`h_mask` | (T,),(H,) | パディング有効マスク | 無効行/列を softmax/decode で除外 |
| `matched_idx` | (H,) | 各列 j の真の型井行 `= argmin_i |t_tvt[i]−h_tvt[j]|` | **教師（学習のみ・入力でない）** |
| `matched_mask` | (H,) | 真の一致が ±1ft 以内かつ有効列 | InfoNCE の列重み |
| `anchor_t_idx` | int | PS 既知 TVT に最も近い有効型井行 | **Viterbi の錨（推論）** |

**使っていないもの（重要）**: 水平の `X,Y,Z`、地層列 `ANCC/ASTNU/…/BUDA`、typewell `Geology`、history チャンネル。
GR のみ。空間(X,Y)は本構想では**最終段 Step6 の空間事前**でだけ入る（v2, 未実装）。

---

## 3. bi-encoder アーキテクチャ

![biencoder](explainer_biencoder.png)

- **Branch1D**（`f`,`g` で同形・重みは別）: `Conv1d(1→96, dilation 1)` → GELU →（dilation 2,4,8 を順に）→
  `Conv1d(96→64, k=1)` → **L2 正規化**。受容野 RF≈31（井内の局所 GR 形状を符号化、相手軸は見ない）。
- `f`: 型井 GR → `(T, 64)`、`g`: 水平 GR → `(H, 64)`。
- **コストボリューム** `C(i,j) = − f(i)·g(j) / τ`（τ=0.1, cosine）。外積構造で **joint 結合なし**。
- **★factorization の帰結**（[README §0/§10](README.md) で実証）: GR がそっくりな型井行 `i*`,`i'` は、
  重み共有 1D の `f` が同じ入力から同じ埋め込みを返すため `f(i*)≈f(i')` が**構造的に必然**。よって
  内積の谷が**結ばれていて引き剥がせない＝エイリアスを保存**する。2D U-Net は joint 文脈で tie を割って
  commit するが、bi-encoder はしない（＝idea.md の核心）。
- 総パラメータ ≈ **0.18M**（小規模・学習が速い）。

---

## 4. 学習（列 InfoNCE）と推論（anchored Viterbi）

![loss_decode](explainer_loss_decode.png)

- **(a) 列ごと InfoNCE**: 各列 j で `softmax_i C(:,j)`（行方向）と、真の行 `matched_idx[j]` を中心とする
  **σ=2 行（±1ft）のガウス soft ラベル**との CE。列を `matched_mask` で重み付け。
  「SDF 場の影を回帰」するのでなく「列内のどの行が勝つかの競争を採点」する。
  そっくりな別層 `i'` には確率質量が残る（保存）。
- **(b) anchored Viterbi**: 状態＝型井行 i、鎖＝評価列 j（MD 単調・i は非単調なので DTW でなく chain-CRF）。
  PS 既知層に**錨**を打ち、遷移罰 `λ·|Δi|`（`TRANSITION_PENALTY`）で連続性を課す。
  **type-B 単列ノイズ谷は罰で除外、type-C 構造エイリアスは温存**して後段の空間事前(Step6)へ渡す。
- decode → 型井行 path → `t_tvt[path]` → 列中心で 1ft 評価行へ線形補間 → pooled RMSE。

---

## 5. ハイパーパラメータ

| 項目 | 値 | 備考 |
|---|---|---|
| 埋め込み次元 D | 64 | cosine 類似 |
| エンコーダ幅 ch | 96 | Conv1d チャンネル |
| dilations | 1,2,4,8 | RF≈31 |
| τ (温度) | 0.1 | logit スケール |
| soft ラベル σ | 2 行（±1ft） | 量子化頑健化 |
| 損失 | 列 InfoNCE | matched_idx 教師 |
| transition_penalty | 0.10 | decode 連続性（各 fold で tp-sweep を表示） |
| 最適化 | AdamW lr=1e-3 wd=1e-4 + cosine | |
| バッチ / epoch | 32 / 80 + early-stop | |
| CV | typewell-group GroupKFold 54群 | leak-free |
| パネル定数 | T=256 / H=768 / H_S=12 / H_H=64 | exp042 lineage |

---

## 6. 関連ファイル

- 実装: [exp049_v1b_cv.py](exp049_v1b_cv.py)（honest CV）/ [biencoder_overfit.py](biencoder_overfit.py)（v1a）/
  [exp049_v1b_cv.ipynb](exp049_v1b_cv.ipynb)（Kaggle NB）
- 図生成: [make_explainer_figs.py](make_explainer_figs.py)
- 設計・実証: [README.md](README.md)（§0 factorization / §9 設計フォーク probe / §10 v1a / §11 v1b）
- 構想原文: [idea.md](idea.md)
