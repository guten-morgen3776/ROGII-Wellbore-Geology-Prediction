# exp043 — CNN-SDF「学習版」公開NBの精読 + 解説

## 施策

公開ノートブック [`pub_nb/lb-15-481-cnn-sdf-train.ipynb`](../../pub_nb/lb-15-481-cnn-sdf-train.ipynb)
（idea: discussion 699853 / coding = gemini, claude + 投稿者, 自己申告 **CV 15.20 / LB 15.585**）を
**精読し、処理内容を図解 md にまとめた**もの。スコア改善実験ではなく **アプローチの理解**が目的。

このノートブックは [exp042](../exp042/EXPLAINER.md) で解析した「2D 画像 SDF 回帰」アプローチ
（hengck23 の SegFormer + GR-only ノートブック）の **洗練・自力学習版**。詳細は **[EXPLAINER.md](EXPLAINER.md)**。

## アプローチ要点

型井 GR(縦)× 水平 GR(横)の **2D 相関パネル**を CNN に入れ、**SDF=`(h_tvt−t_tvt)/40`** を画像回帰、
その**ゼロ等高線**としてトラジェクトリ(層位 TVT)を復元する。地質家の目視ログ相関の深層学習化。

## exp042 元 NB からの主な洗練（差分）

1. **バックボーン**: SegFormer(賞金不可・要DL) → **自作 UNet-ResNet-SE + ASPP**（ライセンスクリーン・スクラッチ学習可）。
2. **入力**: 3ch（GR のみ）→ **21ch**（GR 多スケール + 井内ジオメトリ勾配 dZ/dX/dY/azimuth + C_est + 連続 history + マスク + 座標 CoordConv）。
3. **損失**: マスク付き MSE → **MSE + 0.5·L1 + ゼロ交差重み**（target≈0 = トラジェクトリ画素を最大3倍罰）。
4. **デコード**: 列独立 argmin → **アンカー固定 Viterbi**（遷移ペナルティで連続な経路を選ぶ＝persistence 事前分布の埋め込み）。
5. **CV/拡張**: 型井 GR ハッシュで GroupKFold（typewell 偽装重複リーク対策）+ 水平フリップ拡張。

## 結果（自己申告値の文脈づけ）

- **CV 15.20 / LB 15.585** ≈ **flat persistence(15.91) をわずかに上回るだけ**。PF(11.08) にも未達。
- 全洗練を入れても桁感は **persistence 床近傍**。これは **exp042 の天井仮説の答え合わせ**:
  CNN-SDF は ① **GR→TVT エイリアス壁**、② **オフセット井 X,Y 空間構造を未使用**、を抱える「GR 相関ファミリー」で、
  Viterbi の連続性制約は予測を persistence に寄せる方向に働く。
- ⚠️ CV 分割が GR 完全一致ハッシュ止まり（exp042 の 54 群より非保守的）なので CV はやや楽観の可能性
  （CV→LB の +0.4 ギャップと整合）。

## 結論・採否

- **単体採用は見送り**で確定。GR 相関ファミリーの天井 ≈ persistence/PF、空間系スタック(8.6ft)に遠い。
- 本 NB の価値 = exp042 が残した宿題「ライセンスクリーンに**自力学習できる** CNN-SDF」を実装し、
  その天井が実測 ≈persistence と確定させた点。エイリアス壁 + 空間未使用は洗練では破れないを再確認。
- 検証する価値があるとすれば **スタック多様性アーム**（誤差独立性）。ただし結合器不変性（exp034/exp041）より、
  既存アームと OOF 残差が直交するかを honest 773-CV で測るのが前提（相関が高ければ寄与ゼロ）。

## 追補: early stopping + 学習曲線可視化（4エポック実行ログの分析）

ユーザが元 NB を Kaggle で 4 epoch×4 fold 実行したログ（[`lb-15-481-cnn-sdf-train.log`](lb-15-481-cnn-sdf-train.log),
Average CV **15.05**）を分析し、**early stopping と学習曲線 PNG 出力を足した NB** を実装した。

- **分析結論**: train loss は ep4 でも下げ止まらず（**underfit**）、val SDF loss も 4 fold すべて ep4 が最小、
  best RMSE は 3/4 fold が最終 ep4 → **4 エポックは早すぎる**。val RMSE は Viterbi 経路 flip でノイジー
  （fold2 は 2 連続悪化後に急落）→ patience は大きめ必須。詳細・図は **[LOSS_ANALYSIS.md](LOSS_ANALYSIS.md)**。
- **変更**: `EPOCHS 4→20`、early stopping（val RMSE 監視・`patience=5`・`min_delta=0.01ft`）、
  per-epoch メトリクスを `training_history.json` に逐次保存、学習後に
  `cv_curves_per_fold.png` / `cv_curves_combined.png` を出力するセルを追加。best ckpt 保存は元と同じで infer 無改変。
- 生成物: [`lb-15-481-cnn-sdf-train-earlystop.ipynb`](lb-15-481-cnn-sdf-train-earlystop.ipynb)（Kaggle 実行用）/
  [`out/cv_curves_per_fold.png`](out/cv_curves_per_fold.png)・[`out/cv_curves_combined.png`](out/cv_curves_combined.png)
  （元 4 エポックログ値から描いたプレビュー）。

## 追補2: early-stop NB の実行結果（実測 CV 15.04 = epoch を伸ばしても横ばい）

ユーザが上記 early-stop NB（`EPOCHS=4→20` / patience=5 / min_delta=0.01ft）を Kaggle で実行した
ログ（[`rogii-exp043.log`](rogii-exp043.log)）を分析した。**§追補の「4 エポックは underfit、もっと回せば
伸びる」という予測の答え合わせ**になっている。

![real-run per-fold curves](out/cv_curves_per_fold.png)

（上図は **early-stop 実行ログの実数値**から再描画。out の図と `training_history.json` も実行値に差し替え済。
従来 out にあったのは NB 作成時の 4 エポック preview だった。）

### 実測結果

| fold | best Val RMSE | best epoch | trained epochs | early-stop |
|---|---|---|---|---|
| 0 | 15.24 | ep3 | 8 | @ep8 |
| 1 | **14.47** | ep15 | 18 | @ep18 |
| 2 | 15.63 | ep3 | 8 | @ep8 |
| 3 | 14.82 | ep6 | 11 | @ep11 |

**Average CV = 15.041 ft**（persistence 15.91）。所要 ≈3026s（≈50分, 66s/epoch）。

### 核心の発見: 「epoch を伸ばしても CV は動かない」（学習予算は律速ではない）

- **4 エポック版 15.05 → early-stop 版 15.041。差は −0.01ft = ノイズ**。fold1 は patience を使って
  ep15 まで回した（best）が 4ep 値 14.55 から **−0.08 しか縮まらず**、fold2/3 はむしろ別 seed で
  **わずかに悪化**（15.48→15.63、14.74→14.82）。平均は完全に横ばい。
- **early stopping 機構自体は意図通り動作**: fold1 だけ ep18 まで延ばし（best ep15）、伸びの止まった
  fold0/2 を ep8 で打ち切り。patience=5 が val RMSE のノイズ（fold2 の 2 連続悪化）を正しく吸収した。
- ★**目的関数とメトリクスの乖離（objective–metric decoupling）**: train loss は全 fold で降下継続
  （fold1: 0.39→0.19）、**val SDF loss も降下継続**（fold1: 0.27→0.21）＝ **モデルは確かに学習を続けて
  underfit は解消した**。にもかかわらず **val RMSE は persistence 床（≈15）で頭打ち＋ノイジー**のまま。
  画素 MSE 目的を ~0.06 改善しても **Viterbi デコード後の軌跡 RMSE は ≈0 しか動かない**。

### 解釈と結論

1. **§追補の underfit 診断は技術的に正しかった**（train loss は ep4 で未収束）が、**それを解消しても
   競技メトリクスは改善しない**。すなわち **CNN-SDF の天井 ≈persistence は「学習が足りない」せいではない**。
   ボトルネックは学習予算ではなく **GR→TVT エイリアス壁＝目的関数とメトリクスの構造的乖離**だと実証された
   （SDF 場が鋭くなってもゼロ等高線が複数谷で多義 → デコード軌跡は床に張り付く）。
2. **exp045 が提起した「天井≈persistence は測定アーティファクト（underfit + CV 枠違い）」の疑いのうち、
   *underfit* の枝はこの実行で否定**された。残る生きた論点は exp045 の (A) **列方向ランキング損失**
   （MSE 回帰＝「影の回帰」を CE/softmax の*競争採点*へ）、(B) **オフセット井 X,Y を CNN チャネルに融合**、
   (C) **CV 枠較正**（per-column/per-well）の 3 枝のみ。むしろ「SDF-MSE を下げても本タスクが改善しない」
   本結果は hengck の「MSE-on-SDF は影を回帰しているだけ＝ランキングが要る」主張と**整合**し、(A) の優先度を上げる。
3. ⚠️ early-stop で詰めても **CV はこれ以上下がらない**ので、本 NB を「もっと回す」方向の改善は**打ち止め**。
   GR 相関ファミリー単体採用見送りは不変。次に手を入れるなら epoch ではなく **目的関数(A)か入力(B)**。

生成物: 実行ログ [`rogii-exp043.log`](rogii-exp043.log) / 実数値再描画 [`out/cv_curves_per_fold.png`](out/cv_curves_per_fold.png)・
[`out/cv_curves_combined.png`](out/cv_curves_combined.png) / 実行値 [`out/training_history.json`](out/training_history.json) /
再描画スクリプト [`regen_curves.py`](regen_curves.py)。

## ファイル

[`EXPLAINER.md`](EXPLAINER.md)（解説本体・21ch 詳細・Viterbi・exp042 差分表）/
[`LOSS_ANALYSIS.md`](LOSS_ANALYSIS.md)（学習ログ分析 + early-stop 設計）/
[`lb-15-481-cnn-sdf-train-earlystop.ipynb`](lb-15-481-cnn-sdf-train-earlystop.ipynb)（early stop + 可視化版 NB）。
※ EXPLAINER のスコアはコード精読 + NB 自己申告 + リポジトリ honest ベースラインで文脈づけ（学習再実行なし）。
early-stop NB の図は元 4 エポックログの実数値から生成。
