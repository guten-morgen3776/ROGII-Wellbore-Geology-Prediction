# exp060 — CNN-SDF コストボリューム化（GRマッチを「学習」から「計算」へ）

設計の出発点 = [COST_VOLUME_PROPOSAL.md](COST_VOLUME_PROPOSAL.md)（ユーザの方針）。本 exp は**その方針を
実走可能なパイプラインに落とし込んだもの**。CNN-SDF（exp043, honest-CV 15.04 / LB 15.6）が persistence 床に
張り付く問題に対し、**PF が学習ゼロで持つ2つの prior ——(a) GRマッチ、(b) dip 動力学—— を、それぞれ
「計算（コストボリューム）」「prior チャネル（デッドレコニング）」として CNN に渡し、ネットには残差
（脱多義化）だけを学ばせる**改修。**Stage 0（MVP）と Stage 1（本番）の両方を実装済み**（`config.py` の `STAGE` で切替）。

## 何を作ったか（成果物）

| ファイル | 役割 |
|---|---|
| [`_build/cost_volume_sdf.py`](_build/cost_volume_sdf.py) | **front-end**。`GRDescriptor`（重み共有マルチスケール1Dエンコーダ）/ `build_cost_volume`（コサイン相関 [B,S,T,W]）/ `dead_reckoning_prior_volume`（PF骨格=dip継続 prior）/ `column_match_ce`（コストボリューム上の列内競争を直接採点）|
| [`_build/config.py`](_build/config.py) | `CV_*` フラグ + **`STAGE` セレクタ**（"baseline"=in_c21 / 0=MVP in_c22 / 1=本番 in_c25）。honest CV は **54-typewell-group**（`EDA/typewell_groups.csv` を **Kaggle dataset として外部添付**・train.py が `/kaggle/input` 自動探索） |
| [`_build/dataset.py`](_build/dataset.py) | `h_tvt_pred`（リークフリー dip 外挿）+ **§7.1 `h_gr_fine`（生の細かい水平GR・列整合・リークフリー）** を追加 |
| [`_build/model.py`](_build/model.py) | cost volume(+prior) をパネルに連結（in_c 動的）・**fine GR を記述子に投入**・`CV_AUX_W>0` で補助マッチ損失 |
| [`_build/train.py`](_build/train.py) | exp045 train + 設定バナー + **OOF dump**（per-1ft 予測 parquet + per-well RMSE csv = 採否軸と象限検証の材料）|
| [`_build/infer.py`](_build/infer.py) | exp045 と同一（cost volume は model 内で完結＝無改変で動く）|
| [`_build/smoke_test.py`](_build/smoke_test.py) | **33 検証 全 PASS**（パリティ/段階/勾配/リークフリー/**fine GR 整合**/STAGE 切替/honest grouping）|
| [`_build/build_nb.py`](_build/build_nb.py) | Kaggle NB を組み立てる |
| [`oof_orthogonality.py`](oof_orthogonality.py) | **★採否ゲート**: OOF を exp034 lin2 components に結合→残差直交性 + 非負3アーム refit で**stack 増分**を採点（lin2 8.5676 を厳密再現） |
| [`quadrant_analysis.py`](quadrant_analysis.py) | **§6 Stage-1 検証**: OOF を exp031 の wander×PF不安定 2x2 に結合し、どの経路が効いたか可視化 |
| [`window_clip_check.py`](window_clip_check.py) | **§7.2 診断**: 真TVT excursion がクロップ窓 ±64ft を超える井の SSE 占有を計測（下記★所見）|
| [`visualize_model.py`](visualize_model.py) → [`MODEL_VIZ.md`](MODEL_VIZ.md) | **モデル構造+入力特徴投入の可視化解説**（全体図/25ch内訳/コストボリューム実例の3図） |
| [`lb-cnn-sdf-train-exp060-costvolume.ipynb`](lb-cnn-sdf-train-exp060-costvolume.ipynb) | **Kaggle 実行用 NB**（既定 = **STAGE=1**）|

> **★window_clip_check 実測（773井ローカル）**: excursion>±64ft は **16井(2.1%)** のみだが **persistence-SSE の 22.2%** を占有
> = 重テールの ~1/5 は**クロップ窓の構造的天井**でコストボリュームでは原理的に直せない（`T_H/T_F` 拡張か動的クロップが要）。
> Stage 1 の wanderHI 残差はまずこれを疑う。

## 設計の要点（提案 §4 の実装）

- **照合を *計算* する**：型井GR列・水平GR列に**同じ重み**（Siamese）の1Dエンコーダ→L2正規化記述子の
  **コサイン相関**で 2D コストボリューム `C[i,j]=cos(typewell_i, horizontal_j)` を作り既存21chパネルに concat。
  学習されるのは「GR窓どうしの類似」という**井に依存しない記述子**＝転移する。
- **脱多義化だけ学習する**：既存 UNet はコストボリュームを入力に、連続性・層順・平滑性で整形するだけ。
- **デッドレコニング prior（= PF 骨格, §4.3）**：直近30列の dip-rate を慣性外挿した `h_tvt_pred` から
  prior SDF を1チャネル追加。GRが曖昧なときの落ちどころを「平坦」から「dip継続」へ。**wanderHI 井で選択的に効く見込み**。
- **補助損失（§4.4）**：`column_match_ce` は**コストボリューム（=明示的マッチ）**に対する列方向ソフトCE。
  exp045 が効かなかった「SDF 出力（影）を順位づける」損失との**決定的な違い＝損失の置き場所が出力でなく相関面**。
- **★§7.1 fine horizontal GR（本実装の核心の追加）**：パネルの `h_gr` は ~16ft ブロック平均で**識別に効く
  細かい wiggle を潰している**。`CV_FINE_HORIZ=True` で記述子は**生の ~1ft 水平GR**（長さ `W*H_S=12288`・
  **列整合**・GRのみ=リークフリー）を見て、**Wへのダウンサンプルはエンコーダ後段**で行う（記述子を pool, 波形を先に潰さない）。
  列センターは `map_h_to_original` と同式で算出＝panel と厳密整列（smoke test corr 0.97 で確認）。

## ★段階実験（`config.py` の `STAGE` で切替・提案 §6）

| Stage | プリセット（STAGE で自動設定）| in_c | 目的 |
|---|---|---|---|
| **"baseline"** | CV 全 off | 21 | exp043/044 完全パリティ |
| **0 (MVP)** | `CV_SCALES=(9,)`, prior off, aux 0, fine off, 損失そのまま | 22 | **表現がボトルネックかの直接検証** |
| **1 (本番・現既定)** | `CV_SCALES=(3,9,27)` + prior + aux 0.3 + **fine GR** | 25 | マルチスケール+PF骨格+明示マッチ採点 |

NB の既定は **STAGE=1**。`config.py` の `STAGE` 一行で `"baseline"` / `0` / `1` を切替（**パリティは `STAGE="baseline"`**。
`CV_ENABLE=False` 単独では STAGE preset に上書きされるので注意＝監査の指摘 P5 を修正済）。

### 判定基準
- **推奨順序（§6）**: `"baseline"` → `0`（MVP, 軽い）を**先に**回し「val が ~15 から動くか」を確認 → 動けば `1`。
- **Stage 1**：`quadrant_analysis.py` で**象限別（wander × PF安定性）に勝ち負け**。
  予測＝「dead-reckoning prior は **wanderHI 井で選択的に効く**」→ baseline との Δ が wanderHI でより負なら支持。
  ⚠ STAGE=1 は4レバー同時投入なので、寄与の切り分けは STAGE=1 から1つずつ外す（`CV_FINE_HORIZ=False` 等）。
- ★**最終採否は raw CV でなく honest 773-CV OOF 残差の 対 lin2(8.57) 直交性**（exp034/041 結合器不変性）。
  GR エイリアスの壁自体は破れない（exp031/036/037）ので、単体 CV が下がっても**既存スタックと脱相関でなければ寄与ゼロ**。
  → `oof_orthogonality.py` が `oof_predictions.parquet` × exp034 lin2 components で**残差直交性 + 非負3アーム refit の増分**を採点。

## 検証（ローカル smoke test 全 33 PASS + 多エージェント敵対監査）

```bash
cd EXP/exp060/_build
../../exp042/.venv/bin/python smoke_test.py     # 33/33 PASS
../../exp042/.venv/bin/python build_nb.py        # -> ../lb-cnn-sdf-train-exp060-costvolume.ipynb
```

smoke 確認済み（抜粋）: パリティ（`STAGE="baseline"`→stem in=21・`cv_front None`・front-end は最後に構築＝init RNG 不撹乱）/
in_channels 21/22/25・Stage1 backward で**記述子と match_head に勾配**/ リークフリー（評価ゾーンTVT±50ftで `h_tvt_pred`
未来 **max|Δ|=0**・`h_gr_fine` は TVT 非依存）/ **§7.1 fine GR** 長さ12288・block-mean↔panel h_gr **corr 0.97（列整合）**・
fine→W pool・fine 経路が cost volume を変える/ STAGE 切替/ honest 54-group 既定。NB 実体化→train.py が **54群/773井**を
ロード・STAGE=1 で in_c25 forward+backward 成功。

### ★敵対監査（9エージェント, 5次元 × adversarial verify + completeness critic）
- **leak / fine-align / numerics = CLEAN**（confirmed bug 0）: リークなし・列整合と flip 正しい・AMP 下 NaN/precision 安全。
- 確定した 2 risk は**修正済**: (P5) `CV_ENABLE=False` 単独がパリティでない矛盾コメント → `STAGE="baseline"` 追加 + ドキュメント精密化。
  (F1) CV grouping が round(GR,2) ハッシュ(752群=楽観) → **54-group CSV を外部 Kaggle dataset から読込**(`EDA/typewell_groups.csv` を添付、train.py が `/kaggle/input` 自動探索、未添付なら警告)。
- completeness critic 由来の追加実装: **OOF 直交性ゲート**（`oof_orthogonality.py`, lin2 8.5676 厳密再現）・
  **§7.2 クロップ窓診断**（`window_clip_check.py`, 下記所見）・ablation 指針（STAGE=1 から1レバーずつ外す）。

## Kaggle 実行手順

1. `lb-cnn-sdf-train-exp060-costvolume.ipynb` をアップ（GPU・データセット添付）。**既定 STAGE=1**。
   先に MVP ゲートを取るなら `STAGE="baseline"`→`0` を回す（軽い）。★honest 54-group CV のため `EDA/typewell_groups.csv` を **Kaggle dataset として添付**（train.py が `/kaggle/input` 配下を自動探索、未添付ならログに警告して GR ハッシュへフォールバック）。
2. ログの `[exp060] STAGE=...` バナー・`CV grouping: 54-group CSV -> 54 groups`・`Average CV RMSE`・
   `[oof] pooled per-1ft OOF RMSE`、生成物 `oof_per_well_rmse.csv` / `oof_predictions.parquet` を共有。
3. ローカル判定:
   - `oof_orthogonality.py --cnn oof_predictions.parquet` → **stack 増分**（採否ゲート）。
   - `quadrant_analysis.py --stage1 oof_per_well_rmse.csv [--baseline <baseline run csv>]` → 象限別の効き。
   - `window_clip_check.py` → §7.2 クロップ天井の寄与（実行済, 下記）。
4. クリーン比較は `ABLATION_FIXED_EPOCHS=12`（underfit 交絡分離, exp045 流儀）。

## 既知の限界（提案 §7）

- **§7.1 スケール整合**：★**実装済**（`CV_FINE_HORIZ`）。記述子は生 ~1ft 水平GRを見て pool は後段・列センターは
  panel と厳密整列。なお**型井側は元から 0.5ft 解像度**（ブロック平均で潰れていない）ので fine 化は水平側のみで正しい
  （Siamese 記述子は重み共有でスケール差をマルチスケールカーネルが吸収）。残る局所伸縮は Viterbi/DP が吸収（§4.1）。
- **§7.2 型井クロップ窓**：★**実測済**（`window_clip_check.py`, 773井）= excursion>±64ft は **16井(2.1%) だが
  persistence-SSE の 22.2%** を占有 → **重テールの ~1/5 はクロップ窓の構造的天井**でコストボリュームでは直せない。
  Stage 1 で wanderHI 残差が大きいなら `T_H/T_F` 拡張か動的クロップが必要（コストボリュームと独立の施策）。
- **§7.3** CV-LB 一致は健全さの証明にならない（hengck23）。判定は OOF 直交性で。

## 関連
[COST_VOLUME_PROPOSAL.md](COST_VOLUME_PROPOSAL.md)（設計）/ [WHY_WORSE_THAN_PF_context.md](WHY_WORSE_THAN_PF_context.md)（PF差分考察）/
exp042–exp046（CNN-SDF 解剖・天井=汎化壁の確定）/ exp031（PF難=GRエイリアス・象限の元データ `well_hardness.csv`）/
exp034・exp041（結合器不変性・採否軸 lin2 8.618）。
