# exp063 — exp061(dGRコストボリューム + 連鎖律損失) + SAM optimizer

ベース = [exp061](../exp061/README.md)（dGR cost volume + 連鎖律(フルカーブ)整合損失）の Kaggle ノートブック。
本 exp の変更は **2点**（ユーザ指示）。**実装完了・1回 Kaggle 実走済（STAGE="B"+SAM, CV≈15.0）**。

## ★results-14 実行結果の分析（[RESULTS14_ANALYSIS.md](RESULTS14_ANALYSIS.md)）

STAGE="B"+USE_SAM の run（CV平均 15.005, pooled OOF 15.026）を解析。**結論=「persistence一様」ではなく「勝ち負け混在」**:
- pooled 15.03≈persistence 15.91 だが、これは **改善井40%(中央gain+3.5ft)と壊滅井36%(中央−3.7ft)の相殺**。井ごとRMSE中央 10.53≈pers 10.67・レンジ 2.3〜62.9。**50.7%がpersistence超え=ほぼコイン**。
- モデルは**能動的に動く**(79%の井, 中央 |pred−PS| 4.72ft)が、**静止点の59%で移動を捏造**して wanderLO井を自壊（CNN 8.7-9.0 > pers 7.4-7.5）。wanderHIでは微改善(CNN 18.9-19.3 < pers 20.7-21.3)だが **PF(9.2-14.9)に遠い**=PFと同型失敗だがPFより悪い（PFは慣性背骨で静止井を守る）。
- 方向は真移動点で **63.7%正答**（コイン超だがexp050天井 AUC~0.70 に拘束）。dGR/連鎖律/SAM は aliasing 天井を破っていない。
- スタック価値（oof_orthogonality）: corr(残差,lin2)=0.51、3アームrefitで **lin2 8.568→8.449 (Δ−0.12上限, w_cnn0.25)** = **限界的・不確実**。
- 詳細・図・象限表・採否は [RESULTS14_ANALYSIS.md](RESULTS14_ANALYSIS.md)。

## 変更点

1. **選択を best RMSE に戻す（soft-RMSE 廃止）**：exp061 で入れた soft-RMSE 代理メトリクスと `MONITOR` を**削除**。
   best-ckpt と early-stop は **単一epoch の hard Viterbi RMSE**（exp043/045 設計）。`evaluate_model` は `(val_loss, val_rmse)` に復帰。

2. **★SAM (Sharpness-Aware Minimization) 導入**（汎化向上）：
   - 各ステップで ①勾配方向に半径 `SAM_RHO` だけ上って近傍の最悪点 `w+ε(w)` へ、②その点の勾配で base(AdamW) を更新 → **平坦な極小**へ誘導。
   - **2 forward/backward・fp32(AMPなし)** で正しい上昇ステップ。**BatchNorm の running-stats は2回目の forward で凍結**（二重更新回避, `_bn_running_stats`）。InstanceNorm は running-stats 無しなので影響なし。
   - `train.py` に `SAM` クラス（davda54 流, param_groups を base と共有 → LR スケジューラ互換）。
   - `USE_SAM=False` で従来 AdamW+AMP に戻せる（同一 STAGE で on/off 比較）。

exp061 の安定化（連鎖律の per-well 標準化 + `CHAIN_W=0.1` + warmup 5ep）・dGR cost・STAGE セレクタ・OOF dump・honest 54群CV は**そのまま継続**。

## 成果物
- **[lb-cnn-sdf-train-exp063-sam.ipynb](lb-cnn-sdf-train-exp063-sam.ipynb)** … Kaggle 実行用 NB（既定 **STAGE="B", USE_SAM=True**）。
- **[_build/](_build/)** … exp061 から改修（config に SAM フラグ、train に SAM/BN helper、soft-RMSE 撤去）。
- 検証は exp060 の `oof_orthogonality.py` / `quadrant_analysis.py` / `window_clip_check.py` を流用。

## 設定（`config.py`）
- `USE_SAM=True` / `SAM_RHO=0.05`（典型 0.02–0.1）/ `SAM_ADAPTIVE=False`（ASAM）。
- `STAGE` = `"baseline"`(in_c21完全パリティ) / `"A"`(dGR cost+prior+aux+fine, in_c28) / `"B"`(A+連鎖律損失, **既定**, in_c28)。

## 検証（smoke 43/43 PASS + 7エージェント敵対監査）
in_c数学・パリティ・6ch cost・dGR leak-free＋フリップ符号・連鎖律 FIX① 勾配非爆発(ratio 0.85)・STAGE切替 に加え:
- **SAM**: param_groups 共有(スケジューラ互換) / `first_step`摂動・`second_step`復元(base lr=0で w0 厳密復帰) /
  GeoSteerNet 実1ステップで weights 移動&finite / BN running-stats 凍結→復元 / **★dropout fix(eval-dropoutで2パス一致)** /
  **ASAM 分岐** / chain warmup formula / **soft-RMSE 撤去確認**。NB 実体化→`train_one_epoch`(SAM, fp32, 2 fwd/bwd) 動作確認。

### ★敵対監査（7エージェント, SAM-core/BN-AMP/integration × verify + completeness）
- **confirmed bug = 0**（3次元すべて CLEAN）: SAM の restore-before-step・_grad_norm・param_groups共有(scheduler駆動)・
  BN凍結(全BatchNorm被覆/InstanceNorm不触)・fp32/no-AMP(scaler未使用で安全)・checkpoint(model.state_dict, infer整合)・
  grad-clip は ascent 方向に**不変**(e_w=g·ρ/‖g‖ は一様スケール不変, 2レビュアー一致)、すべて正しいと確認。
- **修正した1点（completeness 由来）= ★SAM+Dropout pitfall**: ASPP の `nn.Dropout(0.1)` が2パスで別マスク→ε(w)と更新勾配が
  別サブネット。→ `_set_dropout` で **SAMステップ中は dropout を eval(決定的)** にし2パス一致（smoke で検証）。
- 反映した運用注意: SAM は ~3-4x 重く収束も遅い → patience/epoch は要調整余地（config に注記、値は on/off 比較のため不変）。
- 据え置き（設計判断/既知）: 選択=best RMSE は**ユーザ方針**（critic は brittle と指摘するが採用）。SAM が効くかは別問題で
  天井は GR-aliasing（SAM は sharpness を叩くが壁は汎化/表現）→ 採否は OOF 直交性で、が監査の総意。

## Kaggle 実行
1. NB アップ（GPU・コンペデータ + `EDA/typewell_groups.csv` を Kaggle dataset 添付＝honest 54群CV 自動）。
2. 既定 **STAGE="B" / USE_SAM=True** で Run。**SAM の効果は USE_SAM True/False を同一 STAGE で比較**（汎化＝held-out RMSE/OOF で評価）。
3. ⚠ **SAM は 2 fwd/bwd × fp32 で 1 step ~3-4倍重い**（Kaggle 9h 内だが、まず `STAGE="A"` で on/off 比較が安全）。
4. ログの `[exp063] ... USE_SAM=True rho=0.05` バナー・`Val RMSE`・`oof_predictions.parquet` を共有 →
   ローカルで `oof_orthogonality.py` で対 lin2(8.57) 増分採点。

## 注意（前回の調査結論の引継ぎ）
- 「val_loss ほぼ不変・RMSE が動く」は**デコード乖離（構造的）**で全ステージに残る（[exp061] diagnose_decoupling）。
  soft-RMSE を外したので、RMSE のエポック間ジッタは見えるが、選択は best RMSE で行う（ユーザ方針）。tail-mean は最終レポートに併記継続。
- SAM は**この乖離を直すものではなく**、汎化（held-out の床）を下げる狙い。採否は OOF 直交性で。

関連: [exp061](../exp061/README.md)（dGR+連鎖律・不安定調査）/ [exp050](../exp050/README.md)（dGR根拠）/ [exp060](../exp060/README.md)（cost volume・採否軸）。
