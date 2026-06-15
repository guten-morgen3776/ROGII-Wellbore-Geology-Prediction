# exp061 — CNN-SDF コストボリューム改修（dGR記述子 + 連鎖律整合損失）

exp060（コストボリューム化）が **Stage 0/1 とも honest-CV ≈ 15（persistence 床）で失敗**したのを受けた
リベンジ。**実装完了・Kaggle 実走待ち**（設計詳細 = **[REVISION_PLAN.md](REVISION_PLAN.md)**）。

## 成果物
- **[lb-cnn-sdf-train-exp061-dgr-chain.ipynb](lb-cnn-sdf-train-exp061-dgr-chain.ipynb)** … Kaggle 実行用 NB（既定 **STAGE="B"**）。
- **[_build/](_build/)** … config/dataset/cost_volume_sdf/model/train/infer/smoke_test/build_nb（exp060 から改修）。
- 検証は exp060 の `oof_orthogonality.py` / `quadrant_analysis.py` / `window_clip_check.py` を流用。

### 実装の要点
- `cost_volume_sdf.py`: `CostVolumeFront` を **desc_val + desc_dgr の2 Siamese 記述子**化 → 6ch cost。
  `chain_rule_consistency`（微分可能 soft-argmin 軌跡 + フルカーブ補間 `_batched_interp` + per-well 正規化 + Huber）。
- `dataset.py`: `t_dgr`/`h_dgr`（σ平滑→勾配・**フリップは符号反転**）・`t_gr_chain`/`h_gr_chain`（σ平滑 GR 曲線）。全 leak-free。
- `model.py`: in_c=28（21+6+1prior）・`CHAIN_W>0` で連鎖律損失を加算。`config.py`: `STAGE` = "baseline"/"A"/"B"。
- **smoke_test 36/36 PASS**（in_c 数学・パリティ・6ch cost・dGR leak-free＋フリップ符号・chain leak-free＋勾配・STAGE 切替・★FIX①勾配非爆発・★FIX② soft-RMSE/warmup）。

### ★不安定対策（val_loss/RMSE 暴れの調査と修正）
[diagnose_instability.py](diagnose_instability.py) / [diagnose_decoupling.py](diagnose_decoupling.py) で原因を特定し2点修正:
- **FIX① 連鎖律の勾配爆発を除去**: 旧実装は `dpred / mean|dpred|`（自己正規化・1e-3床）で、平坦軌跡（学習初期/body）時に **SDF場への勾配が SDF-MSE の最大17,600倍**に爆発していた。→ dataset で chain GR 曲線を **per-well 標準化**（`CHAIN_STANDARDIZE`）し、損失は ΔGR を**直接 Huber 比較**（除算なし）。+ `CHAIN_W` を 0.3→**0.1** に下げ、`CHAIN_WARMUP_EPOCHS=5` でランプ。**実測: 勾配比 17,626×→2.5×（flat〜sharp で一定）**。
- **FIX② デコード乖離への選択指標**: 硬 Viterbi RMSE は場のステップ関数で val_loss と乖離（小さな場変化で大きく跳ねる）。→ **soft-argmin 期待TVT の per-1ft「soft-RMSE」**を毎epochログし、`MONITOR="soft_rmse"` で **best-ckpt と early-stop を平滑指標で**行う（`rmse_tail`/`rmse` も選択可）。
- 切り分け: 修正B（chain, STAGE="B"）固有の暴れが主因。**STAGE="A"（chain off）は元々安定**（aux はほぼ定数・cost は有界入力）。

## 何を直すか（2点・[exp050](../exp050/README.md) の知見ベース）

## 何を直すか（2点・[exp050](../exp050/README.md) の知見ベース）

1. **dGR コストボリューム**: exp060 は生 GR *値* のコサインで cost を作ったが、GR の値はエイリアスで無情報
   （exp050: `corr(GR値,地質位置)=+0.06`）。識別信号は**変化率**。→ **GR記述子 3ch ＋ dGR記述子 3ch = [6,T,W]**
   を別チャネルで投入（値/変化率を後段が別々に重み付け）。dGR は σ≈6–8ft 平滑後の勾配。
2. **連鎖律(フルカーブ)整合損失**: 軌跡を微分可能にデコード後、`ΔGR_pred=GR_tw(TVT(p+δ))−GR_tw(TVT(p))`
   を観測 `ΔGR_obs` に合わせる self-consistency 損失。**局所接線(corr0.24)でなくフルカーブ積分(corr0.37)**を使う
   （exp050 §追補2）。真TVT不使用＝leak-free・汎化壁を直接突く。

## 天井と採否（正直に）
GR 相関ファミリーの施策で天井は ≈PF 11.08 / aliasing 壁(AUC~0.70)。狙いは「persistence 床→GR/PFティア」で
8.57 突破ではない。**採否は raw CV でなく honest OOF 残差の 対 lin2(8.57) 直交性**（exp060 `oof_orthogonality.py`）。

## 段階（`config.py` の `STAGE` 一行で切替）
推奨: `"baseline"`(in_c21 完全パリティ) → **`"A"`**(修正A: 6ch cost+prior+aux+fine, in_c28・変化率で val が 15 から動くか) →
**`"B"`**(A+連鎖律損失, in_c28・**本NB既定**)。ablation: `"A"` から `CV_USE_VAL=False`(dGR-only) / `CV_DGR_SMOOTH_SIGMA∈{4,6,8,12}` / `CV_SCALES`。
各段 honest 54-group CV + `oof_orthogonality.py` で対 lin2(8.57) 増分。詳細・リスク・実装差分は [REVISION_PLAN.md](REVISION_PLAN.md)。

## Kaggle 実行
1. NB をアップ（GPU・コンペデータ + `EDA/typewell_groups.csv` を Kaggle dataset として添付＝honest 54-group CV 自動）。
2. 既定 **STAGE="B"** で Run。先に `"A"` を回して「変化率で床から動くか」を確認するのが安全。
3. ログの `[exp061] STAGE=... in_channels=28 ... chain_w=0.3` バナー・`Average CV RMSE`・`[oof] pooled ...` と
   `oof_predictions.parquet` を共有 → ローカルで `oof_orthogonality.py --cnn oof_predictions.parquet` で採否。
