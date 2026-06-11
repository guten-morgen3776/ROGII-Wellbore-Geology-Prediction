# exp044 — CNN-SDF 学習側リファインメントの実装計画（損失重み付け & データ拡張）

## 施策

[exp043](../exp043/) の CNN-SDF（CV 15.05 / LB 15.585）に対し、ユーザー提案の **2 つの学習側施策**
（①ガウシアン重み付け損失 ②データ拡張＝水平シフト + GR ノイズ）の**実現可能性・有効性を評価**し、
**実装計画を策定**したもの。本 exp は計画フェーズ（実装・実行は未）。計画本体は **[PLAN.md](PLAN.md)**。

> 評価はコード接地で実施（notebook の 4 セルを [`_src/`](_src/) に抽出）。
> 9 エージェントのワークフロー（Analyze→敵対 Verify→Synthesize）で 4 つの load-bearing 主張を検証済み。

## ★結論（TL;DR）

1. **案①「ガウシアン重み付け」は既に実装済み（＝新規でなくチューニング）。**
   `_src/model.py:254` に `target_weight = 1.0 + 2.0*exp(-target²)`。`target` は**真の SDF**（軌道までの縦オフセット、
   /40-ft 無次元）で、SDF=0 でピーク重み 3.0、実効 σ≈28ft の物理 ft 単位ガウス谷。**正しく真 SDF をキー**にしている。
2. **★最重要の訂正：「GR ヒートマップの谷 = SDF ゼロ」は誤り（エイリアスの壁）。**
   `gr_diff≈0` の谷は多数あり真の軌道は 1 つだけ（exp031/036/037）。**損失を `gr_diff` 近接で重み付けすると有害**。
   現状コードは `gr_diff` を入力 ch3（`model.py:189`）にしか使わず損失には触れない＝この罠を回避済み。
   **「GR 谷重み」を新規に足してはならない。**（4 検証エージェントが confirmed）
3. **案②「水平シフト」**：素朴なピクセル平行移動は**危険**（PS アンカー・history/eval 境界が desync、
   `map_h_to_original` が崩壊）。安全形は既存 `offset` パラメータを **per-sample ランダム化（負方向のみ・train-only）**。
   （現状 `offset` は per-dataset の死にコード → per-sample 化が必要、という検証指摘あり）
4. **案②「GR ノイズ」**：**RAW GR・savgol 前**に相対 σ で注入（roll/dGR/gr_diff が自動整合）。ただし
   savgol(50,2)+16ft binning が白色ノイズを ~0.05x に減衰するので低周波ノイズ推奨。**唯一 GR 多様性を足す軸**。
5. **正直な天井**：損失・拡張は **underfit 解消 + 正則化**であって**情報注入ではない**。realistic な到達点は
   **15.05 → ~13ft 止まり**。**目標 11ft には別途オフセット井 X,Y 空間特徴が必要**（本 exp の射程外）。
   本 exp の価値は **既存アームと脱相関したアンサンブル要員**になれるか（OOF 残差相関で判定）に限る。

## 推奨（PLAN.md より）

- **最有効な損失レバー = eval-zone 列重み**（採点される未来列を加重、競技指標に整合、期待 −0.1〜−0.3ft）。
  σ 先鋭化・振幅・focal・曲線 band 距離は **maybe〜skip**（エイリアス天井 + Viterbi 経路劣化リスク）。
- **拡張は offset jitter（安全形）を最優先**、次いで GR ノイズ / GR-affine（diversity 狙い）。
  素朴平行移動・T 軸 flip・mixup は **実装しない**。
- **判定軸は CV ではなく OOF 残差の脱相関**（exp034/exp041 combiner 不変性 / exp038 taming↔diversity）。
  ガードレール: 54 typewell-group CV 化・persistence=15.9099 検算・固定 epoch で underfit 交絡分離・add-one-arm テスト。

## 実装（[lb-cnn-sdf-train-exp044-refined.ipynb](lb-cnn-sdf-train-exp044-refined.ipynb)）

PLAN.md §4 のコード変更を exp043 early-stop NB に組み込み、**全レバーを `config.py` 一括制御**にした。
**デフォルトは全 OFF＝exp043 と完全に同一挙動**（ローカル smoke test で `do_masked_hybrid_loss` がデフォルト時に
元の `1+2·exp(-target²)` と **max|Δ|=0.0** で一致を確認）。flag を立ててアブレーションする。

- **損失** `model.py`: `1+A·exp(-K·target²)`（`LOSS_SHARP_A/K`）+ `LOSS_MODE="evalzone"`/`LOSS_EVAL_BETA` で採点列加重。重みは**真 SDF キー**（gr_diff 禁止コメント明記）。
- **拡張** `dataset.py`: `AUG_OFFSET_MAX_BINS`＝PS 負方向ジッタ（リーク安全・per-sample・train-only）/ `AUG_GR_NOISE_SIGMA`(水平,savgol前低周波)・`AUG_GR_NOISE_SIGMA_T`(型井)。
- **規律** `train.py`: `USE_TYPEWELL_GROUPS_CSV`(54群保守CV) / `ABLATION_FIXED_EPOCHS`(early-stop切固定epoch) / `SEED`(worker seedで拡張も再現)。最後に tail-mean(末尾3ep) も出力。
- **★PLAN からの訂正**: `AUG_GR_AFFINE`（GR gain/bias）は **未配線**。`InstanceNorm2d(17)` が per-channel で scale+mean を厳密に除去するため**純 affine は no-op**（local 検証で確認）。config に flag だけ残し理由を明記。

**検証済み（exp042 venv で smoke test）**: 4 セル parse / 既定損失=元と max|Δ|0.0 / 先鋭化・evalzone が損失を変える&OFF時 no-op / 型井&水平 GR ノイズが効く&OFF時 exact no-op / 実 well の `__getitem__` が train(aug)・val 両方で正常 / **offset jitter は負方向のみ(min−32,max0)・val は h_ps=真PS でジッタ無し** / 実バッチで model forward+loss が default・evalzone 両モードで通る。

## ファイル

- **[lb-cnn-sdf-train-exp044-refined.ipynb](lb-cnn-sdf-train-exp044-refined.ipynb)** — 実装済み NB（Kaggle 実行用、デフォルト=exp043 同等）
- **[PLAN.md](PLAN.md)** — 実装計画本体（評価表・コード変更案 file:line・ablation matrix・ガードレール・実行順序）
- [`_src/`](_src/) — 改修前の notebook セル抽出（config / dataset / model / train .py、差分の参照用）

## 状態

🟡 実装完了・ローカル検証済み（**Kaggle 実行は未**）。次手 = PLAN.md §7 の順:
`ABLATION_FIXED_EPOCHS=12` でクリーン baseline → `AUG_OFFSET_MAX_BINS=2`（C）/ `LOSS_MODE="evalzone",LOSS_EVAL_BETA=2`（B）を 2-fold スクリーニング → survivor を 4fold×3seed → **OOF 残差相関で go/no-go**。54-group CV を使うなら `EDA/typewell_groups.csv` を Kaggle dataset 化して `USE_TYPEWELL_GROUPS_CSV` に指定。
