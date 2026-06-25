# exp129 — TCN: leak-free RevIN + 正しい(pooled)OOF集計

## 施策

公開ノートブック [pub_nb/rogii-tcn-training.py](../../pub_nb/rogii-tcn-training.py)（TCN v3）の
**2点だけ**を修正した版。**それ以外（モデル構造・特徴・ハイパラ・損失・スケジュール・
windowing・clip）は一切変更していない。**

成果物: [rogii_tcn_training_exp129.py](rogii_tcn_training_exp129.py)

### 修正1: RevIN のリーク除去（honest 化）

**v3 のバグ**: RevIN が正規化に使う統計を、**正解 TVT の評価ゾーン統計**から計算していた。

```python
# v3: normalize(x, mask) で mask=ev_mask（評価ゾーン）
self.mean = (x*mask).sum()/mask.sum()   # ← 評価ゾーンの“正解TVT残差”の平均
```

このコンペでは評価ゾーンの TVT はほぼ一定（persistence）なので、`self.mean` は実質
**当てたい level offset そのもの**（[[exp002-gr-correlation-negative]]: 誤差の正体は
level offset, std12.7）。`denormalize` でこれを足し戻すため、

> モデルが正規化空間で **0 を出すだけ**で `denormalize(0)=self.mean`＝正解の per-well 平均が出る

→ 報告 CV が大きく楽観化し、かつ **テスト坑井は評価ゾーン TVT が未知なので推論で再現不能**。

**exp129 の修正**: per-well 統計を **既知ゾーンのみ**から計算（推論でも算出可能）。

```python
known_resid = tvt_in[~ev_mask] - last_tvt      # 既知ゾーン残差
rv_mean = mean(known_resid);  rv_std = sqrt(var(known_resid)+eps)
```

- データ確認済: **既知行では `TVT_input == TVT`（最大差 0.0）** ＝ 学習も推論も `TVT_input`
  から同一に算出でき、train↔inference で完全一致。
- 統計はバッチに `(B,1)` テンソルとして運び、`revin.set_stats()` で注入。train / val / OOF の
  3ループすべてで真の target 統計は一切使わない。

### 修正2: 集計を公式 pooled RMSE に

- **v3**: fold ごとの pooled RMSE を **5fold 単純平均**（`mean_oof`）。
- **exp129**: 全 fold の OOF (preds, tgts) を **1本に連結 → 1回の pooled RMSE**。GroupKFold で
  各坑井は val にちょうど1回入るので、これが公式「全評価点プール RMSE」と一致する。
- 残差空間（pred − last_tvt vs TVT − last_tvt）で算出するが、per-well の `last_tvt` は両辺で
  相殺するので **残差空間 RMSE == TVT 空間 RMSE**。

## ローカル検証（実データ・学習なし）

[smoke test] で実際の exp129 定義（prepare_well / dataset / collate / RevIN）を 12 井で実行:

| チェック | 結果 |
|---|---|
| rv_mean/rv_std の配管 | OK（`(B,1)` で collate まで到達） |
| **リーク除去** | `denorm(0)` = 既知ゾーン平均（−101〜−259ft）。真の評価ゾーン平均（−5〜+20ft）と**中央 149ft 乖離**。「0 予測」の RMSE = **175ft（巨大）** ＝ v3 のように答えを復元しない |
| RevIN 可逆性 | round-trip 誤差 2e-5（厳密逆変換） |
| pooled ≠ mean-of-fold | サイズ差で実際に乖離（1.915 vs 2.000） |

## 注意（honest であることの帰結）

既知ゾーンは**ビルドカーブ（縦→水平の立ち上がり）**を含むため `rv_std` が大きい（中央
**229ft**, mean **−175ft**）。当てたい level offset の規模（std〜12ft）はこの正規化で〜0.05
正規化単位に圧縮される。**＝正直にすると学習は難しくなり、CV は v3 の見かけ値から大きく悪化する
見込み**。これは想定どおりで、**v3 の好スコアはリーク由来**だったということ。

CNN/系列モデル単体の天井は過去に確認済（[[exp089-shrink-not-the-cap]]:
shrink でなく信号が壁 / [[exp123-pos-target-motion-model-no-go]]: pos 追従 CNN は flat-TVT に大敗）。
したがって exp129 の狙いは **standalone 精度ではなく、honest CV を出して既存 HGB blend
（LB8.64近辺, [[exp093-blend-orthogonality-ceiling]]/[[exp119-gate-blend-cv-leak-surface-feats]]）の
新 arm として直交性に価値があるか**を測る出発点を作ること。

## 実行（Kaggle GPU）

- Accelerator: GPU (T4)、ネット: pip 用に必要なら有効（torch インストール）。Code Competition の
  提出推論はこのスクリプトには**含まない**（fold モデル `.pt` と `tcn_config.json` を出力する学習のみ）。
- 出力: `tcn_fold{0..4}.pt`, `tcn_fold{0..4}_best.pt`, `tcn_config.json`（`pooled_oof` が主指標）。

## 結論

- **未提出 / CV 未計測（Kaggle で要 Run）**。本 exp は「v3 のリークと集計を正した honest 版」。
- 次の判断材料: Kaggle で出た `pooled_oof` を見て、HGB blend への新 arm 価値を [[exp093-blend-orthogonality-ceiling]]
  の直交性観点で評価する。
