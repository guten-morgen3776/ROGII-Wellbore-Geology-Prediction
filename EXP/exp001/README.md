# exp001 — Stage 0: Persistence ベースライン 考察

> 実装: [`EXP/exp001_persistence_baseline.py`](../exp001_persistence_baseline.py)
> 目的: 最小ベースラインを確立し、以降の改善の土台となるローカルCRMSE基準値を得る。

---

## 1. タスクの再確認

水平坑井の **Prediction Start (PS) 点より先の評価ゾーン**について、各 1ft 地点の
`TVT`（True Vertical Thickness = 地質的縦位置, ft）を予測する。評価指標は全予測点を
プールした **RMSE**。

利用可能な手がかり:
- 水平坑井の `MD, X, Y, Z, GR`（PS点の前後すべて）
- PS点までの既知 `TVT_input`（評価ゾーンは NaN）
- 割り当てられた Typewell（垂直参照井）の `TVT, GR, Geology`

評価ゾーンの定義（実データで確認）= **`TVT_input` が NaN の行**。PS点はwellの
おおむね 20〜33% 地点にあり、残りの 67〜80%（平均約4,900点）が予測対象。

---

## 2. データ調査から判明した最重要事実

60本の訓練wellを実PS点で分割し、評価ゾーンの既知TVTで各単純ベースラインのRMSEを測定:

| ベースライン手法 | 平均RMSE | 中央値RMSE |
|---|---|---|
| **Persistence（PS点直前のTVTを評価ゾーン全体に横引き）** | **12.2** | **10.3** |
| Z-offset（TVT = −Z + 一定オフセット） | 96.0 | 93.7 |
| Z-linear（TVT〜Z の線形回帰外挿） | 78.4 | 39.4 |
| 局所傾き線形外挿（直近50点の傾きを延長） | 42〜104 | — |

### 核心的洞察
`TVT`（地質的縦位置）は評価ゾーン全体でほぼ一定に留まる（変動幅 ±20〜40ft 程度）。
これは地質学的に自然 — **水平坑井は地層（bedding）に沿って掘られるため、坑井の
`Z`（鉛直深度）は大きく変動しても、地層内の相対位置 `TVT` はほとんど変わらない**。

→ 帰結:
- **「PS点直前のTVTを横引きするだけ」で強いベースライン**になる（RMSE ≈ 10〜12）。
- 逆に、傾きを外挿したり `Z` を使うモデルは**大幅に悪化**する。過剰な変動を導入し、
  数千点にわたって誤差が発散するため。改善は「変動を加える」方向ではなく
  「**地層の緩やかなドリフトだけを正しく捉える**」方向に向かうべき。

---

## 3. 段階的ベースライン戦略

```
Stage 0  Persistence      … 提出可能な最小ベースライン（本exp）
   ↓
Stage 1  GR相関補正        … 横引きに地層ドリフトを上乗せ（pptx想定の本命解法）
   ↓
Stage 2  ML残差モデル      … ΔTVT = TVT − last_known を回帰で予測
```

- **Stage 0（本exp）**: `last_known = PS点直前の TVT_input`、評価ゾーン全行に横引き。
- **Stage 1**: Typewell の GR(TVT) を参照波形とし、水平坑井の GR 系列を DTW / 相互相関で
  アライメント。PS点で既知TVTに固定（アンカー）し、緩やかなTVTドリフトを推定。
- **Stage 2**: `MD, X, Y, Z, GR` ＋ GR移動統計 ＋ Typewellマッチ特徴で、
  **絶対TVTではなく ΔTVT（横引きからのズレ）** を GBDT / 1D-CNN で回帰。
  横引きが強いベースラインなので、残差学習が安定する。

---

## 4. 検証（CV）の組み方

- **訓練wellの構造がテストと完全一致**: 各訓練wellには既にPS点があり、評価ゾーンの
  TVTも既知。よって**追加のCV分割は不要**で、各wellの評価ゾーンでそのまま
  ローカルRMSEを測れる（テスト再現度が高い理想的状況）。
- **指標はプール集計**: 公式は「全予測点を集めた1つのRMSE」（per-well平均ではない）。
  長いwellほど重みが大きい → ローカルでも**プールRMSE**で評価する。
- モデル学習時は各wellのPS点より前（既知ゾーン）、または全TVTを学習に使える。

---

## 5. exp001 の結果（全773 well, ローカルCV）

| 集計 | RMSE |
|---|---|
| **pooled RMSE（公式と同じ全点集計）** | **15.91** |
| per-well 平均 | 12.81 |
| per-well 中央値 | 10.67 |

- 評価点数 = 計 **3,783,989 点**。
- `smooth=5`（直近5点の中央値で横引き）= 15.93 とほぼ不変 → 単純な直前値で十分。
  ノイズ除去より地層ドリフトの捕捉が本質、という見立てと整合。
- **pooled (15.91) > per-well中央値 (10.67)** の乖離は、**長いwellほど後半でTVTが
  ドリフトし、誤差が累積し重みも大きい**ため。ここが Stage 1 で攻める余地。

### 提出ファイル
`submission.csv`（14,151予測行）を生成。`sample_submission.csv` と
**id順・件数が完全一致・NaNなし**。そのまま提出可能な形式。

---

## 6. 実装メモ

- **PS点検出**: `TVT_input` が NaN の行を評価ゾーンとして自動抽出。
  id の `row_index` は 0始まり行番号に厳密対応。
- **提出整合性**: `sample_submission.csv` の id に merge し順序・件数を保証
  （欠損は0補完＋警告）。
- ネット不要・数分で完了。Code Competition の制約（9時間・`submission.csv`）に余裕。

### 再現コマンド
```bash
python EXP/exp001_persistence_baseline.py --mode cv       # ローカルCV
python EXP/exp001_persistence_baseline.py --mode submit   # submission.csv 生成
```

---

## 7. 次の一手

1. **Stage 1（GR相関）** — Typewell GR とのDTWアライメントで地層ドリフトを補正。
   pooled と per-well の乖離（長いwell後半のドリフト）を埋めるのが狙い。
2. **Stage 2（ML残差）** — LightGBM で ΔTVT を回帰。
3. このベースラインを **Kaggle Notebook (.ipynb) に移植**し、実LBスコアと
   ローカルCV（15.91）の相関を確認。
