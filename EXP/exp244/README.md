# exp244 — full249 LGBM の特徴量削減で 773 CV は上がるか

> ユーザ依頼: 以前の HGB 実験([[exp072-feature-pruning-improves-rmse]])で「重要度で特徴を絞ると
> 精度が上がる」ことが分かっている。exp242 の full249 LightGBM についても、importance 上位 K 特徴
> だけで再学習して **773 honest CV** が改善するか検証する。見るべき項目は **773 CV** と **既存手法との
> 誤差相関**(剪定で blend 価値が変わるか)。実装は exp244。

## 方法

- 入力 = [exp242 の Xy.parquet](../exp242/artifacts/full/Xy.parquet)(773井 × 249特徴 + target/well/id、bit-faithful 移植済)。
- ランキング = [exp242 の feature_importance.csv](../exp242/artifacts/full/feature_importance.csv) の `gain_mean`
  (fold平均・割合正規化)降順。gain 上位から top-K を採用。
- 各 K で **出荷と同一の学習レシピ**で 5fold GroupKFold(well)再学習 → OOF pooled RMSE を測定。
  - レシピ = manifest.json の `lightgbm_params`(lr0.02 / n_est8000 / leaves127 / mcs80 / ss0.8 / cs0.6 /
    α1.0 / λ10.0 / max_bin256)、seed=42+fold、early_stopping=200、eval=fold val。
  - K=249 の in-harness retrain が出荷 CV **7.877** を(スレッド非決定性の範囲で)再現すれば harness 整合。
- 判断軸: pooled RMSE(全体・**主**)/ level_resid / swing_resid。
- 剪定後の最良 K の OOF で、[exp242/correlate.py](../exp242/correlate.py) と同じアーム集合・指標で
  **誤差相関 + 2-arm blend gain** を測定([correlate_prune.py](correlate_prune.py))。

```bash
VENV=EXP/exp008/.venv/bin/python
$VENV EXP/exp244/run_prune.py --ks 249 220 200 180 160 140 120 100 80 60 40 25 --out sweep
$VENV EXP/exp244/correlate_prune.py         # sweep で rmse 最小の K を自動選択
```

学習コスト(実測): 1 K あたり ~8分(K=100, M5 Mac lgb n_jobs=-1)。12点 sweep ≈ 90-110分。

## 結果(773 honest CV sweep)

（sweep 完了後に記入）

| K | rmse | level | swing | Δ vs K249 |
|---:|---:|---:|---:|---:|

## 誤差相関（剪定前後）

（correlate_prune 完了後に記入）

## 結論

（記入）

## 生成物

| ファイル | 内容 |
|---|---|
| `run_prune.py` | importance 順 top-K retrain sweep(773 CV) |
| `correlate_prune.py` | 最良 K の OOF で既存アーム誤差相関 + blend gain |
| `artifacts/sweep/prune_sweep.csv` | K ごとの rmse/level/swing/best_iters |
| `artifacts/sweep/oof_prune.npz` | 各 K の OOF(well/id/target/oof_K*) |
| `artifacts/sweep/errcorr_level_pearson.csv` | 剪定前後の level 誤差相関 |
| `artifacts/sweep/blend_gain_prune.csv` | full249 / full249p の 2-arm blend gain |
| `exp244_*.png` | CV vs K 曲線, 誤差相関ヒートマップ |
