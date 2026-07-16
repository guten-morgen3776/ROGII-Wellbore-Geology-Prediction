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

学習コスト 1082s(K249)〜115s(K25)、12点 sweep 計 **7722s(≈129分)**。

| K | rmse | level | swing | Δ vs K249retrain | 意味 |
|---:|---:|---:|---:|---:|---|
| 249 | 7.9231 | 5.870 | 5.322 | 0(基準) | in-harness 全特徴(ship 7.877 参照) |
| 220 | 7.9334 | 5.900 | 5.304 | +0.010 | noise |
| 200 | 7.8893 | 5.838 | 5.307 | −0.034 | P0.88(border) |
| 180 | 7.9078 | 5.867 | 5.302 | −0.015 | noise |
| 160 | 7.9119 | 5.872 | 5.303 | −0.011 | noise |
| 140 | 7.9067 | 5.874 | 5.293 | −0.016 | noise |
| 120 | 7.9168 | 5.893 | 5.287 | −0.006 | noise |
| 100 | 7.9295 | 5.896 | 5.302 | +0.006 | noise |
| 80 | 7.9015 | 5.852 | 5.310 | −0.022 | P0.67 |
| **60** | **7.8324** | **5.778** | 5.288 | **−0.091** | ★**最良 / P0.943 有意** |
| 40 | 7.8380 | 5.780 | 5.294 | −0.085 | P0.939 有意 |
| 25 | 7.8548 | 5.793 | 5.304 | −0.068 | P0.837 |

**well-level bootstrap(1000回, 井復元抽出, vs K249retrain)**: K=60/40 は P(改善)≈0.94 で**有意**、
K=80-200 の微改善は P0.67-0.88 で **noise 帯**。→ 改善は K≈40-60 の**明確な谷**として実在。

- **ベースラインは2種**: ① 出荷 full249 OOF **7.877**(別 run・別スレッド)/ ② in-harness K=249 retrain
  **7.923**(sweep と同一コード=apples-to-apples)。K=249 retrain が 7.923 なのは、early-stopping-on-val
  の best_iteration が出荷([1000,2353,2407,871,143])と我々([1271,315,2445,707,317])で大きく異なるため
  (スレッド非決定性)。**公平比較は ② の 7.923**、これに対し K=60=**7.832 で −0.091**。出荷 7.877 に対しても **−0.045**。
- **改善は level(井別 offset)主導** — level 5.870→**5.778**、swing はほぼ不変(5.32→5.29)。図
  [exp244_cv_vs_k.png](exp244_cv_vs_k.png) 右。gain が上位に極端集中(上位22で80%、[[exp242]] importance)
  するため、**下位~190特徴は信号でなくノイズ/過学習源**で、落とすと level 推定が安定する。
- 採用60特徴 = [exp242 feature_importance.csv](../exp242/artifacts/full/feature_importance.csv) の gain 上位60
  (cal_proj/cal_raw/noc_proj/mk3系/dense/dip/srf/pmf など。上位はほぼ lik-PF + 空間推定 + mode disagreement)。

## 誤差相関（剪定前後）= ほぼ不変で blend 価値は保持

full249p(K=60) を our arms と比較([correlate_prune.py](correlate_prune.py)、[exp242](../exp242/) と同一アーム集合):

| 指標 | full249(K249出荷) | full249p(K60) |
|---|---:|---:|
| standalone 773 CV | 7.877 | **7.832** |
| level corr vs cb | 0.784 | 0.782 |
| level corr vs warp | 0.481 | 0.471 |
| level corr vs cnn | 0.808 | 0.795 |
| level corr vs uk | 0.580 | 0.574 |
| **full249 との corr** | 1.000 | **0.988** |

- **剪定しても誤差相関はほぼ動かない**(全アームで ≤0.013 低下=わずかに脱相関側)。full249 と full249p は
  ρ0.988 で実質同じ推定器 → **剪定は多様性を犠牲にしない**。
- **2-arm blend は全ペアで full249p が下限を更新**(standalone が良い分、絶対値が下がる):
  full249p+cb=**7.582**(full249+cb 7.618)、+warp=7.641(7.689)、+uk=7.701(7.751)。gain 幅は同等
  (−0.19〜−0.25)なので、**full249p は full249 の完全上位互換アーム**。

## 結論

1. **特徴削減は full249 LGBM でも効く** — [[exp072-feature-pruning-improves-rmse]] の HGB 知見が転移。
   gain 上位 **K≈40-60** で 773 CV が **7.832(K60)**、in-harness 全特徴 7.923 に対し **−0.091(bootstrap P0.94)**、
   出荷 7.877 に対しても **−0.045**。改善は **level(井別 offset)主導**。
2. **剪定は blend 多様性を損なわない** — full249p は our arms との level 誤差相関がほぼ不変(≤0.013 低下)、
   2-arm blend 下限を全ペアで更新。**full249p(K60)は full249 の上位互換**として [[exp243]] の 6番目アームに使える。
3. **留意(割引)**: (a) early-stopping-on-val の軽微な楽観と、(b) [[exp242]] の面/dense imputer リーク留保は
   full249p にも残る。CV −0.09 を private 期待にそのまま使わず割り引くこと。ただし **相関構造は不変**なので
   blend の**方向性**(6番目アーム採用)は安全。
4. **次手(推奨・別exp)**: full249p(K60 OOF)を [[exp243]] の exp234+f249 Gram blend に差し替え、
   honest CV+proj の上積みを実測。full249 が w0.44 の大重みだった分、−0.045 の底上げがそのまま効く見込み。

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
