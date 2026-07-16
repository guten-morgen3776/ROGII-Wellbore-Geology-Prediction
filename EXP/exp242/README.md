# exp242 — yiyu の full249 をローカル移植 → 特徴生成 → CV → 既存アームとの誤差相関

> ユーザ依頼: チームマージ相手(yiyu0716)から共有された `yiyu_/full249`(249特徴 LightGBM 5fold の
> 完成品) を **ローカルで動かせる形に移植** → **特徴量生成** → **CV計測** → **既存手法(我々のアーム)との
> 誤差相関** を確認する。目的は「full249 が我々の CB/PF/WARP/CNN と脱相関しているか = merge/blend の芽が
> あるか」を実測で見極めること。yiyu 自身の相関監査(§2.9)では、彼の候補は full249 と ρ0.92-0.98 で
> 「独立でない」。我々の手法は別アーキなので脱相関の可能性がある。

## 対象アセット(共有物)

`yiyu_/full249/`:
- `models/fold{1..5}.txt` … 学習済み LightGBM booster(drift回帰, `TVT = last_tvt + mean(5fold drift)`)
- `public_xgb_train19_source.py`(2756行) … 249特徴を作る特徴生成パイプライン(PF/beam/NCC/dip/surface/mode)
- `public_train19_lgb5fold_repro.py` … 特徴build→5fold LGB学習の再現ラッパ(参考)
- `manifest.json` / `feature_columns.json`(249) / `summary.csv`(OOF CV 7.877)
- 詳細は [yiyu_/EXPERIMENT_SUMMARY_20260715_JA.md](../../yiyu_/EXPERIMENT_SUMMARY_20260715_JA.md) §2.5

## 移植の要点(source は無改変)

`_find_data()` が `DATA_DIR` 環境変数に対応しているため **source は 1 行も変えず**、環境変数だけで
ローカル `input/` を指す。ドライバ [run_features.py](run_features.py) が:

1. `manifest.json` の `public_train19_feature_env` と**同一のフラグ**を import 前に設定
   (`LIKPF_MSEED=8, PMF=1, MODESK=1, NMODES=3, MODECONF=1, PNS=48, PNP=400`、他は 0)。
2. `yiyu_/full249` を `sys.path` に入れ**実名 import** →
   joblib worker(macOS=spawn=新規プロセス)も `import public_xgb_train19_source` で再ロードでき、
   `genphys_one` の unpickle が通る(importlib file-spec ロードだと worker が
   `ModuleNotFoundError` になる罠を回避)。
3. スモーク用に repro.py の `install_max_well_patch`(build_dataset/build_all/add_phys_feats を
   先頭 N 井に制限するモンキーパッチ)を verbatim 移植。`SMOKE_WELLS` env は `N_EST` しか
   制御しないため、井数制限にはこのパッチが必須。

## 手順

```bash
VENV=EXP/exp008/.venv/bin/python   # arm64 py3.11, numba 0.65.1, lgb 4.6.0

# 1) スモーク(先頭8井, 配線確認) → 特徴249が feature_columns.json と完全一致することを検証
$VENV EXP/exp242/run_features.py --max-wells 8 --n-jobs 8 --out smoke

# 2) 773井フル特徴生成 → artifacts/full/Xy.parquet
$VENV EXP/exp242/run_features.py --max-wells 0 --n-jobs 8 --out full

# 3) CV再現(同一GroupKFold分割 + 出荷5モデル) → OOF 7.877 検算 → oof_full249.npz
$VENV EXP/exp242/run_cv.py

# 4) 既存アームとの誤差相関 + blend gain + 図
$VENV EXP/exp242/correlate.py
```

## 検証済み(スモーク)

- 特徴数 **249**、名前・順序が `feature_columns.json` と **EXACT 一致**。
- 井あたり行数一致(000d7d20=3836行)、target 差 max 0.00059ft(= float32 演算差、位置ベースで整列)。
- → **移植は正しい**。773 井フルで CV=7.877 が再現できれば「特徴 + 分割 + モデル」の全整合が確定。

## 結果(773フル)

特徴生成は **9184秒(≈153分)** で完了(phys/lik-PF段が大半、井あたり~20-30s×773/8並列)。
一度キャッシュ(`Xy.parquet` 3.06GB)されたので CV/相関の再実行は ~40秒。

### CV 再現(検算)= ★完全一致

| fold | rmse(実測) | 参照(summary.csv) |
|---:|---:|---:|
| 1 | 7.086547 | 7.086541 |
| 2 | 7.906612 | 7.906613 |
| 3 | 7.616042 | 7.616045 |
| 4 | 8.328452 | 8.328461 |
| 5 | 8.375435 | 8.375435 |
| **OOF** | **7.876978** (level 5.8337 / swing 5.2929) | **7.876982** |

**Δrmse = −0.000004**。per-fold も 4桁一致 → **移植 + GroupKFold分割 + 出荷5モデル + 特徴249 の
全整合が確定**。full249 の 249特徴はローカルで bit-faithful に再現できている。

### standalone(drift空間 pooled RMSE)

| arm | RMSE | | arm | RMSE |
|---|---:|---|---|---:|
| **full249** | **7.877** | | cseg | 10.682 |
| cb(exp218) | 8.255 | | uk(exp117) | 10.622 |
| cnn(exp176) | 9.259 | | warp(exp207) | 11.309 |
| pf(exp211) | 9.579 | | pers | 15.910 |
| selector_decorr | 10.084 | | | |

★ **full249(7.877)は我々の最良単体 cb(8.255)より 0.38ft 強い** = full249 は我々の CatBoost より
良い単一テーブルモデル。

### 誤差相関(full249 vs 我々のアーム、per-well LEVEL Pearson)★hmm + geo 含む全12アーム

| arm | level corr | | arm | level corr |
|---|---:|---|---|---:|
| **hmm** | **0.472** | | geoM3 | 0.578 |
| warp | 0.481 | | cseg | 0.690 |
| pers | 0.532 | | pf | 0.756 |
| geoM2 | 0.553 | | selector_decorr | 0.780 |
| uk | 0.580 | | cb | 0.784 |
| | | | cnn | 0.808 |

★ full249 は全アームと **中程度相関(0.47-0.81)に留まり、高相関(0.9+)ではない**。
yiyu 自身の §2.9 監査では彼の候補が full249 と ρ0.92-0.98 だったのに対し、**我々の別アーキ手法とは
明確に脱相関**している(特に **hmm 0.47 / warp 0.48** / geoM2 0.55 / geoM3 0.58 / uk 0.58 / cseg 0.69)。
level が律速なので、この level 誤差の独立性が blend 価値の源泉。図 [exp242_errcorr_level.png](exp242_errcorr_level.png)。

**hmm は全アーム中で最も独立**(hmm-uk 0.17 / hmm-**geo 0.17-0.18** / hmm-warp 0.22 / hmm-cb 0.40)。
geoM2-geoM3=0.97(M3=M2+dual field でほぼ同一)、geo は cb と 0.76-0.78(cb が exp195_d 幾何特徴を持つため)。
2-arm blend でも full249+hmm=7.636(−0.241, full249+cb −0.259 に次ぐ)、**cb+hmm=7.798(−0.457=全ペア最大)**。

### 2-arm convex blend gain(pooled RMSE)

| pair | w(前者) | blend | 最良単体 | gain |
|---|---:|---:|---:|---:|
| **full249 + cb** | 0.61 | **7.618** | 7.877 | **−0.259** |
| **full249 + hmm** | 0.81 | 7.636 | 7.877 | **−0.241** |
| full249 + warp | 0.83 | 7.689 | 7.877 | −0.188 |
| full249 + cnn | 0.86 | 7.833 | 7.877 | −0.044 |
| full249 + pf | 0.89 | 7.846 | 7.877 | −0.032 |
| **cb + hmm** | 0.74 | **7.798** | 8.255 | **−0.457** |
| cb + warp | 0.80 | 8.026 | 8.255 | −0.229 |

full249 は単純 2-arm でも独立信号を運ぶ(full249+cb で −0.26、full249+**hmm で −0.24**)。
**cb+hmm=−0.457 が全ペア最大**(hmm が cb から最も独立)= hmm が blend の要である裏付け。

## 結論

1. **移植は完全成功** — CV 7.876978(Δ−0.000004)で bit-faithful 再現。`Xy.parquet` + `oof_full249.npz` +
   出荷5モデルで、以降 full249 をローカルで自由に扱える。
2. **full249 は有望な新6番目アーム** — (a) standalone 7.877 が我々の最良単体 cb(8.255)より強く、
   (b) 全アームと中程度相関(level 0.48-0.81)に留まり脱相関。特に **warp/uk/cseg と独立性が高い**。
3. **次手(推奨・別exp)**: full249 を exp222/exp226 の Gram blend に **6番目アーム**として追加し、
   honest CV の上積みを測る。marginal(7.877)が既存 hgb アーム(cb 8.255)より強い分、
   単純な差し替えでなく**併用**が筋([[exp234-geometry-arm-integration-add-not-swap]] と同型)。
4. **留意(yiyu §6.6)**: full249 の一部特徴(surface/dense imputer)は train 全井を使うため、
   厳密には fold 間で軽微な特徴リークの可能性があり、7.877 は真 private よりやや楽観の恐れ。
   blend marginal を private 期待に使う際は割り引いて考える。

## 生成物

| ファイル | 内容 |
|---|---|
| `run_features.py` | 特徴生成ドライバ(source 無改変, env + monkeypatch) |
| `run_cv.py` | 同一分割 OOF 再現 + 7.877 検算 |
| `correlate.py` | 誤差相関 + blend gain + 図 |
| `artifacts/full/Xy.parquet` | 773井 249特徴 + target/well/id |
| `artifacts/full/oof_full249.npz` | full249 OOF(canonical順, well/id/target/oof) |
| `artifacts/full/cv_summary.csv` | per-fold + OOF の rmse/level/swing |
| `artifacts/full/errcorr_*.csv` | 誤差相関行列 |
| `exp242_*.png` | 相関ヒートマップ, full249 vs cb 散布 |
