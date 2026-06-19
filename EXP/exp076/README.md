# exp076 — AutoGluon(AutoML)で手法の限界を測る: 多数モデル → honest CV → 最適アンサンブル探索

## 施策(ユーザー依頼)

> この手法の限界を知りたい。AutoGluon(AutoML)を導入し、**多数モデルで学習 → honest CV 算出 → 最適なアンサンブル手法を探索**。

= combined 特徴(exp059 の 195 + exp070 近傍幾何 29 を dedup した 137 特徴)を AutoGluon に入れ、
bagging+多層stacking+weighted-ensemble で「これらの特徴で到達できる上限」を honest CV で測る。

## ★honest CV の鉄則(最重要)

AutoGluon の**内部ランダムCVに採点を任せない**(同 typewell 井が train/val に跨ぐとリークで楽観)。
→ **外側 typewell-group 5-fold**(exp071/072/075 と完全同一 = `typewell_group` 列の group-rank modulo)で
held-out fold を完全分離して OOF を作り、**773井プール RMSE** を算出する。

- これで単一HGB(exp075 **combined_top40=10.4373 / top50=10.4059**)と**同一土俵で直接比較**できる。
- 各 fold 内では AutoGluon が自前の bagging(8-fold)+ stacking(1層)+ weighted-ensemble を構築
  = **多数モデル学習 & 最適アンサンブル探索**。外側 test fold の井は学習に一切出ない → **外側 OOF は honest**。
- 内側 bagging が random fold でも、それは AutoGluon の*モデル選択*の話で、外側 OOF の honesty は保たれる
  (exp071 の well-holdout 早停止と同じ論理)。

評価 = 単体 raw ΔTVT RMSE / **apply_pp(α1/τ85/wpf.09)後 pooled RMSE**(exp071/072/075 と同じ後処理)。

## 実装

- **`exp076_features.parquet`**(3,783,989行 × 137特徴 + well/typewell_group/target/last_known_tvt, 1.66GB):
  combined プール = sub1_features 195 + exp070_feats 29 → **dedup@0.95 で 137**(near重複87本除去)。
  `typewell_group` 列込みで **Kaggle 上でも combiner 非依存に fold を再現**(self-contained)。
- **`ag_honest_cv.py`**: 外側 typewell 5-fold ハーネス。`--model {hgb,autogluon}`:
  - `hgb` = exp071流 warm_start well-holdout 単一HGB(**ハーネス論理の検証用** = exp075 を再現するか)。
  - `autogluon` = `TabularPredictor(eval_metric=rmse).fit(presets, num_bag_folds=8, num_stack_levels=1)`。
  - `--stride` で train行をper-井間引き(評価は常に全点; AutoGluon を現実的な時間に収める)。
- **`ag_honest_cv_nb.ipynb`**(`build_ag_nb.py` 生成): **Kaggle 実行用**。AutoGluon を pip install(要ネットON; これは
  CV探索ランで提出ではない)→ exp076_features.parquet を attach → 外側5-fold で AutoGluon → honest CV + leaderboard。

## 結果

### ハーネス検証(`--model hgb`, exp075 top40 で再現確認)= ✅ PASS
ハーネス(`--model hgb`, top40)= **raw 10.5437 / apply_pp 10.4753**。exp075 `train_hgb_oof`(10.4373)と **+0.04**
の僅差(差の正体=ハーネスは best_iter 後に**全outer-trainで再fit**、exp075 は fit_mask の staged-predict; どちらも honest)。
flat=15.9099・54群・fold sizes 一致 → **外側fold/OOF/apply_pp/集計は正しい**。AutoGluon は**この同一ハーネス**で評価するので
比較対象は下記「単一HGB(137, 同一ハーネス)」。

### ★特徴セット = 既定は pruned top50(HGBで絞った良特徴をAutoGluonにも使う)
exp072/075 で **絞ると単一HGBが良くなった**(195→top50: 11.04→10.41)。「全部載せ」より絞った方が良いのだから、
AutoGluon にも **まず top50** を使うのが筋(ユーザ指摘, 妥当)。よって**既定 = `exp076_top50.parquet`(top50)**、
137全部載せ(`exp076_features.parquet`)は「AutoMLに選ばせると更に伸びるか」の比較用に残す。

### honest CV 比較(同一ハーネス・同一fold; AutoGluon は Kaggle 実行待ち)
| モデル | n特徴 | raw ΔTVT RMSE | apply_pp RMSE | 備考 |
|---|---|---|---|---|
| 単一HGB(exp075 train_hgb_oof, top50) | 50 | 10.4966 | 10.4059 | exp075 最良 single HGB(参考値) |
| 単一HGB(同一ハーネス, **top50**) | 50 | 10.5371 | **10.4761** | **AutoGluon-top50 の直接比較対象**(既定) |
| 単一HGB(同一ハーネス, top40) | 40 | 10.5437 | 10.4753 | ハーネス検証値 |
| 単一HGB(同一ハーネス, 137) | 137 | 10.7490 | 10.6730 | 全部載せは過学習で悪化(exp072 再確認)。AutoGluon-137 の比較対象 |
| **AutoGluon best_quality(top50, 既定)** | 50 | _TBD_ | _TBD_ | _Kaggle 実行待ち_ |
| AutoGluon best_quality(137, 任意) | 137 | _TBD_ | _TBD_ | _任意_ |

(ハーネス値は exp075 train_hgb_oof より +0.07 高い: ハーネスは best_iter後に**全outer-trainで再fit**+単一draw best_iter, exp075 は fit_mask の staged-predict。どちらも honest。**AutoGluon は同一ハーネスで評価するので比較は「同一ハーネス」行で行う**。)

**比較の読み筋(本命=AutoGluon-top50 vs 単一HGB-top50 10.4761)**:
- AutoGluon-top50 が **10.4761 を有意に下回れば** = AutoML のアンサンブルが「単一HGB」を超える(=同一特徴でもモデル側に伸びしろ)。
- **ほぼ並ぶ(±0.05)なら** = 情報天井は近傍構造の説明力(R²~33%)で頭打ち=**モデルを強化しても限界、伸びしろは特徴/多様性側**。
- 補助: AutoGluon-137 vs AutoGluon-top50 で「AutoMLが過多特徴から追加信号を拾えるか」も分かる。
- leaderboard(`leaderboard_autogluon.json`)で「どのモデル型 / WeightedEnsemble がどれだけ効いたか」を確認。

## AutoGluon インストール & NB 動作テスト(2026-06-18, ローカル実機)= ✅ 動作確認

`ag_honest_cv_nb.ipynb` を実機で検証(外部ライブラリのため):
- ✅ **インストール可**: `autogluon.tabular[all]` 1.5.0(lightgbm/catboost/xgboost/torch2.9.1/fastai)、`TabularPredictor` import OK。
- ✅ **NB がエンドツーエンドで動作**: best_quality・top50・小設定(STRIDE150/TIME_LIMIT60)で **外側fold を 3つクリーン完走**
  (fold0-2, segfault/エラー無し, 各fold で bagging+stacking+WeightedEnsemble 構築)→ 残りは時間都合で停止。fit→predict→leaderboard→OOF→apply_pp の経路が動くことを確認。
- ✅ **テストで NB バグ2件を発見・修正**: ①pip セルの `autogluon.__version__`(存在しない属性=**Kaggleでも落ちる**)→ `autogluon.version.__version__` に修正。
  ②生成NBが旧版のまま反映漏れ → 再生成で解消(FEATURE_PARQUET=top50 既定が正しく反映)。保険で `KMP_DUPLICATE_LIB_OK=TRUE` を追加。
- 📌 **環境注意(重要)**: **x86_64 Python を Apple Silicon 上で Rosetta 実行すると torch↔numpy ABI 不一致 + OpenMP/ray segfault** で動かない。
  → ローカルは **ネイティブ arm64 python(`/opt/homebrew/bin/python3.11`)必須**。**Kaggle は native linux なので無関係**(そのまま動く)。
- テスト venv: `EXP/exp076/.agvenv`(arm64, 検証用。不要なら削除可)。

## 読み筋(事前予測)

- exp066-075 の知見: WHICH を説明するのは近傍構造(幾何)で、その情報量は **R²~33%(opt)/~1.5%(cons)** で頭打ち
  ([[rogii-exp066-which-is-geometry-not-gr]])。単一HGBで既に 15.9→10.4(apply_pp)。**AutoML でモデルを強化しても
  情報の天井(近傍構造の説明力)は動かない**ので、利得は小さい(~0.1-0.3ft?)と予想。大幅改善なら特徴側に未抽出の信号がある証拠。
- 限界が見えたら、伸びしろは「モデル」でなく「特徴(近傍構造の内挿品質)」or「アンサンブル多様性(exp059/075 の blend)」に絞られる。

## ファイル
- `ag_honest_cv.py` — 外側 typewell 5-fold honest-CV ハーネス(hgb 検証 / autogluon 本番)
- `build_ag_nb.py` → `ag_honest_cv_nb.ipynb` — Kaggle 実行用 AutoGluon ノートブック
- `exp076_top50.parquet`(548MB) — **既定**: pruned top50(self-contained, typewell_group 込み)
- `exp076_features.parquet`(1.66GB) — 任意: combined 137全部載せ(self-contained)
- `feature_list.json` — 137特徴リスト
- 実行: ローカル検証 `python3 EXP/exp076/ag_honest_cv.py --model hgb --features EXP/exp075/exp075_train_top40.parquet` /
  本番 Kaggle で `ag_honest_cv_nb.ipynb`(STRIDE/TIME_LIMIT/PRESETS 調整)
