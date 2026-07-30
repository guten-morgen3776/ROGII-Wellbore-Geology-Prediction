# exp280 deploy — ModelB = **AutoGluon**(井グループ bagging)提出物

geo_v5na と同一の 411特徴を、ModelB の LGBM でなく **AutoGluon TabularPredictor
(WeightedEnsemble_L3, 井グループ 5-fold bagging + stack1)** に通す提出NB。
773 honest CV(geo_kmeans fold)= **6.6496**(同特徴の LGBM geo_v5na 6.7735 を −0.124、5/5 fold 改善)。

## 成果物

| ファイル | 用途 |
|---|---|
| `submission_exp280_autogluon.ipynb` | ★提出NB(5セル: attach表 / オフラインpip / CONFIG / engine / main) |
| `infer_ag.py` | エンジン(exp276 geo_v5na engine の `predict_lgb`→`predict_autogluon` 差替版) |
| `build_ag_nb.py` | エンジン→NB生成器(★engine 編集後は再実行) |
| `datasets/rogii-exp280-autogluon/` | 自己完結アセット(`predictor_deploy/` 93MB + `wheels/` 168個 1.4GB) |

## アタッチ手順(Kaggle)— 4つ

1. コンペデータ → `/kaggle/input/competitions/rogii-wellbore-geology-prediction`
2. **`rogii-exp276-geo-assets`**(exp276 と共有)→ `/kaggle/input/rogii-exp276-geo-assets`
   - full249/ memberpath/ warp/ cross/ modelb_geo_v5na/(★features.json 411 だけ使う。model_fold は不使用)
3. **`rogii-cnn-sdf-v31`**(exp265 と共有)→ `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1`
4. **`rogii-exp280-autogluon`**(新規, 下記をデータセット化)→ `/kaggle/input/rogii-exp280-autogluon`
   - `predictor_deploy/`(AG モデル 93MB, WeightedEnsemble_L3)+ `wheels/`(**py3.12** linux wheel 168個)

```bash
cd datasets/rogii-exp280-autogluon
# dataset-metadata.json の id を "<自分>/rogii-exp280-autogluon" にして:
kaggle datasets create -p . -r zip
```

### 実行設定
- **Accelerator: GPU(T4)推奨**(SDF が torch)。AutoGluon の NN は engine 内で **CPU 固定**。
- ネット無効。cell1 が添付 wheel から AutoGluon をオフライン install(1-2分)。出力 `/kaggle/working/submission.csv`。

## ★設計の要点(なぜこうしたか)

1. ★**Python 版を Kaggle と揃えた(py3.12)**。**Kaggle の実機は python 3.12**(提出ログの
   `/usr/local/lib/python3.12/dist-packages` で確認)。当初 py3.11 と誤認して cp311 wheel を用意したところ、
   `pyarrow<21 ... from versions: none` で **pip install が失敗**した(Kaggle 標準の pyarrow が新しすぎ、
   ダウングレード用の cp312 wheel が無かったため)。→ **wheel も学習環境も py3.12 に統一**。
   学習は `EXP/exp280/.venv`(py3.12 + AG1.5.0)。予測値は py3.11 版と bit 一致を確認済。
2. **AutoGluon 本体を wheel で添付**(ネット無効対応)。★**cp312 + `manylinux_2_28`** が必須
   (2014 タグだと lightgbm 4.x が拾えない / cp311 だと Kaggle で install 失敗)。
   numba / cv2 は Kaggle 標準イメージにあるので添付不要(ローカル検証時のみ venv311 に追加)。
3. **NeuralNetTorch を CPU 固定**。MPS(Mac GPU)だと `torch_network_modules.py:170 forward` で初回カーネル
   コンパイルがハングする。engine 内で `torch.backends.mps.is_available = lambda: False` により CPU 推論に固定
   (Kaggle の CUDA/CPU では無害)。GBDT 系(0.1s)にはこの問題は無い。
4. **predictor を 2.2GB→93MB に軽量化**(`delete_models(models_to_keep='best')` + `save_space` で学習データ 2GB を削除)。
   best=WeightedEnsemble_L3 の系譜(L1 全6種 + NeuralNetTorch_L2 + L3)は保持し推論可能を検証済。

## ★検証状況(ローカル end-to-end, 2026-07-25, .venv[py3.12] + cv2 + numba)

| 検証 | 結果 |
|---|---|
| CONFIG 全アセット解決(4データセット) | ✅ OK |
| 411特徴組立(full249/WARP/SDF/HMM→anchor→sg/member/*_sg→cross63) | ✅ 63 cross cols |
| AutoGluon 予測(WeightedEnsemble_L3, 9850行/2井) | ✅ 非有限 0 |
| submission.csv(`id,tvt`) | ✅ 9850行 |
| predictor load / predict(CPU 固定) | ✅ full L3 予測 0.3s |

## ★位置づけ(必読)

- 773 CV **6.6496** は「凍結した AG 設定下の honest RMSE」= **特徴セットの天井の下界**。stride=3(1/3行)・
  time_limit・stack1 のハンディ付き。天井そのものはこれより低い可能性がある。
- LB は未測。CV では geo_v5na LGBM(6.7735)を −0.124 上回るが、この差が LB に転移するかは実測待ち。
- ★別 fold の値(exp279 6.5775 等)とは fold が違うので比較不可。geo fold 内の比較のみ有効。
