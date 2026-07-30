# exp276 deploy — geo-fold ModelB **geo_v5 / geo_v5na** 提出物

全アーム geo_kmeans fold で再学習した ModelB([../README.md](../README.md))を LB 実測するための提出NB2本。
狙い = exp269 の v5na=6.60 の「線形超え」の残り(fold揃えで消えなかった −0.03、best-epoch/露出 confound込み)が
LB でどう出るかを実測する確認提出。**CV 上は線形ブレンド(exp265/exp275, LB6.004)を超えない**(§0 の判定)。

## 成果物

| ファイル | 用途 |
|---|---|
| `submission_exp276_geo_v5na.ipynb` | ★提出NB(**exp249 anchor** + SDF特徴、geo_v5na 411列)。773 geo CV = 6.7735 |
| `submission_exp276_geo_v5.ipynb` | ★提出NB(**exp265 anchor** = SDF w=0.40 焼込、geo_v5 411列)。773 geo CV = 6.8867 |
| `infer_geo_v5na.py` | エンジン(exp269 infer_modelb_v5na.py を verbatim。exp249 anchor) |
| `infer_geo_v5.py` | エンジン(↑を exp265 anchor 0.40/0.05/0.15/0.40+SDF / cross anchor_label=exp265 に改修) |
| `build_geo_nb.py` | エンジン→NB生成器(★エンジン編集後は再実行) |
| `build_cross_features.py` | with_sdf 対応・anchor_label テンプレート版(exp269 と同一) |
| `datasets/rogii-exp276-geo-assets/` | 自己完結アセット |

## アタッチ手順(Kaggle)— 3つ(exp269 と同型、#2 のみ差替)

1. コンペデータ `rogii-wellbore-geology-prediction` → `/kaggle/input/competitions/rogii-wellbore-geology-prediction`
2. **`rogii-exp276-geo-assets`**(下記をデータセット化)→ `/kaggle/input/rogii-exp276-geo-assets`
3. **`rogii-cnn-sdf-v31`**(exp265 と共有・既存)→ `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1`
   - exp265 を提出済みなら既にアップロード済み。無ければ `wody_wody/kaggle_infer_v3.1/` をその階層で(約314MB)。

データセット #2 の内部(~230MB):
- `full249/` … public_xgb_train19 + models/fold{1-5}.txt(★**exp242 well-fold 正準デプロイ**。cv7.877)
- `memberpath/` … sg/member/live_v2/strong_base online lib + selector
- `warp/` … deploy_warp.py + warp_raw_bundle.pt(**e207 正準デプロイ**)
- `cross/` … build_cross_features.py(with_sdf・anchor_label テンプレート)
- `modelb_geo_v5na/` `modelb_geo_v5/` … **features.json(411)+ model_fold{1-5}.txt(exp276 geo)**

```bash
cd datasets/rogii-exp276-geo-assets
# dataset-metadata.json の id を "<自分>/rogii-exp276-geo-assets" にして:
kaggle datasets create -p . -r zip
```

### 実行設定
- **Accelerator: GPU(T4)**。SDF(torch)は HMM の前に走り解放。ネット無効。出力 `/kaggle/working/submission.csv`。
- スモーク: `ROGII_MAX_TEST_WELLS=N`。復号 `SDF_DECODE=argmin`(既定)。

## ★アームは正準デプロイ(fold揃えは CV 測定用)

deploy 時のアームは **5fold ensemble** で fold 分割の差はほぼ平均化される。よって full249=exp242 well-fold /
WARP=exp207 e207 という **LB 実証済みの正準デプロイ**を使うのが実運用的に正しい(exp270/271 の geo 再学習は
CV から peer confound を除くための測定用で、新デプロイ bundle を作る目的ではない)。SDF=v3.1(geo native)/
HMM(fold非依存)は元から一致。→ **差替は ModelB モデル + anchor のみ**。

## ★検証状況(ローカル end-to-end, 2026-07-24, exp008 venv + cv2)

| 検証 | geo_v5na | geo_v5 |
|---|---|---|
| CONFIG 全アセット解決 | ✅ OK | ✅ OK |
| final_features | ✅ 411 | ✅ 411 |
| anchor(print で確認) | ✅ `[exp249] w=(0.6,0.2,0.2)` | ✅ `[exp265] w=(0.4,0.05,0.15,0.4)` |
| SDF drift(v3.1, argmin) | ✅ 0% 欠損 | ✅ 0% 欠損 |
| cross(with_sdf) | ✅ 63列 | ✅ 63列(exp265 名) |
| ModelB 5fold → submission.csv | ✅ `id,tvt` 9850行/2井 | ✅ `id,tvt` 9850行/2井 |

★**ログ内の `modelb_v5na` / `sg_..._exp249` 等の表示は fork 由来の名残**(タグ文字列のみ)。
geo_v5 は `[exp265] w=(0.4,0.05,0.15,0.4)` の print が出れば exp265 anchor + geo_v5 モデルで正しく動作している。

## ★LB 期待(CV からの見立て)

- **geo_v5na(exp249 anchor)**: geo CV 6.7735。exp269 v5na(well-fold 6.60, LB 未測)と同系。期待 LB ≈ 6.0-6.4。
- **geo_v5(exp265 anchor)**: geo CV 6.8867。exp265 は LB 6.004 実証。GBDT 再学習ぶんで LB は 6.0 前後〜やや上。
- ★どちらも **exp265 線形(LB6.004)を明確に下回る可能性は低い**(exp276 の CV 結論)。本提出は結論の LB 追認。
