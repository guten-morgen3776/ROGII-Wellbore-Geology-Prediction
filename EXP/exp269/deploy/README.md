# exp269 deploy — ModelB **v5na** 単体(direct)提出物

**v5na = exp249 アンカー + CNN-SDF を特徴として追加(411列)→ direct**。
狙いは「SDF をアンカーに焼き込む(exp265, LB 6.004)」でなく「中立アンカーに特徴として与え GBDT に非線形ブレンドさせる」版。
773 honest CV = **6.6014**(exp265 アンカー 6.7946 より −0.19)。ただし cross-anchor + confound で膨張しており、
**期待 LB ≈ 6.0(exp265 6.004 と概ね tie、上振れ下振れあり)**。SDF は public-favorable なので exp248 型の破滅は起きない
= **上振れ賭けの1提出**(→ [../SUMMARY.md §7](../SUMMARY.md))。

パイプライン: full249 + WARP(e207) + **CNN-SDF(exp264)** + HMM(exp224) →
**exp249 アンカー(0.60/0.20/0.20、★SDF はアンカーに入れない)** → sg/member/warp_sg/hmm_sg/**sdf_sg** path →
cross(warp17 + hmm21 + **sdf25** = 63) → **ModelB v5na(411特徴)** → `tvt = last_tvt + v5na_drift`。

## 成果物

| ファイル | 用途 |
|---|---|
| `submission_exp269_v5na.ipynb` | ★提出ノート(GPU / SDF=argmin 固定) |
| `infer_modelb_v5na.py` | エンジン本体(exp262 v4 から fork。`--verify-cross` でローカル cross 検証) |
| `build_submission_nb.py` | エンジン → ノート生成器(★エンジンを編集したら再実行) |
| `build_cross_features.py` | with_sdf 対応版(trainer と 63列 bit一致) |
| `datasets/rogii-exp269-v5na-assets/` | 自己完結アセット(full249 / memberpath / warp / modelb_v5na / cross) |

## アタッチ手順(Kaggle) — 3つ

1. コンペデータ `rogii-wellbore-geology-prediction` → `/kaggle/input/competitions/rogii-wellbore-geology-prediction`
2. **`rogii-exp269-v5na-assets`**(下記をデータセット化) → `/kaggle/input/rogii-exp269-v5na-assets`
3. **`rogii-cnn-sdf-v31`**(exp265 の提出で使った既存データセット) → `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1`
   - ★exp265 を提出済みなら**既にアップロード済み**。無ければ `wody_wody/kaggle_infer_v3.1/` をその階層でアップロード(約314MB)。

データセット化の例(#2):
```bash
cd datasets/rogii-exp269-v5na-assets
# dataset-metadata.json を作り id を "<自分>/rogii-exp269-v5na-assets" にしてから:
kaggle datasets create -p . -r zip
```

### 実行設定
- **Accelerator: GPU(T4)**。SDF(torch)は HMM(numba.cuda)の**前**に走り `del`+`empty_cache` で解放(OOM 回避)。
- Internet: OFF。Run All → `/kaggle/working/submission.csv`。
- cell1(CONFIG)が全パスを `OK`/`⚠ MISSING` で print。MISSING が出たらそこだけ直す(集約済み)。
- スモーク: `ROGII_MAX_TEST_WELLS=N` 環境変数で先頭 N 井のみ。

## ★検証状況(ローカル、2026-07-23)

| 検証 | 結果 |
|---|---|
| **compute_sdf_drift**(test 3井) | ✅ drift が exp265 の verified SDF と**一致**(000d7d20 [−10.92,3.08] / 00bbac68 [−24.59,16.41] / 00e12e8b [−14.87,10.12]、0% 欠損)。exp265 が LB 6.004 に deploy した SDF と同一 |
| **cross(with_sdf)** | ✅ trainer の `add_cross_sdf` と **63列 bit一致**(`--verify-cross` の names_match=True / gen_cross=63) |
| **cross lib byte一致** | ✅ deploy/build_cross_features.py == exp269 trainer検証済み版 |
| **v5na features.json** | ✅ 411列(末尾 = …quad_mean / sdf_base_minus_exp249_base / sg_prop_minus_sdf_base / hmm_base_d / sdf_base_d) |
| **end-to-end**(pseudo_root 3井) | 実行し 411特徴組立 + submission.csv を確認(下記) |

★sdf_sg pass は warp_sg/hmm_sg と同一機構(`build_sg_path_features(base_source="sdf_base_d").add_prefix("sdf_")`)で、
v4 deploy(LB 6.385)と学習側 sidecar 生成の双方で実証済み。

## エンジンの v4 からの差分(6箇所)

1. config: `SDF_ASSET` / `V5NA_ASSET`(features.json 411)/ `CROSS_LIB`→exp269(with_sdf)
2. `compute_sdf_drift()` 追加(exp265 CELL_SDF 逐語 + HMM 型行整列。argmin 復号 / anchor は TVT_input 最終既知値 / 5fold は場で平均)
3. main: WARP 後・HMM 前に SDF を計算(torch GPU を解放してから numba.cuda HMM へ)→ `sdf_base_d`
4. アンカーは **exp249 のまま(SDF 非混入)**
5. hmm_sg の後に `sdf_sg` pass 追加
6. cross `with_sdf=True` / 特徴数 assert 368→**411** / model を v5na に

★**絶対に落とさないもの**: ET selector の `_install_simpleimputer_shim`(無いと Kaggle の新 sklearn で et.joblib が silent skip)。
★SDF の3罠(exp265 で確定): anchor=TVT_input 最終既知値 / fold 平均は場で / 復号=argmin。全て継承済み。
