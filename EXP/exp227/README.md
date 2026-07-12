# exp227 — 純GR WARP(exp207)の GPU(CUDA/Kaggle T4)学習 + 773 honest CV ノート

## 目的(ユーザ依頼)

ローカル MPS で毎回 5時間+ の学習を回すのが面倒 → **学習を CUDA 対応にし、Kaggle T4 GPU で
[[exp207]] と同じように WARP を学習して 773 honest CV を算出する .ipynb** を実装する。

## 成果物

- **`train_warp_cv_gpu.ipynb`** … Kaggle にアップして GPU で Run するだけで 773 honest CV を出すノート。
- `warp_cv_lib.py` … WARP 本体(モデル/特徴/学習/CV)を **device 非依存**で自己完結実装(ノートに埋め込み済)。
- `build_cv_nb.py` … lib + `wid_fold.json` を自己完結セルとして埋め込みノートを生成。
- `wid_fold.json` … exp140 recovered_fold(773井の honest 分割, exp207/exp214 と同一)。ノートに埋め込み済。

## exp207 との同一性(何を GPU 化しただけか)

**モデル・特徴・分割・学習ロジックは exp207 と完全同一**。変えたのは実行 device のみ:
- device = **cuda(Kaggle T4)→ mps(ローカル Mac)→ cpu** の自動選択([warp_cv_lib.py](warp_cv_lib.py) 先頭)。
- 中身: SCA-U2Net backbone(exp140/src/model.py 忠実移植) + typewell cross-attention +
  **dTVT cumsum 積分**アンカー + 純GR **15ch** 特徴(exp204 build_gr_features 忠実移植) +
  **同一 recovered_fold** 5-fold honest OOF + EMA(exp207 train_ema と同一 seed/loop)。

## Kaggle での使い方

1. コンペ **rogii-wellbore-geology-prediction** のデータを attach(標準パス
   `/kaggle/input/competitions/rogii-wellbore-geology-prediction`)。**外部データ/重みのアタッチは不要**。
2. **Accelerator = GPU (T4 ×1)** をオン。
3. Run All。冒頭「パス設定」セルで存在チェック(`OK`/`⚠ MISSING`)を確認。
4. 出力(`/kaggle/working/`): `cv_result.json`(CV値) / `oof.npz`(773 OOF) / `warp_folds_bundle.pt`(5fold重み)。
5. 所要 T4 で 5-fold × 100ep ≈ **1.5〜2.5h**(9h 制限内)。素早い配線確認は先頭セルの `CFG` の `epochs` を小さく。

## 期待値・集計健全性

- flat persistence pooled = **15.9099**(=exp001。ノートが `assert` で検算。ズレたらデータ/分割の不一致)。
- **raw OOF ≈ 11.31**(exp207 raw=11.3089)、ema OOF ≈ 11.46(exp207 ema=11.4567)。
- ★**CUDA は MPS と RNG stream/BN backend が違うため bit 一致はしない**(exp186 の numba↔GPU +0.09 と同種)。
  CV は **~±0.1 の範囲で 11.3 帯**に入る見込み。分割・特徴・アーキ・epoch は完全一致なので方法論は同一。

## ローカル検証済(この実装が正しいこと)

- **特徴 bit 一致**: `warp_cv_lib.build_one` の出力が exp204 `gr_features_cache.pkl` と **maxΔ=0.0**
  (features/tw_tokens/target/last_tvt/n_eval すべて)。
- **学習ロジック一致**: ローカル [[exp214]] の `train_ablation` all_cumsum(=同一設定)が exp207 を
  **pooled 11.3089・全fold bit一致**で再現済(=本 lib と同一の train_fold/EMA/seed)。
- **end-to-end smoke**: `run_cv`(build→5fold→pooled CV→save)を MPS・小subset・2ep で通し、
  `cv_result.json`/`oof.npz`/`warp_folds_bundle.pt` 生成を確認。CUDA でも同コードが動く(device 非依存)。

## 使い回し

- `use_typewell`/`epochs` 等は先頭 `CFG` で変更可。ablation(geom/gr 等)をやりたい場合は
  `build_features` の特徴列を subset すれば [[exp214]] と同じ分解を GPU で回せる。
- 保存した `warp_folds_bundle.pt` は deploy(test 推論)に流用可能(exp207 deploy と同構造の state_dict + norm)。

## 結論

- exp207 の WARP 学習+773 CV を **CUDA 化して Kaggle T4 で回せる自己完結ノート**を実装。ローカル MPS の
  長時間占有を回避。特徴 bit 一致・学習ロジック一致・end-to-end 動作を検証済。CV は RNG stream 差で
  exp207 と bit 一致しないが ~11.3 帯(方法論は完全同一)。
