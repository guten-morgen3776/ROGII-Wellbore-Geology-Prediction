# exp162 — LB-7295 公開NB の honest 773-CV 再構成（中断ポイント記録）

依頼: `pub_nb/rogii-lb7295-public-rebuild.ipynb`（LB 7.295）の **全体としての honest CV** を算出。
現状 LB-overfit の疑い。部品CVしか測られていなかった全体を leak-free に 773 井で組み直す。

## 提出物の構造（実際の submission.csv）
```
final = gold_overlay( contact_override( 0.55*sp45 + 0.45*fleongg ) )
  sp45    = projection( 0.3*(LGB/CB ridge-stack + PP)  +  0.7*(PF-lik-ensemble + beam + selector) )
  fleongg = (同特徴 + 128-seed likpf) -> 5-booster ridge-stack + PP
```
- `contact_override`(cell36) と cell17 の physical 上書き = **重複(overlap)井リーク**。private では no-op → honest では除外。
- `gold_overlay`(cell38, conservative) = leak-free だが小・非転移 → 別途注記、headline からは除外。

## 確定した数値（honest 773-CV, pooled RMSE on TVT）
| 項目 | CV |
|---|---|
| flat persistence（exp001照合） | **15.9099** ✓ 完全一致＝集計が公式773CVと同一 |
| 5 boosters 単体（ΔTVT RMSE） | 10.47–10.77 |
| sp45 sub_1（ridge-stack + PP, sg平滑後） | 10.3648 |
| sp45 sub_2（PF lik-ens + beam + selector, leak-free） | 10.4452 |
| 0.3*sub1 + 0.7*sub2 ブレンド | 9.547 |
| **sp45 FULL（+ projection cell20）** | **9.3587** ★今回の中断点 |

→ sub1(GBDT)とsub2(PF/beam)は直交性が高く、ブレンドで 10.4→9.55 と大幅改善。projection で 9.36。

## 残り（再開時のTODO）
4. **fleongg OOF**: 特徴=train.csv 195列 + likpf(s5/s8/s12 既に整列済) → 5-booster(3LGB+2CB) ridge-stack 5-fold + PP(cell32, w_sub1=0.6, likpf_scale5 40%混合)。
   - CLAUDE.md 方針では重いGBDTはKaggle。ローカルは faithful-class（exp143 が同設計を honest **9.54** と実測）。
   - スクリプト: `step5_fleongg.py`（`PROBE=1` で1fold計時, `MODELS=lgb` で軽量化可）。
5. **最終ブレンド**: `step6_final_blend.py` で 0.55*sp45_full + 0.45*fleongg → honest CV。override除外, gold別途。
6. README + all_exps.md 追記、図、cv_lb_scores.md。

## 環境・再開手順
- Python: `~/.pyenv/versions/3.13.0/bin/python`（pandas/sklearn/lightgbm/catboost/joblib + `pip install koolbox` 済）。
  numba は 3.13 で llvmlite ビルド不可 → likpf は exp137 cache から抽出済なので不要。
- 重い中間生成物は scratchpad（session-scoped）。**再開で消えていたら再生成**:
  - `data/train.csv`, `models/*.pkl` ← `unzip pub_nb/wellbore-geology-prediction-artifacts.zip`（local）
  - `booster_oof.npz` ← pkl から `.oof_preds`（~30s）
  - `train_keycols.npz` ← step1（chunked read, low_memory=True 必須・Falseは7GBでハング）
  - `likpf_aligned.npz` ← `step3a_align_likpf.py`（exp137 cache, 7s）
  - `geom_cache.npz` ← `step3b_geom_cache.py`（8s）
- **再生成不要な確定結果（repo保存済 `EXP/exp162/results/`）**:
  - `sp45_sub2_oof.npz`（★PF 1時間ジョブの結果, 再計算回避）, `sp45_full_oof.npz`（sp45ブランチ最終）, `sp45_sub2_variants.csv`
- スクリプト順: step1 → step2(sub2, ~1h) → step3a/3b → step4 → step5(fleongg) → step6。

## 注意
- EXP/exp161 は**別セッションの実験**（offset-UK）。混同しないこと。本作業は exp162。
