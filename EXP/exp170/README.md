# exp170 — exp075 の特徴プールに「exp117版UK」+「exp160 128-seed PF とその関連特徴」を足して RMSE/importance を算出

## 施策(ユーザー依頼)

> exp117版UK や exp160 の 128seed PF やその関連特徴も入れた上で RMSE, importance を算出して下さい。実装は exp170 に。

exp075 の combined pool(exp072 top50 parquet + exp070 e70)へ、これまで **単一HGB の特徴に無かった**
2系統を per-point 特徴として追加し、honest tw-fold OOF 単一HGB で **pooled RMSE** と **permutation importance** を測る。
背景: [[exp143]] で U2Net>HGB の正体が特徴 `likpf`(128-seed lik-PF)で、HGB に足すと −0.88ft と判明。だが exp143 の likpf は
**公開 U2Net NB 産(exp137 cache)**。本 exp は **我々の exp160/exp166 pf_engine(128-seed lik-PF)を直接使い**、
さらに **exp117 の offset-UK(group-aware augment)** も特徴化して、RMSE/importance で寄与を測る。

### ★指定部品(勝手に替えない — [[feedback-instructions-are-absolute-flag-before-deviating]])

- **UK = exp117 `group_uk.predict_well_grp` の `augment_k4_a1`**(mode=augment, k=4, n_aug=1)。
  leave-one-well-out honest(`ref.drop(index=w)`)、pooled=**10.6217**(exp169 の UK arm と同一)。
  ※ exp034 の `uk_delta`(=素 offset-UK K=4=10.6414)ではなく、**exp117 augment 版**を使う(exp169 で確立した「ユーザ指定の exp117 UK」)。
- **PF = exp160/exp166 `pf_engine`(128-seed lik-PF)**。N_SEEDS=128 / N_PART=500 / init_spread=2.0 / SCALE=5 /
  `SeedSequence(12345)`(exp160 の連番seed相関バグ回避)。exp169 build_gram6 と **bit 一致**の engine・seed。

## 追加する per-point 特徴(delta = pred − last_known_tvt; leak-free)

| 特徴 | 定義 | 出自 |
|---|---|---|
| `uk117_d` | exp117 augment_k4_a1 UK − last | exp117 group_uk |
| `pf_base_d` | `combine(pb,lb,scale=5)` − last(= exp160 base PF) | pf_engine base |
| `pf_lik_s3_d` | `combine(pb,lb,3)` − last(尖った seed 加重) | 多スケール likpf |
| `pf_lik_s8_d` | `combine(pb,lb,8)` − last | 多スケール likpf |
| `pf_lik_s12_d` | `combine(pb,lb,12)` − last(なだらか) | 多スケール likpf(exp143 最強 corr0.748) |
| `pf_combined_d` | `combine(pc,lc,5)` − last(exp132 ramp: 自build×型井) | pf_engine combined |
| `pf_selector_d` | exp023 selector(scale-route+beam-mix+hold) − last | pf_engine + exp023 |
| `pf_seedstd` | 128 seed 予測の点別 std(seed 不一致=confidence, [[exp125]]/[[exp164]]) | pf_engine |

- base/lik_s5 は同一(scale=5)なので `pf_base_d` に集約(lik は s3/s8/s12 を別列)。
- 全て eval 点(TVT_input=NaN)で計算 → exp034 点順(=exp071/exp075 の canonical 点集合, 3,783,989 点/773井)へ厳密整列。
  整列は **method 非依存の target=true−last** で per-well 照合(exp169 と同一 alignment guard)。

## ハーネス(exp075/exp143 と完全同一)

- 点集合 = `exp034_components.npz`(well/target/uk_delta/sel_delta)。
- base pool = `exp071_run.load_aligned`(exp059 parquet を npz 点順へ)+ `exp070_feats.npz`(e70 29本)= exp075 と同じ 77 プール。
- 学習 = `exp071_run.train_hgb_oof`(typewell 5-fold, warm_start 10%well-holdout 早停止)→ `apply_pp`(α1/τ85/w_pf.09)。
- importance = exp075 と同じ permutation importance(fit 800k / eval 150k, HGB max_iter=400)。
- 評価セット(RMSE 比較, いずれも honest tw-fold OOF 単一HGB apply_pp pooled):
  - `base_top30`(=exp143 base, 期待 10.4142)/ `base_top50`(=exp075 best, 期待 10.4059)
  - `+uk` / `+pf` / `+uk+pf`
  - 追加込みプールの **importance 上位 top-K**(30/40/50)刈り込み
- 参考: [[exp143]] 流の **between/within 分解**(likpf は between で効く)、exp041 との凸ブレンド(× d41)。

## ★提出NB(`submission_aug50_nb.ipynb`)— aug_top50 単一HGB standalone(LB 実測用)

honest tw-fold CV **8.4275** の aug_top50 単一HGB を **ノート内で 学習→推論→submission.csv**(ブレンドなし standalone)。
生成元 = `build_aug50_submission_nb.py`。exp075 の build_well+e70+HGB パイプラインに、exp170 で効いた 3 特徴
(uk117_d / pf_combined_d / pf_seedstd)を足しただけ。

- **構成(全て検証済み部品を verbatim/exec 再利用・自己完結)**:
  - build_well = 公開NB dual-pipeline cell10(`@njit(cache=True)`→`cache=False` 変換; parquet 特徴)
  - e70 = exp075 `e70_infer`(近傍 train 雲から e70 特徴)
  - PF エンジン = exp166 `CELL_ENGINE`(exp160 numba_grid, `run_store`/`combine`/`prep_well`/`build_setup`; exp169 と bit 一致)
  - UK = exp169 の exp117 `augment_k4_a1`(`build_reference`/group照合/`predict_uk_aug`/`uk_eval`; VGM=exp029 partA・train groups を**埋込**)
  - TEST 特徴 = build_dataset(parquet)+ e70(batch)+ **per-well{uk117_d, pf_combined_d, pf_seedstd}**(id=`{well}_{行index}` で merge)
  - 単一HGB(aug_top50, CV と同一 warm_start 10%well-holdout 早停止→best_iter 全再fit)→ apply_pp(α1/τ85/w_pf.09)→ submission.csv
- **アタッチ**: ①コンペデータ ②`exp170_train_aug50.parquet`(train 特徴 fast-path = CV 厳密一致; 490MB)。koolbox/LGB/CB/torch/ネット **不要**、CPU。
- **ローカル端到端 smoke(3井sample, `_smoke_aug50.py`/`smoke_aug50.log`)= PASS**: 全8コードセル実行(199s)、
  HGB best_iter=300・holdout apply_pp 8.024(CV 8.4275 の妥当範囲)、**新特徴 id merge 14151/14151 一致・uk_fail 0**、
  submission.csv 14151行=sample一致・id集合一致・NaN無し・tvt∈[11592.6, 12241.9](妥当な絶対TVT)。→ `smoke_submission_aug50.csv`。
- **静的監査 PASS**: 禁止依存なし(koolbox/LGB/CB/torch/ネット)、UK は VGM/groups 埋込で自己完結、build_dataset は `is_train=False`(test真値不使用)、
  UK は `ref.drop(index=w)`(leak-free)、局所絶対パスなし、njit コードは全て `cache=False`。
- ⚠ **コスト**: 隠し井あたり build_well(ANCC-PF+motion-PF+beam)+ exp160 PF 2 arm(base 128seed=seedstd / combined 128seed)+ UK。
  exp075(build_well+exp041)と同程度〜やや重(≤9h 想定)。逼迫時は `N_SEEDS=64`(CV 定数は 128)。
- **★LB 実測(2026-07-02)= public LB 8.853**(honest CV 8.4275, **LB−CV=+0.43**)。
  - **standalone 単一HGB として過去最良**: exp075 top40 standalone(LB9.971)から **−1.12**=UK+PF 追加効果が LB に転移。
  - **全 PF系提出を上回る単一モデル**: exp160 base 8.929 / exp168 gate 8.901-8.902 / exp169 Blend B 8.892 を −0.04〜−0.08。
  - ただし **blend 本命(exp075 blend 8.640 / exp094 blend+proj 8.545)には及ばず**(standalone の限界)。
  - **LB−CV=+0.43** = uk117 の spatial-CV 楽観が部分顕在化。だが exp117単体(+0.90)/exp169 Blend A(UK重0.67, +0.84)より**小**
    = UK が50特徴中1本で希釈+GBDT が緩和。**exp075 standalone は LB<CV(−0.47)** だったが UK 追加で GBDT系の favorable 転移が **+0.43 の正ギャップへ反転**=UK の CV楽観コストは実在も致命的でない。
  - **importance の結論(uk117 rank1 / combined-PF rank2 が効く)は LB でも裏付き**(単一HGB で PF-blend 群を超えた)。
  - 次手 = **aug_top50 × exp041 ブレンド(honest 8.062)** を提出し blend 本命 8.545 を更新できるか実測(UK 楽観は blend にも乗る点は留意)。
- **train↔test 算法差**(リークでない): train uk117 は既知 typewell_group、test は typewell を train group へ照合(RMSE<2.0)or grp=-1 fallback(=exp029)。exp117/exp169 の deployable 設計。

## ファイル

- `exp170_build_feats.py` — UK117 + PF160 per-point 特徴を計算し exp034 順で `exp170_feats.npz` に保存(per-well npz cache で resumable / parity smoke)。
- `build_aug50_submission_nb.py` → `submission_aug50_nb.ipynb` — 提出NB生成器 / 提出NB(aug_top50 単一HGB standalone)。
- `exp170_train_aug50.parquet` — 提出NB fast-path 用 TRAIN 特徴(well/id/target/last_known_tvt + aug_top50)= CV 厳密一致。
- `_smoke_aug50.py` / `smoke_aug50.log` / `smoke_submission_aug50.csv` — 提出NB のローカル端到端 smoke。
- `exp170_run.py` — 特徴結合 → importance → honest OOF RMSE(各セット)→ between/within → blend → 図。
- `exp170_feats.npz` — 追加特徴(well/target + 上表8列)。
- `combined_importance_exp170.csv` / `exp170_results.csv` / `feature_sets_exp170.json` / `fig_exp170_*.png`。

## 実行

```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp170/exp170_build_feats.py --limit 8    # smoke: parity(base10.72/comb10.52/sel10.17/uk10.62)+align
$PY EXP/exp170/exp170_build_feats.py              # full 773(background ~1h)
$PY EXP/exp170/exp170_run.py                      # importance + honest RMSE(background)
```

## 結果(2026-07-01 full 773 honest tw-fold OOF 単一HGB)

### 検証(bit-parity / alignment / leak)

- **engine bit一致**: exp170 の per-well SSE を exp169 `per_well6.csv`(Gram対角)と突き合わせ **max rel diff 3.1e-9**
  = exp160 PF engine + exp117 UK を **bit 一致**で使用。full 773 pooled も **pers 15.9099 / base 10.7248 / combined 10.5195 /
  selector 10.1683 / uk 10.6217** と exp169 期待値に4桁一致。
- **alignment**: exp034 target と max|Δ|=9.4e-04(float32 相当)。全 8 新特徴 NaN=0(773井全て生成)。
- **leak-free**: `group_uk.predict_well_grp` は `anchor=TVT_input[last known]`(PS前既知)+ **他井**の kriged 地層面
  (`ref.drop(index=w)`)+ 幾何 Z のみ使用。予測に評価ゾーン真値は不使用(真値はスコアリングのみ)= within/cross-well とも leak なし。
  HGB は tw-fold OOF・新特徴は LOO/per-well 物理 → honest。
- **敵対監査(独立エージェント, 4観点)= CLAIM SOUND**: ①直接target leak なし(uk117=TVT_input[PS前]+他井面+幾何Z / PF=型井grid+自坑井MD/Z/GR のみ)②CV-fold leak なし(uk117 は LOO・HGB は tw-fold で test井を学習に含めない=正当な stacking)③spatial-CV楽観の転移注意は実在かつ正しく明記(下記⚠)④target近似 leak なし(全特徴 max|corr_t|=0.771<0.95, 物理由来で妥当)。

### permutation importance(統合85特徴中, 新特徴が **上位4を独占**)

| rank | 特徴 | imp | \|corr_t\| | 種別 |
|---|---|---|---|---|
| **1** | **uk117_d** | **0.4146** | 0.747 | exp117 UK(group-aware augment) |
| **2** | **pf_combined_d** | **0.1228** | 0.771 | exp160 combined-ref PF(exp132 ramp) |
| 3 | pf_lik_s3_d | 0.0294 | 0.756 | 128-seed likpf(尖) |
| 4 | pf_selector_d | 0.0294 | 0.768 | exp023 selector-PF |
| 5 | tvt_dense50_d | 0.0046 | 0.553 | (旧最強 parquet) |
| 6 | pf_ancc_delta | 0.0046 | 0.562 | (旧2位) |
| 10 | pf_seedstd | 0.0033 | 0.052 | seed 不一致(confidence) |
| 14/16/17 | pf_lik_s8/base/s12 | ~0.001 | 0.76 | likpf(共線で分散) |

★ **uk117_d の imp=0.4146 は旧最強 tvt_dense50_d(0.0046)の ~90倍**。pf_combined_d が2位。likpf 多スケール(s3/s5/s8/s12)は
互いに共線のため permutation で寄与が分散(個別rankは低いが group で効く, 下表 +pf 参照)。

### honest tw-fold OOF pooled RMSE(単一HGB, apply_pp)

| 特徴セット | n | 新 | raw | **pp** | between | within | Δ vs base_top30 | best blend(×exp041) |
|---|---|---|---|---|---|---|---|---|
| base_top30(exp075/exp143) | 30 | 0 | 10.471 | **10.4142** | 8.082 | 6.567 | — | 8.2617 @w0.85 |
| base_top50(exp075 best) | 50 | 0 | 10.469 | 10.4059 | 8.060 | 6.582 | −0.008 | 8.2582 @w0.85 |
| **top30 + uk** | 31 | 1 | 9.688 | **9.6431** | 7.443 | 6.131 | **−0.771** | 8.2559 @w0.80 |
| **top30 + pf** | 37 | 7 | 9.211 | **9.1783** | 6.878 | 6.077 | **−1.236** | 8.1740 @w0.70 |
| **top30 + uk + pf** | 38 | 8 | 8.587 | **8.5752** | 6.440 | 5.662 | **−1.839** | 8.1375 @w0.60 |
| top50 + uk + pf | 58 | 8 | 8.627 | 8.6143 | 6.450 | 5.710 | −1.799 | 8.1554 @w0.60 |
| aug_top30(imp刈込) | 30 | 3 | 8.515 | 8.5171 | 6.382 | 5.640 | −1.897 | 8.0924 @w0.55 |
| aug_top40 | 40 | 3 | 8.465 | 8.4672 | 6.333 | 5.621 | −1.947 | 8.0746 @w0.55 |
| **aug_top50 ★最良** | 50 | 3 | 8.422 | **8.4275** | 6.285 | 5.614 | **−1.987** | **8.0619 @w0.55** |

- **単一HGB honest CV が 10.41 → 8.43(−1.99ft)**。参考: U2Net(9.30, exp137)/ exp143 HGB+likpf(9.54)を **大きく上回る**。
- **uk と pf は直交して積む**: +uk 単体 −0.77 / +pf 単体 −1.24 / +両方 −1.84(≈和)。UK=cross-well 地層面, PF=seed平均レベル。
- **between が主戦場**: base 8.082 → aug_top50 6.285(−1.80)= [[exp143]] と同じく井別DCレベル offset を回収(uk117 の面 + likpf の seed 平均)。
  within も 6.567 → 5.614(−0.95)。aug_top50 の between 6.285 は **U2Net の 6.97 より低い**。
- **aug 刈込で新特徴は 3本に集約**(uk117_d / pf_combined_d / pf_seedstd)。likpf 多スケールや base/selector は pf_combined と |corr|>0.95 で畳まれる
  = **UK 1本 + combined-PF 1本 + seedstd 1本**が実効の追加分。それだけで 8.43。
- **ブレンド**: aug_top50 × exp041 = **8.062 @ w0.55**(exp075 の 8.258 / exp152 の 8.019 と同帯)。ただし最適 w が 0.85→**0.55** に
  下がった = sub_1 が exp041 と同じ UK/PF 情報を持ち **相関up → 直交利得が縮小**(sub_1 単体 8.43 → blend 8.06 は −0.37 のみ)。

図: `fig_exp170_rmse.png` / `fig_exp170_importance.png`(上位4=新特徴) / `fig_exp170_decomp.png`(between/within)。

## 結論

- 🟢 **「何が効くか」= 明快**: **exp117 UK(uk117_d)が単一HGB特徴として断トツ1位**(imp 0.4146, 旧最強の90倍)、次いで **exp160 combined-PF**。
  128-seed likpf は多スケールで共線のため個別 importance は低いが、group として +1.24ft(top30+pf)を出す。**seed-std(confidence)も弱いが正の寄与**。
- 🟢 **honest CV は −1.99ft(10.41→8.43)** = leak-free で正当な数値。exp143(HGB+likpf 9.54)を更新し U2Net(9.30)も上回る。
  正体は **exp143 で欠けていた「cross-well 地層面(UK)」+「combined/selector PF」を単一HGB に与えた**こと。
- ⚠ **LB 転移は要実測(過信禁物)**: 支配特徴 uk117 は exp117 UK 由来で **単体 LB−CV=+0.90 の spatial-CV 楽観**([[exp117]] CV10.62→LB11.52)を持つ。
  uk117 が rank1 で HGB がこれに強く依存する以上、honest CV 8.43 は **UK の spatial 楽観と thin-tail([[exp124]]/[[exp132]]/[[exp133]])を継承**しうる。
  [[exp119]](surface特徴の CV リーク +0.05)の強化版。**importance の結論は堅牢、RMSE の LB 転移は別問題**。次手 = aug_top50 sub_1 の提出 NB 化 → LB 実測、または exp169 blend への arm 投入。
- ⚠ ブレンド利得は縮小(w 0.85→0.55, blend −0.37 のみ)= sub_1 と exp041 が UK/PF を共有し直交性低下。**単一 HGB を強くした分だけ blend の上積みは減る**([[exp093]] 直交性天井)。
