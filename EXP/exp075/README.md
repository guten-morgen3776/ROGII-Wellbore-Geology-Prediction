# exp075 — exp072 top50 に exp070 特徴を加えて効果検証 → 刈り込みで最適セット探索

## 施策(ユーザー依頼)

> exp070 に使った特徴の一部を exp072 の top50 に**追加して効果を見る**。**ほぼ同じ特徴が無い限り一旦全部混ぜて学習→importance 算出**まで。それを元に exp072 と同じように要らなそうなものを抜いて **honest CV 比較で最適な特徴量セットを探索**(exp075)。

## 実装(773井フル honest tw-fold OOF)

**前提=点集合の整列**: exp070 の `predict_hgb.build()` は EVAL_STRIDE=10 で間引かれ点集合が parquet と異なる。
→ `build_exp070_feats.py` で exp070特徴29本を **stride=1・全評価点・npz点順**に再計算し、parquet(=exp034 npz点順)と
**厳密整列**(well順一致・target max|Δ|=0.00094=丸め, tw_anom の7%だけ中央値補完)。これで列結合が厳密に妥当。

手順:
1. **混合**: exp072 top50(parquet)+ exp070特徴29 = **79本**。
2. **「ほぼ同じ」事前除去**(|corr|>0.98, top50優先): **2本のみ除去** → `e70_md_from_ps`(≈md_since, corr1.000), `e70_reld_EGFDU_c`(≈e70_reld_EGFDL_c, corr0.999)。**exp070特徴は大半が新規**。
3. **全部混ぜて HGB 学習 → permutation importance**(combined_importance.csv)。
4. exp072 と同じく **冗長畳み込み(|corr|>0.95)+ top-K**(50/40/30/20)候補を作り、各セットを単一HGB honest tw-fold OOF
   (exp071_run 流用・同一プロトコル)で実測 RMSE 比較 → 最適探索。baseline = exp072 top50(parquetのみ)= 10.6687。

## 結果

### exp070 特徴の importance(全体での順位)

| exp070特徴 | imp | \|corr_t\| | 位置 | 種別 |
|---|---|---|---|---|
| **e70_geom_drift_o** | **0.0173** | **0.559** | **全体6位** | 近傍構造ドリフト(opt) |
| e70_reld_EGFDL_c / EGFDU_o | 0.004 | 0.01-0.04 | ~14-15位 | 近傍トップreldepth |
| e70_geom_drift_global | 0.0039 | 0.287 | ~16位 | 全域dip投影 |
| e70_along / nbr_rstd_c / geom_drift_c | 0.001-0.003 | 0.06-0.19 | 中位 | 近傍幾何 |
| **e70 GR系(sgr/dgr*/absdgr*/tw_anom/gr_formnorm 計15本)** | **≈0** | ≈0 | 最下位 | GR |

★**`e70_geom_drift_o`(近傍井の構造ドリフト, optimistic)が突出** = importance 全体6位・|corr_t|0.559 は parquet 最強級
(tvt_dense50_d 0.553 / pf_ancc_delta 0.562)に匹敵。**exp070 の GR系15本は importance≈0** → 「GRは WHICH を動かさない」再現。
**exp070 の価値=近傍幾何(構造ドリフト)であって GR ではない**(exp066-070 と完全整合)。

### honest tw-fold OOF RMSE(刈り込み × 特徴セット)

| 特徴セット | n | うち e70 | sub_1 単体(apply_pp) | Δ vs top50 | best blend(×exp041) |
|---|---|---|---|---|---|
| exp072 top50(parquetのみ, baseline) | 50 | 0 | 10.6687 | — | 8.2974 @ w0.90 |
| combined_all74 | 74 | 24 | 10.5582 | −0.110 | 8.2871 @ w0.85 |
| **combined_top50** ★最良 | 50 | 13 | **10.4059** | **−0.263** | **8.2582** @ w0.85 |
| combined_top40 | 40 | 9 | 10.4373 | −0.231 | 8.2612 @ w0.85 |
| **combined_top30** ★高効率 | 30 | 6 | 10.4142 | −0.255 | 8.2617 @ w0.85 |
| combined_top20 | 20 | 4 | 10.4621 | −0.207 | 8.2601 @ w0.85 |

★**exp070特徴の追加は全予算で top50 を改善**(全 combined セットが baseline 10.6687 を下回る, `fig_exp075_rmse.png`)。
- **最良 = combined_top50 = 10.4059(−0.263 vs parquet-only top50)**、同じ50特徴予算で exp070近傍幾何13本を入れた効果。
- **combined_top30 = 10.4142(−0.255)** はわずか30特徴(e70 6本)で combined_top50 にほぼ並ぶ=高効率。
- **combined_top20(10.4621)** ですら e70 4本(geom_drift_o/reld_EGFDL_c/reld_EGFDU_o/geom_drift_global)で top50 を −0.21 上回る。
- **combined_all74(10.5582)は top50/30 より悪い** = 全e70(importance≈0のGR系含む)を入れるとノイズで戻る → exp072 同様、**刈り込みが必須**。
- **blend も改善**: combined_top50 の best blend **8.2582 @ w=0.85** は exp072 top50(8.2974)・exp059 LGB×3+CB×2+Ridge(8.305)・195-HGB(8.328)を**いずれも上回り、この sub_1×exp041 系統で honest 最良**。最適 w が 0.90→**0.85** にシフト(sub_1 が強くなり 15% 混ぜる方が良い)。

## 結論 = 🟢 exp070 の近傍幾何を top50 に足すと honest RMSE が明確改善(−0.26)

- **追加すべきは exp070 の『近傍構造ドリフト』系**(`e70_geom_drift_o` が筆頭, +`reld_*`/`geom_drift_global`/`geom_drift_c`/`nbr_rstd_c`)。**GR系15本は不要**(importance≈0)。
- = exp066-070「WHICHを運ぶのは近傍井の連続構造(幾何)でGRでない」の**追加実証**: parquet の dense/formation 空間特徴に対し、exp070 の **PSアンカー構造ドリフト(clip±60, damp)は直交的に上乗せ**する(同じ"近傍構造"でも算法が異なり相補的)。
- **推奨セット**(`feature_sets.json`): **combined_top30**(10.4142, 30特徴, ~16min)を常用、絶対最良が要るとき **combined_top50**(10.4059)。両者とも exp072 top50 より高精度。
- ⚠ optimistic 近傍(`_o`)が効くのは同フィールド train 近傍がある前提(exp067/070)。隠し test の新フィールドでは崩落しうる(cons `_c` 版も併用しているのは保険)。LB 転移は別途要確認。

## 提出NB(`submission_top40_nb.ipynb`)— CV↔LB 確認用

combined_top40 の **単一 HGB をノート内で 学習→推論→submission.csv** 出力(exp041 ブレンドなし)。CV(apply_pp)= **10.4373** に対する LB を測る。

### ★LB 実測(2026-06-18)= public LB **9.971**(CV 10.4373, **LB−CV=−0.47 = LB の方が良い**)
- **新フィールド崩落(LB≫CV)は起きず、逆に LB<CV**。= sub_1 が属する **DWT-NB系譜の転移パターン**(公開NB baseline LB−CV −0.60 / cloud-plane −0.39 と同帯; public 52井が易しめ + PF 等 well-internal GR予測子を含む)。支配特徴(tvt_dense50_d/geom_drift_o)の optimistic 近傍が public draw では機能。
- 特徴選択が honest に LB へ転移: 公開NB195→exp072 top50(CV11.04→10.67)→ exp075 top40(exp070 geom_drift_o 追加で10.44)→ **LB 9.971**。
- **ただし standalone は中位**: 我々の stack(exp041 LB8.907 / exp059 8.729 / exp034 9.221)に遠く及ばない=**sub_1単体でなく blend材料としての価値**。未提出の **combined_top50×exp041 ブレンド(honest CV 8.258)** が次手。
- ⚠ public favorable の可能性、private 148井は ~CV 10.4 へ回帰見込み。詳細 [docs/cv_lb_scores.md](../../docs/cv_lb_scores.md)。

- **生成** = `build_submission_nb.py`。検証済み部品を組み合わせ(ローカルでエンドツーエンド実行確認済):
  - **Cell2** = 公開NB `dual-pipeline` cell10 を **verbatim**(`build_well`/`build_dataset` + FormationPlaneKNN/DenseANCCImputer + PF/beam/NCC numba kernels)→ test の **parquet系31特徴**を offset(train)井から計算。
  - **Cell3** = `e70_infer.py` を embed(`build_e70`)→ test の **e70系9特徴**を近傍 train 井から計算。**train を max|Δ|=0 で再現**を検証済。
  - **TRAIN特徴** = fast-path で `exp075_train_top40.parquet`(precomputed = CV と厳密一致)を読込。無ければノート内 build へフォールバック。
  - **学習** = CV と同一の **warm_start 10% well-holdout 早停止 → best_iter で全train再fit**。holdout の apply_pp RMSE を表示(CV 10.44 の sanity)。
  - **推論** = `pred = last_known_tvt + apply_pp(md_since, HGB予測Δ, pf_ancc−last_known; α1/τ85/wpf.09)`(SavGol なし)。
  - **submission** = sample_submission に左結合で完全性保証(id=`{well}_{0始まり行index}`)。
- **依存除去**: koolbox/LightGBM/CatBoost/Trainer は不要(build_well は numba/scipy のみ)→ アタッチは **コンペデータ + `exp075_train_top40.parquet`(394MB)** のみ。Code Comp 制約(ネット無効/≤9h/出力 `submission.csv`)準拠。
- **ローカル検証**(exp008 venv, 3井sample): submission.csv 14151行=sample一致・id集合一致・NaN無し・tvt 11592–12240(妥当な絶対TVT)。
- **多エージェント敵対監査(4レンズ×敵対検証)= 確定欠陥0件**(ok-confirmation 45)。確認済: テスト真値リーク無し / TOP40・apply_pp・HGB_KW が CV と厳密一致 / build_well↔e70_infer の id 一致 / submission 完全性 / koolbox・ネット非依存 / numba cache OK / ≤9h。唯一の指摘は未使用 import(savgol_filter)= 無害 nit。

### CV↔LB を読む上での注意(NBにも明記)
1. **新フィールド転移**: 支配特徴 `tvt_dense50_d`/`e70_geom_drift_o` は optimistic 近傍前提 → 隠し test が新フィールドだと崩落しうる(exp010/067/070)。**LB > CV ギャップの主因候補**。
2. **`_c`(cons)特徴**: test は typewell_group 不明 → group=−1 で同group除外が効かず `_o` 相当(train とは算法差; リークではない)。top40 の `e70_geom_drift_c`/`reld_EGFDL_c`/`nbr_rstd_c` が該当。
3. 後処理は apply_pp のみ(CV と一致)。提出は **TVT 絶対値**(=last_known+Δ)。

## ★提出NB②(`submission_blend_top50_nb.ipynb`)— exp041 ブレンド本命(未提出『次手』)

上の standalone NB(top40 単体, LB 9.971)に対し、こちらは **combined_top50 単一HGB sub_1 を exp041(gated)と 0.85/0.15 で
ブレンド**する本命提出 NB(`build_blend_submission_nb.py` で生成)。honest tw-fold 773CV = **8.2582 @ w(exp041)=0.85**
(= exp041 単体 8.349・exp059 195スタック blend 8.305 を更新する候補。両者とも **絶対TVT** を出すので per-id 線形結合 = CV のΔブレンドと厳密等価)。

- **構成**(全て検証済み部品を verbatim 再利用):
  - **Part A** = sub_1: build_well(公開NB cell10)+ e70_infer + **combined_top50 単一HGB** を ノート内 学習→推論 → `sub1_df`(id, tvt)。学習は CV と同一の warm_start 10%well-holdout 早停止 → best_iter で全train再fit。
  - **Part B** = exp041: `EXP/exp041/predict_gated.py`(selector-PF ⊥ offset-UK の per-well gated 物理ブレンド)を inline(`__main__`除去+`__file__`シム)→ `exp041_df`(id, tvt)。
  - **Part C** = `0.85·exp041 + 0.15·sub_1` → `submission.csv`(exp041 へ LEFT 結合 → sample_submission で完全性保証)。
- **依存除去**: **koolbox / LightGBM / CatBoost 不要**(build_well=numba/scipy・sub_1=sklearn HGB・exp041=自己完結)。Code Comp 制約(ネット無効/≤9h/出力 `submission.csv`)準拠。**CPU で可**。
- **アタッチ**(パス自動検出): ①コンペデータ ②`exp075_train_top50.parquet`(~540MB; sub_1 train特徴 fast-path = CV厳密一致。無ければノート内 build へフォールバック)③`exp041_train_table.csv`(exp041 ゲート表)。
- ⚠ test 物理が Part A(build_well の PF)と Part B(selector-PF+beam+UK)で **2回**計算(exp059 同様, ≤9h 想定)。

### 検証(ローカル端到端 + 多エージェント敵対監査)
- **ローカル端到端 smoke**(exp008 venv, input/ の3井sample, `_smoke_blend.py`/`_smoke_blend.log`): 全17セル実行(koolbox/LGB/CB 無し)→ sub1_df/exp041_df/submission 各 **14151行=sample一致・NaN無し**、**ブレンド算術 max|err|=1.8e-12**、`mean|blend−exp041|=0.687 ≈ 0.15×mean|sub1−exp041|(4.583)`= 重み 0.15 整合、persistence=15.910、tvt∈[11588,12240]。
- **4レンズ敵対監査**(leak/deps/CV-faithful/completeness): **leak なし**(test に TVT 列なし・force_hidden=False は隠しtestで不発火・e70は target不使用)、**禁止依存なし**・Kaggle パス解決OK、**CV 8.2582 構成を忠実再現**(HGB_KW/PP/TOP50/ w0.85)。
- **監査で発見→修正済(robustness)**: ①ブレンドの inner-merge+長さassert は build_well が1井 drop すると **数十分後に落ち完全性フォールバックを潰す** → **exp041 への LEFT 結合 + 欠損sub_1を exp041 で補完**(その id は実質 w=1)に変更。②sub_1/exp041 の finiteness assert を **fill 化**(1点のNaNで9hランを捨てない)。dropped-well 単体テストで確認済。

### CV↔LB を読む上の注意
- 支配特徴 `tvt_dense50_d`/`e70_geom_drift_o` は optimistic 近傍前提 → 隠し test が新フィールドだと崩落(LB>CV)しうる。exp075 単体は LB9.971<CV10.44 だった([[exp093-blend-orthogonality-ceiling]] の通り、sub_1 standalone と blend 価値は別物)。
- LB 転移は exp059(CV8.305→LB8.729)に倣えば小幅改善見込みだが **52井 public ノイズ ±1.6ft 内**の可能性。第2提出(多様性ヘッジ)候補。

## ファイル
- `build_exp070_feats.py` — exp070特徴29本を全点・npz整列で再計算(`exp070_feats.npz`)
- `build_submission_nb.py` → `submission_top40_nb.ipynb` — 提出NB生成器 / 提出NB(学習→推論→submission.csv)
- `e70_infer.py` — exp070特徴の self-contained 推論(NB に embed)
- `exp075_train_top40.parquet`(394MB) — precomputed TRAIN特徴(well/target/last_known_tvt + top40)= NB の fast-path 用
- `build_blend_submission_nb.py` → `submission_blend_top50_nb.ipynb` — **提出NB②**(top50 sub_1 × exp041 0.85/0.15 ブレンド → submission.csv)
- `exp075_train_top50.parquet` — 提出NB② fast-path 用 TRAIN特徴(well/id/target/last_known_tvt + combined_top50)= CV と厳密一致
- `_smoke_blend.py` / `_smoke_blend.log` — 提出NB② のローカル端到端 smoke(3井sample, ブレンド算術・完全性検証)
- `exp075_run.py` — 混合+事前除去+importance+冗長畳み込み+top-K honest OOF 探索(exp071_run 流用)
- `combined_importance.csv` — 統合プール77特徴の importance(e70 印あり)
- `exp075_results.csv` / `feature_sets.json`(combined_top50/40/30/20 リスト) / `fig_exp075_rmse.png`
- `oof_*.npz` — 各セット OOF キャッシュ。実行: `python3 EXP/exp075/build_exp070_feats.py && python3 EXP/exp075/exp075_run.py`
