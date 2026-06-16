# exp071 — exp059 の sub_1(195特徴 GBDT スタック)を **単一 HistGradientBoostingRegressor** に置換して honest CV

## 施策(ユーザー依頼)

> exp059 の GBDT スタッキング(**比率0.1で混ぜてるやつ** = `0.90·exp041 + 0.10·sub_1`)について、
> **特徴量は同一**の状態で **HistGradientBoostingRegressor** に入れて予測させ honest CV を計測するスクリプトに移植して。

= exp059 の sub_1 を構成する **モデルだけ** を差し替える検証。

| | sub_1 のモデル部 | 特徴 | fold | 後処理 | 評価 |
|---|---|---|---|---|---|
| exp059 | **LGB×3 + CB×2 → Ridge(positive, α1.66) メタ** | 195 (parquet) | typewell 5-fold | apply_pp(α1/τ85/w_pf.09) | pooled 773 + blend |
| **exp071** | **単一 HistGradientBoostingRegressor** | **同一 195** | **同一** | **同一** | **同一** |

特徴量・点集合・fold・後処理・評価指標・ブレンド土俵をすべて exp059 と一致させ、**モデルクラスのみ**を
LGB×3+CB×2+Ridge → 単一 HGB に変えたときの honest CV を読む。

## 実装(`exp071_run.py`、773井 leak-free / 3,783,989 評価点)

- **特徴** = `EXP/exp059/sub1_features.parquet` の **195列**(`well`/`id`/`target` 以外を**全部**、exp059 の `feats` と同一)。
  parquet は exp034 の npz(sel/uk/target)と **完全同一点順・target max|Δ|=0.0000** で揃う(検証済)→ per-point ブレンドが厳密に妥当。
- **exp041_out**(per-point OOF) = `combiner.eval_combiner(tw, λ=0.5)` の per-well gated (a,b) → `d41 = a_w·sel + b_w·uk`。
  pooled = **8.349**(combiner 現行 gated tw-OOF と厳密一致)。flat = **15.9099**(exp001 公式と一致 → ハーネス集計の正しさ確認)。
- **sub1_out(HGB)**(per-point OOF) = 195特徴で **単一 HGB** を **typewell-group 5-fold** OOF 学習 → `apply_pp(α1/τ85/w_pf.09)`。
  - HGB 設定: `learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=40, l2_regularization=10.0, max_bins=255`。
  - **早期停止 = exp059 と同一の leak-free 流儀**: 各 fold で train から **10% well-holdout** を切り、
    `warm_start` で 50本ずつ追加 → well-holdout RMSE が `patience=3` 改善しなくなった `best_iter` を採用、
    test fold は `staged_predict` の `best_iter` 本で予測(sklearn HGB は外部 eval セットを取れないため warm_start で代替)。
  - test fold の井は train に一切出ない(honest tw-fold)。SavGol は test時のみの平滑なので headline 無し・別途併記。
- **評価** = pooled 773 RMSE。「比率0.1で混ぜてるやつ」= `blend(w)=w·exp041+(1−w)·sub_1` を w スイープ、
  さらに w(exp041)∈{argmin, 0.80, 0.85, **0.90**} で typewell-group bootstrap(`P(blend<exp041)` と Δpooled CI95)。

## 結果(773井フル honest tw-fold, `run_hgb.log` / `exp071_blend_hgb.png`)

起動時 sanity(ハーネス健全性, 全て一致): flat = **15.9099**(exp001 公式)/ exp041 OOF 復元 = **8.3492**(exp059 ベースライン)/ parquet↔npz **完全同一点順・target max|Δ|=0.0000**。

| sub_1 モデル | sub_1 単体 (honest) | best blend | @ w(exp041) | Δ vs exp041 | P(gain) w=.80/.85/.90 | 事前ゲート |
|---|---|---|---|---|---|---|
| exp059: **LGB×3+CB×2+Ridge** | **10.633** | **8.305** | 0.90 | **−0.044** | – / 0.78 / **0.91** | 辛うじて PASS |
| **exp071: 単一 HGB** | **11.0415** | **8.3280** | **0.90** | **−0.021** | 0.31 / 0.51 / **0.74** | **FAIL**(P(gain)<0.80) |

- **HGB sub_1 単体 = 11.0415**(raw booster 11.1455 / +SavGol 11.0382 ≈ 差無し)。LGB×3+CB×2+Ridge アンサンブルより **+0.41 悪化**。
- **best blend = 8.3280 @ w(exp041)=0.90**(= sub_1 を 10% 混ぜる)= exp059 と**同じ最適混合比**。Δ vs exp041 = **−0.021**(exp059 −0.044 の **約半分**)。
- w=0.90 bootstrap: **P(blend<exp041)=0.74**, Δpooled CI95 **[−0.086, +0.042]**(負寄りだがゼロを跨ぐ)。事前登録ゲート(tw が >0.02 改善 **AND** P(gain)>0.80)を **P(gain) 側で FAIL**(exp059 は辛うじて PASS)。
- ブレンドスイープは exp059 と同形状(w=0.90 を底に頑健, w=0.85〜0.95 でフラット)。**SavGol 有無は差 <0.001**(exp059 と同じく無視可)。

### honest-CV 健全性の敵対的監査(多エージェント, 4レンズ×敵対検証)

「モデルのみ差し替え/honest」を主張する以上、リーク・楽観・実装バグが無いか独立監査した結果 **real defect = 0件**(34 ok-confirmations):
- **tw-fold OOF は leak-free**(test fold の井は train に一切出ない)。早期停止 well-holdout は **train の他井からのみ**切られ test に漏れない(exp059 と同一流儀)。
- **warm_start はツリーを正しく蓄積**(refit でない)、**staged_predict の best_iter 抽出に off-by-one 無し**。
- **195特徴・点順・apply_pp パラメータ(w_pf.09/τ85/α1)が exp059 と厳密一致**。唯一の差は意図通り「LGB×3+CB×2+Ridge → 単一 HGB(Ridge メタは単一モデルなので不要)」のみ。
- blend 曲線の非線形(端点 11.04→8.35 だが中点は線形でない)は **per-point ブレンドの異質性由来で正常**。

## 結論 = 🔴 単一 HGB は LGB×3+CB×2+Ridge スタックの代替にならない(honest 多様性利得が約半分でゲート FAIL)

- **port は faithful & honest**(監査で確認)。fold/特徴/点集合/後処理/評価/ブレンド土俵は exp059 と完全同一で、**変えたのはモデルクラスだけ**。
- **単一 HGB は構造的に弱い sub_1**: 195特徴に対し単一 HGB(11.04)は LGB×3(seed/葉数違い)+CB×2 を Ridge(positive)で束ねたアンサンブル(10.63)に **honest で +0.41 負ける**。これは「アンサンブル>単一」の素直な帰結で、不公平な比較ではなく **モデル容量(異質性)の差**そのもの。
- **exp041 への多様性アームとしての価値も半減**: best blend Δ が −0.044→**−0.021** へ縮小し、P(gain) が 0.91→**0.74** と事前ゲート(0.80)を割る。
  → exp059 の blend 利得は **sub_1 のアンサンブル多様性(複数モデルクラス)に由来**しており、単一 HGB ではその直交性が出ない。
- **最適混合比 w=0.90(sub_1 を 10%)は不変**=固定2スカラ路線([[rogii-exp034-refined-stack]])の頑健性は再確認。
- **示唆**: もし HGB ベースで exp059 相当の多様性を得たいなら「単一 HGB」では不足で、**異なる seed/depth/特徴サブサンプルの HGB を複数 + メタ結合**が必要(= LGB-stack がやっていた異質化を HGB クラス内で再現する)。素の単一 HGB は exp070 と同様「素の予測器」に留まる。

## 195特徴の内訳(特徴量探索 / `feature_breakdown.py`)

特徴の出典 = 公開NB `rogii-dual-pipeline-self-verifying` の `build_well`([pub_nb/...ipynb](../../pub_nb/rogii-dual-pipeline-self-verifying.ipynb) cell48=オフセット定義 / cell50=特徴生成)。各行=1評価点, target=ΔTVT=TVT−last_known_tvt。
195 = 198列 − {well,id,target}。命名規則で **26 family** に分類(下記)。実データの **HGB permutation importance**(fit=tw-fold≠0 から80万行サブ, importance=fold==0 から15万行 / *ランキング専用, スコアでない*)と **family 内冗長度(平均|corr|)** を計測。

| family | n | 意味(NBソース確認済) | perm_imp合計 | family内冗長 |
|---|---|---|---|---|
| dense(近傍密度モデル) | 9 | DenseANCCImputer(K=20 KDtree IDW): TVT=−Z+近傍ANCC内挿+既知bias。`tvt_dense_d/densew/dense50`=Δ | **0.321** | 0.224 |
| PF(粒子フィルタ) | 6 | `pf_ancc/pf_z`=粒子フィルタ(MOM .993/600粒子/GRソフト尤度)のドリフトトラッカー予測, `_delta`=Δ | **0.162** | 0.184 |
| 地層集約 | 3 | `form_mean_d/std/rng`=6地層フィットの集約Δ | 0.041 | 0.369 |
| 幾何(現在点) | 8 | z,dx,dy,dz,dxy,d*dmd=軌道変位 | 0.014 | 0.448 |
| 傾き(slope) | 5 | slp_all/50/z=Theil-Senロバスト傾き+外挿 | 0.011 | 0.210 |
| beam(ビームサーチ) | 11 | typewell GR を DP整合する7設定+集約 | 0.009 | 0.355 |
| **地層別TVTフィット(6層×8変種)** | **48** | FormationPlaneKNN(K=10 WLS平面)×6地層×{tvtF/tvtFw/tvtF50/bw/bww/bw50/bw_early/bw_mid} | 0.006 | **0.996** |
| td:TVT距離(全体/beam/scan/PF) | 44 | `hgr−interp(候補±offset)`=各候補TVT周辺のGR不整合テレイン | ≈0 | 0.42-0.66 |
| 地層フィットRMSE | 6 | `frm_rmse_*`=各地層の既知ゾーン適合RMSE | 0.003 | 0.978 |
| sc(スキャン相関器) | 10 | 既知ゾーンGRとの多スケールNCC自己照合(窓8/15/25+ensemble+trust) | ≈0 | 0.353 |
| GR(現在点)7 / 移動窓8 / ラグリード8 | 23 | gr, grm/grs{5,21,51,101}, glag/glead{1,5,15,30} | ≈0 | 0.36-0.87 |
| 手法間不一致/calibration/signal/typewell/長さ/spatial/既知TVT/位置/hybrid | 22 | メタ(差分・適合度・範囲・位置基底) | ≈0〜負 | 様々 |

**個別 Top:** `tvt_dense50_d`(imp0.312,|corr_t|0.55) ≫ `pf_ancc_delta`(0.113,0.56) > `pf_z_delta`(0.046,0.38) > `form_mean_d`(0.038,0.25) > `tvt_dense_d`(0.010,0.50) … 以降 dx/slp_50/slp_z/tda80 など微小。

**読み(探索の核心):**
1. **信号は実質4特徴に集中** = `tvt_dense50_d` + `pf_ancc_delta` + `pf_z_delta` + `form_mean_d`。= **近傍構造(空間)** と **PFドリフトトラッカー** = exp066-070「WHICH=幾何」「PF=ドリフトトラッカー」がこの195特徴スタックでも再現。
2. **48の地層別TVTフィットは family内 |corr|=0.996 でほぼ完全重複**かつ個別importance≈0。permutation は冗長特徴を過小評価する性質があり、同一の空間平面信号が `dense*`(冗長0.224)と `form_mean_d`(集約)に "クレジット" を取られているだけ(=信号が無いのではなく48列に分散・重複)。`既知TVT統計`0.994/`地層RMSE`0.978/`signal`0.954/`位置`0.912/`ラグリード`0.869 も高冗長。
3. **GR系(現在点GR+移動窓+ラグリード+td* ≈67列)は importance≈0** → exp066/068/069/070「GRは WHICH を動かさない」をこの実スタックでも確認。td*(GR不整合テレイン44列)も含めほぼ無効。
4. → **195は大幅に過剰**。実効信号は ~10数特徴(dense*/PF*/form_mean_d/slope/幾何)、残り ~170 は GRノイズ(WHICH向け)か近傍空間推定の準重複。単一HGBがアンサンブルとブレンド利得でほぼ並ぶ([結果](#結果)で gain 約半分どまり)のは、**信号が低次元なので単一木でも吸えるから**で、アンサンブルの優位は追加信号でなく分散低減だったと整合。

図: `fig_family_importance.png`(family別importance) / `fig_top_features.png`(個別Top30) / `fig_family_redundancy.png`(family内冗長) / 全特徴表 `feature_table.csv`。
⚠ importance は単一fold holdout fit(RMSE10.44=honest OOF11.04より楽観)由来の**ランキング専用**で、CV値ではない。

## ファイル

- `exp071_run.py` — exp041 OOF 復元 + sub_1(単一 HGB)tw-fold OOF 学習 + apply_pp + ブレンドスイープ + bootstrap
- `feature_breakdown.py` — 195特徴の family 分類 + permutation importance + 冗長度(`feature_table.csv` / `fig_family_*.png`)
- `plot.py` — w スイープ可視化(exp059 LGB×3+CB×2+Ridge sweep を重畳)→ `exp071_blend_hgb.png`
- `sub1_oof_hgb.npz` — sub_1(HGB)OOF キャッシュ(`d_sub1`/`d_sub1_sg`/`r_raw`)
- `blend_sweep_hgb.npz` — w スイープ結果
- `run_hgb.log` — 実行ログ
- 実行: `python3 EXP/exp071/exp071_run.py`(重い場合 `EXP/exp008/.venv/bin/python`)。データ源は exp059 の parquet・exp034 npz。
