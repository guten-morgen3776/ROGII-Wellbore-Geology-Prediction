# exp124 — 4本腕 {PF, UK, HGB, exp116} の最適ブレンド探索

## 施策(ユーザー依頼)

> exp119 で採用している **UK・PF・特徴量厳選 HGB・exp116** の4つについて、最適なブレンド方法を
> 包括的に探索する。線型結合 / ridge スタッキング / well 別比率予測 / step 別比率予測(PF で意味)など
> あらゆる戦略を検証し最良を見つける。ML 予測を使う際は **リーク・test 利用可否を厳重に**確認する。

## ★提出結果(2026-06-25): LB 8.831 = exp119(8.399)から +0.43 明確悪化 → **REFUTED / revert to exp119**

honest CV −0.18(8.236→8.06)が **LB +0.43 へ逆噴射**(LB−CV=**+0.77**、我々の stack 系譜 exp041→119 の +0.17〜+0.51 を大きく逸脱、初の LB 後退)。
**敵対検証の CONFIRMED_THIN 警告が的中** = thin-tail 過適合: CV 利得は破綻 PF/UK 井の HGB joint 救済に支配され
(tw 利得 0.181 → top10 井除外で 0.002, helped 399/hurt 374)、[[exp012]]/[[exp024]] の「少数井局在の CV 利得は
52井LB/148井private に乗らない」罠そのもの。**leak は無関係**(target 摂動 0.0 で検証済)=純過適合。

**教訓**: gate は exp041 の default GBDT(depth3/leaf15)の **diffuse**(多数井の穏やかな再加重 [[rogii-exp041-gated-combiner]])版を保つこと。
CV を下げる目的の gate **shallow 化(depth2/leaf7)/ 腕追加(joint-HGB)** は per-well 重みを sharp/brittle にし、thin-tail 過適合で **LB 逆効果**。
→ **本提出は撤回。standing best は exp119(LB 8.399)**。有効な副産物のみ残る = **exp116 は4本目の腕として無価値**(UK 共線 0.796, 直交性天井 [[exp093-blend-orthogonality-ceiling]] の4腕版)。
以下の「8.06」は honest CV 上の値であり LB では非転移だった点に注意。

## 結論(先に要点)

1. **最適ブレンド = 3腕 joint gate{pf, uk, hgb}(HGB を固定0.15でなく per-well 重みで gate)+ shallow 化した
   gate GBDT(depth2/leaf7/min_leaf40)+ λ=0.5 + exp094 projection。** → honest CV ~**8.06(tw-fold)/ ~8.10(well-fold平均)**。
   clean production(gate{pf,uk}+0.15hgb)8.2364 を **−0.13〜−0.18** 改善。**完全 leak-free**(2エージェント独立検証で confirmed)。
2. **exp116 は加えても改善しない(むしろ悪化)。** 5戦略(linear / ridge / gate / per-step / GBDT-stacker)すべてで否定。
   理由 = exp116 は UK と強共線(誤差相関 **0.796**)で、直交情報を持たず推定分散だけ増やす(exp093 直交性天井の再現)。
3. ただし利得は **thin-tail**: tw-fold の利得 0.18 は上位10井(破綻 PF/UK 井の HGB 救済)で消える。
   honest な期待値は **−0.13 前後**。符号は全 fold seed で正(P(gain>0)≈0.97)。**8.0354 を絶対指標にしない**(CLAUDE.md thin-tail 則)。

## 4本の腕(すべて delta-from-last frame, leak-free OOF/LOO, 3,783,989点に整列)

| 腕 | ソース(leak-free) | standalone RMSE |
|---|---|---|
| pf  | `exp034/exp034_components.npz['sel_delta']`(selector-PF) | 10.5862 |
| uk  | `exp119/uk_aug_aligned.npz['uk_aug']`(augment offset-UK, exp119採用) | 10.6218 |
| hgb | `exp075/oof_combined_top50.npz['d_sub1']`(特徴厳選 単一HGB) | 10.4059 |
| **e116** | **本exp生成** `-0.6*(dz - b_drill*md_since)`(構造dipドリフト, 近傍方位投影 LOO) | **12.1518** |
| flat(persistence) | pred=0 | 15.9099(集計健全性 sanity) |

- **e116 の生成**(`build_arms.py`): exp116/neighbor_ab_final.py の drift-only(kap=0)を per-point に展開。
  `pred_delta = -c*(dZ - b_drill·dN)`、`dZ=Z_eval-Z_PS=baseline_cache['dz']`、`dN=MD-MD_PS=md_since`。
  `b_drill`(井1個のスカラ)= K=80 近傍の `b_am1`(近傍の eval最適dip=正当に既知)を IDW 重み付き最小二乗で
  掘削方位 `u_self` に投影、**LOO(自身除外)**。test では 773 train 井が近傍候補=現実的。
  standalone RMSE 12.1518 が exp116 公表 12.15 と一致(整列・符号 確認)。**leak なし**(自身のeval TVT 不使用)。
- 誤差相関(point-level): e116↔uk **0.796**, e116↔hgb 0.698, e116↔pf 0.529, pf↔uk 0.497, pf↔hgb 0.624, uk↔hgb 0.696。

## ハーネス(全 honest 773 / typewell 5-fold = group-rank%5 / exp094 projection)

- `harness.py`: arms 読込, pooled RMSE, **exp094 projection**(leak-free 決定的), OOF線型フィッタ。
- `combine.py`: **一般 N腕 gated combiner**(exp041 アーキ)。per-well 十分統計 → oracle joint 重み(fit target のみ)
  → typewell-fold ごとに GBDT が **leak-free CONSIST 特徴**(各腕 mean/absmean/std + pair disagree/corr + PF seed_std)
  から重みを回帰し per-fold global へ λ 収縮 → OOF。**検証: gate{pf,uk}+0.15hgb+proj = 8.2364 が exp119 clean 8.236 と完全一致**。

## 探索した全戦略(honest OOF, pre/post-proj, with/without e116)

| 戦略 | best(post-proj) | clean 8.236 超え | e116 効果 | 結論 |
|---|---|---|---|---|
| **C: per-well gate(本命)** | **8.0354(tw)/8.10(wf)** | **YES** | **悪化(+0.09)** | ★採用。joint-HGB + shallow gate の2レバー |
| D: per-step(md_since別) | 8.1814 | YES(joint gate と同値) | 悪化(seed依存) | per-step 単体の上積み無し。e116の重みは**PS近傍で最大→遠方で0**(仮説の逆) |
| B: ridge/lasso/enet stack | 8.2780 | no | 微改善だが seed 内 noise | 正則化は無価値(腕が共線で LS==ridge)。交互作用は悪化 |
| E: GBDT per-point stacker | 8.2970 | no | 悪化(全variant) | 非線形は共線腕を過学習。0/5 seed で baseline 未満 |
| A: linear/convex/NNLS+残差化 | 8.3395 | no | ~0(残差化しても0.0225相関) | 大域線型は per-well gate に勝てない。simplex は e116 重み=0 |

### 2つのレバーの分解(`decompose.py`, tw-fold +proj)

| config | RMSE | レバー |
|---|---|---|
| gate{pf,uk}+0.15hgb default λ0.5(**production**) | 8.2364 | — |
| gate{pf,uk}+0.15hgb **shallow** λ0.5 | 8.1752 | shallow gate −0.06 |
| joint gate{pf,uk,hgb} default λ0.5 | 8.1814 | joint-HGB −0.055 |
| **joint gate{pf,uk,hgb} shallow λ0.5(採用)** | **8.0559** | 両方 −0.18 |
| joint gate{pf,uk,hgb} shallow λ0.7 | 8.0354 | (tw楽観端, wf平均はλ0.5と同値) |
| joint gate{pf,uk,hgb,**e116**} shallow λ0.5 | 8.2784 | **e116で+0.22 悪化** |

- **joint-HGB gating**: HGB を固定0.15 でなく per-well で重み付け。破綻 PF/UK 井を HGB で救済できる。
- **shallow gate**: 既定 GBDT(depth3/leaf15)は per-well oracle 重みを過学習。depth2/leaf7/min_leaf40 で正則化すると
  難井での重み配分が安定し改善。nested-CV(hp,λ を inner のみで選択)でも 8.0644 = full-data tuning leak ではない。

### e116 が効かない決定的証拠

- linear: 残差化(e116⊥{pf,uk,hgb})しても target 相関 0.0225 = 実質ノイズ。simplex 重み = **正確に0**。
- per-step: 「ドリフトが md_since で蓄積→遠方で効く」仮説を **per-bin 重みプロファイルが反証**:
  e116 の重みは **PS近傍[0,50)ft で 1.01 と最大 → [1000,inf)で 0.04** へ単調減衰(pf は逆に増加)。
  e116 は PS 近傍の良条件域(uk/hgb と最も共線)を再表現するだけで、難しい遠方域には何も足さない。
- GBDT-stacker: permutation importance +0.0155(e116 を壊すと改善)。

## 独立2エージェント敵対検証(verdict = CONFIRMED_THIN)

- **leak-free**: gate 特徴18個すべて test 計算可(腕由来統計 + PF seed_std)。oracle 重みは fit target のみで feature 不使用。
  決定打 = **target 摂動制御**: held-out fold の target に +1000 しても当該 fold 予測の変化 **= 0.0**(自身の target は予測に不関与)。
  oracle target をシャッフルすると 8.66 へ劣化(リークなら 8.04 のまま)。exp116/well_features の leaky 列(b_full/dip_deg 等)不使用。
- **fold-seed**: tw=8.0354 は楽観端。well-fold 5 seed = 8.0537/8.1453/8.1625/8.1800/8.1954(平均8.147)。**全 seed で clean 未満(符号は安定)**。
- **thin-tail**: 上位2井=利得の37.5%、上位5=69%、上位10除外で利得≈0.002(`finalize.py`: full 0.181→top2除外0.118→top5 0.055→top10 0.002, helped 399/hurt 374)。
  機序 = shallow joint gate が破綻 PF/UK 井(例 86454a6f rmse 29.1→22.9)を HGB で救済。構造的に本物だが少数井支配。
- bootstrap(2000×井): P(gain>0)≈0.97, 95%CI 下限が 0 を僅かに跨ぐ。

## 採用と提出方針

- **採用 = joint gate{pf, uk, hgb} / shallow GBDT(depth2,leaf7,min_leaf40)/ λ0.5 / + projection**(e116 除外)。
  λ は **0.5**(honest robust; λ0.7 は tw 楽観で wf 平均は同値)。
- honest 期待 post-proj ≈ **8.06(tw)/ 8.10(wf)**、利得 **−0.13〜−0.18**(thin-tail 留保つき)。符号は全 seed 正。

### 提出 NB(★作成済・スモークテスト pass)

**`submission_exp124_joint_gate_nb.ipynb`** = exp119 refit NB の combiner を **3腕 joint shallow gate** へ差し替え。
`build_submission_nb.py` が exp119 NB を anchored 書換で生成(全 code cell compile 確認):
- **(A) cell13**: 既存の exp041 ゲート実行中に **raw 腕(d_sel=pf, d_uk=uk, seed_std, last)を `RAW_ARMS` へ採取**(単一計算・追加のみ)。可視井は `PHYS_WELLS` に記録。
- **(B) cell16**: 0.85/0.15 を廃し、**3腕 joint shallow gate** へ。`exp124_train_table.csv`(全773 train, CONSIST-3 特徴 + oracle a*,b*,c*)で 3 本の shallow GBDT を学習 → test per-well CONSIST-3 特徴(hgb は `sub1_df` − last)へ適用 → `last + a·pf + b·uk + c·hgb` → submission。global=full-train LS [0.510,0.558,0.277]、λ0.5、weight clip[-0.5,2.0]。
- **(cell18)**: exp094 projection は不変。
- test 欠損/ゲート失敗井は `exp041_df`(2腕ゲート)へフォールバック=完走保証。

**leak-free**: ゲート特徴は腕由来 CONSIST + PF seed_std のみ(test 計算可)、ゲートは train 学習。`_e124_consist`(test時)== `make_train_table.feats3`(train 表) を **max\|Δ\|=0.0** で一致確認(train/test 特徴定義の同一性=リーク無)。

**スモーク**(`smoke_e124.py`, 全 pass):①特徴定義一致 max\|Δ\|=0.0 ②3 local 井を `force_hidden=True` で実 end-to-end → raw 腕採取・3腕ゲート・projection が完走、submission.csv 14,151行 全有限・tvt mean 11904。

**★アタッチ**(Kaggle): ①コンペデータ ②`exp075_train_top50.parquet` ③`exp119_train_table.csv`(2腕ゲート=raw腕計算用) ④**`exp124_train_table.csv`**(3腕ゲート, 本exp生成)。
**未提出**(honest CV ~8.06, thin-tail 留保)。LB は production exp119=8.399 と比較予定。docs/cv_lb_scores.md は提出後に追記。

### 低リスク代替(任意)
`gate{pf,uk} を shallow 化 + 0.15hgb 据置`(=exp119 NB の GBDT_KW を depth2/leaf7/min_leaf40・LAMBDA0.7 へ 2行 patch)だけでも **8.236→~8.16**(−0.06)。broad で thin-tail が小さく deploy リスクほぼ 0。本命(3腕)の joint-HGB 部分=破綻井救済(thin-tail)を見送る保守版。

## ファイル
- `build_arms.py`→`arms.npz`(4腕+leak-free特徴+fold) / `harness.py` / `combine.py`(一般N腕gate)
- `landscape.py`(相関・oracle・線型) / `validate_gate.py`(production再現) / `decompose.py`(2レバー分解)
- `strat_{linear,ridge,gate,perstep,gbdt}.py`(+`*_best.npy`) / `strat_gate_robust.py` / `verify_*.py`(敵対検証)
- `finalize.py`→`exp124_winner_oof.npz` / `fig_exp124.png`
- **提出**: `make_train_table.py`→`exp124_train_table.csv` / `build_submission_nb.py`→`submission_exp124_joint_gate_nb.ipynb` / `smoke_e124.py`(全 pass)
