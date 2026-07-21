# exp262 — ModelB v4 CV リーク監査（2026-07-21）

対象: **ModelB v4 honest OOF = 7.3204**（773井 / 5-fold GroupKFold on well）
問い: 「私の CV が信用できる値なのかリークチェックしてほしい。yiyu とかなり乖離しているので」

★**本書の数値はすべて実測。走らせなかったものは「走らせていない」と明記する。**
図: `artifacts/leak_audit/leak_audit_summary.png`（6パネル統合） / `selector_leak.png` / `probe.png`

---

## TL;DR

1. 🟢 **CV 7.3204 は信用してよい。** 5経路 + shuffled-target probe のいずれからも実質的なリークは検出されず、
   検出された分を全部足しても **0.12 ft 以下**（A selector ≤0.02 / E WARP ≤0.10 / B・C・D は検出限界以下）。
2. ★**yiyu との「0.9 悪い」は比較の誤り。** yiyu 6.4145 は surface prior 自井 leak 込みの値で、
   leak 価値 **0.843 ft** を戻した honest 等価物は **7.7921**。honest 同士なら **v4 が 0.47 良い**。
3. **予測 public LB = 6.4〜6.65（点推定 6.5）**。3通りの独立外挿が一致し、既に実測済みの exp255 = 6.412 と同帯＝内挿。
   ただし **v4 は未提出＝LB 実測ゼロ**。

---

## 1. 監査した5経路の結論

| # | 疑い | 判定 | v4 CV への楽観寄与 | 決定的な実測 |
|---|---|---|---:|---|
| **A** | selector を yiyu が train 全井で学習 | 🟢 実質ゼロ | **≤ 0.020 ft**（95%CI上端） | 指紋列 blanking Δ = **−0.0002 ft** |
| **B** | imputer 4種を train 全773井で構築 | 🟢 検出されず | ≈ **0 ft** | 自井除外が実効（CV vs NOSELF 0.030ft vs CV vs LEAK 5.90ft） |
| **C** | full249 の249特徴に近傍井情報 | 🟢 モデルレベル honest | ≈ **0 ft** | in-fold test: own 7.887 / other 1.259 = **比 6.27** |
| **D** | target 由来・未来情報の列 | 🟢 検出されず | **0 ft** | 最良の単独特徴 RMSE = **7.4831**（= leak-free アンカー）、RMSE<7.0 は 0件 |
| **E** | WARP/HMM OOF の honest 性 | 🟡 WARP のみ小さな楽観 | **0.05〜0.10 ft** | アンカー warp 除去で 7.4831→7.6555（+0.172） |

### A. selector 全井学習 — 効果は「汎化する prior」であって memorization ではない
- 学習規模は manifest 類に**一切記載が無く**、LGB の root `internal_count`/bagging から逆算した:
  sg selector **≈719井** / member selector **≈706井**（773井フルではない）。`et.joblib` は**推定不能**。
  いずれにせよ我々の valid fold（155井）と大きく重なるので、経路は原理的に存在する。
- 伝播: `tab_score`/`member_tab_score` → `vp_score` → KEEP 24 → `segmented_posterior_path` の重み →
  `sg_prop_d` / `memb_path_mtw*_d` → v4 の 368特徴。**selector 依存列は 88列・gain 31.1%**（うち memb_ が 26.4%）。
- 120井 ablation（アンカー exp249 部分集合 6.9219, 井単位 bootstrap n=10000）:

| 条件 | mtw4 RMSE | Δ vs 通常 [95%CI] | P |
|---|---:|---|---:|
| 通常 | 7.1436 | — | — |
| member selector OFF | 7.8440 | **−0.700** [−1.189, −0.218] | 0.998 |
| sg selector OFF | 6.9286 | **+0.215**（sg は正味ゼロ〜有害） | 0.13 |
| **指紋列 blanking** | **7.1439** | **−0.0002** [−0.020, +0.018] | 0.48 |

  → 井を一意に特定できる絶対深度列9本（gain 5.4%）を潰しても効果は **0.0003（0.03%）**しか動かない。
  member selector の skill は `mean_level_delta`（gain **70.0%**）＝「base レベルに近い候補が良い」という井をまたぐ prior、
  sg selector は `agg_family__anchor_mean`（gain **77.3%**）＝構造規則。**答えの読み出しは起きていない。**

### B. imputer 全井構築 — 自井除外は全経路に存在し、実効
- 対象 55/249列・gain 19.2%（DenseANCC 8.12% / DipField 6.34% / Surface 2.29% / FormationPlaneKNN 2.04% / cross 0.40%）。
  SurfaceImputer と DipField は **目標変数 TVT そのもの**を近傍井から吸うので最も疑わしかった。
- 全9箇所の呼び出しが `swid = wid if is_train else None` を渡し、`dist = where(wids==self_wid, inf, dist)` でマスク（L506/562/880/1161）。
- 実測（5井×14特徴=70組）: **CV vs NOSELF（772井で再構築）median 0.030 / max 0.534 ft** に対し、
  **CV vs LEAK（自井除外を外す）median 5.90 / max 44.02 ft**。比 0.005。
  → 監査に十分な感度があり（自井除外が壊れていれば必ず見える。例 `srf_nbr_d` 8.40→3.05ft）、その規模のリークは**無い**。
- fold-mate（transductive）成分: 100井で CV vs NOFOLD(618井で再構築) を比較 → 全5特徴で
  Wilcoxon **p 0.16〜0.43**、勝率コインフリップ、`form_mean_d` は逆に CV が悪い（+0.180）。
  ★さらに **本番と regime が一致**する: imputer は常に `DATA/"train"` のみから構築され test 井は雲に入らない。
  本番 = 773井近傍・自井不在 / CV = 772井近傍・自井マスク済。NOFOLD(618井) はむしろ本番より悲観的。

### C. full249 の honest 性 — in-fold test で決定的
出荷 booster `fold{m}.txt` を全fold井に当てた RMSE 行列（125井 = gkf各fold 25井, 620,095行）:

| model \ 井fold | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| model1 | **8.457** | 0.934 | 0.925 | 0.942 | 0.932 |
| model2 | 0.526 | **6.907** | 0.529 | 0.525 | 0.537 |
| model3 | 0.519 | 0.538 | **8.055** | 0.519 | 0.528 |
| model4 | 0.996 | 1.032 | 1.009 | **7.344** | 1.036 |
| model5 | 3.254 | 3.139 | 3.312 | 3.446 | **8.673** |

own 7.887 / other 1.259 = **比 6.27**。各 fold モデルは自分の fold 井を記憶していない＝補集合で学習された。
同時に **我々の GroupKFold 再現が yiyu の分割と一致する**ことを独立に裏付ける。
（残る穴＝249特徴自体の imputer は全 fold 同一に効くので本テストでは見えない → B で別途否定）

### D. target 由来列 — 名前・相関・単独RMSE の3方向で否定
- 名前スキャン 368列: `target/truth/oracle/label/gold/answer/future/ahead/leak` **ヒット0**。
  `tvt` を含む24列はすべて推定器（`tvtF*_d`=近傍面投影 / `tvt_dense*_d` / `last_tvt`＝既知ゾーン最終値）。
- ソース監査: 真値 `hw["TVT"]` の出現は `public_xgb_train19_source.py` の **L642（存在チェック）と L826（target 生成）だけ**。
  派生ファインダは `usecols={MD,X,Y,Z,TVT_input}` で真値列を**読み込みすらしない**。
- 相関（3,783,989行×368列）: 最大 |r| = **0.8849**（`sg_base_d` = exp249 アンカーそのもの）。**|r|>0.95 は 0件**。
- ★単独予測器 RMSE: 最小 **7.4831**（= exp249 honest OOF と一致）、**RMSE<7.0 は 0件**。
  リークがあれば RMSE≈0 の列が出るはずで、出ていない。
  `exp116 TVT=EGFDL−Z+C` の自井 identity も否定（`tvtF_EGFDL_d`: r=+0.253, RMSE=45.995）。
- ⚠️ **設定事故の経路を1件発見**（本番では踏んでいない）: `live_v2_candidate_generator.py:167 _surface_tops_for_hw` は
  hw が FORMATION_COLS を持つと**自井の層トップを除外なしで素通し**する。train 形式 CSV を食わせれば真値をほぼ復元してしまう。
  実測: 本番 sidecar 4本はすべて `artifacts/pseudo_root`（hw列 = `MD,X,Y,Z,GR,TVT_input` のみ、773/773井で確認、
  評価ゾーン NaN マスクも train と 773/773 一致、`EXCLUDE_SELF=1`）を使用。真値列を持つ `pseudo_root_fullcols` は
  `diag_surface_prior.py` からのみ参照（repo 全体 grep で他ゼロ）。
  → **推奨**: `build_sidecars.py` L420 `ensure_pseudo_root` 直後に「hw 列が test 6列であること」を assert するゲートを置く。

### E. アーム honest 性 — WARP のみ小さな楽観
- **HMM = HONEST**。井ごとに自己完結（`TVT_input`・幾何・自井 typewell のみ）、評価ゾーン TVT を読まず井間学習なし。
  実測 11.04443 = exp235 の CPU base 参照 11.0444 と一致＝**sweep 勝者ではなく未調整 base**。選択リークなし。
- **WARP = 楽観あり**。(a) fold が別物（exp140 `recovered_fold`、GroupKFold と **ARI 0.00048** = 独立）→
  v4 の各 val fold の 155井のうち **平均 118〜122井（78%）が WARP の学習に入る**二次的 peer リーク（自己リークではない）。
  (b) checkpoint を自分の val fold で選択 → best vs 終盤20ep平均で **平均 +0.63 ft の楽観**（印字epochのみなので下限）。
- 伝播量（実測）: アンカーを warp_raw→warp_ema に差替 7.4831→**7.5658（+0.083）**、WARP 完全除去 **7.6555（+0.172）**。
  → v4 7.3204 への寄与は **0.05〜0.10 ft** が上限見当。
- exp249 の重み 0.60/0.20/0.20 は CV 最適 0.66/0.15/0.19 ではない丸め値＝重み選択リークは無視可能。

---

## 2. shuffled-target probe（CV 手続きそのものの検査）

250井 = 1,213,719行 / 368特徴 / v4 と同一パイプライン（n_estimators=800, lr=0.05, ES=100, GroupKFold(5)）。
井の target 系列をドナー井の系列で丸ごと置換（固定点なし、shuffle後 corr 0.032/0.028）。

| run | CV RMSE | persistence | gain | bootstrap P | best_iter/fold |
|---|---:|---:|---:|---:|---|
| **対照（通常 target）** | **7.4801** | 16.0882 | **+8.6081** | 1.0000 [7.09, 10.19] | 569/239/309/799/62 |
| 全シャッフル seed A | 16.0064 | 16.1651 | +0.1588 | 0.879 [−0.101, +0.404] | 1/5/20/13/2 |
| 全シャッフル seed B | 15.8012 | 15.7997 | **−0.0015** | 0.496 [−0.221, +0.207] | 2/1/1/1/1 |
| レベルのみシャッフル | 15.5437 | 16.1141 | +0.5704 | 0.989 | 1/19/62/502/3 |
| **陽性対照1: fold破壊** | **0.4489** | 16.1651 | **+15.7163** | 1.000 | 800×5 使い切り |
| **陽性対照2: 井平均target注入** | **6.8687** | 16.0882 | +9.2195 | 1.000 | 796/73/489/64/57 |

- **判定: CV 手続きは clean。** シャッフルすると gain は persistence に張り付き（+0.159 / −0.002、CI が 0 を跨ぐ）、
  early stopping が **1〜20 iteration** で止まる＝定数しか学べていない。対照 gain の **1.8% 以下**。
- **検出力の証明**: fold を井単位でなくランダム行IDで切ると 16.01 → **0.449**。
  実測が 16.01 である以上、**fold 汚染・行重複・アンカー経由の分割不一致は完全に否定**される。
- ★**較正値**: 理想的な level リーク（井平均 target を1列注入）ですら **−0.611 ft しか買えない**（368列の中で希釈）。
  yiyu の leak 価値 0.843 ft と同オーダー。逆に言えば我々の 7.32 と yiyu honest 7.79 の 0.47 差を
  「隠れリーク」で説明するには**井平均 target 級のリーク1本が丸ごと必要**になる。
- 残った +0.159 の正体はリークではなく「評価ゾーン内相対位置」構造（target = TVT − last_tvt なので
  どの井でも先頭が ~0。RMS(target) の相対位置5分位が元 8.91/14.67/16.73/18.52/19.41 に対し
  シャッフル後 8.58/14.33/16.84/18.91/19.66 とほぼ同一）。relpos 特徴からこれを学ぶのは正当。
- ★**原理的限界**: shuffled-target test が否定できるのは**手続きの汚染**だけで、
  **特徴に真の target が焼き込まれている型は検出できない**（特徴は真 target で1回作られて固定されているため、
  target をシャッフルすると有無に関わらず同じ null が出る）。後者は §1 の D/A/B がカバーする。**両者を合わせて初めて「リーク無し」と言える。**

---

## 3. ★yiyu との乖離の説明

| 量 | 値 | 性質 |
|---|---:|---|
| yiyu modelb_v2（公称 CV） | **6.4145** | 🔴 **leaky**（surface prior 自井 leak + base=upf_level） |
| yiyu 等価の honest 再現（我々 v2repro） | **7.7921** | honest |
| **我々 v4** | **7.3204** | honest |
| yiyu LB | 6.012 | honest（後述） |

- leak の正体は既に確定済み（FINDINGS §6.6）: `ROGII_SURFACE_PRIOR_EXCLUDE_SELF=0` による自井 leak
  （層トップ MAE honest **14.25 ft → leak 0.33 ft**）+ base 取り違え。
  両方揃えると 773井フルで **7.4543 vs yiyu 公称 7.4536 = 残差 0.0007 ft** で再現。**leak 価値 = 0.843 ft**。
- ★したがって **「我々が 0.9 悪い」は leaky と honest を直接引いた artifact**。
  honest 同士なら **v4 7.3204 vs yiyu 等価 7.7921 = 我々が 0.47 良い**。**符号が逆転する。**
- ★**非対称に注意**: この leak は **train 側にしか効かない**（本番 test 井は train prior に居ないので自動的に自井除外相当）。
  したがって **yiyu の LB 6.012 自体は honest な数字**であり、彼らは
  「train で 0.33ft だった特徴が test で 14.25ft になる」train/test 分布シフトを抱えたままその値を出している。
- 整合性: yiyu の gap = 6.4145 → 6.012 = **−0.40**。我々の GBDT 族（−0.62〜−0.78）より 0.2〜0.4 **小さい**。
  ★**leak で CV が楽観化した分だけ favorable gap が食われている**という予測どおりの向き。
- **未解消**: yiyu P01 は warp35 アンカー + ゲート込みで modelb_v2 standalone ではない。
  我々の同族実測 exp255 = 6.412 との差 0.40（アンカー差 + ゲート候補差 + 52井ドローノイズ）は**分解できていない**。

**結論: 乖離の主因は yiyu 側の leak。我々側の残存リークは合計 0.12 ft 以下で、乖離を説明しない（そもそも向きが逆）。**

---

## 4. ★LB 予測

gap = LB − CV（負 = LB の方が良い）。`docs/cv_lb_scores.md` の 60+ 提出から族別に抽出:

| 族 | gap |
|---|---|
| 生UKなし LGB（full249 / exp250 / exp254） | −0.784 / −0.664 / −0.620 |
| **生UKあり LGB（exp248 / exp170 / exp174）** | **+0.390 / +0.43 / +0.41** 🔴 |
| aug_top50 GBDT（exp202/218/231/185） | −0.215 / −0.214 / −0.017 / −0.400 |
| UK・幾何 standalone | +0.90 〜 +2.13 🔴 |
| HMM / WARP / PF / U2Net | −2.44 / −1.89 / −1.20〜−1.94 / −0.12〜−0.15 |
| **exp249（v4 のアンカー）** | 7.4831 → 6.558 = **−0.925** |
| blend 群（exp222/226/230/234/236） | −0.06 〜 −0.77 |
| thin-tail 事故（exp124 / exp178 private_safe） | +0.77 / +0.36 🔴 |

**gap が明確に正になったのは 3 パターンだけ**: ①UK/空間 standalone、②生UK族を全井 GBDT 特徴に入れた、③thin-tail 過適合ゲート。

### 3通りの独立外挿
| 方法 | 根拠 | 予測 LB |
|---|---|---:|
| 1. アンカー相対 | exp249 の実測 gap −0.925 をそのまま当てる | **6.395** |
| 2. 生UKなし LGB 族 | gap 平均 −0.689 | **6.631** |
| 3. 成分加重 + 圧縮 | 0.60·(−0.784)+0.20·(−1.887)+0.20·(−2.446) = −1.337、exp249 実測から圧縮率 0.692 → −0.925 | **6.40** |

> ### 予測 public LB = **6.4 〜 6.65（点推定 6.5）**

★**整合性チェック**: 我々は **exp255 で LB 6.412 を実測済み**。v4 は exp249 より honest CV が −0.163 良いので、
6.4 帯は**外挿でなく内挿**。CV が破綻的に楽観ならこの一致は成立しない。

### v4 は「CV 良い・LB 悪い」型（exp248/exp197）と同型か → **No**（実測3点）
- `features.json` 368列に `uk`/`exp195`/`krig`/`surface`/`upf`/`m2_`/`m3_`/`target`/`truth` を含む列は **0本**
- gain 構成: memb_ **43.69%** / sg_(exp249) **35.68%** / その他 well-internal 9.71% /
  **cross-well spatial（ANCC/surface-nbr/dip/knn）4.93%** / hmm_ 4.55% / warp_ 1.44%
  → [[exp250 露出量が gap を決める]] に照らし、v4 の空間露出は exp250（gap −0.664）以下
- 利得は **456〜470/773 井で勝ち**の diffuse な level 改善（thin-tail でない）

⚠️ **提出は direct 7.3204 を使うこと。** Scheme2@0.10 の 7.2287 は leaky 候補依存 + 発火455井で **exp124 型リスク**。

---

## 5. 残る不確実性（検証できなかったこと）

正直に列挙する。

1. **selector の fold 別再学習（leak-free selector）は走らせていない。** 実現可能で 2〜3時間（候補プール生成20分 →
   ラベル化 → GroupKFold(5) で 118特徴 LGB 5本 → sidecar 4×12分 → ModelB 35分）だが、
   指紋列テストで memorization 成分が 0.03% と出ている以上**期待リターンが極めて低い**ため優先度最下位。
   なお `et.joblib` は学習規模が推定できないので厳密を期すなら et も自前再学習が要る（ただし sg selector は
   正味ゼロ〜有害なので、**単に切る**方が安価で mtw4 は 7.1436→6.9286 と**むしろ改善**する）。
2. **指紋列テストの仮定**: 「井の同定は絶対深度列でしか出来ない」に依存。**相対列の組合せによる近似的同定は排除しきれていない。**
3. **yiyu が selector のハイパラ/特徴を全井 CV で選んだことによる選択バイアス**は、本監査の方法では測れない。
4. **測定の部分集合性**: selector ablation は 120井（アンカー 6.9219 は 773井 7.4831 より易しい側）、
   probe は 250井（対照 7.480、773フルは 7.3204）、imputer は 5井/100井。**773フルでの再実行はしていない。**
   ModelB を再学習しての最終 CV 差分も**走らせていない**。
5. **imputer の完全 LOO 再構築（773回）は走らせていない。** 5井×14特徴のスポット検査と 100井の fold-mate 検定のみ。
6. **v4 は一度も提出していない。** §4 はすべて外挿で、LB 実測はゼロ。
7. yiyu 6.012 と我々 exp255 6.412 の差 0.40 の内訳（アンカー / ゲート / 52井ドロー）は**分解できていない**。

---

## 6. 成果物

| ファイル | 内容 |
|---|---|
| `artifacts/leak_audit/leak_audit_summary.png` | ★6パネル統合図 |
| `artifacts/leak_audit/selector_leak.json` / `.png` | 疑いA（学習規模逆算 / ablation / bootstrap / 指紋列） |
| `artifacts/leak_audit/imputer_leak.json` ほか | 疑いB（自井除外・fold-mate 検定、`imputer_nofold_*`） |
| `artifacts/leak_audit/full249_infold_test.json` / `.py` | 疑いC（in-fold RMSE 行列） |
| `artifacts/leak_audit/feature_scan.json` | 疑いD（368特徴 × r / 単独RMSE / 名前スキャン） |
| `artifacts/leak_audit/arm_honesty.json` / `warp_*.json` | 疑いE（アーム由来・fold不一致・epoch選択） |
| `artifacts/leak_audit/probe.json` / `.png` / `probe_runs/` | shuffled-target probe 6run |
| `artifacts/leak_audit/cv_lb_calibration.md` | CV→LB キャリブレーション全文 |
| スクリプト | `selector_leak*.py` / `leak_audit_imputer{,2}.py` / `probe_{shuffle,baseline,analyze,plot}.py` / `leak_audit_plot.py` |
