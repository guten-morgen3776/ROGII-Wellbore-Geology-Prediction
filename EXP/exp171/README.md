# exp171 — exp160 PF の「難易度帯 × 外し方」ステップ計装解析

## 目的
exp160(= exp011 の numba_grid 高速版, honest CV **10.7248** / LB **8.929**)の PF を
**1ビットも変えずに** 走らせ、**773 井 全評価点(3,783,989 点)** について
「各ステップで PF が GR にどう追従し、どのタイミングでどう外し、そこから回復するか」を
追える per-step 診断ログを取得・解析する。次施策の設計はここから出す。

## 忠実性(最重要)
- エンジンは exp160 `pf_numba.run_ens(grid=True)` を **`_ens` 直呼び**して per-seed×per-step の
  `preds(128,n)` と `lik(128)` を取り出しただけ。`pred=(w[:,None]*preds).sum(0)` は
  exp160 の出力と **bit一致**(smoke 12 井で per-well SSE diff = **+0.000** を検証済)。
- seeds は exp160 と同一 `SeedSequence(12345)`。pooled は exp160 と一致(検算: persist=15.9099)。
- 環境: arm64 py3.11 venv `/Users/aokitenju/.venvs/numba311`(numba 0.65.1 = Kaggle 同版)。

## ファイル
- `pf_trace.py` … 計装トレーサ。exp160 `_ens` を呼び per-step 診断量を返す。
- `run_trace.py` … 773 井を回し `traces_steps.parquet`(全 per-step)+ `wells_meta.csv` を出力。
- `analyze.py` … 帯分け・逸脱エピソード検出・アーキタイプ分類 → `wells_analysis.csv` /
  `episodes.csv` / `band_stats.json` / `narrative/`。
- `figs.py` … 可視化(分布/アーキタイプ/エピソード/機序/代表井軌跡)。

## per-step 診断量(traces_steps.parquet)
`md, dist_ps(=PS距離), z, gr(観測), true, pred, err, persist_err,`
`seed_std/seed_std_u/p10/p90(アンサンブル不一致=自信), eg_pred/eg_true(期待GR),`
`gr_res_pred/gr_res_true(GR残差), grad_true/grad_pred(|dGR/dTVT|=局在情報), d_true/d_pred/d_z`

判定軸:
- **GR-alias(誤マッチ)**: `|gr_res_pred| < |gr_res_true|` なのに `|err|` 大 = 予測地点が真より GR に
  合う(非一意アリアス, [[exp096-pf-failure...]]/[[exp126-pf-divergence-rescue...]])。
- **flat/underdet(過少決定)**: `grad_true` 小(GR 平坦)で局在情報無く漂流([[exp151-nonfault-divergence...]])。
- **fault(断層)**: onset 近傍で真 TVT がステップ的ジャンプ([[data-tvt-contains-fault-steps]])。
- **level-offset**: 頭から一定オフセットで平行にズレ、lock しない([[exp105-good-vs-bad-well...]])。
- **dip-drift**: `|err|` が PS 距離に比例成長、seed_std 小(自信満々で外す)。

## 結果

### 0. 忠実性(検算)
- pooled PF = **10.724824898303181** vs exp160 numba_grid **10.724824898303185**(差 4e-15 = 浮動小数和順のみ、**bit一致**)。
- pooled persist = **15.9099**(exp001 公式と一致 → 集計 = 公式773CV)。773 井 / **3,783,989** 評価点。

### 1. 難易度分布は極端な重テール(`fig_exp171_distribution.png`)
per-well RMSE 中央値 **5.59**、平均 7.82、p90 16.3、p99 36.4。SSE集中: **上位5%井=SSE49% / 10%=63% / 20%=78%**。
185 井は persistence(flat)にも負ける。帯別:

| 帯 | rmse範囲 | 井数 | pooled | SSE寄与 | onset~PS距離 | 支配アーキタイプ |
|---|---|---|---|---|---|---|
| A_locked | <2 | 46 | 1.60 | 0.1% | ~1975ft | locked |
| B_good | 2–4 | 208 | 3.09 | 2.2% | ~1463ft | locked / gr_impotent |
| C_moderate | 4–7 | 211 | 5.42 | 7.0% | ~1069ft | gr_impotent / dip_drift / gr_alias |
| D_poor | 7–12 | 179 | 9.08 | 17.3% | ~724ft | dip_drift / gr_impotent |
| E_bad | 12–25 | 101 | 16.61 | 30.6% | ~720ft | **dip_drift** |
| F_catastrophic | >25 | 28 | 35.92 | **42.8%** | ~536ft | **dip_drift / level_offset / gr_impotent** |

→ **E+F の 129 井(全体の 17%)が SSE の 73.4%**。誤差は数十井の尾に集中(exp135 の step 版検証)。

### 2. 難しい井ほど「早く外して回復しない」(`fig_exp171_episodes.png`)
- **onset は概ね難易度で PS に近づく**: 初回 onset 中央値 A~1325ft → F~411ft(mean は A~1975→F~536)。良い井は遠方で初めて崩れ、悪い井は PS 直後から崩れる。
  ★検証(C2)で **厳密単調は不成立**(D558→E565 で微逆転)だが方向性は成立、Spearman corr(rmse, onset距離)=**−0.34**(中程度)。
- **回復率↓ / そのまま逸脱↑**: 逸脱エピソードが lock に戻る率 A **60%** → F **21%**、末尾まで逸脱継続 A **4%** → F **44%**。
  エピソード中央長 A 32step → F **876step**(尾は「一度外すと坑井末尾まで数十ft ズレたまま」)。
- **PF はそもそも真に lock しない**: エピソードの onset 前 5step で |err|≤2 だった割合(`from_lock`)は全帯 **≈0**。
  PF は 2–5ft の DRIFT 帯を常時漂い、|err|>5 への逸脱を繰り返す。「lock→発散」でなく「準lock→逸脱」。

### 3. 外し方の機序: **運動漂流(GR無力)が支配、GR誤マッチ(alias)は尾を駆動しない**(`fig_exp171_mechanism.png`)
step 単位で「PF の居場所が GR に合うか」を 2 軸に分けた(相補):
- **drift(GR無力)**: 予測が真より **GRに合わない**(`|res_pred|>|res_true|`)= 運動で流され GR(大きい gs)が戻せない。
  → **全帯で onset の ~50%**(A0.51〜F0.56)、最大勢力。lost step 中央でも `|res_pred|−|res_true|=+1.65API`(予測は真より GR に**劣る**位置)。
- **alias(GR共犯)**: 予測が真より **GRに合う**(非一意誤マッチ)= GR が誤地層へ引いた。
  → lost step で「予測が真より GR に合う」割合 **0.4255** だが、**全 step でも 0.4346 と同一**(corr(alias,is_lost)=−0.014)。**alias 二値率は lost を識別せず尾を主駆動しない**。
  ただし検証(C4)で **margin では弱い severity 信号**あり(alias-margin>3API 発火率 lost 29.9% vs 非lost 23.9%)= alias は「onset の引き金 + 最悪井 8本(F の 30%)の主役」の位置づけ。
  - **★alias の具体例 4パターン**(`fig_exp171_alias_examples.png`, `viz_alias.py`): 511e1db0(A: 一過性→自己回復)/ffefef30(B: 低振幅を確信的に貼付)/d7ba4f9d(C: 中程度持続)/ab112491(F: 深い確信的→回復せず)。
    各3パネル: **(a) GRマッチ地形**=型井 GR(TVT) 曲線に観測GRの水平線を引くと **候補TVTが4〜34箇所**で交差(非一意)、真は残差33〜54API の悪位置・予測は残差0〜9API の好位置(別ピーク)。
    **(b) 窓内GR系列**(決定的)=観測GR は 型井@予測深(eg_pred)を 型井@真深(eg_true)より良く再現(平均|残差| pred 4.9〜10.3 ≪ true 16.7〜26.1)= **観測GR がそもそも予測=誤位置の見た目**。**(c) TVT軌跡**で 6〜40ft のズレを確認。
    → alias は「型井 GR プロファイルが別 TVT に酷似区間を持つ(scale-free 反復, [[exp090-gr-spectrum-is-scale-free-redbnoise]])ため GR 単独では真と区別不能」という非一意性の帰結。
- **seed 発散**: seed_std スパイクを伴う逸脱は **易井で多く(A0.55)難井で減る(F0.08)**。
  → 尾の破綻は「アンサンブルが割れて発散」ではなく **seed_std が低いまま(自信を持って)コヒーレントに外す**。
  corr(seed_std, |err|)=0.37(部分的較正)だが、|err|大でも seed_std 小の塊(confidently-wrong)が厚い([[exp164-zspan-neval-untrustworthy]] の低AUCと整合)。
- **GR局所平坦は誤差を説明しない**: corr(grad_true=|dGR/dTVT|, |err|) = **0.019 ≈ 0**。「GR平坦で局在不能」は step レベルで**否定**([[exp151...]] の過少決定は局所平坦でなく尤度の大域一様性の話)。
- **断層**: |d_true|>1.5ft/step は全体の 0.01%(稀=真の不連続)だが **F 帯 onset の 19% が断層近傍**(A は 2%)。尾では断層が引き金の一つ。

### 4. 尾(E/F)の共通した「外し方の形」(`fig_exp171_exemplars.png` / segment digest)
代表井の segment digest が示す典型シーケンス:
1. **PS 直後 数百ft は lock**(既知 PS TVT に正しくアンカー、err≈0、seed_std≈0.1)。
2. **400–1200ft 付近で 1 回の転移**(しばしば断層 d_true>1.5、時に単なる DRIFT 逸脱)で lock を失う。
3. **単一の非常に長い LOST**(数千 step、err_mean 30–60ft)へ入り、**seed_std は低〜中のまま**(1–5ft、稀に発散型で 20+)。
4. **回復は稀**(部分回復して末尾で lock に戻る井もあるが、多くは坑井末尾まで数十ft ズレ続ける)。
- 例: F_catastrophic **113011eb** = 1149ft まで lock → 断層(d_true=3.54)で LOST 2082step, err_mean33.9/peak50, seed_std1.15(自信満々で誤り)。
- 例: E_bad **9ab94eeb** = PS 直後に pred が真より ~20ft 下へ滑り、以後坑井全長を −20ft 平行にズレ(gr_impotent, seed_std 低)。
- **span_pred/span_true**: A–E は **≈1.0**(PF は動く量は正しく追うが絶対レベル/位相を外す=誤登録・井固有 level offset)。
  **F のみ 0.68**(真が大きく動く: span中央 44.8ft/net drift 29.5ft のに PF は persistence 近くに留まり**運動を追従不足**)。
  ★検証(C6)で F中央0.68/A-E~1.0 は正確に再現されたが、**F内は双峰**(q25=0.32/q75=1.50、約40%は逆に overshoot、mean0.96)= 「F が一律 under-follow」は言い過ぎで median 傾向として保持。
  → 尾の 2 亜種: **(i) 誤登録**(E中心: 正しい振幅・誤ったレベル)と **(ii) 運動追従不足/overshoot**(F: 大 dip を取りこぼす or 行き過ぎ、いずれも persistence からの片方向 ramp)。

### 5. 含意(次施策の的) — ★決定的な所見
- **主敵は「GR無力下のコヒーレント運動漂流」**(alias でも seed 発散でもない)。gs が大きく GR 尤度が弱い井で、
  運動モデル(MOM=0.998 の慣性)が particle を真からゆっくり引き離し、GR が戻せない。**seed 不一致では検知できない**(尾は自信満々)。
- **★E_bad の LOST step の 72.5% で「単純 persistence の方が PF より誤差小」**(pred RMSE 19.74 vs persist 16.92)。
  = **PF は GR を口実に良い事前(persistence)を捨てて悪化させている**。これが「PF出力を捨てて異手法 rescue」の直接的根拠。
- **★D_poor の LOST step の 81% で真は seed 雲(p10-p90)の外** = 雲を広げても真は入らない → **AMCL/雲拡張は無効**([[exp158-amcl-injection-catastrophic]] 再確認)。
- **thin-tail 転移注意**: 尾の 73% は E/F の 129 井。CV 改善が LB(public 52 井)へ転移するとは限らない([[exp135-simple-pf-per-well-distribution]]/[[exp133-ramp-on-selector-pf]])。判定は honest 773 + dSSE テールで。

### 6. ワークフロー統合(帯別詳細 + 主張の敵対的検証)  `wf_analysis.js`(13エージェント)
帯別アナリスト6 + 主張検証6(各自 venv で parquet を再クエリ)+ 統合1。**主張検証の結果**:

| 主張 | 判定 | 実測 |
|---|---|---|
| C1 E+F=SSE73% | ✅yes | 129井=73.3%(F単独42.8%)、pooled 10.7248 再現 |
| C2 難井ほど早く onset | 🟡partial | A>F は成立(Spearman −0.34)だが厳密単調でない(D558→E565 逆転) |
| C3 尾は発散でなく確信drift | ✅yes | seed発散トリガ A0.55→F0.08 単調減。ただし尾の少数(F9井 seed>10)は発散も残る |
| C4 alias は非尾駆動 | ✅yes | alias率 全0.435≈lost0.426(corr−0.014)。margin では弱信号残 |
| C5 GR局所平坦は無関係 | ✅yes | corr(grad,|err|)=0.019、平坦五分位で |err| フラット(最平坦がむしろ良) |
| C6 F は運動追従不足 | 🟡partial | F中央0.68/A-E~1.0 は正確、但し F内双峰(40%は overshoot) |

**帯別タクソノミー(SSE配分と支配形)**:

| 帯 | SSE | 支配形 | 機序(ALIAS/IMPOTENT) | end-stuck | 回復率 |
|---|---|---|---|---|---|
| A_locked | 0.12% | 長期lock→局所転移→自己回復 | 33%/49% | 4% | 97% |
| B_good | 2.2% | lock土台＋浅い一過性逸脱 | 41%/59% | 5% | 29% |
| C_moderate | 7.0% | PS近接lock→250ftでDRIFT→813ftでLOST滑走 | 33%/58% | 8% | 21% |
| D_poor | 17.3% | 初期lock→中距離片方向drift→居着き | 43%/57% | 72% | 23% |
| E_bad | 30.6% | 300-900ftで一度転移→終端固着(dip_drift) | 29%/58% | 92% | ~半分だが最終固着 |
| F_catastrophic | 42.8% | clean-lock→崖落ち→単調ramp(never return) | 30%/70% | 96% | ~0% |

- **機序の相補分割**: 全帯で impotent(GR無力で運動漂流)が多数派、alias(GR共犯の誤マッチ)は少数だが D帯 SSE の42%・最悪井群の主役。
  archetype は falias 軸できれいに層別(D帯: gr_impotent falias0.34 ↔ gr_alias0.58)。
- **回復機序**: PF の自己修正でなく **外部幾何(dip 反転 / Z 再交差)による受動再捕捉**。GR 単独の引き戻し力はほぼ無い。
  LOST-ft の 86-94% が 200step 超の「終着型ラン」= 一度深く外すと坑井末尾まで戻らない。

**次レバー(割に合う順、統合結論)**:
1. **★最有力=E/F(SSE73%)へ PF出力でなく異手法 rescue**。impotent井(多数・dip_drift/level_offset)→ persistence/UK level anchor で運動漂流を止める。alias井(少数・低seedで確信誤マッチ)→ 異手法(UK=PFと別誤差構造)で thin-tail 頑健化(後選択では救えない)。
   **これは [[exp168-per-well-blend-gate]]/[[exp169-pf-uk-blend-two-philosophies]] の rescue 路線と同一で、唯一 LB 転移が実証された方向**(exp168 LB8.929→8.901)。gate は易誤発火率で選ぶ(AUCでない、exp169教訓)。
2. between-well level-offset 特徴 + onset前縮約。[[exp170-uk-pf-features-in-hgb]] が UK+PF を HGB 特徴化して honest 10.41→8.43 の実績(ただし uk117 の spatial楽観 +0.90 継承で LB 転移未証明)。
3. **やってはいけない(本解析で反証)**: 雲拡張/AMCL(真は雲外)・seed発散ゲートで尾を救う(尾は確信的)・GR尤度の先鋭化(alias谷を強める)・GR平坦/断層トリガ対策(平坦無関係・断層少数)。

**A_locked の計測上の注意**(帯別エージェント発見): per-well `med_seed_std`(=正規化前 `seed_std_u`)は雲幅スケール人工物で、alias 耐性ロック井を誤って低信頼に見せる。**信頼度ゲートは正規化 seed_std で見よ、seed_std_u で直接ゲートするな**。

