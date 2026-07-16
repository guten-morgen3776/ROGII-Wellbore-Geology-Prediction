# exp239 — 学習済み WARP(exp207)の内部機序解析(第1波: mechanistic interpretability)

## 問い(ユーザ)

> exp207 の WARP がなぜそこそこ効くのか、まだ腑に落ちていない。exp214 で「単体では弱いが特徴セットで
> 効く/同じ特徴でも HGB では出ない」ことは分かった。今度は **実際に特徴量がモデル内部でどう扱われて
> いるか** を様々な観点で分析したい。

## 位置づけ — exp214 との差別化

exp214 が測ったのは **「再学習した部分集合」**(geom だけ/GR だけで学習し直した WARP)と
**「point-wise HGB の permutation importance」**。どちらも *展開済み(deployed)の WARP 本体が内部で
どう処理しているか* ではない。

→ **exp239 = `warp_raw_fold*.pt`(exp207/228, standalone honest OOF 11.3089)そのものを解剖**し、
「訓練済みネットが入力をどう扱うか」を測る。exp214=「何の情報が要るか」、exp239=「訓練済みネットが
それをどう処理するか」で相補的。**再学習は基本ゼロ**。

## 共有基盤(★検証済み)

- [probe_lib.py](probe_lib.py) … exp204 の `compute_norm`/`predict_well`/`pooled_rmse` を import 流用し、
  学習時と bit 一致の正規化・forward を保証。各井は **hold-out fold の重み + その fold の train 統計**で評価(honest)。
  device 既定 CPU(決定論・MPS 競合回避)。
- **健全性ゲート合格**: `python probe_lib.py` → honest OOF = **11.3089**(期待 11.3089)/ flat = **15.9099**(期待 15.9099)。
  = 集計が公式 773 CV と同一、重みは正しい 100ep 収束版。
- forward ラッパ: `forward_delta`(RAW→delta,inc)/`forward_norm_feat`(occlusion 用)/`cross_attn_weights`(ruler attention)/
  `outconv_scale_decomp`(6 side スケール分解)。全ヘルパの相互整合を smoke-test 済(cumsum↔inc 厳密, outconv 再構成 1e-6, attention 行和=1)。

## 入力チャネル(build_gr_features.py 実測)

| idx | 0-6 GR系 | 7-14 幾何系 |
|---|---|---|
| | hgr, gr_d1, gr_d2, gr_env, gr_sm5, gr_sm15, gr_lstd | z_rel(=Z−last_Z), dzdmd, dxdmd, dydmd, md_since(=MD−last_MD), frac, dxy, azimuth |

typewell tokens (T=192,2): `tw_gr`(型井GR), `tw_tvt_rel`(=tgrid−last_tvt)。出力=per-step 増分 inc → cumsum 積分。

## 第1波プローブ(5本, ワークフロー並列 → 敵対検証 → 統合)

| key | 手法 | 答える問い |
|---|---|---|
| **A1** | Shift/不変性プローブ(z_rel/md_since/tw_tvt_rel に DC 加算→出力 shift するか) | **Q1: 絶対レベル使用 vs shift 不変** → ★exp229案1(再アンカー)の生死 |
| **A2** | 推論時 occlusion(各 ch を平均に潰し honest OOF 再計算) | Q2/Q4: 展開済みネットの実依存(exp214 再学習ablation との異同) |
| **A3** | 合成入力 dGR→dTVT 伝達関数 + 幾何ゲーティング | Q2/Q3: シナジーは内部の乗算ゲートか(登録の実在) |
| **B2** | typewell cross-attention 重み可視化 | Q3: 系列登録は実在するか/diffuse か |
| **C2** | outconv スケール混合重み + スケール別寄与分解 | Q6: どのスケールが増分支配、under-warp と整合か |

各プローブは `probe_<key>.py` / `figs/<key>_*.png` / `res_<key>.json` を出力。決定的クレーム(A1 不変性・A3 ゲーティング・
A2 集計健全性)は独立再実装で敵対検証(`verify_*.py`)。

---

## 結果(第1波・確定版)

ワークフロー(5プローブ並列 → 3敵対検証 → 統合, agent9体/689k tok)。全プローブで baseline honest OOF=**11.3089**・
flat=**15.9099** を bit 一致で先に検算(集計ハーネスは公式773CVと同一)。集約は全て773井フル・各井 its-fold の model+norm。

### ★結論サマリ(4行)

- **WARP の実体は「局所幾何スロープ dzdmd の増分積分器」**。**絶対レベル(z_rel/md_since/tw_tvt_rel の DC 値)を
  load-bearing に使わない**(A1, verify_A1 で CONFIRMED)。md_since・dxy・tw_tvt_rel は **shift 不変**(provably inert)、
  z_rel だけ弱い spurious 結合(伝達の~9.5%、実データDC変調1.34x・非単調・**幾何恒等式と逆符号**)。
  → **exp229案1(3ch の crop アンカー再相対化)は WASH で確定 NO-GO**(既報 [[exp229-idea1-zrel-reanchor-relocates-mismatch]] を機序で確定)。
- **exp214 の「幾何×GR シナジー(交互作用 −2.31)」は展開済みネット内部の乗算ゲート**として **REAL 井で確定**(A3, verify_A3 CONFIRMED)。
  GR バンプの dTVT 応答が幾何 present で **1.54x**(bootstrap CI95[0.62,0.68]が1を除外、76.7%の井で幾何除去により縮小)。
  GR・幾何どちらを除いても flat15.91 を超えて崩壊 = 両モダリティ必須。
- **系列登録(sequence registration)は実在しない**(B2)。typewell cross-attn は diffuse(実効133/192)、予測レベル±20ft
  質量=一様(比0.98)、GR一致 attend も無し(corr median −0.29 逆符号)。ruler occ +0.71=非レバー(exp214 の −0.26 と整合)。
  **WARP の blend 価値 = 「GR レベル登録をしない幾何積分器」**という機序が確定 → PF/UK(GRレベル登録系)との脱相関源。
- **under-warp(exp228の誤差66%)は特定スケール欠落でなく全スケール一律の振幅ダンピング**(C2, shrink 中央0.72)。outconv W は
  近一様・全正・和≈1で6スケールは平均0.73相関=冗長 → **idea3(side枝ens)は重みレベルで死**。真レバーは outconv 再重み付けでなく loss/epoch 側。

### 問い別「確定した機序」

**Q1(A1)★案1の生死** — CONFIRMED(verify_A1 独立再現)。WARP は TVT レベルを**局所 Z 勾配 dzdmd の積分**で再構成
(dzdmd slope −564、99%井で負=幾何恒等式 TVT=EGFDL−Z+C の正しい負符号)。**絶対 DC 値は使わない**:
md_since(slope −0.0001、|s|>0.05 の井 **0%**、maxabs 0.029ft)と dxy は完全 shift 不変、tw_tvt_rel もほぼ不変(+0.009、8.9%、0.27ft)。
**z_rel だけが唯一 live** だが弱く(slope +0.09、72.7%井、maxabs~1.9ft)、全伝達の~9.5%・**符号が幾何恒等式(−1)と逆(+)=spurious 弱 prior**。

**Q2/Q4(A2,A3)** — シナジー=**乗算ゲート**(verify_A3 が REAL 773井で再現、合成論争に非依存)。幾何 present の
net_step 2.56ft は幾何 absent(8ch occlude)1.66ft の **1.54x**(pooled 0.648, CI95[0.620,0.677]、76.7%井で縮小)。
GR→dTVT 伝達は**閾値付きシグモイド**(不感帯<25API・半値45API・活性0.134ft/API・>60飽和)。チャネル依存(A2, 測定は
verify_A2 で bit 一致)は群 occ が信頼できる読み: GR全7 +8.78 / 幾何全8 +5.56 / ruler +0.71(両モダリティ必須)。
★単ch occ 順位 dzdmd(+34.56)≫gr_d1(+13.03)>dydmd(+9.83)>**z_rel(+5.37, 4位)** = WARP(増分積分器・微分ch支配)と
HGB perm imp(level回帰・z_rel突出)の**アーキ差**が最も堅牢な発見。

**Q3(A3,B2)** — 登録は実在しない(B2)。cross-attn は水平の自レベルを全く読まず(±20ft質量=一様、attend重心 −180ft の
深部固定マーカ、GR一致 attend 逆符号)、MD非依存の水平ストライプ=準静的サマリ。ゲートは z_rel 局在でなく**幾何チャネル全体に分散**
(verify_A3: z_rel 単独 occl では応答縮まず 2.77≥present、縮むのは全幾何 occl のみ)。

**Q6(C2)** — outconv W 近一様・全正・和≈1.009(mean[0.256,0.182,0.132,0.124,0.140,0.176]、微U字で最細s1最大)=6スケール
加重平均。増分**分散**は最細主導(s1 LMG 0.345)だが**71%が6スケール共有共分散**(mean corr 0.73)。予測TVT軌道への寄与はU字で
ほぼ一様(fine0.43/coarse0.31)。**under-warp は全スケール一律の振幅ダンピング**(shrink 中央0.72、大ワープ井で0.52)、
s6は「0増分persistence」でなく低周波レベルchannel(autocorr0.998)。

### 敵対検証で REFUTED/PARTIAL → 確定から除外

| 主張 | verdict | 扱い |
|---|---|---|
| A1: 絶対DC不使用・案1 WASH | **CONFIRMED** | 確定採用 |
| A3 広義: 幾何が GR を非加法的にゲート(内部シナジー実在) | **CONFIRMED**(REAL井) | 確定採用(1.54x・CI 1除外・76.7%) |
| A3 狭義: **z_rel 絶対レベルが 4.88x 単調ゲート** | **REFUTED** | **棄却**(REAL井で1.34x・非単調、z_rel単独occlで応答縮まず。4.88x単調=合成OODの産物) |
| A2 測定値(occ ΔRMSE) | **CONFIRMED**(bit一致) | 群occの数値のみ判断に使用 |
| A2 解釈「dzdmd支配+34.56」「シナジー推論時"実証"」 | **PARTIAL(過大)** | 単ch magnitude 棄却(off-manifold膨張: dzdmd単ch45.87≫全特徴0=17.31)。方向(両モダリティ必須)のみ確定 |
| B2/C2 の全結論 | 独立verify無し(probeレベル) | recon bit一致+相互補強で弱確定、adversarial未検証と明記 |

★**z_rel の統合像**: A1(+0.09、spurious 正符号)と verify_A3(実データ 1.34x・非単調)が独立に「z_rel 絶対DCは弱い・
spurious・非単調 modulator であって load-bearing なレベルアンカーでない」で一致。A3-probe の「4.88x単調」だけが合成OODとして棄却。

### exp229「次の一手」への含意

**案1(z_rel/md_since/tw_tvt_rel 再アンカー)は実行せず NO-GO 確定**: md_since/tw_tvt_rel は provably inert、唯一 live な
z_rel も伝達~9.5%・逆符号・実データ変調1.34x非単調の弱 spurious prior で正しい向きの補正が乗る余地が無い。試すなら z_rel のみ・
期待は wash〜わずかに有害。**idea3(side枝ens)も重みレベルで死**。**under-warp の振幅回復は outconv 再重み付けでは治らない**
(全スケール一律ダンピングでスケール欠落でない)→ 真レバーは loss/epoch 側([[exp207-ema-nonlever-and-undertraining]] epoch数、
ただし [[exp216-mse-loss-nogo]] は net負)。**戦略含意**: 幾何×GR は本物の乗算ゲートで両モダリティ load-bearing =
**幾何チャネルを平坦化する前処理は GR 登録経路を弱める(危険)**。WARP=「絶対レベルを登録しない幾何増分積分器」が B2/A1 で機序確定
→ **PF/UK 系との脱相関源として温存すべき**。

### 図 ↔ 結論(主要)

| 図 | 結論 | verdict |
|---|---|---|
| `A1_slope_boxplot.png`/`verify_A1_slopes.png` | md_since/dxy shift不変・z_rel弱正・dzdmd強負 | CONFIRMED |
| `A1_tvt_curve_overlay.png` | z_rel DCで予測TVTが平行に上下する level-knob(弱~9%) | CONFIRMED |
| `A2_group_delta.png` | 群occ:GR全7 +8.78/幾何全8 +5.56(両必須) | CONFIRMED |
| `A3_geometric_gating.png`/`A3v_gating_response.png` | 幾何presentのGR応答1.54x(乗算ゲート、REAL井・CI 1除外) | CONFIRMED |
| `A3v_occlusion_rmse.png` | full11.31<flat15.91<geo-occl16.87<GR-occl20.09(両必須) | CONFIRMED |
| `B2_gr_level_alignment.png`/`B2_distributions.png` | ±20ft質量=一様(0.98)・実効133/192 diffuse(登録でない) | probe |
| `C2_a_weights.png`/`C2_d_redundancy_underwarp.png` | W近一様・6side平均0.73相関(idea3冗長)+一律shrink0.72 | probe |

### Q5/Q7

第1波では未割当(A1/A2/A3/B2/C2 のみ)。Q5(ch別ERF)・Q7(hidden probe)は次波の対象。

## ファイル

- `probe_lib.py` … 共有基盤(検証済 11.3089 再現)
- `probe_A1.py`〜`probe_C2.py` … 各プローブ実装
- `verify_A1.py`〜 … 敵対検証
- `res_*.json` / `figs/*.png` … 数値・図
