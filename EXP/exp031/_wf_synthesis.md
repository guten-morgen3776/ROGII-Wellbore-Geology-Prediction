The "confident-but-wrong" tail is confirmed and important: 22.5% of harm wells have below-median seed_std, including the single largest harm well (70e1788b, gain -30.8, seed_std 0.89) and a4f989c2 (seed_std ~0, gain -24.2). These are isolated (n_within_5k 4-10). This is the crucial complementary failure mode. I have everything I need to write the report.

# PF壊滅井の共通項

対象: ROGII Wellbore Geology Prediction の PF (Particle Filter) pooled CV 11.08。これを駆動するのは少数の壊滅井(top40 sse_pf = 全SSEの **51.6%**)。本報告は GR/PF内部だけでなく全モダリティを横断し、length(井長 n)と wander(rmse_pers=本質的難易度)を統制した後に残る共通項のみを「確定」とする。

**2つの壊滅定義を厳密に分離する**(これが本報告の背骨):
- **cata_abs** = top40 by sse_pf。pooled metric を支配するが、半数は「本質的に難しいだけで PF は persistence に勝っている」井(rmse_pers中央値 **20.2**)。PF の罪ではない。
- **cata_harm** = sse_excess>0 / gain<0。PF が flat 保持より悪化させた井(rmse_pers中央値 **10.5** ≒ 母集団、しかし seed_std **2.94** vs 母集団 1.30)。**これが「PF壊滅」の本来の標的。**
- 両定義の重なりは 23/40 のみ。**「壊滅=長い/動く」は誤り** ── 動きを統制すると別物が見える。

---

## 1. 確定した共通項 (length & wander 統制後に残る独立形質)

| 形質 | モダリティ | 効果量(統制後) | 対象 | leak-free |
|---|---|---|---|---|
| **seed_std_mean / post_std_max**(PFシード自己不一致) | PF内部 | partial ρ(log_sse)=**+0.539**(n+rmse_pers+span+xy+drift統制後)、bootstrap 95%CI[0.481,0.592]。OLS β=+0.281 (t=13.55)。11個の他因子を同時統制しても残差 r=+0.227 (p=2e-10) | **両方**。cata_abs AUC 0.638 / cata_harm 0.702(harmで強い) | **yes**(PF実行のみ、truth不要) |
| **空間孤立**(n_within_5k 低 / nn5_dist 高) | 空間 | partial ρ(log_mse,n-free)=**-0.092**(n+pers+seed_std統制後, p=0.011)。OLS log_mse t=-4.18, log_excess t=-3.02。length/wanderの交絡ではない(n_within_5kとnの corr=-0.09) | **主に cata_abs**(AUC 0.681)。cata_harm はAUC 0.548と弱い | **yes**(centroid幾何のみ) |
| surf_roughness(断層/うねり代理) | 地質面 | partial ρ(log_sse_pf)=**+0.077**(6統制後, p=0.032)。OLS β=+0.096 (t=3.13) | **cata_abs のみ**(AUC 0.605)。cata_harm はAUC 0.491=消失 | **yes**(面depthの線形残差) |
| tw_n_geol(typewell細分層数) | typewell | partial ρ(log_excess)=**+0.094**(フル統制後, p=0.0095)。leak-free多変量で +0.0139 OOF AUC | **cata_harm のみ**(AUC 0.577)。cata_abs はAUC 0.488=null | **yes**(Geologyラベル数) |

**強さの順位は圧倒的に seed_std が首位**(β 0.28 vs 他は 0.08–0.10、約3–4倍)。残り3つは「弱いが本物の独立残差」で、二次特徴の域を出ない。

**重要な留保 ── seed_std だけでは不十分**:harm井の **22.5%(9/40)** が母集団中央値未満の seed_std を持つ「自信過剰で外す(confident-but-wrong)」尾。しかもこの尾に**最大の harm 井**が集中する:

- `70e1788b` seed_std=0.89, gain **-30.8**(全harm最大), n_within_5k=6
- `a4f989c2` seed_std≈0.00, gain **-24.2**, n_within_5k=7
- `113011eb` seed_std=0.71, gain -23.7, n_within_5k=10

→ seed_std はランク予測子として強いが recall ~0.5 のハードゲートには使えない。**この尾の共通項は「空間孤立」(n_within_5k 4–10)** であり、seed_std を補完する第2軸として孤立度が効く。

---

## 2. 交絡だったもの(追うな・名前で潰す)

すべて「raw では効くが length(n)/wander(rmse_pers)/seed_std を統制すると崩壊」したもの:

| 因子 | 何の交絡か | 統制後 | 教訓 |
|---|---|---|---|
| **tvt_drift / |tvt_disp|(raw drift量)** | **wander(rmse_pers)** & **LABEL** | ρ(-gain) -0.49 → 統制後 **+0.086(符号反転)**。OLS残差 β=+1.43(=drift多いほど僅かにPF負け) | drift は sse_pf を膨らませるが PF は勝つ。「壊滅=動く」は虚偽。**LABELなのでそもそも test 計算不能** |
| **monotonicity / motion coherence(反転動作)** | **rmse_pers**(persistence相手の弱さ) & **LABEL** | ρ(-gain) -0.31 → rmse_pers統制で **-0.050(NS)** → +seed_std で **-0.003(死)**。rmse_pf との相関は **-0.004(≒0)** | gain相関は「単調=純変位大=persistence相手が弱い」だけの artifact。PF挙動の差ではない。「PFLOSE全部 mono<0.09」は再現せず偽 |
| **jag / max_rate(局所ギザギザ)** | **seed_std + tvt_drift** & **LABEL** | eval版は length統制を生き残るが、leak-free な **known-zone版は AUC 0.46–0.48 / ρ≈0**。eval版もtvt_drift追加で NS | known-zoneで信号ゼロ=test計算不能で失格 |
| **gr_std_eval(eval GRノイズ)** | **wander(rmse_pers/tvt_drift)** (length ではない) | cata_abs AUC 0.683 だが n-free per-pt MSE で ρ=**-0.033(符号逆)**。増分R²+0.7pp。 | finderの「length交絡」説明は誤り(gr_std vs n の ρ=0.05)。正しくは wander交絡。binary尾に弱信号(AUC 0.62)のみ残る |
| **md_eval_span / xy_len / frac_eval / z_range_eval** | **length(n)** | log_sse で raw ρ~0.25 が log(n)統制で **~0.00–0.12** に崩壊(md_eval_span 0.255→0.004) | sse_pf が長井を算術的に優遇するだけ。per-point では消える |
| **seed_std / rmse_pers 比** | **leaky分母 + 定義的循環** | placebo: shuffle-rmse_persでAUC 0.632に低下、leak-free分母で生 seed_std と同一(nested t=0.6 NS)。cata_abs で AUC 0.468=逆効果 | -gain も sse_excess も rmse_pers を含むので循環。生 seed_std を使え |
| **n_surf_crossed_eval(eval内で面横断)** | **vertical wander(tvt_drift)** | OLS β=+0.192 → tvt_drift追加で p=0.256(NS)。**cata_harm で AUC 0.490=null**、横断井は gain正(PFが勝つ) | 絶対難易度の代理。PF-harm を局在化できない。max=2・53井のみで実用枠も無い |
| **convex-hull頂点** | **外れ値2井 + cx東西勾配**(孤立とは別物) | mean gap 13.4 vs 7.8 は外れ値駆動(中央値 7.3 vs 5.6)。on_hull AUC 0.54。n_within_5kとの collinearity は -0.16 のみ | factor1(孤立)と同一という主張は偽。cata_harm で完全に死(ρ -0.012) |
| **空間誤差自己相関(neighbor-mean of sse)** | **LABEL + 既知の per-well交絡の空間像** | Moran's I 0.120 → seed_std統制で 0.060(半減)。honest OOS で **増分ゼロ**(RMSE 0.5421→0.5428) | neighbor の真の誤差は test で観測不能。生の per-well 信号の焼き直し |
| **regional cy / surf_prox_min** | **拡散2D位置 + 相互代理(corr -0.40)** | spatial-block CV で平均 ρ=+0.029(5block中2つ負)。surf_prox_min は cata_abs で AUC 0.409(符号逆) | 北座標勾配ではなく cx も同等に効く拡散パッチ。PF-harm に対し null |
| **typewell_group 15 identity** | **多重比較 + 過学習**(per-group推定が非転移) | omnibus group F=1.22(p=0.18, NS)、Bonferroni不通過、honest LOO ρ=0.11。g15内 19井中 8井は PF が**助ける** | 37群から最悪を後付け選択。group dummy は19井の自分の outcome に過学習。**tw_n_geol(連続・転移可)に置換せよ** |
| **alias系(alias_modes/frac, tw_gr_autocorr, gs/seq_confuse)** | **GRフィットノイズ/構造複雑性の尾** | 全 AUC 0.43–0.56。easy井と壊滅井で候補GRマッチ領域数同一(5–9)、truth が候補内 100%(両群)。harm で逆向き | 非識別性仮説は不支持。exp012/015 の「GRフィット品質≒無相関」を再確認 |
| **z_range_eval(eval Z励振)** | **length(ρ0.61) + seed_std** | partial ρ(log_sse_pf|n,pers)=+0.123 → +seed_std で +0.068(NS)。sse_excess に対し ρ≈0 | geometry唯一の生存者だが seed_std に食われ、harm にゼロ |

---

## 3. 統合シグネチャ(壊滅井の最小プロファイル・チェックリスト)

**目的に応じて2つのプロファイルを使い分ける**(これが核心):

### A. PFが本当に壊す井(cata_harm / sse_excess>0)── 修正・ゲートの標的
```
□ seed_std_mean が高い (≳2.0、母集団中央値1.30の~2倍)        [一次・最強]
   ── ただし single 最大harm井は seed_std 低の「自信過剰」尾
□ 【補完軸】空間孤立:n_within_5k ≲ 8 / nn5_dist 高           [二次・尾を捕捉]
   ── seed_std 低の confident-but-wrong 尾(22.5%)はここで拾う
□ tw_n_geol ≥ 10(typewell細分・深い)                        [弱い加点 AUC0.577]
□ wander は母集団並み(rmse_pers ~10.5)── 「大人しい井でPFが動きを捏造」
```
判定ロジック:**high seed_std OR (孤立 AND seed_std非ゼロ)**。two-axis にして初めて尾を含む recall が上がる。

### B. pooled SSE を支配する井(cata_abs)── CV/LB 内訳の理解用
```
□ rmse_pers が高い (~20、本質的に難しい)── 多くは PF が勝っている(罪なし)
□ seed_std_mean 高い
□ 空間孤立(n_within_5k 低)        [AUC 0.681、ここでは強い]
□ surf_roughness 高い(断層/うねり) [AUC 0.605]
```
**重要**:Bプロファイルの井の修正は CV を最も下げるが、その半数は PF が既に最善を尽くしている。**修正で稼げるのは A(PFが余計なことをする井)であって、B の本質的難井ではない。**

---

## 4. 空間/地質ストーリー

**空間孤立は本物だが「絶対誤差の大きさ」の信号で、「PFが悪化させるか」の信号ではない**:
- n_within_5k 低 → cata_abs AUC 0.681、最孤立五分位 rmse_pf 9.36 vs 最密 5.49。length交絡ではなく(corn -0.09)、wander三分位ごとに生存。
- だが他の空間代理(nn5_dist, field_dist)を同時に入れると独自残差は NS(-0.044)に。**孤立は「offset井支持の局所密度」という単一軸の一facet** であり、記憶 `rogii-key-lever-offset-well` / exp028-030 の既知レバーと同じもの。新しい独立レバーではない。
- **field_dist(field中心からの距離)は無効**(top50で rmse 差なし)。効くのは「中心からの遠さ」ではなく「近傍offset井の少なさ」=density であって edge-ness ではない。
- convex-hull頂点・空間自己相関・regional cy は**すべて交絡**(§2)。極端壊滅井は**空間的に散在**(最近接他壊滅井 21268ft vs null 13549ft, p=0.95 で有意に散らばる)── 一つの悪ブロックではない。

**地質**:
- surf_roughness(断層/うねり)は cata_abs に弱く効くが(partial ρ +0.08)、**cata_harm では消失(AUC 0.491)**。しかも roughness の上振れは「PFが勝つ本質的難井」側に居る(PF-WINS subset 中央値 12.71 vs PF-HARMS 8.25)。**roughness は難しい地形のタグであって PF 失敗のトリガーではない**。
- n_surf_crossed_eval(面横断)も同様 ── 絶対難易度(4.5倍オッズ)だが横断井では PF が勝つ(gain +3.2)。tvt_drift の代理。

**機構的含意**:近傍offset井が少ない → UK/spatial trend 平面が外挿に退化 → exp028/029 の rawUK が dip を過外挿(overshoot)→ PF シード面がバイアスを持つ → seed_std 上昇(n_within_5k vs seed_std ρ=-0.149)。つまり**孤立 → seed_std を経由した間接効果が約1/3、直接効果が約2/3**。地質(dip/断層/drift)は空間的に滑らかに変化するため、孤立と地質難度は同じ地域で同居し、誤差が空間相関を持つ(が test には転移しない)。

---

## 5. メカニズム ── なぜ PF が外すのか

3つの失敗モードに整理できる。**「動きの量」ではなく「動きを追えるか」**が分水嶺:

1. **非識別性 / マルチモーダル(seed_std 高、recall ~0.5)**
   シードアンサンブルが不一致 → posterior が多峰・不安定 → 選ばれる track が恣意的 → 大誤差。これが seed_std が直接測っているもの。harm の主軸。

2. **自信過剰な dead-reckoning(seed_std 低の confident-but-wrong 尾, 22.5%)**
   アンサンブルが**揃って間違った GR-alias / drift方向にロック**し、誤った track をドリフト累積。早期の drift にコミットして巻き戻せず、persistence(flat保持)にすら負ける。`70e1788b`(seed_std0.89, gain-30.8)が典型。seed_std には見えない。**これらは空間的に孤立**(offset支持欠如で誤ったシード面を共有)。

3. **GR盲目の動き(弱・低信頼)**
   真のTVTが GR が局所平坦な区間を動くと、PF は更新信号を得ず stale drift を維持。motion_gr_info_corr が partial ρ -0.19 で seed_std から僅かに独立だが、最悪 harm 井を分離できず弱い。

**反証された機構**:非識別性=GRエイリアシング(easy井と壊滅井で同一)、面近接で失敗(surf_prox_min符号逆)、反転動作で巻き戻せない(mono は rmse_pf と無相関)── いずれも persistence相手の強弱や LABEL の焼き直しだった。

---

## 6. offset_KNN との関係(PF-hard と KNN-hard は重なるか)

**結論:空間孤立という共通土台を持つが、別の失敗モードに作用する。**

- **共通項=空間孤立(offset井支持の欠如)**。n_within_5k 低は本報告の PF壊滅(特に confident-but-wrong 尾)にも、記憶上の KNN/offset-UK 系(exp028/029 rawUK overshoot, exp004 IDW平面)にも現れる。両者とも「近傍offset井が少ない → 外挿 → dip過外挿」という**同一の上流原因を共有**する。
- **distinct な点**:
  - KNN/offset は**空間平面そのものの推定**問題(rawUK が遠外挿で flat に負ける、K=4 が最適、被覆≠精度)。誤差は**面勾配のズレ**として現れ、leak-free な offset密度で部分的に予測・転移可能(exp029: K=4 LB=12.005 が転移実証)。
  - PF壊滅は**GR-typewell マッチによる深度トラッキング**問題。誤差は**seed_std(自己不一致)とdead-reckoning累積**として現れ、主軸は PF内部信号であって空間ではない。
  - 重要な非対称:**空間孤立は PF の「絶対誤差大きさ」(cata_abs AUC 0.681)には強いが、「PF-harm」(cata_harm AUC 0.548)には弱い**。一方 seed_std は harm でこそ強い(AUC 0.702)。→ **KNN-hard ≈ PF-cata_abs(本質的難地形)で重なるが、PF-cata_harm(PFが余計に壊す)は seed_std 駆動で KNN とは別**。
- **stack 上の含意**:孤立は両者で冗長(同じ offset-support 軸)。記憶 `rogii-exp019-stack`(PF+KNN 2スカラ blend で 9.50、PF悲観×KNN楽観が相殺)と整合 ── **孤立した井では PF が壊れやすく、そこを KNN/flat persistence にゲートする**のが筋。seed_std 高 AND 孤立 を flat 寄せのゲート条件にできる。

---

## 7. 留保と次の一手

**サンプルサイズ/統計の留保**:
- top40 = わずか 5.2% の井。多くの AUC の CI は広い。typewell は実質 54–57 ユニーク(記憶 `rogii-typewell-dedup`)→ pseudo-replication。孤立は grid-block bootstrap(8000ft)で生存(95%CI が0を除外)したが、group識別は多重比較で死。
- **per-group / spatial-block 推定は非転移**(group15 LOO ρ=0.11、spatial OOS 増分ゼロ)── 過去 exp024/026/030 の「空間プーリングは転移しない」と一貫。

**まだ不確実なこと**:
- confident-but-wrong 尾(22.5%, 最大harm井を含む)の **leak-free な検出器が無い**。seed_std はこれを見逃す。孤立が部分的に拾うが完全でない。**ここが残る最大の盲点。**
- tw_n_geol が PF-harm を予測する**機構が未同定**:提案された flat-GR経路(tw_grad_band)は反証された(tw_grad_band の outcome 相関 ρ=-0.010)。残差経路は不明。
- surf_roughness が cata_abs には効くが harm に効かない理由(難地形タグであって PF失敗トリガーでない)は確定。

**次の一手(優先順)**:
1. **confident-but-wrong 尾の leak-free 検出**:アンサンブルが「揃って間違う」状況を捕える指標を探す ── 例えば「単一GR-alias に過剰収束」(seed_std 低 かつ posterior が単峰だが arrival-GR と不整合)を測る新PF内部統計。これが seed_std を補完する第2軸の最有望候補。
2. **two-axis ゲート実装**:`high seed_std OR (n_within_5k≲8 AND seed_std>0)` で harm井を flag → flat persistence / KNN へ blend。記憶 stack の PF/KNN 2スカラに孤立ゲートを足す A/B。
3. **tw_n_geol の残差経路調査**:fine-layered typewell が harm を生む真の channel(flat-GR でないなら何か)を raw で特定。効けば leak-free 連続特徴として安価。
4. **追うな(dead end)**:tvt_drift, monotonicity/reversal, jag, gr_std, hull頂点, group識別, alias系, cy/surf_prox, z_range ── §2 の全交絡。これらに per-state σ / de-damp 系の過学習を重ねないこと(記憶 exp020/024/027 の非転移教訓)。

---

**一行要約**:PF壊滅井の唯一の強い leak-free 共通項は **seed_std_mean(PF自己不一致, ρ+0.55, harmでAUC0.70)**。その盲点(自信過剰で外す最大harm井22.5%)を埋める第2軸が **空間孤立(n_within_5k低=offset井支持欠如)**。surf_roughness と tw_n_geol は弱い二次特徴。「長い/動く/反転する/面を横断する」はすべて length・wander・seed_std の交絡で、追ってはならない。

(検証用ファイル: `/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp031/well_features.csv`、補助 `monotonicity.csv` / `jag_features.csv` 同ディレクトリ)