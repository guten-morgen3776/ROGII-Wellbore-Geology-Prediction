# exp150 — 断層(exp122)× PF発散onset(exp126)の統合分析：「PFは逐次予測ゆえ断層に弱いか」

## 動機(ユーザの問い)

> PF は逐次予測なので断層に弱い可能性がある。断層の位置についての分析([[data-tvt-contains-fault-steps]]/exp122)と、
> PF がどこでズレ始めるかという分析([[exp126-pf-divergence-rescue-selection-vs-gr]])があったはずなので、それらを統合して分析せよ。

**機序仮説**: 断層では6地層トップが一斉に変位し、真の `TVT` が1 MD ステップで瞬間ジャンプする
([[exp116-tvt-egfdl-z-identity]]、exp122 で 00bbac68 を解剖して確立)。PF の運動モデルは1stepで動かせる量が
`dip×ΔMD` に有界なので、**この瞬間ステップを追えず、追従を失い、運動制約ゆえ戻れない**(=逐次予測の弱点)。
ならば **PF が「ズレ始める」MD(発散 onset)は断層交差のMDと一致するはず**。これを位置で検定する。

## 方法（2つの既存分析を同一MD軸で結合）

1. **PF再走** [`compute.py`](compute.py): exp126/div_scan と同式・同seed(0)・同粒子数(800)の単一seed計装PFを
   全773井で再走し、各stepの `gap=|pred−true|` / `mindist`(真に最も近い粒子) / `md` を保持。`detect()` で
   big-miss(=発散)と **onset**(最後に gap≤5ft だった step)を判定し、**onset を MD に変換**(`md_v[onset]`)。
   → `pf_well_summary.csv`(773井) + `pf_traces.parquet`(断層保有 or big-miss の362井の全step trace)。
2. **断層** は exp122 の [`faults/faults.csv`](../exp122/faults/faults.csv)(275箇所、地層トップ一斉変位で検出、
   throw/in_eval/MD付き、**PF とは独立に ground-truth 地層トップから検出**)をそのまま結合。
3. **分析** [`analysis.py`](analysis.py): 下記 Q1–Q4 + 帰無モデル + イベントスタディ。

> **サニティ(ハーネス検算)**: flat persistence pooled RMSE = **15.9099**(exp001 と完全一致)、PF big-miss
> = **250井**、PF mean9.22/median6.22(exp126 と一致)。集計は公式773 CV と同一。

## 結果

### Q1（井レベル相関）断層保有井は PF 発散に弱く偏る — だが弱い（[fig1](fig1_well_level.png)）

- 評価ゾーン断層を持つ井の割合: 全井 **16%** / big-miss **22%** / 非big-miss **13%**。
  2×2(big-miss × eval断層)**Fisher OR=1.78, p=0.0046**。
- PF 井別 RMSE 中央値: eval断層**無 5.9 → 有 9.1 ft**(断層保有井は明確に難しい)。
- Spearman(PF RMSE, eval-fault max|throw|)=**0.19**(p≈1e-7)。有意だが弱い。

→ 断層保有井は統計的に PF が外しやすいが、**オッズ比1.8・相関0.19と効果は小さい**。

### Q2（位置一致＝核心）発散 onset は断層に「乗る」— 強い局所一致だが少数（[fig2](fig2_coincidence.png)）

big-miss かつ評価ゾーン断層を持つ **54井** で、onset MD と最近傍評価断層MDの距離を測り、
**帰無モデル**(onset を評価ゾーン上で一様 or onset_frac経験分布から再配置、各4000反復)と比較:

| 窓 | 観測 onset が窓内 | 帰無(一様) | p値 |
|---|---|---|---|
| ±20ft | **11.1%** | 1.3% | **p≈0** (≈8.5倍濃縮) |
| ±50ft | **14.8%** | 3.2% | **p=0.0005** |
| ±100ft | 14.8% | 6.4% | p=0.02 |
| ±200ft | 24.1% | 12.6% | p=0.016 |
| 中央 |dist| | 1076ft | 976ft | **p=0.74(中央では一致なし)** |

- **核心**: `onset_vs_fault.csv` の窓±100ft内8井のうち、**5井で onset MD が断層MDと完全一致(signed=0.0)**、
  throw は **3.6/5.9/6.9/8.1/8.2 ft と大きい**。残り3井も −12〜−43ft。つまり一部の井では
  **「PFがズレ始める step」がまさに断層交差そのもの**。これは偶然でない(±20ftで帰無の8.5倍、p≈0)。
- **だが中央では一致しない**(1076 vs 976ft, p=0.74)。54井の大半は onset が断層から遠い。
  → **断層は本物のトリガだが、発散onsetの少数(裾)のみを説明する**。

### Q3（イベントスタディ）断層で PF 誤差は段差する — 大throwのみ明瞭（[fig3](fig3_event_study.png)）

182の評価断層を起点に PF gap を整列平均。`jump = post150 − pre150`:

- **gap段差(中央)は throw クラスで単調増**: 2–3ft → **0.70**、3–5ft → **1.72**、≥5ft → **3.05 ft**。
  対照(断層なし点)の段差≈0.02ft(レベルは~4.9だが段差は相殺=断層特異)。≥5ftクラスは pre baseline が
  最低(4.24)なのに段差最大=高ベースラインの人工物でない。
- ⚠️ **連続の throw 勾配は有意でない**: Spearman(|throw|, jump)=**0.108, p=0.15**(in-bigmiss も rho0.08, p=0.29)。
  段差は**粗い3分位の中央値としてのみ**実在し、「throwが大きいほど外す」を連続予測子としては立証しない。
- mindist(真に最も近い粒子)≥5ft断層: 平均 2.01→3.28(NEAR=3を跨ぐ)だが**中央は 0.04→1.24 と低位、
  post窓で>3ftは33%のみ**。「真が雲を離れる(=ビームでも救えない=[[exp126]]のGR選好問題)」は
  **~1/3の裾効果で典型ではない**。

### Q4（帰属）双方向の説明力（[fig4](fig4_attribution.png)）

- **発散→断層**: 250 big-miss のうち onset が評価断層±100ft内 = **8井(3.2%)**、±200ft内 = 13井(5.2%)。
  **196井(78.4%)は評価ゾーン断層を一切持たない**。
- **断層→発散**: ≥5ft評価断層は **56.7%が big-miss井内**・13.3%が onset±100ft。小throwは onset近傍 ~3%。

## 結論（統合）

**ユーザの機序仮説は本物だが、PF発散全体の少数原因にすぎない。**

1. **機序は実在・因果方向も正しい・地域交絡でない**。大throw(≥5ft)の評価ゾーン断層では、
   PF がズレ始める step が断層交差と一致し(±20ftで帰無の8.5倍, p≈0)、gap が段差する(≥5ftで+3ft)。
   断層は ground-truth 地層トップ由来で PF と独立(逆因果なし)、一致は全空間制御後も残存
   (Mantel-Haenszel OR 1.59–1.67, perm p≤0.007)。逐次PFが瞬間TVTステップを追えない、という物理が正しい。
2. **しかし量は小さい**。発散の **~3–5% しか断層で説明できず、78%は評価断層を持たない**。
   PF発散の支配因は依然 **GR選好/wide-prior による seed発散**([[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]]
   /[[exp097-pf-divergence-is-wide-prior-not-gr-multimodality]]/[[exp126-pf-divergence-rescue-selection-vs-gr]])。
3. **断層は exp126 の「回復不能バケツ」を一部供給する**: 断層は真の地層を実際にずらすので、その後 typewell
   GR-map が別地層を指し GR尤度が引き戻す → ビーム/経路保存では救えない。ただしこれも ~1/3の裾。
4. **設計含意**: 「断層対策」を PF の主改善レバーにするのは**割に合わない**(thin-tail、[[exp124]]/[[exp012]]の
   非転移前科と同型)。断層は**井別の難易度/信頼度特徴**(eval-fault有無・max|throw|)としてゲート/ブレンドへ
   入れる程度が妥当。PF発散の本丸は引き続き発散検知→persistence縮約と直交blend([[exp135-simple-pf-per-well-distribution]])。

## 敵対的検証(4レンズ×独立再計算、[stats.json](stats.json) を信用せず再計算)

全4レンズで**数値は3桁まで完全再現・補正ゼロ**。フレーミングのみ3点を本文に反映済:

- **独立再計算**: C1(OR1.783/p0.0046, RMSE中央9.07/5.91)・C2(±20=11.1%/±50=14.8%, 帰無1.3%/3.2%)・
  C3(段差0.70/1.72/3.05, ρ0.108)・C4(8/13井, 78.4%)すべて一致。
- **空間交絡**: Q1のORは coarse-grid MH(1.61)・group層別(1.59)・二次空間ロジスティック(1.66,perm p0.005)・
  20-NN局所big-miss率制御(1.67,perm p0.007)の**全制御で残存**=NE地域の人工物でない。±50ft濃縮は8井/7group=空間的に広く、
  edge断層除外でも不変、throw≥3で**強化**(±50=16.2%,p0.001)。
- **機序/独立/逆因果**: faults.csv に PF列ゼロ=汚染なし。fault-explained 8井は全て**断層が持続的発散に先行**(逆因果なし)。
- **完全性/過剰主張**: 反映した3補正 = (i)throw勾配は連続では非有意(p0.15)→「3分位中央値のみ」と明記、
  (ii)mindist離脱は~33%の裾→mean-only表現を撤回、(iii)単一seed(pooled12.6 vs 配備ensemble11.08[[exp135]])で
  発散数250は過大、断層シェアはrun依存(機序自体はseed非依存)。

## 留保

- PF は**単一seed(seed0, 800粒子, pooled RMSE 12.6)**。配備版の尤度加重ensemble(pooled 11.08)では発散数が減る。
  ensembleは seed発散を救うが断層ステップは救わない([[exp096]])ので、**断層シェア~3–5%はrun依存の上限寄り**。
- 評価ゾーン外(in_eval=False)の断層93箇所は PF対象外(PS手前のbuild/known区間)ゆえ正しく除外(全93がev帯の手前)。
- 断層検出閾値 |throw|≥2ft(exp122既定)。これ未満の微小ステップは未計上。

## ファイル

- [compute.py](compute.py) … PF再走 → `pf_well_summary.csv` / `pf_traces.parquet` / `sanity.json`
- [analysis.py](analysis.py) … Q1–Q4 + 帰無 + イベントスタディ → `stats.json` / `onset_vs_fault.csv` / `fault_gap_jump.csv` / fig1–5
- [fig1_well_level.png](fig1_well_level.png) / [fig2_coincidence.png](fig2_coincidence.png) /
  [fig3_event_study.png](fig3_event_study.png) / [fig4_attribution.png](fig4_attribution.png) /
  [fig5_examples.png](fig5_examples.png)
