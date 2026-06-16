# exp068 — 地層ラベルを考慮した GR の説明力(oracle ラベル / 近傍井ラベル)

🔬 **分析/可視化 exp**(スコア提出でなく説明力の定量化)。[exp066](../exp066/README.md)/[exp067](../exp067/README.md) の続き。
ドメイン知識: [gr_geology_domain_knowledge.md](gr_geology_domain_knowledge.md)。

## 0. 動機(ユーザー依頼)

> GR 単体の説明力は近傍井の幾何関係に比べ弱いと分かった([exp066](../exp066/README.md)/[exp067](../exp067/README.md))。
> では **地層ラベルも考慮した GR の説明力**を、ドメイン知識を使って検証してほしい。
> また実予測では **その坑道の地層ラベルは使えない** ので、**近傍井の地層ラベル**を使った時の説明力も検証してほしい。

ドメイン知識の示唆: GR 絶対値は岩相と非単射(Eagle Ford の U 異常 / 砂岩のカリ長石)だが、**層ラベル × GR(微分)の
交互作用**・**層内ロバスト正規化(U補正)**・**層境界**を使えば WHICH/WHEN が読めるかもしれない。

## 1. 鍵となる構造的事実(Part1, grounding)

地層ラベル = 各点のビット subsea 高度 Z が、地層トップ列(ANCC..BUDA, subsea)のどの区間にいるか。

- **地層別 GR はドメイン知識と整合**(Buda 40 低 / Eagle Ford-L 89 高 / Austin Chalk 中)だが **分布の重なりが大きい**
  (fig_geo1a)= GR 値で地層を一意に分けられない。
- ★**評価ゾーンは geosteer により 93% が単一地層、88% が EGFDL(目標貯留層 Eagle Ford Lower)に収まる**(fig_geo1b)。
  ⇒ **地層ラベルは評価ゾーンでほぼ一定 = 条件付けの余地がほぼ無い**。
- **大移動(WHEN)は地層境界の近くではない**: 境界まで中央 **2947ft**、<200ft はわずか **2%**(fig_geo1c)。
  = 評価ゾーンの TVT 変化は **単一地層内のドリフト**であって岩相境界イベントではない。
- 補足: EGFDL 内の per-well `corr(GR, TVT)= −0.06`(= 目標層の中で GR は aliased。ドメインの「U異常」と整合)。

## 2. 地層ラベルを考慮した GR の WHICH 説明力(Part2, 教師あり GBDT, honest GroupKFold54群)

ΔTVT(=WHICH, PS基準)を回帰し OOF R² を比較(384万点中 32万点サブサンプル)。

| 特徴セット | **OOF R²** | 含意 |
|---|---|---|
| GR(純: 平滑GR・多スケールΔGR・|ΔGR|・井内正規化) | **−1.6%** | GR 単体は WHICH 説明ゼロ(exp066 と整合) |
| **GR + 地層(oracle)**(ラベル + 層内正規化GR=U補正) | **−0.6%** | ★地層を考慮しても GR は効かない |
| **GR + 地層(近傍)**(近傍トップ内挿で推定ラベル) | **−0.7%** | ★運用(近傍ラベル)でも同じく効かない |
| 地層ラベルのみ(oracle) | 1.2% | ラベル単体は ~1%(境界跨ぎの少数井のみ) |
| **近傍構造(幾何, PS基準相対深度)** | **36.3%** | ★WHICH を運ぶのは連続的な構造(=exp067 幾何) |
| GR + 近傍構造 | 36.2% | GR は幾何に上乗せ ≈0(僅か悪化) |

⇒ **地層ラベルを考慮しても GR の WHICH 説明力は ≈0(oracle でも近傍でも)**。WHICH を説明するのは
**地層ラベル(離散)でなく近傍の連続的『構造(相対深度)』= 幾何**(36%)。

## 3. 地層ラベルを考慮した GR の WHEN 説明力(Part3, 大移動検出 AUC, W=64ft)

| 予測器 | **AUC** | 含意 |
|---|---|---|
| plain \|ΔGR平滑\| | **0.630** | exp050 の GR-WHEN |
| **地層内正規化 \|ΔGR\|(oracle, U補正)** | **0.630** | ★plain と完全同一 |
| 地層境界への近さ | 0.533 | ほぼコイン(移動は境界で起きない) |
| 幾何 \|ΔRsurf_nbr − Δz\|(参照, exp067) | **0.807** | WHEN は幾何が最強 |

⇒ **地層内正規化は plain GR と同一 AUC**。理由は明快 — 評価ゾーンは単一地層なので層内正規化は
**定数スケール変換**=順位を変えず AUC 不変。**地層ラベルは WHEN も改善しない**。WHEN は幾何(0.81)が依然最強。

## 4. 結論(ユーザー2問への答え)

1. **地層ラベルを考慮しても GR の説明力は上がらない** — WHICH ≈0%(GR純 −1.6% → GR+地層 −0.6%)、
   WHEN 0.63(plain=層内正規化)。
2. **近傍井の地層ラベルを使っても同じ**(WHICH −0.7%)。近傍ラベルの推定精度は 0.92 と高いが、それは
   **大半が EGFDL(多数派)だから当たるだけ**で、「EGFDL である」は全井共通=WHICH を分けない。
3. **なぜか**: ドリラーは目標層(EGFDL)に留まるよう geosteer する → **評価ゾーンは構造上ほぼ単一地層**。
   その結果 (a) 地層ラベルは評価ゾーンで一定で条件付けの余地が無く、(b) その目標層内で GR は aliased
   (Eagle Ford の U 異常)、(c) 層内正規化は定数スケールで AUC 不変、(d) 移動は境界イベントでない。
   ドメイン知識の「層×微分の交互作用」「層内正規化」「層境界」は **landing/build 区間では有効でも、
   予測対象の lateral 評価ゾーンでは効かない**。
4. **WHICH/WHEN を運ぶのは地層ラベル(離散)でなく近傍井の連続的な構造**(WHICH 幾何 36% / WHEN 幾何 0.81)。
   地層ラベルはその構造の lossy な離散化で、評価ゾーンでは変動すらしない。

→ exp066「WHICH は幾何で GR でない」/ exp067「幾何=局所構造(WHICH)+大域 dip(WHEN)」に、
**『地層ラベルを足しても GR は救われない(geosteer で評価ゾーンが単一地層だから)』** を追加。
スコアの伸びしろは依然 **近傍井の連続構造**([[rogii-key-lever-offset-well]])で、地層ラベル特徴は脇役。

**位置づけ**: 情報量(R²/AUC)の測定で stack 寄与は別(結合器不変性 [[rogii-exp034-refined-stack]])。
GR 以外のログ(CALI/DT/RHOB/RT, ドメイン§7)は本データに無く検証不能。

## 5. 出力ファイル

- `geo_common.py`(地層ラベル/近傍トップ内挿) / `part1_grounding.py` / `part2_geology_aware_gr.py` / `part3_when_geology.py`
- `fig_geo1_grounding.png`(地層別GR・単一地層・境界距離) / `fig_geo2_which_ablation.png`(WHICH R² 棒) / `fig_geo3_when.png`(WHEN AUC 棒)
- `metrics_grounding.csv` / `metrics_geo_which.csv` / `metrics_geo_when.csv`
- 実行: `python3 EXP/exp068/part1_grounding.py` → `part2_geology_aware_gr.py`(~30s)→ `part3_when_geology.py`(~23s)。
  exp066 の `cache_v1.npz` を利用(無ければ先に `python3 EXP/exp066/loader.py`)。
