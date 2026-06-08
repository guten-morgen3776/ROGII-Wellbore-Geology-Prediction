# PF壊滅井の共通項 — 全データモダリティ横断調査(多エージェント検証)

> 問い: PF壊滅井に共通するものは何か。GR/PF内部だけでなく、軌道幾何・空間配置・地層サーフェス・
> typewell構造・TVT真値ダイナミクス、何でもよいので共通項を探す。
>
> 方法: 64特徴の per-well 表([extract_features.py](extract_features.py)→[well_features.csv](well_features.csv))を作り、
> **8レンズ並列探索 → 16候補を交絡統制つきで敵対検証 → 統合 → 完全性クリティック**(26エージェント, 965kトークン)。
> 生ログ: [_wf_synthesis.md](_wf_synthesis.md) / [_wf_critic.md](_wf_critic.md)。独立再現: [verify_blocks.py](verify_blocks.py)。
> **鉄則**: raw相関ではなく **length(井長n)と wander(rmse_pers=本質的難易度)を統制した後に残る効果のみ「確定」**とする。

---

## 0. 一行要約

PF壊滅井の**唯一の強い leak-free 共通項は seed_std(PFシード自己不一致, ρ+0.55)**。それを補う弱い第2〜4軸が
**①空間孤立(近傍offset井が少ない)②地質ブロック(壊滅井は地理的にクラスタする・孤立とは別軸)③typewell細分層数④地層面の粗さ(断層/うねり)**。
**「長い/大きく動く/反転する/地層面を横断する」はすべて length・wander・persistence baseline の交絡で、追ってはならない。**

---

## 1. 2つの壊滅定義を分離する(本調査の背骨)

| 定義 | 中身 | rmse_pers中央値 | seed_std中央値 | 意味 |
|---|---|---|---|---|
| **cata_abs** = top40 sse_pf | pooled(11.08)を支配(全SSEの52%) | **20.2** | 1.9 | 半数は「本質的に難しいだけで PF は persistence に勝つ」=PFの罪ではない |
| **cata_harm** = top40 sse_excess (gain<0) | PFが flat保持より悪化させた井 | **10.5**(母集団並) | **2.9** | **「PF壊滅」の本来の標的**。大人しい井でPFが余計なことをする |

両定義の重なりは 23/40 のみ。**だから「壊滅=長い/動く」と一括りにすると誤る** — 動きを統制すると別物が見える。

---

## 2. 確定した共通項(length & wander 統制後に残る独立形質)

| 形質 | モダリティ | 効果量(統制後) | どちらの定義 | leak-free |
|---|---|---|---|---|
| **① seed_std_mean / post_std_max**(PFシード自己不一致) | PF内部 | partial ρ(log_sse)=**+0.539**(n+pers+span+xy+drift統制後)。OLS β=+0.281(t=13.6)、11因子同時統制でも残差 r=+0.227 | **両方**(harmで最強 AUC0.70) | **yes**(PF実行のみ・truth不要) |
| **② 空間孤立**(n_within_5k 低 / nn5_dist 高) | 空間 | partial ρ(log_mse)=**−0.092**(n+pers+seed_std統制後)。length交絡でない(n_within_5kとnのcorr=−0.09)、全length/wander三分位で生存 | abs AUC0.68 / harm(top40 excess) AUC**0.64** | **yes**(centroid幾何のみ) |
| **③ 地質ブロック**(壊滅井の空間クラスタ) | 空間+地質 | 近傍同種率 0.115 vs base 0.052、**置換 p=0.003、孤立度で層化しても p=0.024**(独立再現済)。**②孤立とは別軸** | **両方**(abs/harm共に) | **yes**(centroid+typewell署名) |
| **④ tw_n_geol**(typewell細分層数 ≥10) | typewell | partial ρ(log_excess)=**+0.094**(フル統制後)。leak-free多変量で +0.014 OOF AUC、harmで2位 | **harm のみ**(AUC0.58) | **yes**(Geologyラベル数) |
| **⑤ surf_roughness**(断層/うねり代理) | 地層面 | partial ρ(log_sse_pf)=**+0.077**(6統制後)。OLS β=+0.096(t=3.1) | **abs のみ**(AUC0.61)。harmでは消失 | **yes**(面depthの線形残差std) |

**強さは圧倒的に①が首位**(β 0.28 vs 他 0.08–0.10、3〜4倍)。②〜⑤は「弱いが本物の独立残差」=二次特徴。

### ★ ①の致命的盲点 — confident-but-wrong 尾
harm井の **22.5%(9/40)が母集団中央値未満の seed_std** を持つ「自信過剰で外す」尾。しかもこの尾に**最大の harm 井**が集中:

| wid | seed_std | gain | n_within_5k | 性質 |
|---|---|---|---|---|
| `70e1788b` | 0.89 | **−30.8**(全harm最大) | 6 | アンサンブルが揃って誤track |
| `a4f989c2` | ≈0.00 | −24.2 | 7 | seed_std完全に見逃す |
| `113011eb` | 0.71 | −23.7 | 10 | 同上 |

→ **seed_std はランク予測子として強いが、ハードゲートには使えない(recall~0.5、precision 0.08)**。この尾を部分的に拾うのが **②空間孤立**(尾の井は n_within_5k 4–10 で孤立)。だが完全な検出器は存在しない=**残る最大の盲点**。

---

## 3. 交絡だったもの(=共通項に見えるが、追ってはならない)

raw では効くが length / wander / seed_std を統制すると崩壊したもの。**ここが本調査の最重要産物**(無駄な探索を防ぐ):

| 一見の共通項 | 実体 | 統制後 |
|---|---|---|
| **長さ**(md_eval_span, xy_len, frac_eval, z_range_eval) | **機械的SSE膨張**。sse_pf は長井ほど点が多く算術的に大きい | log分解で n は分散の **5.8%** しか説明せず、per-point MSE が 94.4%。最長40井のうち壊滅は3/40のみ。per-point では ρ≈0 |
| **tvt_drift / 大きな変位** | **wander(rmse_pers)** & **LABEL** | drift は rmse_pers を4倍膨らませる(PFは勝つ)。ρ(−gain)−0.49 → 統制後 **+0.086(符号反転)**。drift多いほど僅かにPF負け |
| **monotonicity / 反転動作**(「反転すると巻き戻せない」) | **persistence baseline の強弱** & **LABEL** | ρ(−gain)−0.31 → rmse_pers統制で −0.05(NS) → seed_std追加で −0.003(死)。**rmse_pf との相関は −0.004 ≒ 0**=PF挙動の差ではない |
| **GRエイリアシング系**(alias_modes, alias_frac, tw_gr_autocorr, tw_grad_band) | **静的指標は壊滅を分離しない** | 全AUC 0.43–0.56。easy井と壊滅井で候補GRマッチ領域数同一、truth が候補内100%(両群)。**非識別性は静的typewell指標では測れず、PFのseed_stdにのみ現れる** |
| **gr_std_eval**(eval GRノイズ) | **wander交絡**(lengthではない) | per-point MSE で ρ=−0.033(符号逆)。binary尾に弱信号(AUC0.62)のみ |
| **n_surf_crossed_eval**(eval内で面横断) | **vertical wander(tvt_drift)の代理** | tvt_drift統制で p=0.26(NS)。harmで AUC0.49=null、横断井は PFが勝つ(gain+3.2) |
| **convex-hull頂点** | **外れ値2井 + cx東西勾配**(孤立とは別物) | 中央値 7.3 vs 5.6、on_hull AUC0.54。harmで死 |
| **空間誤差自己相関**(neighbor-mean of sse) | **LABEL + per-well交絡の空間像** | Moran's I 0.12 → seed_std統制で 0.06。**honest OOS で増分ゼロ**(RMSE 0.5421→0.5428)=転移しない |
| **typewell_group identity**(最悪群15) | **多重比較 + per-group推定の非転移** | in-sample では群15が harm-SSE 12%だが、**honest LOO ρ=0.11≒0**。連続な tw_n_geol に置換せよ |
| **jag/max_rate, seed_std/pers比, regional cy** | LABEL / leaky分母 / 拡散2D位置 | いずれも統制 or spatial-block CV で崩壊 |

> 注: MD刻みは eval帯で**一定1ft**(サンプリング由来の provenance quirk は無し=ruled out)。

---

## 4. 統合シグネチャ(目的別2プロファイル)

### A. PFが本当に壊す井(cata_harm)── 修正・ゲートの標的
```
□ seed_std_mean 高い (≳2.0、母集団中央値1.30の~2倍)        [一次・最強]
□ 【補完】空間孤立 n_within_5k ≲ 8                          [seed_std低の自信過剰尾を拾う]
□ 地質ブロック内に居る(近傍に他のharm井)                   [孤立と独立・第3軸]
□ tw_n_geol ≥ 10(typewell細分・深い)                       [弱い加点]
□ wander は母集団並み(rmse_pers~10.5)= 大人しい井でPFが動きを捏造
```
判定: **high seed_std OR (孤立/ブロック)**。ただし two-axis でも recall~0.75 / precision~0.08 でハードゲート不可(クリティック実測)。

### B. pooled SSE を支配する井(cata_abs)── CV/LB内訳の理解用
```
□ rmse_pers 高い(~20、本質的に難しい)── 多くは PF が勝っている(罪なし)
□ seed_std 高い / 空間孤立(AUC0.68) / surf_roughness 高い(AUC0.61) / 地質ブロック
```
**含意**: 修正で稼げるのは **A(PFが余計なことをする井)**であって、B の本質的難井ではない。

---

## 5. メカニズム ── なぜ PF が外すのか(動きの「量」でなく「追えるか」)

3つの失敗モード:
1. **非識別性 / マルチモーダル(seed_std 高、harmの主軸)**: シードが不一致→posterior多峰→選ばれるtrackが恣意的→大誤差。**ただし非識別性は「静的なtypewell GRのエイリアシング」では測れない**(§3で反証)。**その井の実際のGR系列が状態を pin できるか**という動的性質で、PFのseed_stdにのみ現れる。
2. **自信過剰な dead-reckoning(seed_std 低の confident-but-wrong 尾, 22.5%)**: アンサンブルが**揃って誤ったtrackにロック**しドリフト累積。persistence にすら負ける。`70e1788b`(seed_std0.89, gain−30.8)が典型。**空間孤立**(offset支持欠如で誤シード面を共有)が部分的シグナル。※クリティック反証: 「known-zoneのdriftに早期コミット」説は不支持(これらの井は known-zone 勾配がほぼflat)=機構の詳細は未同定。
3. **GR盲目の動き(弱)**: 真TVTがGR局所平坦区間を動くとPFは更新信号を得ず stale drift。partial ρ −0.19 で seed_std から僅かに独立だが弱い。

---

## 6. offset_KNN との関係(空間孤立という共通土台)

- **共通項=空間孤立(offset井支持の欠如)**。n_within_5k 低は PF壊滅(特に confident-but-wrong 尾)にも、KNN/offset-UK系(記憶 [[rogii-exp028-rawuk-rootcause]]/[[rogii-exp029-interp-extrap-k]] の rawUK overshoot)にも現れ、**同一の上流原因「近傍offset少→外挿→dip過外挿」を共有**。
- **distinct**: KNN/offset は**空間平面の推定**問題で誤差=面勾配ズレ、leak-free に予測・転移可(exp029 K=4 LB転移実証)。PF壊滅は**GR深度トラッキング**問題で主軸は PF内部の seed_std。
- **非対称**: 空間孤立は PF の**絶対誤差(cata_abs AUC0.68)**に強いが、**harm**には中程度(top40 excess AUC0.64)。seed_std は harm でこそ強い(0.70)。→ **KNN-hard ≈ PF-cata_abs(本質的難地形)で重なり、PF-cata_harm は seed_std 駆動で別**。
- **stack含意**: 孤立は両者で冗長(同じoffset-support軸)。記憶 [[rogii-exp019-stack]] と整合 → **孤立 AND seed_std高 の井を flat persistence / KNN へ寄せるゲート**が筋。

---

## 7. クリティックによる統合レポートの訂正(重要)

| 統合レポートの主張 | 訂正 |
|---|---|
| 「極端壊滅井は空間的に**散在**、単一の悪ブロックではない(p=0.95)」 | **誤り**。検出力の無いペア距離統計だった。近傍同種率の置換検定では **クラスタする(p=0.003)、孤立度で層化しても生存(p=0.024)**=**地質ブロックは第3の独立軸**(§2③、独立再現済) |
| 「孤立は harm に弱い(AUC0.548)」 | gain<0の187井で測った数字。**top40 sse_excess(本来のcata_harm定義)では AUC0.64**。seed_std(0.70)と apples-to-apples ではそれほど弱くない |
| 「機構#2=known-zoneのdriftに早期コミット」 | 不支持。confident-but-wrong井は known-zone勾配がほぼflat。**この尾の leak-free検出器は依然不在** |

代表ブロック(typewell署名を共有=同一地質ブロックの証拠):
- **Block1** ~(3.035M,1.094M): `1b1eba53,4c2208f5,57f05c51,7850c72e`。**非孤立**(n_within_5k 10–12)・surf_rough 高(15–24)・多くgain>0=**本質的に急峻/粗い地質ブロック**。layer_thick_med が 52.7/52.7, 134.5/134.5 とペアで一致。
- **Block2** ~(2.888M,1.011M): `84c3b497,b3388334,fb03ae90`。**孤立**(n_within_5k 5)・多くgain<0=**PF harm**。layer_thick_med 全て 61.0 で一致。

---

## 8. 留保と次の一手

**留保**: top40=全井の5.2%、多くのAUCのCIは広い。typewellは実質54–57ユニーク([[rogii-typewell-dedup]])で pseudo-replication。**per-group/spatial推定は非転移**(過去 exp024/026/030 と一貫)。

**まだ不確実**: ①confident-but-wrong尾(最大harm井含む)の **leak-free検出器が無い**(残る最大の盲点)。②tw_n_geol が harm を生む**機構が未同定**(flat-GR経路は反証)。

**次の一手(優先順)**:
1. **confident-but-wrong尾の leak-free検出**: 「アンサンブルが揃って間違う」(seed_std低・posterior単峰だが arrival-GR と不整合)を捕える新PF内部統計。seed_std を補完する第2軸の最有望候補。
2. **地質ブロック特徴の構築**(クリティック推奨の最高価値プローブ): centroid XY(~5000ft)× typewell署名(tvt-span+layer厚)でクラスタリングし、孤立度を統制してブロック膜性 vs log_sse を検定。leak-free・転移安全な第3軸になりうる(Block1の非孤立壊滅井は seed_std/孤立では拾えない)。
3. **two-axis/ブロックaware ゲートの A/B**: `seed_std高 OR 孤立 OR ブロック` で flag → flat/KNN へ blend。stack の PF/KNN 2スカラに足す。
4. **追うな(dead end)**: §3 の全交絡(length/drift/monotonicity/reversal/jag/gr_std/hull/group-id/cy/alias系)。per-state σ や de-damp の過学習を重ねないこと([[rogii-exp020-dpf-plan]]/[[rogii-exp024-uk-variance]] の非転移教訓)。

## ファイル
| file | 役割 |
|---|---|
| [extract_features.py](extract_features.py) → [well_features.csv](well_features.csv) | 全モダリティ64特徴の per-well 抽出(773井) |
| [verify_blocks.py](verify_blocks.py) | 地質ブロック軸(空間クラスタ生存)の独立再現 |
| [_wf_synthesis.md](_wf_synthesis.md) / [_wf_critic.md](_wf_critic.md) | 多エージェント統合レポート / 完全性クリティック生ログ |
