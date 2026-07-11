# Writeup要約③: 「SEGN — Autoregressive Cost-Map View of TVT」

> **対象**: [segn_cost_map_tvt.md](segn_cost_map_tvt.md)（Project Writeup, 2026-07-07, Vishal Kishore @kishorevishal）
> **種別**: writeup の**忠実な日本語要約**（原文の数値・主張をそのまま保持。評価・照合・我々のEXPとの突き合わせは入れない）。
> 私のEXP知見との照合・新知見調査は [investigation_segn_cost_map_tvt_ja.md](investigation_segn_cost_map_tvt_ja.md) を参照。
> **報告 public LB: 6.1 RMSE**（作成者環境）。

---

## この writeup は何か(1段落)

Kaggle「ROGII Wellbore Geology Prediction」で、TVT を**単一値の回帰でなくコストマップ上のマッチング問題**として扱う自作システム **SEGN(Structured Energy Geosteering Network)** の設計・実験ノート。各測定深度で候補 TVT を採点したコストマップ `C_t(z)` を作り、それを分布 `p_t(z)=softmax(−C)` に変換して**事後平均でデコード**する。中心的な診断の問いは終始一貫して「**誤差は証拠(evidence)から来るのか、証拠の読み出し(decode)から来るのか**」。9系統の施策を CV と public slice の二軸で検証し、最終的に「主要な残差は shape でなく **level/gain 較正**」「その gain は test 時特徴から見えない(情報律速)」という結論に至る。提出は SEGN と公開成果物(sp45/fleongg)の外部ブレンドで public **6.1**。

## 中心的貢献(1文)

TVT 予測を**候補 TVT 上のコスト関数 `C_t(z)` の学習**として定式化し、証拠(evidence)・読み出し(decode)・アンカー漂流(anchor drift)・レベル/ゲイン較正(level/gain calibration)の**4つの失敗モードを分離**して、残る本質的壁が「井ごとの gain/level 較正であり、それは test 時特徴から見えない情報限界」であることを定量的に境界づけた点。

## SEGN の数学的定式化(原文の量)

| 概念 | 式 / 量 | 意味 |
|---|---|---|
| 候補 TVT グリッド | z ∈ Z | 各深度で単一値でなく多数候補を持つ |
| コストマップ | C_t(z) | 候補 z のコスト。低いほど確信 |
| 事後分布 | p_t(z)=exp(−C_t(z))/Σexp(−C) | コストを確率様分布へ |
| 平均デコード | ẑ_t=Σ p_t(z)·z | 事後平均。mode/soft より振幅収縮が小 |
| モードデコード | ẑ_t=argmin_z C_t(z) | 最安候補。自己相似 GR 区間で脆い |
| アンカー相対 offset | Δ_t=z_t−z_anchor | TVT を直近の信頼アンカーからの相対で予測。誤アンカー→再帰漂流 |
| ゲイン補正 | z=z_anchor+g·Δ̂_t+b | 乗法的 under-scaling を捕捉。bias だけでは不足 |
| affine 診断 | z=α+β·ẑ_t+γ·h_t | 残差が level/gain/horizon drift のどれかを検定 |
| エントロピー / 谷の鋭さ | H_t=−Σ p log p, sharpness≈1/H | コストマップの不確実性・確信度 |
| デコード不一致 | d_t=\|ẑ_mean−ẑ_mode\| | 大きい=曖昧/自己相似区間のフラグ |

---

## 評価プロトコル

- 数値は主に **leave-well-out CV の dTVT RMSE(ft)**。単一井の結果は最終証拠でなく診断扱い。
- 二軸で追跡: **local CV** と **public leaderboard slice(test の約24%)**。
- **CV は改善するが public を悪化させる変更 = 自分の検証への過学習**として扱う(→ public を信じる)。

---

## 施策サマリ(原文 Table)

| # | 施策 | 状態 | 主要結果 | 教訓 |
|---|---|---|---|---|
| 0 | 大域系列アラインでなく自己回帰(AR)化 | 採用 | chunked trunk **5.8** vs full-sequence warp **8.0** | 全系列アラインは井別 scale が不定で不利 |
| 1 | コストマップ evidence-fusion trunk | 中核採用 | shape は追えるが深部で level が **−27〜−35ft** ズレ | backbone は正しく、level 較正が誤り |
| 2 | チャネル別 evidence 監査 | 採用+刈込 | 5枠中 **2枠**だけが良く localize | 鋭くする ch と coverage だけの ch がある |
| 3 | soft/mode/mean/DP デコード | mean 採用 | 同trunk で **15.17→11.36** | mean デコードが振幅回復に優れる |
| 4 | アンカー再基準化 + previous_delta 修正 | 出荷 | oracle アンカー **2.67–4.70** vs 実配備 **7.01–13.57** | アンカー漂流が主要な再帰誤差 |
| 5 | K仮説アンカー選択 | 構築(未出荷) | oracle **3.84** / true-anchor 4.13 / baseline 8.43 | 機序は有効だが selector の学習ノイズ不整合で配備悪化 |
| 6 | CRPS 分布損失 | 却下 | 配備 **6.7→7.1** | fusion を1chに崩壊させた |
| 7 | 地層面 + XGBoost | 却下 | 約 **12** vs SEGN 約 6.7 | 面回帰は log マッチ証拠を捨てる |
| 8 | 外部アンサンブルブレンド | 床近く採用 | **6.965→6.516**(SEGN 重み増) | SEGN が脱相関メンバー |

---

## 肯定的に採用された手法・測定

### 自己回帰(AR)化(施策0)
- 公開系の多く(full-sequence DP/Viterbi、beam、最適輸送、大域 warp)は **warp の scale を知る必要**があるが、本問題では **scale が井別に同定不能**。
- **中核所見**: 予測↔真の移動の**方向相関は強い(0.93–0.97)が、必要な倍率 multiplier が 1.05×〜6.55× と大きくばらつく**。局所 evidence はこの倍率を確実に選べない。
- 結果: full-sequence DP/Viterbi デコード **~8.0** vs chunked AR trunk **~5.8** → AR を採用。
- トレードオフ: AR は実配備プロトコル(prefix だけ既知、将来 TVT を再帰予測)と一致するが、**アンカー漂流**(誤アンカーが次の特徴を汚し累積誤差)を生む。

### コストマップ evidence fusion(施策1)
- 支持の厚い区間では谷が真曲線に整合しデコードはほぼ自由。難区間では**shape は正しく追うが谷全体が 27–35ft シフト**。
- 主結論: trunk は有用な shape を学習済。支配的失敗は **shape でなく level/較正**。

### チャネル監査(施策2)
- 5 fusion ch を個別監査。明確に有用な 2 ch = **bilinear(TCN×typewell 相互作用)** と **multi-head cosine matching**(鋭く良 localize)。弱い ch は diffuse/縞状で coverage のみ寄与。
- 教訓: 全 ch を等信頼すべきでない。fusion は**連続的な trust を学習**すべき(ハードルール禁止)。

### デコード実験(施策3)
- soft/mode デコードは移動を圧縮し実ピークを undershoot(診断 RMSE **15.17**)。読み出しだけ事後平均に替えると同trunk で **15.17→11.36**(evidence 不変の大利得)。
- DP デコードは却下: 階段状軌道、自己相似の誤 evidence にハードコミット、真 cutoff 診断で flat アンカーより約 **6ft 悪い**。→ mean 採用、DP は局所的に魅力的でも禁止。

### アンカー漂流と修正(施策4)
- アンカー相対座標が長区間の droop を生む。`previous_delta` の train/eval skew が再帰特徴を不整合化(学習時と推論時で別特徴)。両者が **誤アンカー→誤特徴→次予測悪化→漂流**のフィードバックループを形成。
- 診断: oracle アンカー(0.90 cutoff)**2.67–4.70** vs 実配備(0.60 cutoff)**7.01–13.57**。誤差の多くは trunk が無用なのでなく再帰漂流由来。

### K仮説アンカー選択(施策5)
- 1 アンカーでなく **K 個の候補アンカーを持ち selector で選ぶ**。oracle K選択 **3.84** / true 単一アンカー 4.13 / baseline 8.43。**oracle K選択は true 単一アンカーすら上回る**(複数候補が局所的にヘッジ)。
- 未出荷の理由: 実 selector はチャンス以上だが提出を悪化。**学習時ノイズが実推論時のアンカー誤差と不一致**。機序は有効・放棄せず、negative sampling/ノイズモデル改善まで保留。

### 学習した soft routing(施策13.6 / needle表)
- ハンドメイドの井バケツは不使用。fusion gate が**谷の鋭さ・matcher 確信度・アンカー以遠距離・局所 evidence 品質**から連続 trust を学習。clean-log 井は matching ch に、noisy 井は spatial/base prior に自然に寄る。ハード if/else routing は悪化(oracle hard source 5.71 → learned soft **5.13**)。

---

## 否定された実験(negative results)

- **CRPS 分布損失(施策6)**: 局所診断は改善だが配備 **6.7→7.1** 悪化。原因は **fusion 重み崩壊**(costmix ch 37%→71%、extra MLP ch 21.4%→5.2%)。見かけの鋭さを報酬に evidence 多様性を削った → 却下。
- **地層面 + XGBoost(施策7)**: 面回帰 ~12 vs SEGN ~6.7。gamma-ray マッチ証拠を捨てるため → clean rejection。
- **DP デコード**: 上記(階段状・自己相似ハードコミット・flat より約6ft悪)。
- **soft/mode デコード**: 振幅圧縮で undershoot(15.17)。
- **bias-only 補正**: 6.24→**8.31**(誤差は加法 bias でなく乗法 gain/level)。
- **ハード if/else routing**: 学習 soft trust に負ける。

---

## 主要データ知見

### 13.1 最大誤差は shape でなく level/gain
| 補正 | before | after |
|---|---|---|
| oracle affine 補正(難井 tail) | 6.24 | **2.44** |
| bias-only 補正 | 6.24 | **8.31** |

誤差は単純加法 bias でなく主に**乗法 gain/level**。ただし**必要 gain は test 時特徴から見えない**(最良でも相関 **r=−0.107**)= モデル技術不足でなく**ハードな情報限界**。

### 13.2 prefix-fit 回帰が系統的 under-scaling を示す
| 量 | 値 |
|---|---|
| slope(予測 vs 真 offset) | **0.735** |
| bias | −0.34 ft |
| RMSE | 4.92 |
| 相関 | 0.889 |

方向はほぼ正しいが**系統的に移動を under-scale**。近似補正で約 **1.36×** の scaling が必要。

### 13.3 誤差は難区間に集中
アンカー近傍の易区間はほぼ解決済。残差は**遠方・発散・深部・自己相似 GR 区間**に集中。必要補正が**井別**のため単一大域補正では解けない。

### 13.4 gamma-ray マッチは見かけより弱い
| 診断 | 結果 |
|---|---|
| GR–typewell NCC top-1 | **12.4%**(ランダムの約15倍) |
| GR–typewell NCC top-5 | チャンスへ低下 |
| GR–typewell W1 top-1 | 3.3%(約4倍) |
| 方向符号一致 | 54.6% vs 50% |

GR に信号はあるが**強く自己相似で偽マッチを容易に生む** → ハード DP コミットが失敗する理由。

### 13.5 public slice はしばしば local CV と食い違う
一部の案(CRPS、近傍寄り)は local CV 改善だが board 悪化。**CV と public が食い違えば public を信じる**。local 検証は gameable なので、変更は両軸を通過して初めて信頼。

### 13.6 井別 routing は手書きでなく学習すべき
手書きバケツ不使用。fusion gate が谷の鋭さ・matcher 確信・アンカー以遠距離・局所 evidence 品質から連続 trust を学習。ハード routing は悪化。

---

## モデル不確実性

- 2つのネイティブ信頼信号: **谷の鋭さ(sharp=確信/diffuse=不確実)** と **デコード不一致 \|mean−mode\|(大=難区間、深部/発散/自己相似)**。
- **重要な限界**: これらは「精度が低い場所」は示すが「**系統的に誤っている場所**」は確実に示さない。主要残差の **level/gain drift はこれら不確実性信号にほぼ不可視**。
- CRPS は真の分布較正の試みだったが ch 多様性を崩壊させ失敗 → 守れない較正区間は提示しない。

---

## 外部アンサンブルブレンド(施策8)

- 最終ブレンド = **SEGN + sp45 + fleongg**(sp45/fleongg は公開成果物、出力レベルで無改変使用)。

| SEGN 重み | public score |
|---|---|
| 0.1 | 6.965 |
| 0.2 | 6.694 |
| 0.3 | 6.570 |
| 0.4 | 6.516 |

- 最適 SEGN 重み ~0.38–0.40、期待床 ~6.51。sp45↔fleongg は近い(~3.2ft)、**SEGN は両者から遠い(~3.9–4.3ft)= 唯一の真に脱相関なメンバー**。ブレンド利得は主にメトリック最適化で地質的洞察ではない。

## 何が効いたか(needle 表)

| 変更 | before | after | 注 |
|---|---|---|---|
| chunked trunk vs full warp | 8.0 | 5.8 | AR 化 |
| mode→mean デコード | 15.17 | 11.36 | 読み出しのみ変更 |
| 0.60→0.90 cutoff | 7.01–13.57 | 2.67–4.70 | アンカー漂流が主要 |
| baseline→oracle K selector | 8.43 | 3.84 | selector 天井が強い |
| anchor-shift head | 9.35 | 8.87 | 出荷、ただし天井 3.78 |
| oracle hard source→learned soft | 5.71 | 5.13 | 学習 trust がハード選択に勝つ |
| 外部ブレンド SEGN 0.1→0.4 | 6.965 | 6.516 | 床 ~6.51 |

**主結論**: 単一部品が結果を担ったのではない。trunk localization・mean デコード・アンカー漂流修正・fusion 較正・外部脱相関ブレンドの寄与の合算。

---

## 物理的解釈・最終見解

- コストマップは**層序位置上の分布**として物理的に意味を持ち、デコード経路は一貫した地質面を辿るべき → DP の階段状経路(地質的に非妥当)を却下した理由。
- 物理的に意味あり: evidence fusion / ch レベルマッチ / mean 事後デコード / アンカー漂流診断。主にメトリック最適化: 外部ブレンド / 一部デコード微調整。
- **出荷ルール**: 物理が示唆する、または CV と public 両方が支持する変更のみ出荷。単一の局所勝ちで出荷しない。
- 進歩の本質は失敗モードの精密な診断(evidence / decode / anchor drift / level-gain の切り分け)。却下案(大域アライン・DP・CRPS・面 XGB)も方向を綺麗に閉じた点で有用。
- **残る未解決問題 = gain/level 較正**。今や漠然でなく良く特徴づけられた問題になった。

## 公開成果への謝辞

最終ブレンドは公開成果物 **sp45** と **fleongg** を出力レベルで無改変使用。内部は不問。作成者の貢献は検証プロトコル・evidence-fusion 設計・コストマップ診断・アンカー漂流解析・SEGN 固有のモデリングと解釈。
