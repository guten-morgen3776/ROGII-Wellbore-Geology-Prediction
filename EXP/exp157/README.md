# exp157 — 横坑井 GR と Typewell GR の「装置・孔内環境による系統差」調査

## 動機（ユーザ問い, 2026-06-29）

「horizontal と typewell はそもそも別の時に計測された（別坑道・別構造）。だから
**横坑井 GR と Typewell GR で装置・孔内環境（borehole environment）に系統差がある
可能性**がある。その仮説を調査してほしい。」

これは [[exp142]]（hz/tw GR の「一貫ノイズ」7検定）を **物理的に鋭く再定式化** した問い。
exp142 は「除去可能な一貫ノイズ層は無い」と結論したが、ユーザの仮説は
**LWD(掘削同時検層) vs wireline 的な装置差・孔内環境差**という具体機序を指す。exp142 が
取りこぼした角度（細スケール平滑が"地質幾何"か"装置分解能"か、レベルoffsetが
"検層キャンペーン/環境で構造化"されているか）を本 exp で正面から測る。

## 調査軸（4 finder × 敵対検証）

- **A1 絶対レベル / 較正構造**: 井別 hz−tw レベル offset は構造化（空間クラスタ/深度/
  傾斜=キャンペーン・環境プロキシ）されているか、ランダムか。matched-geology 分布比較。
- **A2 鉛直分解能 / 取得帯域（本丸）**: hz 1ft / tw 0.5ft サンプリング差、共通 TVT 系での
  実効平滑カーネル推定、**走向幾何 stretch と装置分解能の切り分け**。
- **A3 取得・処理フィンガープリント**: サンプリング厳密性・量子化・ダイナミックレンジ・
  飽和/クリップ・matched-geology 分布形状(歪度/尖度, KS)。
- **A4 スコアレバー判定**: 分解能差があるなら tw を hz 分解能に平滑→leak-free GR 整合は
  改善するか。構造化 offset 除去は効くか。773 フル honest。

全 4 軸を **finder ×（独立再計算する）敵対検証** の 2 段で測定（全 773 井）。**4/4 とも検証 confirmed・罠なし**。

## 結果

### A1 — 絶対レベル / 較正構造（full 773）→ **キャンペーン/環境署名なし・井別ナゲット**
artifacts: `a1_level_structure.py` / `a1_level_structure.png` / `a1_level.json` / `a1_per_well.csv` / `a1v_verify.py`(検証)

井別 matched offset `L_w = median(GR_hz − GR_tw)`（known zone, exp142 法）の **構造** を測定。
「別キャンペーン/別装置なら較正 offset が空間・深度・型井群で構造化するはず」を直接検定。

| 軸 | 測定値 | 解釈 |
|---|---|---|
| L_w 大域 mean/median | **−0.44 / −0.36 API** | exp142(−0.44)を bit 再現＝集計正。大域バイアス実用上 0 |
| L_w std / robust_std / MAD | **3.02 / 2.51 / 1.69 API** | 井別較正ばらつきの大きさ（exp142 3.02 再現） |
| 空間 eta²(KMeans k=8/12/15) | 0.049 / 0.079 / **0.104** (null~0.02) | 統計的に実在だが極小。**var(L_w) の ~90% は井別ナゲット** |
| **共有 typewell 群** within-var (size-matched null) | obs 4.77 vs null 4.85, **p=0.58** | ★同一型井ファイルを共有する井(13群/34井)でも L_w は似ない＝**キャンペーン署名なし** |
| corr(L_w, Z / TVT) | −0.077 / +0.093 | 符号不一致＝深度依存は spurious |
| corr(L_w, incl / dogleg) | −0.00 / −0.03 | **孔の傾斜/粗さ(borehole 環境)は offset を駆動しない** |
| corr(matched resid_std, dogleg) | 0.009 | 粗い孔ほどマッチが汚いわけでない＝match noise は地質 |
| L_w 回帰 R²(X,Y,Z,incl,dogleg) | **0.012** | 全 campaign/環境プロキシ合わせて L_w の ~1% しか説明せず |
| 地質ラベル別 offset spread/range | std 2.89 / range 12.08 API | 岩相依存(EGFDL −2.3 .. LTGT +4.8)＝**地質/spectral mismatch であり additive 較正でない** |

→ **L_w は井別 irreducible ナゲット。装置/キャンペーン署名（共有型井 p=0.58, 環境 R²=0.012）は無い。**
唯一の構造は弱い空間 eta²~0.1（実体 ~0.9 API 分）と岩相依存 offset（但し地質, 計器較正でない）。
検証注: 「地質 offset range 12 API」は ~22% が井別レベル交絡＋極端値は 1–8 井の小標本。well-populated 5 地質に限ると
demeaned range ~4.3 API(std 1.48)＝地質床 ~10 API の 0.42 倍。**no-instrument 結論を強める方向**。

### A2 — 鉛直分解能 / 取得帯域（本丸, full 773）→ **真の装置分解能差なし（exp142 の平滑は幾何）**
artifacts: `a2_resolution.py` / `a2_resolution.png` / `a2_resolution.json`

exp142 の hf-std 比 0.45（hz が細スケールで平滑）を **走向幾何 / サンプリング / 装置** に分解。
LWD(掘削同時)が wireline 型井より粗分解能、という仮説を共通 TVT 系で正面検定。

| 測定 | 値 | 解釈 |
|---|---|---|
| hf-std 比 hz_lateral(MD)/tw(0.5ft) | **0.36** | exp142 0.45 を再現＝lateral/MD 系では hz は平滑に見える（**交絡した数字**） |
| **hf-std 比 build 区間・共通 0.5ft TVT 系** | **1.02** | ★決定的: hz を tw と同じ TVT 格子へ写すと細スケールエネルギー**一致**＝平滑は消える＝**装置でない** |
| スペクトル傾き hz/tw(共通TVT, build) | −2.01 / −2.18 | hz は急でない＝余分な高域 rolloff 無し。両者 red-noise −2(exp090 整合) |
| rolloff knee hz/tw | 3.29 / 3.13 ft | 実効鉛直分解能ほぼ同一（~3ft, 地質スペクトル由来で計器カットオフでない） |
| w*(hz とマッチ最大化の tw 平滑幅) | median 1.25 ft (corr +0.027 のみ) | known/build とも 1.25＝内挿/残差幾何由来で計器限界でない |
| サンプリングのみ寄与(tw 0.5→1.0ft) | hf 比 0.935(−6.5%) | 粗いサンプリングは deficit の ~10% のみ |
| **deficit 分解 サンプリング/幾何/装置** | **10% / 90% / ~0%** | 走向幾何(薄層→lateral で多 MD-ft)が支配・装置効果はゼロと区別不能 |

→ **真の hz-tw 装置/取得分解能差は無い。** exp142 の 0.45 は ~90% 走向幾何 ＋ ~10% サンプリング ＋ ~0% 装置。
実効鉛直分解能は **両者 ~3ft** で地質スペクトルが決める。検証: build 区間を 1.0ft 格子(hz native, 非 upsample)で
再計算しても hf 比 0.98＝格子非依存で内挿アーティファクトでない。score lever none。

### A3 — 取得/処理フィンガープリント & 整合地質内の分布形（full 773）→ **量子化・サンプリングに実在差・但し非レバー**
artifacts: `a3_fingerprints.py` / `a3_fingerprints.png` / `a3_fingerprints.json` / `a3_per_well_range.csv`

| 項目 | hz | tw | フィンガープリント? |
|---|---|---|---|
| **(1) サンプリング** | MD **1.0ft 全773井 例外0/ギャップ0** | TVT **0.5ft 653井 / 0.25ft 91 / 0.1ft 8 / 1.0ft 21** | ★**実在**: tw は campaign で間隔が違う(120井が非0.5) |
| **(2) 量子化** | full-float(連続, 格子なし) | **0.01 API 格子(2桁丸め) 773/773井** | ★**実在の決定的署名**: 別処理パイプ |
| **(3) レンジ/飽和** | min med 33.7 / max med 186.9 | min med 28.3 / max med 207.0 | **無し**: 固定クリップ天井/床なし・負GR hz0/358万・tw0/157万・固着<0.34% |
| **(4) 整合地質内の形(offset除去, pooled)** | MADr 0.97, skew 0.68, kurt 1.55 | —, 0.71, 2.77 | **無し(=同系統)**: KS=0.019・Q-Q直線・skew一致 |
| **(5) スパイク率(整合地質)** | 0.047 | 0.044 | **無し**: ほぼ同率 |

**計器署名と認められるのは2つだけ、いずれも取得メタ情報=非レバー**:
1. tw GR は **0.01 API 2桁丸め(773/773)**、hz は生full-float。明白な別処理痕だが丸め幅0.01は
   地質ミスマッチ~13 APIに対し3桁小さく回収信号ゼロ。
2. tw サンプリング間隔が **不均一(0.5/0.25/0.1/1.0ft)**=複数campaign。hz は全井 MD=1.0ft 厳密。
   campaign を spatial/depth でなく **tw 間隔で直接 proxy** できる弱い群分け軸候補。

**交絡(計器署名と誤読禁止)**: 整合地質内の kurtosis差(ANCC hz2.3/tw6.4 等, tw が一貫高kurt)は
tw の **縦切り走向幾何＋細サンプリング(0.25-0.1ft)の解像度**効果([[exp142]] hf-std比0.45と同根)で
計器応答差でない。pooled MADr 0.97・skew一致・KS 0.019・Q-Q直線が「同分布族(=同系統計器)」を支持。
小標本地質の大KS(UTGT 0.156, OLMOS 0.076)は片側裾の地質ミスマッチで pooled に埋もれる非系統。

### A4 — 系統差は score lever か（honest, leak-free, full 773）→ **none**
artifacts: `a4_lever.py` / `a4_lever.png` / `a4_lever.json` / `a4_per_well.csv`

**TEST 1 解像度整合レジストレーション**（known zone のみ, 正解 shift s*=0 → |s_hat|=登録誤差ft）:

| sigma_ft | |reg_err|中央値[ft] | reg_err平均[ft] | match_rms中央値[API] |
|---|---|---|---|---|
| 0.0 | 0.250 | 0.524 | 13.70 |
| 1.0 | 0.250 | 0.600 | 12.90 |
| 2.0 | 0.250 | 0.835 | 13.12 |
| 4.0 | 0.500 | 1.434 | 13.51 |

- 登録誤差は型井平滑で **改善しない**（中央値 0.25ft 不変、平均は単調悪化、最良 sigma=0）。
  登録誤差>3ft の 27 井（テール=TVT 律速井）は sigma=1 でも 7.25→6.00ft と壊滅のまま。
- match_rms は sigma=1 で −0.66 API 下がるが、型井細スケール地質 scatter を消した **一様な
  振幅縮小**で登録精度向上でなく、**~11-12 API の GR-match 床を割らない**。
- 自前推定の hz/tw 細スケール hf-std 比 = 0.788（hz が平滑、exp142 の 0.45 と同方向）。

**TEST 2 構造化 offset 除去**（leak-free 予測 offset, LOO/OOF）:

| 推定器 | 残差 offset std[API] | R² |
|---|---|---|
| 大域平均(=std L) | 3.020 | 0 |
| kNN(X,Y) LOO | 2.936 | 0.055 |
| combined OOF | 2.843 | 0.114 |
| ORACLE per-well | 0.000 | 1.0(上限) |

- leak-free 予測の天井は **R²≈0.11**（exp131 と整合: 井別 offset は空間 pure-nugget で予測不能）。
- pooled matched 残差床は within-well 地質床 13.89 API に支配される:
  no removal 14.22 → best leak-free 14.18（**−0.04**） → oracle 13.89（−0.33 だが leak で deploy 不可）。

## 結論（ユーザ仮説への回答）

**ユーザ仮説「横坑井 GR と Typewell GR に装置・孔内環境の系統差がある」は、物理的には正しい——但し
実在する系統差はいずれも『取得メタ情報レベル』で、地質ミスマッチ床(~13 API)に対し梃子にならない。**

実在が確認された系統差（敵対検証 4/4 confirmed・罠なし）:
1. **量子化** [A3]: tw GR は **0.01 API 2桁丸め(773/773井)**、hz は生 full-float＝明白な別処理パイプ痕。
   但し丸め幅 0.01 は地質床 ~13 API の 3 桁下で回収信号ゼロ。
2. **サンプリング間隔** [A3/A2]: hz は MD=**1.0ft 厳密(全773井)**、tw は **0.5/0.25/0.1/1.0ft の非一様(120井が非0.5)**＝
   複数取得キャンペーン。hz の 1ft は Nyquist=2ft の帯域制約。但しこの差は分解能 deficit の ~10% のみ。
3. **大域レベル** [A1]: 大域 offset **−0.44 API**（実用上 0）＋ 井別ばらつき robust_std **2.5 API**。

実在 **しない**（ユーザ仮説で想定し得たが否定された）系統差:
- **装置分解能差なし** [A2]: exp142 の「hz が細スケール平滑(hf比0.45)」は **~90% 走向幾何 ＋ ~10% サンプリング ＋ ~0% 装置**。
  共通 TVT 系の build 区間では hf 比 **1.02**・傾き・knee が一致＝LWD 的粗分解能の証拠なし。実効分解能は両者 ~3ft。
- **較正キャンペーン署名なし** [A1]: 井別 offset L_w は空間 eta²~0.1 以外ほぼ純ナゲット。共有型井群 **p=0.58**・
  深度/傾斜/dogleg(環境プロキシ)の R² 合計 **0.012**＝別キャンペーン/別孔環境の構造的痕跡は検出されない。
- **分布応答差なし** [A3]: 整合地質内の GR 分布は同族（pooled KS 0.013–0.019, MAD/std 比 ~1.0, Q-Q 直線, スパイク率同等）。
  クリップ/飽和/負値も無し。kurtosis 差は型井の縦切り＋細サンプリング(解像度/幾何)の交絡で計器応答差でない。

**score lever 判定 = none** [A4, leak-free honest 773]:
- 解像度整合レジストレーション: 型井を hz 分解能へ平滑しても登録誤差は **改善せず（最良 σ=0, 単調悪化）**、
  TVT 律速のテール 27 井も救えない。match_rms の −0.66 API は一様振幅縮小で測位向上でなく、GR-match 床 ~11-12 API を割らない。
- 構造化 offset 除去: leak-free 予測の天井は **R²~0.11**（exp131 整合, 井別 offset は空間 pure-nugget）。
  pooled matched 残差床は within-well 地質床 13.89 API 支配で、leak-free 除去は **−0.04 API**、oracle でも −0.31 API のみ。

**最終所見**: ユーザの物理的直感（別時刻・別孔・別構造ゆえ装置/環境差がある）は **当たっている**——丸め・サンプリング・
較正ばらつきの形で確かに残る。しかし *それらは GR を測位に活かす邪魔をしている層ではない*。律速は一貫して
(1) 井別 level offset(irreducible)＋(2) 横引き地質 mismatch(~13 API) で、両方とも **計器・環境差の補正では動かない**。
[[exp073-gr-match-ceiling]] [[exp101-gr-pos-is-tvt-relabeled]] [[exp131-typewell-calibration-from-prePS-no-go]]
[[exp142-hz-tw-gr-no-consistent-noise]] [[exp153-approximation-formula-ceiling]] と完全整合。
**採否: 🔬 機序解明（スコアレバーにならない）。** 唯一の副産物＝tw サンプリング間隔(0.5/0.25/0.1/1.0ft)を
弱い campaign 群分け軸として将来使える可能性（[[exp112-typewell-group-is-compact-field]] 系, 期待値小）。
