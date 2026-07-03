# Writeup調査②: 「The Acquisition Physics of the ROGII Tail」照合調査報告

> **対象writeup**: [rogii_tail_writeup.md](rogii_tail_writeup.md)（2026-07-03, Anthony Yanza）／要約は [summary_tail_writeup_ja.md](summary_tail_writeup_ja.md)。
> **手法**: 6クラスタ並列の照合ワークフロー（tool operator / coherence / 空間 / oracle ladder / 実装系 / 否定実験）→統合。
> **自己検証済み(load-bearing な「不在」主張)**: `public 6.955` は docs/cv_lb_scores.md に**不在**を確認（記録上の public 最良は lb7295系 ~7.24 と exp179 推定 ~7.02、自前 honest stack は exp152 **8.160**）。引用EXP(exp050/067/078/083/088 等)は全て実在を確認。

---
## 総括

この writeup(rogii_tail_writeup.md)は、私の EXP 群の中核結論と**機序レベルで高い整合性**を持つ。特に「誤差=構造面(EGFDL)推定誤差」(exp116)、「per-well 補正は存在するが選択情報が井とともに来ない=representable not selectable」(exp127/128/105)、「近傍・アナログ特徴は CV を下げるが public/private に非転移」(exp004/144/170)といった主張は、私の複数 EXP が独立に到達した結論と一致し、**外部独立再現として強い確証価値**を持つ。

一方で、**看過できない要修正点が2系統**ある。第一に、writeup の中核である「acquisition tool response operator(affine gain 0.79 / offset 17.8)が微細帯をローパス除去して情報床を作る」という物理帰属は、exp142/exp157 が**正面から反証済み**(0.79 は OLS 希薄化トラップで真の TLS ゲインは 1.0、build 区間 hf 比 1.02=ローパス無し)。第二に、「deployable classical system が public 6.955」という数字は私の記録に一切存在せず(自前 honest stack の public 最良は exp152=8.160)、honest stack と public 特化 NB(exp179 系, favorable-draw 蜃気楼)の**取り違えの疑い**が濃い。

最重要の**新発見**は「heel 固定 oracle 直線床 7.59」(legal 寄りの床として exp087 の 6.70 より枠組みが良い)と「offset-baseline public score による hidden test 地理距離の legal デコード(~1000ft)」の2点。逆に writeup が**見落としている**のは、hedge の発火判定を within-PF near-tie(exp121/164 で null)でなく **cross-method arm 不一致(exp168 AUC 0.98、実際に LB 8.929→8.901 転移)**で行うべき、という実装可能ルートである。

---

## 新しい発見(EXPに無い/逆輸入すべき)

### 1. heel 固定 oracle 直線床 = pooled 7.59ft(担当課題の核心・value=high)

| oracle 種別 | 値 | 出所 | 自由度 |
|---|---|---|---|
| heel 固定・傾きのみ oracle | **7.59** | writeup(NEW) | 切片=既知 heel、傾きのみ自由 |
| 自由最小二乗直線 | 6.70 | exp087/exp154 | 切片も傾きも自由(illegal) |
| 完全2次 oracle | **4.28** | writeup(NEW) | 曲率まで自由 |

- **何が新規か**: EXP は「切片も傾きも真値に合わせる」自由 fit の 6.70(exp087 linfit)しか持たない。writeup の 7.59 は切片を heel 値に固定した別 oracle。7.59 > 6.70 は自由度が1少ない分だけ整合し、差の 0.89ft は「真の切片を heel 値より正確に知る価値」=井別レベル offset のコスト。
- **なぜ価値があるか**: テスト時に heel TVT は既知なので、7.59 は **legal 寄りの直線床**として原理的に妥当。切片に eval 真値を使う exp087 linfit(illegal)より床の枠組みが良く、**逆輸入価値が大きい**。ラダー順序 persistence 15.91 > 7.59 > 6.70 も整合。
- **繋がる EXP**: exp087(eval TVT is linear in MD)、exp154(問題=経路積分外挿)。上位陣 ~5.35 が 6.70/7.59 を下回るのは非線形 wiggle(曲率)を当てているから、という解釈は exp154 の「非線形 wiggle を読めば線形床を下回れる、5.6<6.70 は矛盾でない(2026-07-01 訂正済)」と一致。

### 2. offset-baseline public score による hidden test 地理距離の legal デコード(value=high)

- **何が新規か**: EXP は hidden test 距離を直接測れなかった(input/test は提出確認用3井のみ、CLAUDE.md 明記)。私が持つのは (a) 可視3井の直接測定 nbr 937/961/1261ft(exp005、ただし hidden 非代表)、(b) exp175 の CV↔LB 統計逆推定のみ。writeup の「offset 付き baseline の public score で地理配置を合法デコード → hidden test → 最近傍 train median ~1000ft、test-test 最近傍 1–3kft」は**別手法の初の legal 直接測定**。
- **なぜ価値があるか**: hidden test 200井全体の実距離を初めて legal に与える。~1000ft は exp005 の可視3井(937–1261ft)と整合方向、test-test クラスタ性は exp112(同 typewell-group 内 6,631ft のコンパクトフィールド)と定性整合。
- **留保**: メトリック単井デコードの信頼性・分散が writeup 側で未定量。逆輸入時は不確実性の明示が必要。

### 3. whole-toe NCC joint 2-param 探索の定量ダメ押し(value=medium)

- pooled 81ft、正 alias 枝を 31% しか選べず、family oracle 6.4ft。EXP はこの特定の目的関数(全 toe 同時 dip+datum NCC)をこの形では未測。方向・機序は exp128(best-of-K oracle 7.80 vs 実現選択器 9.5–11=representable not selectable)、exp122(ΔGR 谷 oracle でも 3.5ft 外す)、exp159(NCC 窓 rank-of-truth 0.506=ランダム)と完全一致。破綻規模 81ft は exp095(motion-only 94–107)/exp158(AMCL 34–61)と同型。

### 4. deployed stack 残差の自己 oracle 二次補正 = 8.20→3.29(value=high の確証)

- 各井を自身の oracle 二次で補正すると 8.20→3.29。数値は NEW だが、「2係数/井が test 時に何からも回帰不能(全 model 族で負の OOF R²、縮約は全 cohort 悪化)」という結論は exp105/exp100/exp148/exp153 が別角度で独立到達した中心結論と機序まで一致。**逆輸入というより私の複数 EXP 結論の外部独立再現**。

### 5. その他の NEW 定量(補強候補)

- 断面解像 correlation: heel 0.81 / full 0.755 / toe 0.665(EXP は単一 0.81 のみ、exp142 matched corr 0.81 と厳密一致)。
- hz-tw magnitude-squared coherence の断面別スペクトル表(125ft=0.62→5ft=0.12)。
- pad-mate 救済の失敗定量: consensus dip 脱相関 0.0023 vs 単井自身 0.0016 ft/ft、log-to-log datum 3ft 以内 20%、誤差は 7ft 倍数に集中。
- pooled レバーアーム(heel 以降 MD の RMS)=3,124ft、5.35↔残差 dip 1ft/1000ft の換算。

---

## 要修正・矛盾点(CONTRADICTED)

### ★1. tool operator gain 0.79 は希薄化トラップ、真の TLS ゲインは 1.0(最重要・value=high)

| 量 | writeup 主張 | EXP 実測 | 正しい解釈 |
|---|---|---|---|
| affine gain | **~0.79(物理ツールゲイン)** | OLS slope 0.80、**TLS slope 1.00**、std比 hz/tw=0.99(std_hz22.1/22.4 API)、matched corr 0.81(exp142 T2/T3a) | gain=corr×std比=0.755×~1.0≈0.79=**decorrelation の言い換え**。真の振幅ゲインは型井と同一 |
| affine offset | ~17.8 GR units | 大域加法 offset **−0.44 API**(井別 std 3.02、exp142 T1) | OLS 切片 b=(1−0.79)×平均GR≈0.21×85≈17.8=**gain と結合したアーティファクト**。実在レベルシフトではない |
| build 区間振幅 | ローパス減衰 | **hf比 1.02**(exp157、共通 TVT 系) | build 区間で振幅一致=ローパス無しの直接反証 |

- **なぜ深刻か**: exp142 の最大の非自明点は「GR 2系列比較は OLS でなく TLS/std比で見よ(OLS 0.8 は errors-in-variables 希薄化の罠)」。synthetic 生成で 0.79 を掛けて型井振幅を縮めると**実害**が出る。writeup が operator を synthetic 事前学習に使う(§3/§7)構想は、この誤ゲインを注入する危険がある。
- **アクション**: gain 記述に **TLS=1.00/std比0.99 を必ず併記**し、「0.79 は decorrelation 指標であり振幅補正係数ではない」と明記。

### ★2. 「instrument ローパスが情報床を作る」機序帰属は全面修正(value=high)

- writeup: 微細帯コヒーレンス崩壊 = acquisition physics / instrument information floor。
- EXP(exp142 T3b/exp157 A2): hz/tw 同スペクトル傾き(hz −1.52 / tw −1.60、追加ローパス無し)。細スケール hf-std比 0.45 の分解 = **走向幾何 ~90% + サンプリング ~10% + 装置 ~0%**。build 区間 hf比 1.02 が決定打(hz が縦断すれば微細構造は完全保存)。
- **正しい機序**: toe の低コヒーレンスは「装置が信号を消した」のではなく、(1) 水平坑井が層理に沿って走り微細鉛直周期を縦断しない**走向幾何**、(2) GR が自己相似赤色雑音(exp090、スペクトル傾き −1.5)で**非一意**、が真因。

### ★3. public 6.955 の「deployable classical system」は系の取り違え(value=high)

| 指標 | writeup | EXP 実測 | 判定 |
|---|---|---|---|
| honest stack CV | 8.20 | exp094=8.236 / exp152=8.019(leaked)~8.07(clean) | CONFIRMED |
| **public** | **6.955** | stack public 最良=exp152 **8.160**、exp094 8.545。6.955 は cv_lb_scores.md に**一切なし** | CONTRADICTED |

- 6.955 級は exp179 の **lb7295+de-shrink 純 public 特化(推定 ~6.91–7.02)**でしか出ない領域で、これを私は「PF/selector 重テールの favorable-draw 蜃気楼で private ~9–10 に回帰」と明確に否定済。honest CV 8.20 と public 6.955 を同一「deployable system」の対で並べるのは、**honest stack(public~8.16)と public 特化 NB(private 非転移)の取り違え**。

### ★4. synthetic scale が「残るレバー(transfer still descending)」は NO-GO 確定と正面衝突(value=high)

- writeup §7: synthetic 事前学習(measured operator 経由)は残る2大レバー、transfer 曲線はまだ降下中(19.97→15.93)、上位陣 ~1000 倍規模。
- EXP(synthetic-data-nogo): 物理合成は offset 復元(10NN R² −0.093)も汎化(正則化 1000 倍で OOF ≤0.12ft 不動、within 床 6.16 で HGB=U2Net タイ飽和)も**実測 NO-GO**。期待効果 ~0.00ft。指標を支配する tail(worst5%=SSE40%)の 72.5% が between=合成が触れないチャネル。唯一の勝ち介入=特徴 likpf −0.88ft(合成の ~9 倍価値)。
- **正しい教訓**: レバーは**データ量でなく情報(特徴)**。19.97→15.93 は劣化ベースライン内改善で classical stack 8.2 に桁違いに遠く、「transfer descending」は within 側 ~0.3ft の body 改善であって指標が乗る tail ではない。

### ★5. PF+beam 単独「median 4.74 / pooled ~8.5」は過大の疑い(value=high, 一部は要確認)

- **median 4.74 は強く疑わしい(要確認)**: 4.74 は CLAUDE.md が**分布推定に使用禁止**と明記する input/test 隠れ3井の smoke RMSE(**4.7403/4.7449**, exp011/178/179)と数値がほぼ一致し、**per-well median の真値は 5.63**(exp135 simple PF)。多様PFなら 5.63 を下回る余地はあるが、この一致は「隠れ3井smoke値を per-well median と取り違えた」可能性を示唆する。原文の算出定義を要確認。
- **pooled ~8.5 は系の帰属ミス(確度高)**: PF 系**単独** honest は未到達(exp166 selector 10.17 / exp160 numba 10.72 / exp011 11.08)。pooled ~8.5 は UK+GBDT を足した **stack の値**であり、「多様PF+beam」単独の数字として提示するのは過大表示。

---

## 補強できる点(REFINED)

### 1. 「6地層面は平行=物理」→ ラベル生成物(exp025)

- writeup は平行を**物理的性質**として提示するが、exp025/exp106: 平行は**丸め精度**で成立(井内 form 差=厳密 0.01ft=格納丸め床、affine slope a=1.0 で max|a−1|=2e-5、相互相関 0.980)。1マイル横引きの実地質 isopach 変化 1–60ft に対し観測 0.004ft は 250–10,000 倍小=**地質的に不可能=単一面+6固定 offset+0.01ft 丸めのラベル生成物**。
- 誤差=面推定誤差という帰結は不変だが、**平行性を acquisition physics の物証に使うと誤導**。framing を「ラベルは単一面の剛体平行移動」に修正すべき。

### 2. 「構造面は約99%線形」→ 井内では約45%(exp087)

- exp087: 井内 TVT の linfit 残差 6.70ft vs within 床 9.04ft ⇒ 線形が説明するのは**井内分散の約45%**、非線形残差 6.70ft は無視できない。分解は level 13.1 ⊕ MD 線形傾き 6.1 ⊕ 非線形残差 6.70。
- 98.98%(等方性、exp025)や 0.980(6面相互相関)を linearity と**取り違えた可能性**。「per-well drift+datum で表せる」定性方向は正しいが、数値「99%」は要修正。

### 3. 残差 std ~11 の機序帰属を correspondence へ(exp142/073)

- 数値 ~11 は exp073 の eval 残差 std 11.6 API、exp142 の横引き地質ミスマッチ ~13 API とほぼ一致。ただし writeup は「ツール(演算子)の構造化残差」とするが、EXP は**横引き地質ミスマッチ(井別 level offset+横方向地質変化)**と同定し、除去可能な一貫ノイズ層は無いと結論。
- **task ヒントの exp029 √c0≈8ft 対応は単位違い(TVT ft vs GR API)で無効**、対応先は exp142 の ~13 API。

### 4. deployable「anchored continuity decode ~0.3」→ 実測 ~0.1ft(exp094)

- heel アンカーを lateral へ伝播する連続性デコードは exp094 projection(cell20 robust deg-4 多項式)と同一機構で、LB へ転移するのは正しい(方向 CONFIRMED)。ただし実測 deployable 利得は **honest CV −0.076 / LB −0.095 ≈ 0.1ft** であって「near 0.3」は約3倍過大。0.3 は別部品(exp152 多様性 blend −0.24LB 等)との混同の疑い。

### 5. 井間 dip ばらつき 34ft/1000ft のラベル精査(exp067)

- 34ft/1000ft は field 平均 dip 2.1°=37ft/1000ft(exp067、R²0.92 の一様単斜)と数値近似。ただし exp067 は**一様単斜の平均 dip magnitude** であり、writeup が言う「井間 dip ばらつき(spread)」とは概念が別。数値 34≈37 は整合だが「natural well-to-well variation」のラベルは平均 dip との取り違えの可能性。

### 6. selection AUC 0.673 は「どの alias 枝が正か」、exp168 の 0.98 は「崩壊するか」

- 両者は矛盾でなく**ターゲット差**。exp164 の序列(C/max_absdrift 0.75 > seed 不一致 0.69–0.76 ≫ z_span/n_eval 0.5)に 0.673 は中位で収まる。writeup の「selection is information bound」は正しいが、**hedge 発火の判定は選択 AUC でなく検出 AUC(exp168 の 0.98)で行うべき**、と明示区別すれば強くなる。

### 7. coherence スペクトルの先行測定(exp050)を相互参照

- hz-vs-tw セクション別測定は新規だが、Welch coherence² で「低波長ほど落ちるローパス形状」は exp050(観測 GR 変化 vs 連鎖律 movement 信号)に先行測定あり(128ft=0.49→32ft=0.35→11ft未満<0.1)。32ft でほぼ一致(0.35 vs 0.38)。「完全新規」と主張せず exp050 を相互参照するのが誠実。

---

## 裏が取れた点(CONFIRMED、要約)

- **S = TVT + Z 恒等式**: exp116 の pos=TVT+Z=EGFDL+C_well(残差 0.0066ft)と完全一致。Z は誤差ゼロ寄与で相殺、誤差=面推定誤差に帰着(exp106 裏付け)。
- **datum は heel/PS アンカーで pin、誤差が距離累積**: exp154(経路積分、PS で ≈0→RMS 2.7ft<500→10.8ft@4-8k)、exp106(アンカーでズレ0)。
- **アーキ構成**(数百粒子 PF+beam+マルチスケール NCC+ordinary kriging → 3HGB+2GBT → 非負 ridge → 4次平滑): lb7295 公開 NB/exp094 stack recipe と同型。
- **近傍/アナログ特徴 = CV 改善だが public 悪化**: exp004(CV12.29→LB14.419)、exp144(CV8.60→LB11.673)、exp170(UK+PF 特徴 LB+0.43)、exp005(spatial ~2pt 楽観)。私の最頻出パターン。
- **representable not selectable**(best-of-modes 5.6 / committed 9.3–15): exp127/128 の本家概念(best-of-K oracle 7.80 vs 実現選択器 9.5–11)。
- **per-well 補正は回帰不能・縮約は全 cohort 悪化**: exp105(OOS R²0.16≪oracle0.43)、exp100(dip 補正 OOF R²0.093)、exp148(likpf 後残差 R²0.003)、exp153(level offset は空間 pure-nugget)。
- **whole-toe joint 2-param 破綻(81ft)・alias 枝 31%・peak 無情報**: exp122/exp159/exp096/exp097/exp095/exp158。
- **GR は絶対 dip を運ばず dip は Z/切片 b に宿る**: exp101/exp116/exp122。GR 不使用 Z-only 傾き 15.1ft≈flat。
- **heel dip は幾何外挿で決まり難所は lateral 遠方 drift**: exp028(err_dip 相関 −0.065、holdout λ=0 最適)、exp100。
- **pad-mate/consensus/peer 救済は全 oracle 失敗**: exp108(disagreement 98% が共有 nugget)、exp161(peer 合体 LB12.112 で最悪・健全井を壊す)、exp117(group-aware NO-GO)。
- **posterior-mean hedge は tail 限定で有効・全体 commit 勝ち**: exp121(平均は発散井を救い本体悪化で純負)、exp159(利得はテール集中・易井課税)。
- **test 16000ft 前提の撤回・~1000ft への自己訂正**: exp005(可視3井 937–1261ft)、exp175(周縁だが persistence 56%ile=極端外れでない)、CLAUDE.md と整合。
- **red not white 残差**: exp090(GR スペクトル傾き −1.5、白色床なし)。

---

## writeup が見落としている EXP 知見

1. **hedge は within-PF near-tie でなく cross-method arm 不一致で発火せよ(最重要)**
   writeup §5 は「ambiguous core は near-tie probe で detectable」とするが、私の実測では within-GR/PF の多峰性・near-tie 系は per-well 崩壊を**予測しない**(exp121 二峰率 Spearman −0.07=null、exp164 bimodality AUC −0.07、z_span/n_eval AUC≈0.5)。一方 **exp168 の cross-method arm 不一致 dis_ab は崩壊を AUC 0.98 で leak-free 検出し、実際に LB 8.929→8.901 に転移**(易井を割らず崩壊井のみ base+combined/kde 共発火で rescue)。writeup の「detect→hedge」の結論は正しいが、検出根拠を near-tie から arm-disagreement へ差し替えるべき。

2. **exp169C(selector-PF+異手法 UK rescue)が全 PF 系提出を総なめ(LB 8.593)**
   rescue は同手法内でなく**異手法 UK** で thin-tail を頑健化するのが転移安全、gate は AUC でなく「易井で誤発火しない」で選ぶ、CV 最小 ≠ LB 最良(CV8.34 の A は LB8.966、CV9.77 の C が LB8.593)。writeup の hedge 設計に直結する実 LB 実績。

3. **exp143/likpf が「U2Net>HGB」の正体**: 128-seed lik-PF 特徴を HGB に足すだけで −0.88ft(corr_target 0.748)。synthetic より ~9 倍価値。writeup の「残るレバー」議論は synthetic でなくこの特徴軸に向けるべき。

4. **CV 比較は同一分割で測れ**(exp141): U2Net>HGB は fold map 差し替えで反証し「CV 人工物でなく実差」。writeup の各種 CV 値(8.02→7.68 等)を並べる際、分割の同一性が担保されないと比較不能。

5. **exp010/exp104: 律速軸は絶対最近傍距離でなく片側性/PS 距離×型井信頼度 knerr**。writeup は ~1000ft(絶対的に近い)から「近傍問題が再オープン」と結論するが、絶対距離は元々 operative 軸でない(exp010=遠×片側の角のみ LB14.4、exp104=精度は凸包深さ h に非依存 spearman +0.007)。よって ~1000ft と「周縁/spatial shift」は矛盾せず両立し、~1000ft は近傍問題を**何ら再開しない**。

6. **exp067 の距離減衰曲線を撤回する必要はない**: writeup は「近傍構造相関の距離減衰 curve を script/log 再現不能で撤回」としたが、私は同曲線を独立実測保有(exp067 corr 0.74(<300ft)→0.19(>2kft)、exp066 <300ft で |Δρ|7.5ft 共有・between 説明 31%、exp154 局所 dip 300ft で 0.411→0.007)。survey-density 説(誤差=dip-rate×井間距離)も discussion-stop-reforking/exp104 で CONFIRMED。撤回は過度に慎重で EXP 数値で復元・補強可能。

---

## 中間賞 writeup としての改善提案

1. **tool operator の gain 記述を全面修正(最優先)**
   「gain 0.79」を単独提示せず、必ず **TLS=1.00/std比 0.99 を併記**し「0.79 は decorrelation 指標、振幅は型井と同一」と明記。offset 17.8 も「gain と結合した OLS 切片アーティファクト(真の加法 offset は −0.44 API)」と訂正。build 区間 hf 比 1.02 を根拠に「instrument はローパスでない」と機序を「走向幾何+自己相似赤色雑音」へ差し替える。過剰な物理主張を除くことでホスト評価の信頼性が上がる。

2. **public 6.955 の主張を撤回または系を明示分離**
   honest stack(public ~8.16)と public 特化 NB(private 非転移の favorable-draw 蜃気楼)を明確に分け、6.955 を「deployable」と呼ばない。honest CV 8.20 と対にするのは public ~8.16。private-robust な数字で語る方が中間賞として誠実で説得力が高い。

3. **synthetic scale を「残るレバー」から降格**
   「データ量でなく情報(特徴)がレバー」へ framing 転換。transfer 19.97→15.93 は劣化ベースライン内 body 改善で指標支配 tail(72.5% が between)に届かないと明記。likpy 型の直交特徴(−0.88ft)を主軸に据える。

4. **独自性(新規測定)を前面に**: heel 固定 oracle 直線床 7.59(legal 床として 6.70 より妥当)、offset-baseline による hidden test 距離 ~1000ft の legal デコード、断面別 coherence スペクトル、pad-mate dip 脱相関 0.0023 vs 0.0016・7ft alias。これらは EXP に無い真の貢献であり、ここを厚く書く。ただし coherence は exp050 型先行測定への相互参照を添える。

5. **hedge 節を「検出=arm 不一致(AUC 0.98)/hedge=persistence・UK 寄せ縮約」に書き換え**
   near-tie probe が検出器として弱い(二峰率 null)ことを認め、cross-method arm-disagreement による leak-free 検出+tail 限定 hedge が実際に LB 転移した(8.929→8.901)実績で裏付ける。selection AUC 0.673(alias 枝選択)と検出 AUC 0.98(崩壊判定)のターゲット差を明示。

6. **平行性・線形性の数値を精査**: 「6面平行=物理」→「丸め精度のラベル生成物(exp025 型)」、「99%線形」→「井内では約45%、非線形残差 6.70ft」へ訂正。等方性 98.98%/6面相互相関 0.980 と linearity を混同しないよう用語を分離。median 4.74 は隠れ3井 smoke RMSE(使用禁止サンプル)なので per-well median 5.63 に差し替える。