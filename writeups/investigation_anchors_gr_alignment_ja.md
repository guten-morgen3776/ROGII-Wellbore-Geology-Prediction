# ROGII Wellbore writeup 「Anchors, GR Alignment, and Guarded Geosteering」照合調査報告

> **対象writeup**: [rogii_anchors_gr_alignment.md](rogii_anchors_gr_alignment.md)（2026-07-02）／要約は [summary_anchors_gr_alignment_ja.md](summary_anchors_gr_alignment_ja.md)。
> **手法**: 11クラスタ並列の照合ワークフロー（各エージェントが writeup の主張を memory/・docs/all_exps.md・EXP/*/README.md と実照合）→統合。
> データ統計・flat分布・GR欠損率は照合官が773井から独立再計算し**小数点まで一致**を確認済。

---

## 総括

この writeup は、私の EXP 知見と**驚くほど高い整合性**を持つ。データ構造・テール統計・GR 欠損率・flat baseline の分布統計は 773 井の実データと**小数点まで完全一致**しており(照合官が独立再計算)、独立到達した EDA として信頼できる。中核洞察「GR に信号があるか、ではなく、いつそれを信じるか」は、私の最も反復された結論(exp096/098/127/128/135/168)と**完全収束**する。

一方で**要注記・要修正**が 2 系統ある。(1) writeup 全体の RMSE 数値(flat 12.81 等)は **per-well 平均**であり、本コンペ公式指標の **pooled RMSE=15.9099(exp001)** に一度も言及していない — 読者が公式スコアと誤認する危険。(2) GR アラインメントの高相関(0.80)を「物理的に本物」で止め、それが**主にビルド区間由来**で評価ゾーン(全水平ラテラル)では逆問題が非一意(exp002/exp073/exp083)という境界条件を欠く。最大の逆輸入価値は、writeup が「将来路線」として楽観する path-level confidence を、私が **exp168 で実装・数値化・deploy 済(arm 不一致 AUC0.98, LB8.901)**でありながら **net-gain は出ず downside protection に留まる**と実証している点である。

---

## 新しい発見(EXP に無い/逆輸入すべき)

writeup 側が独自に測定し、私の EXP に同一実装が無い確定値。

| 項目 | writeup の新規測定 | 逆輸入価値 | 繋がる EXP |
|---|---|---|---|
| **隠しテール構造の確定 EDA 表** | 平均井長 6587.65 / テール平均 4895.20・中央 4840 / 隠し率 73.3% / ブロック数=全 773 井きっちり 1 | 773 井直接再計算で**全数値一致**。EXP に一括記録なし → docs に残す価値大 | data-preps-includes-build-and-lateral(評価ゾーン中央 4839ft と整合) |
| **テール内 TVT 移動の分布統計** | mean 29.41 / median 26.37 / p95 54.42 / **max 121.84** ft | 4 数値完全一致。EXP はテール移動を分布数値化していない。max121.84 の重テールは断層ステップ井の実在と整合 | data-tvt-contains-fault-steps, exp150, exp089(wander~26ft) |
| **GR 欠損率(prefix/tail 分解)** | all 29.4% / prefix 23.6% / tail 31.5%(中央・最大併記で 9 値) | 9 値すべて一致。**tail(31.5%)> prefix(23.6%)= テールで GR マッチ信頼性が下がる**理由付けは正しく EXP に欠損率集計が無い | — |
| **flat 分布の裾** | flat p95=29.01 / max=70.64 | exp001 は mean/median/pooled のみ報告。§4 の個別井 flat RMSE(70.25, 70.63)と max70.64 が整合し蓋然性高(UNVERIFIABLE だが棄却材料なし) | exp001 |
| **cheap GR-match の oracle 分解** | always-flat 12.81 / always-match 32.88 / **oracle min = 11.94(採用 9.4% 井)** | EXP に同一実装なし。「少数 drift 井のみ救い全体利得は −0.87mean 止まり」の具体分解は診断値として有用 | exp073(honest match 13.4), exp074(oracle spike 9.84), exp128 |

これらは writeup の「読み応え」と独自性の核であり、ホスト評価上も**独立再現された確定 EDA**として強い。docs/competition_summary.md へ逆輸入する価値がある。

---

## 要修正・矛盾点(CONTRADICTED / 要訂正)

### 1. 【最重要】公式指標 pooled RMSE=15.9099 への言及が皆無 — per-well との混同危険

writeup は §3-§10 の**全ての表**(baseline 12.81 / GR マッチ 32.88 / gate 13.726 等)を per-well 平均で提示し、**公式 pooled RMSE に一度も触れていない**。矛盾ではないが集計軸が公式と異なる:

- exp001 は同一計算で **pooled=15.9099 / per-well 平均=12.81 / per-well 中央値=10.67** の 3 つを明示。
- pooled(15.91)> per-well 中央値(10.67)の乖離機序=**長い well ほど後半で TVT ドリフト＋評価点重み大**(exp135: worst5%=39 井で SSE の 51%)。
- CLAUDE.md および docs/all_exps.md はすべて **pooled 15.9099 を flat 下限ベースライン**として基準にしている。

**アクション**: 「本コンペ公式指標は全予測点プールの pooled RMSE=15.91、本 writeup の 12.81 系は診断用 per-well 平均」という橋渡し注記を必須で追加。これが無いと読者・ホストが 12.81 を公式スコアと誤認する。

### 2. GR アラインメント高相関(0.80)の機序解釈が甘い — ビルド区間支配を欠く

writeup §2.5 は prefix GR↔型井 GR 相関 mean0.8005/median0.8141 を「物理的に本物の信号で LB アーティファクトでない」で結論。**数値は正しい**が機序が不足:

- exp002: この 0.81 は**主にビルド区間**(縦→横で TVT が数百 ft 動く既知部)由来。評価ゾーン(=全水平ラテラル、TVT±20ft しか動かない)では逆問題 GR→TVT の SNR が極端に低く**非一意**(単一地層で level 方向にエイリアス)。
- exp078/080-086: standalone GR レジストレーションは全方式 ≒ persistence、動かす自由を与えるほど悪化、**honest 11ft 不可・天井 12.8-13ft**。
- exp073: 真 TVT 既知でも GR 残差 std11.6API(説明率 39%)、点単位測位の上限は低い。

**訂正**: 「相関が高いこと ≠ 評価ゾーンで使えること。GR の正しい使い道は**絶対測位でなく level 補正/blend 部品**」を明記。writeup が §4 で「trust 問題(逆問題)が本質」と部分的に捉えているのは正しいので、§2.5 と §4 を機序で繋ぐと強くなる。

### 3. model-package tiny blend「7.261→7.218 改善」を実利得扱いするのは危険

writeup §6.5 は弱 base 上での +0.043 public 改善を「base 依存の教訓」として提示。base 依存論自体は妥当(直交性天井=強 base は既に誤差部分空間をカバー, exp093)だが:

- exp162 実測: lb7295 系 NB の**全体 honest 773 CV=9.136**(persist15.9099 で検算済)。public LB7.295 は PF/selector 重テールの **favorable draw**で private~9-10 に回帰する見込み。
- exp124: joint gate blend は CV8.06 でも提出 LB8.831(+0.43 悪化)= thin-tail 非転移の実例。

**訂正**: +0.043 の public 改善は **52 井 draw ノイズ内で private 無意味の公算**。「改善した」を実利得と扱わず「弱 base の public 上の見かけ改善」と限定すべき。public-overlap RMSE 0.01 台での比較も overlap=リーク近傍で private 非転移。

### 4. Gold/contact prefix calibration を「strong when consistency holds」と肯定寄り(PARTIAL)

writeup §6.3 は prefix 整合が高い時の高信頼 override を肯定的に記述。方向(contact は guard 必須)は正しいが:

- exp094: Gold prefix-cal を honest 化して適用すると **CV+0.29 悪化**(267 井適用の 62.9% が悪化、prefix で勝つ候補が ill-posed な eval へ非転移)。
- 公開 NB で Gold/contact が効いたのは cell36/38 の **overlap contact = train copy 真 TVT を読むラベルリーク**由来。override 除去版でも public LB 7.244≒7.295(exp162)。

**訂正**: honest 条件下では Gold/contact override 自体が net 負。public で効いた分は hidden/private で no-op。「strong」より「public overlap 限定・honest 化すると転移せず」が正確。

---

## 補強できる点(REFINED)

方向は正しいが、私の EXP がより精密な数値/機序を持つ箇所。

| writeup の主張 | EXP による精密化 | 根拠 |
|---|---|---|
| Robust projection(TVT+Z 低次射影)を「conservative に使用」と控えめ | 実測では**単一最大の後処理レバー**。dU=(TVT+Z)−anchor の robust deg-4 射影で honest CV 8.258→8.182(−0.076)→**提出 LB8.545=チーム最良**。deg2/3 は悪化し deg4 で反転という精密条件も保有 | exp094 |
| 学習ゲート OOF corr 一律 0.02-0.05 で失敗 | 予測ターゲットで信号量が違う。**改善量**予測は corr~0.02-0.05 だが**難易度**予測は OOS R²~0.16(完全ゼロでない)。純幾何(frac_extrap/z_span)は ≈0 | exp105, exp127 |
| Bayesian smoother: structural prior 24.09 / mixed 21.39 で大敗 | regime が完全対応:structural 24.09 ≒ 私の free level/slope **26.99**(exp088)、mixed 21.39 ≒ free-δ **20.55**(exp083)。私はさらに **−0.56 の弱信号**(向き corr0.43)を分離した精緻化を保有 | exp088, exp083, exp080(NCC18.30) |
| PF/beam alignment は guard すれば有用・アンカーへ保守ブレンド | 私の追加条件: 救済標的は**同種 PF でなく異手法(UK)**にすると thin-tail 頑健化(P 改善 0.80→1.00)。異手法 rescue が LB 転移する唯一の路線 | exp168, exp169(Blend C LB8.593), exp149 |
| blend weight 微調整は robust 改善でない | 同一 arm 内は直交性天井でフラット(exp093, w=0.83-0.85)だが**モデルクラス多様性ブレンドは別レバー**として実 LB 利得(LB8.399→8.160, −0.239) | exp093, exp152 |
| naive slope 外挿 mean59.33 で失敗 | 機序一致:dip 線形外挿は overshoot(exp123 pos_motion=23.67)、zfollow=55.78(exp037)。評価ゾーンほぼ水平(ΔTVT≈0)ゆえ pre-PS 傾き外挿は反物理 | exp123, exp037 |

---

## 裏が取れた点(CONFIRMED、要約)

- **データ構造・テール統計・GR 欠損・flat 分布**: 全数値が 773 井実データと小数点まで一致(照合官の独立再計算)。EDA の正確性は完璧。
- **検証哲学**(連続末尾テール模擬・ランダム分割回避): CLAUDE.md ローカル CV 鉄則・exp010(flat CV15.91≒LB15.88 完全転移)と方向一致。
- **中核洞察「when should we trust it?」**: exp096(発散井が全 SSE の 57%)、exp098(GR が良い事前を悪化)、exp127/128(選択の壁, oracle 天井 7.80 も実選択器 21-28)、exp135(易井過剰移動 median+0.72)が独立に裏付け。
- **単純観測ゲートは flat を超えない**: exp105(全 leak-free OOS ゲート悪化, headroom0.47ft)、exp164(z_span 発散 AUC0.508・n_eval0.521≈乱数)、exp012/015/024。
- **Heel/Affine GR 校正は LB 悪化**: exp037(affine26.59)、exp131①(corr−0.115・最適 α*=0.02)、exp157(最良 σ=0)で**三重**に裏取り。discussion #712037 の「heel 較正 80%回収」楽観も否定済。
- **anchor residual(ΔTVT)modeling が絶対 TVT より安定**: 私の常用パイプ exp075/exp041 の中核設計。exp102(絶対 POS 化は +2.68ft 悪化)。
- **multi-reference contact override が改善しない**: exp116(TVT=EGFDL−Z+C は残差 0.007ft の厳密恒等式=各 contact は既知 Z と冗長)。
- **public 可視 test=3 井**(000d7d20/00bbac68/00e12e8b)が train にも存在=フォーマット確認用: input/test・input/train 双方に実在を ls 確認、CLAUDE.md と整合。

---

## writeup が見落としている EXP 知見(書けば価値が上がる)

1. **exp168: arm 不一致 gate が実際に LB 転移した具体数値**。writeup が §5/§9 で「beam disagreement」を名前だけ挙げる箇所を、私は実装・数値化・deploy 済:arm 不一致 dis_ab=RMS(p_a−p_b)=√((g_aa+g_bb−2g_ab)/n) は**真値相殺で leak-free**、崩壊/救済予測 **AUC0.98**(発散 0.76)、幾何 z_span/n_eval≈0.5 を圧倒。gate LB8.901(base8.929 から −0.028)。**Gram/複数 arm から「無料」に得られる**(PF 再実行不要)点が writeup に無い最大の逆輸入対象。

2. **path-level confidence でも net-gain は出ない(温度感の修正)**。writeup は path-level を「有望方向」と楽観するが、私は「**信号は強い(AUC0.76-0.98)のに score レバーは小さい**」を実証:exp168 per-well routing は固定 blend を超えず価値は**易井 no-harm(downside protection)のみ**、exp128 oracle path 選択天井 7.80 も deployed blend8.06 を −0.26 のみ、exp164 seed 不一致 AUC0.76 でも得量 ~0.015ft。理由=(1)選択は参照精度で頭打ち、(2)利得は重テール局在で LB 非転移リスク(exp124 thin-tail REFUTED)。

3. **PF likelihood と disagreement の分解**。writeup §9 表が「PF likelihood」を confidence 信号に列挙するが、within-path/single-seed の GR 適合尤度・雲集中は**弱く、しかも confidently-wrong**:exp125(neff↔誤差 Spearman−0.006, 最集中 step の 45% が >3ft 外す)、exp096(soft 診断 null)、exp062(avg_loglik は rmse 無相関, seed_std のみ ρ+0.51)。**効くのは between-seed/between-arm の不一致であって within-path 尤度でない**と分解すべき。

4. **部分集合サンプリングが重テール手法を楽観化する(exp012)**。writeup の検証哲学に、私のより鋭い定量教訓「ランダム 160 井では PF が honest9.45→フル 773 で 11.08 と −1.6ft 楽観化」を足すと、検証設計の説得力が増す。

---

## 中間賞 writeup としての改善提案

ホスト評価を意識し、独自性(新規測定)を際立たせ、過剰主張を除く具体アクション:

1. **公式指標の橋渡し注記を冒頭に追加(必須)**。「本 writeup の RMSE は診断用 per-well 平均。公式指標は pooled RMSE で flat baseline=15.91」。これが最優先の信頼性修正。

2. **§2.5 と §4 を機序で接続**。GR 高相関(0.80)は**ビルド区間支配**、評価ゾーンでは逆問題非一意で level 方向にエイリアス、と明記。「物理信号は本物だが絶対測位に使えず level 補正/blend 部品」という境界条件を格上げ。これが「when to trust」洞察の物理的根拠になる。

3. **§6.5 の model-package「改善」を過剰主張から降格**。+0.043 public は弱 base(favorable draw)上の値で private 無意味の公算、と限定。public-overlap 比較はリーク近傍で private 非転移である旨を明記。

4. **§6.4 Robust projection を「主力後処理」に格上げ**。TVT+Z への低次(deg4)射影は単一最大の後処理レバー(honest CV−0.076→LB−0.095 で over-transfer)。deg 次数依存という精密条件を添えると独自性が際立つ。

5. **path-level confidence の温度感を「breakthrough でなく modest lever」に修正**。arm/seed 間 disagreement は AUC0.98 と強力だが net-gain でなく downside protection、という精密化を足すと、楽観的な「将来路線」提示より遥かに説得力が出る(独立測定として差別化)。

6. **Gold/contact override を honest 条件で再評価**。public で効いた分は overlap ラベルリーク由来で hidden/private では no-op、honest 化すると net 負(+0.29)、と正直に記述すると robustness 哲学(§8, §11)と一貫し、ホストへの誠実さで加点しやすい。

（参照ファイル: writeup 原文 `/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/writeups/rogii_anchors_gr_alignment.md`）