# ROGII Wellbore writeup 「Anchors, GR Alignment, and Guarded Geosteering」照合調査報告

> **対象writeup**: [rogii_anchors_gr_alignment.md](rogii_anchors_gr_alignment.md)（2026-07-02）／要約は [summary_anchors_gr_alignment_ja.md](summary_anchors_gr_alignment_ja.md)。
> **手法**: 11クラスタ並列の照合ワークフロー（各エージェントが writeup の主張を memory/・docs/all_exps.md・EXP/*/README.md と実照合）→統合。
> データ統計・flat分布・GR欠損率は照合官が773井から独立再計算し**小数点まで一致**を確認済。
>
> **⚠️ 前提**: この writeup は**完全な第三者(競合)による独立の成果**で、作成者は我々の実験を知らず、我々も作成者の実験環境を知らない。本報告は「彼らへの添削」ではなく、**我々(読み手)が彼らの公開主張から何を学び、どれを信用し、どれを割り引くか**という視点の競合インテリジェンス。彼らの環境固有の実測値そのものを否定はできない — 「我々の独立実測では〜」という相対比較として読むこと。

---

## 総括

この writeup は、**別の参加者が独立に到達した成果**でありながら、我々の EXP 知見と**驚くほど高い整合性**を持つ。データ構造・テール統計・GR 欠損率・flat baseline の分布統計は我々の 773 井実データと**小数点まで一致**(照合官が独立再計算)。中核洞察「GR に信号があるか、ではなく、いつそれを信じるか」も、我々の最も反復された結論(exp096/098/127/128/135/168)と**独立収束**しており、これは我々の方向性が外部から裏付けられたことを意味する(=安心材料)。

一方で、我々の独立実測と照らすと**額面通りに受け取るべきでない主張**が 2 系統ある。(1) 全 RMSE 数値(flat 12.81 等)は **per-well 平均**で、公式 **pooled RMSE=15.9099(exp001)** とは別軸 — 我々が彼らの数字を公式スコアと**取り違えない**ための注意。(2) GR アラインメントの高相関(0.80)は**主にビルド区間由来**で、評価ゾーンでは逆問題が非一意(exp002/exp073/exp083) — 「相関が高い=測位に使える」ではない。逆に、彼らが「将来の有望路線」として楽観する path-level confidence は、我々が **exp168 で既に実装・数値化・deploy 済(arm 不一致 AUC0.98, LB8.901)**で、しかも **net-gain は出ず downside protection 止まり**と実測済 = **我々の方が一歩先を測れている領域**。

---

## 新しい発見(我々のEXPに無い/取り込み候補)

writeup 側が独自に測定し、我々の EXP に同一実装が無い確定値。

| 項目 | writeup の新規測定 | 取り込み価値 | 繋がる EXP |
|---|---|---|---|
| **隠しテール構造の確定 EDA 表** | 平均井長 6587.65 / テール平均 4895.20・中央 4840 / 隠し率 73.3% / ブロック数=全 773 井きっちり 1 | 773 井直接再計算で**全数値一致**。EXP に一括記録なし → docs に残す価値大 | data-preps-includes-build-and-lateral(評価ゾーン中央 4839ft と整合) |
| **テール内 TVT 移動の分布統計** | mean 29.41 / median 26.37 / p95 54.42 / **max 121.84** ft | 4 数値完全一致。EXP はテール移動を分布数値化していない。max121.84 の重テールは断層ステップ井の実在と整合 | data-tvt-contains-fault-steps, exp150, exp089(wander~26ft) |
| **GR 欠損率(prefix/tail 分解)** | all 29.4% / prefix 23.6% / tail 31.5%(中央・最大併記で 9 値) | 9 値すべて一致。**tail(31.5%)> prefix(23.6%)= テールで GR マッチ信頼性が下がる**理由付けは正しく EXP に欠損率集計が無い | — |
| **flat 分布の裾** | flat p95=29.01 / max=70.64 | exp001 は mean/median/pooled のみ報告。§4 の個別井 flat RMSE(70.25, 70.63)と max70.64 が整合し蓋然性高(UNVERIFIABLE だが棄却材料なし) | exp001 |
| **cheap GR-match の oracle 分解** | always-flat 12.81 / always-match 32.88 / **oracle min = 11.94(採用 9.4% 井)** | EXP に同一実装なし。「少数 drift 井のみ救い全体利得は −0.87mean 止まり」の具体分解は診断値として有用 | exp073(honest match 13.4), exp074(oracle spike 9.84), exp128 |

これらは彼らが独立に測り、我々の EXP に**一括記録が無い**確定 EDA。全て 773 井で再計算し一致を確認済なので、**我々の docs/competition_summary.md へ取り込む価値**がある(彼らの writeup を出典として明記)。

---

## 我々の独立実測と食い違う/額面通り信じるべきでない彼らの主張(CONTRADICTED)

> 第三者の writeup なので「彼らへの訂正」ではなく、**我々(読み手)が彼らのどの主張を信用し、どれを割り引くか**の判断材料。数値は彼らの環境での実測なので直接否定はせず、「我々の独立実測では〜」という相対で扱う。

### 1. 【最重要】全 RMSE が per-well 平均 — 公式 pooled(15.9099)と混同しないこと

writeup は §3-§10 の**全ての表**(baseline 12.81 / GR マッチ 32.88 / gate 13.726 等)を per-well 平均で提示し、**公式 pooled RMSE に一度も触れていない**。矛盾ではないが集計軸が公式と異なる:

- exp001 は同一計算で **pooled=15.9099 / per-well 平均=12.81 / per-well 中央値=10.67** の 3 つを明示。
- pooled(15.91)> per-well 中央値(10.67)の乖離機序=**長い well ほど後半で TVT ドリフト＋評価点重み大**(exp135: worst5%=39 井で SSE の 51%)。
- CLAUDE.md および docs/all_exps.md はすべて **pooled 15.9099 を flat 下限ベースライン**として基準にしている。

**我々の扱い**: 彼らの 12.81 系を公式 pooled(=15.91 が flat 下限)と**混同しない**。彼らの数字は per-well 平均という別軸として読む(矛盾ではなく集計軸違い)。他者の writeup を読む際の一般的注意点でもある。

### 2. GR アラインメント高相関(0.80)を「測位に使える」と読み替えないこと

writeup §2.5 は prefix GR↔型井 GR 相関 mean0.8005/median0.8141 を「物理的に本物の信号で LB アーティファクトでない」と結論。**数値は我々の実測と一致(本物)**だが、我々の独立実測はこの相関の機序を切り分けている:

- exp002: この 0.81 は**主にビルド区間**(縦→横で TVT が数百 ft 動く既知部)由来。評価ゾーン(=全水平ラテラル、TVT±20ft しか動かない)では逆問題 GR→TVT の SNR が極端に低く**非一意**(単一地層で level 方向にエイリアス)。
- exp078/080-086: standalone GR レジストレーションは全方式 ≒ persistence、動かす自由を与えるほど悪化、**honest 11ft 不可・天井 12.8-13ft**。
- exp073: 真 TVT 既知でも GR 残差 std11.6API(説明率 39%)、点単位測位の上限は低い。

**我々の見立て**: 相関 0.80 は本物だが、**主にビルド区間由来で評価ゾーンでは非一意**。彼らの「GR アラインメントは物理的に本物」を「だから評価ゾーンで測位に使える」と読み替えないこと。彼らが §4 で「trust 問題(逆問題)が本質」と捉えている部分は、我々の実測(GR は絶対測位でなく level 補正/blend 部品)と一致しており、そこは信用してよい。

### 3. model-package tiny blend「7.261→7.218」を実利得と受け取らない

writeup §6.5 は弱 base 上での +0.043 public 改善を「base 依存の教訓」として提示。base 依存論自体は我々の実測と整合(直交性天井=強 base は既に誤差部分空間をカバー, exp093)だが、public 上の +0.043 の解釈には我々の実測が警告を出す:

- exp162 実測: lb7295 系 NB の**全体 honest 773 CV=9.136**(persist15.9099 で検算済)。public LB7.295 は PF/selector 重テールの **favorable draw**で private~9-10 に回帰する見込み。
- exp124: joint gate blend は CV8.06 でも提出 LB8.831(+0.43 悪化)= thin-tail 非転移の実例。

**我々の扱い**: ここは2つの別指標を区別する必要がある —
- **+0.043(7.261→7.218)= public LB(実 hidden test ≈52井)上の変化**で、52井 draw ノイズ(±1.6)内。私が前に「public=サンプル3井」と混同したのは誤り(public LB とサンプル3井は別集合)。
- **0.0132→0.0237 = 彼らが train と重複する overlap 井(=答えが読める train コピー)で取った near-oracle な local 検証値**(だから絶対値が 0.01ft と非現実的に小さく、検証信号としての信頼度が低い)。

どちらも private の実利得を意味しない → **我々ならこの model-package 案を採らない**。※彼らの system・環境は別なので数値自体は否定しない。

### 4. Gold/contact prefix calibration「strong」を採用前提にしない(PARTIAL)

writeup §6.3 は prefix 整合が高い時の高信頼 override を肯定的に記述。方向(contact は guard 必須)は我々の実測と一致するが、「strong」の評価には我々の実測が反例を出す:

- exp094: Gold prefix-cal を honest 化して適用すると **CV +0.29〜+4.42 悪化**(conservative +0.29/balanced +1.31/aggressive +4.42、全 P(gain)=0、prefix で勝つ候補が ill-posed な eval へ非転移)。
- **実 test にはサーフェス(contact)列が無い**(スキーマ=`MD,X,Y,Z,GR,TVT_input` のみ)→ contact override は private で**構造的に no-op**(効きも害もしない)。
- ⚠ **「public は overlap リークで上振れ」は撤回**: lb7295 系公開NB の good public LB は overlap contact override では説明できない。override 除去版でも public LB **7.244≒7.295**(Δ<0.05 ノイズ内, exp162 実測)= 主因は PF/selector 重テールの **favorable public draw**。当初のリーク帰属は exp162 で否定済(public LB は提出確認用サンプル3井とは別集合)。

**我々の実測**: 彼らが「strong」と評するのは、prefix(ビルド区間寄り・GR照合容易)での整合が評価ゾーン(非一意)へ**転移しない**ため我々の環境では成立しない(exp094 honest で net 負)。加えて実 test に surface 列が無く private では no-op → **採用候補にしない**(彼らの環境で効いている可能性は否定しない)。

---

## 補強できる点(REFINED)

方向は正しいが、我々の EXP がより精密な数値/機序を持つ箇所。

| writeup の主張 | EXP による精密化 | 根拠 |
|---|---|---|
| Robust projection(TVT+Z 低次射影)を「conservative に使用」と控えめ | 実測では**単一最大の後処理レバー**。dU=(TVT+Z)−anchor の robust deg-4 射影で honest CV 8.258→8.182(−0.076)→**提出 LB8.545=チーム最良**。deg2/3 は悪化し deg4 で反転という精密条件も保有 | exp094 |
| 学習ゲート OOF corr 一律 0.02-0.05 で失敗 | 予測ターゲットで信号量が違う。**改善量**予測は corr~0.02-0.05 だが**難易度**予測は OOS R²~0.16(完全ゼロでない)。純幾何(frac_extrap/z_span)は ≈0 | exp105, exp127 |
| Bayesian smoother: structural prior 24.09 / mixed 21.39 で大敗 | regime が完全対応:structural 24.09 ≒ 我々の free level/slope **26.99**(exp088)、mixed 21.39 ≒ free-δ **20.55**(exp083)。我々はさらに **−0.56 の弱信号**(向き corr0.43)を分離した精緻化を保有 | exp088, exp083, exp080(NCC18.30) |
| PF/beam alignment は guard すれば有用・アンカーへ保守ブレンド | 我々の追加条件: 救済標的は**同種 PF でなく異手法(UK)**にすると thin-tail 頑健化(P 改善 0.80→1.00)。異手法 rescue が LB 転移する唯一の路線 | exp168, exp169(Blend C LB8.593), exp149 |
| blend weight 微調整は robust 改善でない | 同一 arm 内は直交性天井でフラット(exp093, w=0.83-0.85)だが**モデルクラス多様性ブレンドは別レバー**として実 LB 利得(LB8.399→8.160, −0.239) | exp093, exp152 |
| naive slope 外挿 mean59.33 で失敗 | 機序一致:dip 線形外挿は overshoot(exp123 pos_motion=23.67)、zfollow=55.78(exp037)。評価ゾーンほぼ水平(ΔTVT≈0)ゆえ pre-PS 傾き外挿は反物理 | exp123, exp037 |

---

## 裏が取れた点(CONFIRMED、要約)

- **データ構造・テール統計・GR 欠損・flat 分布**: 全数値が 773 井実データと小数点まで一致(照合官の独立再計算)。EDA の正確性は完璧。
- **検証哲学**(連続末尾テール模擬・ランダム分割回避): CLAUDE.md ローカル CV 鉄則・exp010(flat CV15.91≒LB15.88 完全転移)と方向一致。
- **中核洞察「when should we trust it?」**: exp096(発散井が全 SSE の 57%)、exp098(GR が良い事前を悪化)、exp127/128(選択の壁, oracle 天井 7.80 も実選択器 21-28)、exp135(易井過剰移動 median+0.72)が独立に裏付け。
- **単純観測ゲートは flat を超えない**: exp105(全 leak-free OOS ゲート悪化, headroom0.47ft)、exp164(z_span 発散 AUC0.508・n_eval0.521≈乱数)、exp012/015/024。
- **Heel/Affine GR 校正は LB 悪化**: exp037(affine26.59)、exp131①(corr−0.115・最適 α*=0.02)、exp157(最良 σ=0)で**三重**に裏取り。discussion #712037 の「heel 較正 80%回収」楽観も否定済。
- **anchor residual(ΔTVT)modeling が絶対 TVT より安定**: 我々の常用パイプ exp075/exp041 の中核設計。exp102(絶対 POS 化は +2.68ft 悪化)。
- **multi-reference contact override が改善しない**: exp116(TVT=EGFDL−Z+C は残差 0.007ft の厳密恒等式=各 contact は既知 Z と冗長)。
- **public 可視 test=3 井**(000d7d20/00bbac68/00e12e8b)が train にも存在=フォーマット確認用: input/test・input/train 双方に実在を ls 確認、CLAUDE.md と整合。

---

## 同じ問いに我々が独立に持つ、彼らに無い結果(我々の差別化点)

> 彼らはこれらを知り得ない(我々の非公開実験)。「彼らの writeup に足すべき」ではなく、**同じ問いを我々の方が先に/深く測れている=競合優位**の整理。彼らが「有望」と楽観する路線を、我々が既に測って天井を知っている点に価値がある。

1. **exp168: path-level confidence(arm 不一致)は既に実装・deploy 済で LB 転移も測定済**。彼らが §5/§9 で「beam disagreement」を名前だけ挙げ「将来の有望路線」とする箇所を、我々は実装・数値化・deploy 済:arm 不一致 dis_ab=RMS(p_a−p_b)=√((g_aa+g_bb−2g_ab)/n) は**真値相殺で leak-free**、崩壊/救済予測 **AUC0.98**(発散 0.76)、幾何 z_span/n_eval≈0.5 を圧倒。gate LB8.901(base8.929 から −0.028)。**Gram/複数 arm から「無料」に得られる**(PF 再実行不要)= 我々が既に握っている優位。

2. **path-level confidence でも net-gain は出ないと我々は既に測っている(彼らの楽観への冷却剤)**。彼らは path-level を「有望方向」と楽観するが、我々は「**信号は強い(AUC0.76-0.98)のに score レバーは小さい**」を実証:exp168 per-well routing は固定 blend を超えず価値は**易井 no-harm(downside protection)のみ**、exp128 oracle path 選択天井 7.80 も deployed blend8.06 を −0.26 のみ、exp164 seed 不一致 AUC0.76 でも得量 ~0.015ft。理由=(1)選択は参照精度で頭打ち、(2)利得は重テール局在で LB 非転移リスク(exp124 thin-tail REFUTED)。→ **我々自身がこの路線へ過投資しない根拠**でもある。

3. **PF likelihood と disagreement の分解**。writeup §9 表が「PF likelihood」を confidence 信号に列挙するが、within-path/single-seed の GR 適合尤度・雲集中は**弱く、しかも confidently-wrong**:exp125(neff↔誤差 Spearman−0.006, 最集中 step の 45% が >3ft 外す)、exp096(soft 診断 null)、exp062(avg_loglik は rmse 無相関, seed_std のみ ρ+0.51)。**効くのは between-seed/between-arm の不一致であって within-path 尤度でない**と分解すべき。

4. **部分集合サンプリングが重テール手法を楽観化する(exp012)**。writeup の検証哲学に、我々のより鋭い定量教訓「ランダム 160 井では PF が honest9.45→フル 773 で 11.08 と −1.6ft 楽観化」を足すと、検証設計の説得力が増す。

---

## あなた(我々)の戦略への含意 — この writeup をどう使うか

第三者の公開 writeup から、我々の campaign に活かす形での含意:

1. **取り込む(採用)**: 彼らの独立 EDA(隠しテール構造・テール移動分布・GR 欠損の prefix/tail 分解)は 773 井で一致確認済 → 我々の docs へ出典付きで取り込む。彼らの独立到達自体が、我々の方向性(GR は trust 問題/anchor-residual/選択の壁)への**外部裏付け**でもあり、継続の安心材料。

2. **信用してよい(方向一致)**: 「素朴 slope 外挿は破滅(mean59.33)」「単純メタデータ・学習ゲートは flat を超えない」「Heel/Affine GR 校正は悪化」「anchor-residual が絶対 TVT より安定」— いずれも我々の実測と独立収束。彼らの negative results は我々の再投資不要リストと重なる。

3. **割り引く(過信しない)**: 彼らの public 上の見かけ改善(model-package +0.043、public-overlap 0.01 台、Gold/contact「strong」)は、我々の環境では favorable draw / overlap リーク近傍 / honest で net 負。**我々の採用候補にはしない**。彼らの数字を「実利得」と読み替えない。

4. **我々が先行している領域(過投資しない)**: path-level confidence(arm/seed 不一致)は彼らが「有望路線」とするが、我々は既に exp168/128/164 で「AUC0.98 と強いが net-gain 無し・downside protection 止まり」と測定済 → 我々はここへ過剰投資しない。robust projection(TVT+Z 射影)も我々は既に主力後処理として回収済(exp094, LB8.545)。

5. **読解上の注意**: 彼らの RMSE は per-well 平均(公式 pooled 15.91 と別軸)、GR 高相関 0.80 は「本物だが評価ゾーンで測位に使える」ではない。他者 writeup を読むときの一般的な落とし穴として記憶。

（対象 writeup 原文: [rogii_anchors_gr_alignment.md](rogii_anchors_gr_alignment.md)）