# exp155 — LM-EnRML（アンサンブル平滑化による逆問題TVT推定）の本コンペ適用設計

対象プラン: [lm_enrml_competition_plan.md](lm_enrml_competition_plan.md)
位置づけ図: ![positioning](lm_enrml_positioning.png)（生成: [lm_enrml_positioning.py](lm_enrml_positioning.py)）

LM-EnRML = 勾配不要の **アンサンブル平滑化**（Levenberg-Marquardt トラストリージョン付き Gauss-Newton による iterative ensemble smoother）。
フォワード模型 `g(tvt)=α·typewell_GR(tvt)+β` を既知ゾーンで較正し、評価ゾーンの実測GRに合うTVT列を逆問題で推定する。
本書は (1)7角度の分析 と (2)9主張×2レンズの敵対検証 を統合した、本コンペ適用の設計・修正・採否プロトコルである。

---

## 0. 結論（先に要点）

- **位置づけ**: LM-EnRMLは本コンペの PF系（[[exp011]]/[[exp135]]）・level registration系（[[exp101]]/[[exp134]]）と**完全に同じ問題クラス**（GR尤度でTVTを逆問題推定）。フォワード模型 `α·tw_GR+β` は GR-registration そのもの。
- **standalone天井**: GR-registrationの standalone honest 天井 = **~12.8-13ft**（[[gr-registration-standalone-ceiling]]、検証 confirmed）。persistence(15.91)をわずかに上回るか、動かしすぎると発散(16-26ft)の二択で、**blend honest 8.0-8.2 / U2Net 9.30 / HGB+likpf 9.5355 を単体で塗り替えない**。standalone提出はNO-GO。
- **本命 = 特徴化**: 事後平均→likpf相当の直交補強、事後分散(seed間不一致)→confidence。ただし likpf がすでに between の70%(-0.88ft)を回収済み([[exp143]])・within は 6.16 で U2Net と完全一致(飽和)・[[exp148]]が likpf後残差のR²=0.003(飽和)を実測 → **新規利得は薄い**（事実として置く）。
- **最大リスク = thin-tail 非転移**: 本手法のCV利得はほぼ確実に「発散少数井の救済(median≈0, worst5%集中)」に出る。[[exp132]]/[[exp133]]/[[exp124]] が同型機序で全てLB非転移を実測済み。採否は773フルhonest CVの **diffuse vs thin-tail スクリーン**を必ず通す。
- **プランは現状そのままでは1井も動かない**: §4更新式が次元不一致でクラッシュ（blocker, 検証 confirmed）、§3事前が上昇ランプで真値から線形乖離(prior-mean RMSE ~101-1359ft, 検証 confirmed)、単位バグ複数。§3を直してもなお情報天井(~12.8-13ft)は不変。
- **それでも測る理由**: LM damping(ソルバ側trust region)は [[exp097]] wide-prior発散診断への**初のソルバ側修正**で、特徴は外れても安い(特徴計算のみ)。ただし**機序の新規性は本物だが「効く新規性」は未証明**（C8 verdict: data=partial / mechanism=refuted）。

---

## 1. 問題対応と手法の正体

LM-EnRMLは新手法でなく、本コンペで既に天井が測られた filter-PF / level-registration の **batch-smoother 版**である。

| 論文(LM-EnRML) | コンペ(ROGII) | 既存実装/前例 | 同一性 |
|---|---|---|---|
| 推定対象 = 比抵抗・層境界 | 推定対象 = TVT列 | [exp011/predict_min.py:96-98](../exp011/predict_min.py) | 同じ状態 |
| 既知データ = LWD測定 | 既知データ = 実測GR | — | 同じ観測 |
| フォワード `g(x)` = EMシミュレータ | `g(tvt)=α·tw_GR(tvt)+β` (Typewell補間) | [[exp101]] GR registration / [[exp073]] shift-match | **GR-registration そのもの** |
| 観測尤度 = ガウス misfit | `exp(-0.5((gr-eg)/gs)²)` | [exp011/predict_min.py:122-130](../exp011/predict_min.py) | 同じ尤度 |
| 縮退対策 = アンサンブル更新 | (PFは resample) | [exp011/predict_min.py:133-139](../exp011/predict_min.py) | 機構差(下記§2) |
| 出力 = 事後分布 | `ensemble.mean(0)` → TVT予測 | [exp135/run_pf_dist.py:101](../exp135/run_pf_dist.py) | 同じ readout |
| 指標 = MAE(接触率) | **pooled RMSE**(eval全点プール) | sanity persist=15.9099 | — |

**含意**: 観測オペレータ・目的関数(GR-misfit最小化)が PF と同一なので、LM-EnRMLは PF が落ちた同じ最小解(別地層のGRに合う発散経路)へ引かれる。[[exp127]]:50-56 が「総GR尤度を使う全ての leak-free 選択器が**発散経路を選ぶ**(best-of-16=13.8 vs 全選択器21+)」と実測。batch化はこの選択を回避し得るが、尤度面そのものは同じ([[exp126]]の62%は「GR選好問題」で smoother でも未解決の公算)。

---

## 2. 何が"本当に新しい"か（誇張せず verdict 併記）

| 主張する新規性 | 中身 | Verify verdict | 評価 |
|---|---|---|---|
| **(i) LM damping = ソルバ側 trust region** | λで step を受理/棄却(過大移動を抑制)。PF([[exp011]] MOM=0.998)には無い | C8 data=**partial** / mechanism=**refuted** | 機構は別物。だが[[exp097]]の発散は wide-prior(R²0.223)が真因で**GR尤度面の縮退**(R²0.023)。λはソルバ側でこの**フォワード模型の縮退に触れない**。[[exp098]]/[[exp103]]はGR尤度peakへ寄せると単調悪化(10.42→21.09)を実測 |
| **(ii) batch smoother = premature pruning 無し** | 全eval点を同時逆解析、逐次resampleしない | C8 data=**confirmed**(機構として) | **唯一構造的に新しい**点。[[exp126]](真は93%雲内・物理PONRの~7倍早く枝刈り)/[[exp127]](逐次pruning後の選択がボトルネック)の故障を別機序で回避し得る。だがbulk(80%井)は[[exp135]]で既にfloor~5ft、テール改善は非転移 |
| **(iii) 無情報な所で事前へ復帰=優雅な劣化** | GRが無情報なら事後≈事前=persistenceへ縮退、momentum-RW PFの一方向漂流とは逆 | C2 data=**refuted** / mechanism=**partial** | 前提(GR劣決定 corr≈0.07)は confirmed。**だが結論は成立しない**: プラン§3の事前は persistence でなく**累積RW(cumsum)で上昇ドリフト**(§3参照)。「事前へ復帰」しても復帰先が persistence でなく発散側。実LM-EnRMLシミュ40井で prior~1325ft→post~1292ft(33ftしか縮まず flat 8.9ftに全敗) |

→ **正味**: 「本当に新しい」のは (ii) batch平滑化 の1点のみ。(i)(iii) は [[exp097]]/[[exp151]] が診断した真因(GR過少決定 × アンカー無きmotion漂流)を別の梃子で触るだけで、[[exp149]]が同じ発散井集合で測って thin-tail非転移だった前科がある。

---

## 3. プランの技術的要修正（severity 付き・verdict 反映）

プランは現状そのままでは**1井も動かない**。blocker を潰しても情報天井(§4)は不変だが、まず動かすために以下を順に修正する。

### 3-1. §4 更新式の偏差行列の向き（severity: **blocker** / C1-inversion confirmed）
`dD=(N,d)` を SVD すると `U` がアンサンブル空間(N次元)に住み、L139 `Up.T @ (res_j/Cd)` が `(p,N)@(d,)` で次元不一致 → `d=eval_len(数百〜数千) ≠ N(40-100)` で**全実井クラッシュ**(再現: `ValueError size 200 != 40`)。

> **fix**: 偏差を (状態/観測)×アンサンブル = 転置で持つ。`DM=dX.T (m,N)`, `DD=dD.T (d,N)`。`SVD(DD)→Ud(d,p)`(観測空間), `Vdt(p,N)`。
> `update = DM @ Vdt[:p].T @ diag(Sp) @ solve(inner, Ud[:,:p].T @ (res/√Cd))` → `(m,)` を返す。

### 3-2. §3 事前アンサンブルが上昇ランプ（severity: **blocker** / C1-prior-drift confirmed×2）
`delta_tvt_template = np.diff(typewell_tvt[...])` はソート済み型井TVT軸の差分=**グリッド間隔(773/773井で全正, 中央+0.5ft/step)**。`cumsum` で全メンバーが毎step ~0.5ft上昇 → 中央eval_len≈4801点で**事前平均が +2400ft 上振れ**、prior-mean pooled RMSE = **101-1359ft**(flat persistence 5-13ft, 真eval TVTドリフト中央 -0.20ft でほぼ一定)。[[exp116]]恒等式 `dTVT=dEGFDL−dz` より型井TVTステップは `dz` を引き忘れた `dEGFDL` で、評価ゾーンでは坑井がdipに追従し純TVTドリフト≈0。これは [[exp095]] motion-only破綻(94-107)・[[exp116]] a=-1,b=0(107.5)・[[exp123]] pos化大敗 と同型。

> **fix**: `delta_tvt_template` を**除去**。`ensemble[j] = tvt_start + cumsum(N(0,σ))`(ドリフトなしRW)または `tvt_start + N(0,σ_flat)`(flat摂動)で flat-persistence を中心に置く。dipを入れるなら型井TVT差分でなく **PS前last-30点の既知TVT_inputの傾き × 収縮 c≈0.6**([[exp116]])。生のa=-1線形外挿は数千ftの腕でovershootし107ft級破綻。

### 3-3. §3 事前ノイズ σ の単位バグ（severity: **blocker** / C3/feasibility confirmed）
L75 `sigma = np.sqrt(Cd)*2.0`。Cd は GR残差分散(API², 中央 sqrt(Cd)≈11.6-12.7API)なのに、これを L79-80 で TVT delta(ft) に毎step加算 → API値をft探索幅に流用。√4801×25.4 ≈ **±1759ft**に拡散(eval drift中央7.6ft/最大20.4ftに対し過大)。

> **fix**: 事前ノイズσは **TVT-ft空間**で設定。換算するなら `σ_TVT = σ_GR/|dGR/dTVT| = 11.62/2.327 ≈ 5ft`([[exp073]] tw_grad)。Cd(API²)は §4 の尤度/更新式でのみ使う。

### 3-4. §2 α の OLS 希薄化（severity: **major** / C7-calibration confirmed）
L32-34 `α=cov/var` は OLS で、横引き地質という巨大なx側ノイズで**回帰希薄化**を起こす。[[exp142]]実測: OLS slope中央=**0.801** vs TLS=**0.984**/std比=**0.988**。恒等式 `OLS = corr(0.814) × std_ratio(0.988) = 0.801` が機械精度で成立=減衰の教科書的署名。真のゲイン差はほぼゼロ。

> **fix**: TLS(直交回帰/Deming閉形式)または std比で推定、最も頑健には **α=1.0 固定**。OLSの0.8 は希薄化トラップ。
> **留保**(C7 mechanism partial): 目的が逆問題感度行列なら物理ゲイン(=1.0)が正しいが、目的が予測較正(MMSE denoising)なら OLS縮約が正しい場面もある。逆問題尤度にどちらが効くかは773フルで実測必要。

### 3-5. §2 β(オフセット)較正は触りすぎ注意（severity: **major** / C7/error-structure confirmed, C4 partial）
L35 `β=mean(hz)-α·mean(tw)` を既知ゾーンで較正し eval に固定適用するのは [[exp131]]① と同型。pre-PS GRオフセット較正は `corr(Δ_known, Δ_eval)=-0.115`(無相関〜逆相関)、pooled +1.0ft悪化、最適収縮 **α*=0.02**(=補正しないのが最善)、mean|bias| 1.49→3.82。型井オフセットは固定ツール定数でなく**非定常局所岩相差**。raw型井は既に level offset 中央1.16API≈0.5ftで無バイアス。

> **fix**: β は強収縮(α*≈0.02)または **β=0**。既知ゾーンβの eval 固定適用はしない。
> **注(C4 verdict)**: 「GR-level は全面的に不可視」は言い過ぎ。**clean GR-registration(corr≤0.07)は床を下げないが、PF尤度加重の likpf は between を弱く下げる**(-0.88ft, 70% between, likpf-pred と真levelの raw corr 0.83)。β較正(clean reg側)は転移しないが、likpf側(尤度加重平均)は実利得あり=区別せよ。

### 3-6. §5 Cd 過小推定（severity: **major** / C3/error-structure confirmed）
L48-49 `Cd=var(known残差)` は heel近傍/既知ゾーンで楽観的([[exp130]]/[[exp134]])。eval-zone ナゲット床=**9.54API(91API²)**(同TVT・同ツール・<50ft, facies由来で除去不能)を過小評価 → 遠方評価点でGRを過信し**発散側へ振れる**。

> **fix**: Cd を eval-zone ナゲット床 **9.54API(91API²)以上に膨張**、または PS距離依存(遠方ほど大)。対角スカラー一定でなく距離重み付きCd。

### 3-7. §5 NaN マスク（severity: **major** / feasibility confirmed）
eval-zone GR は平均**31%**(中央30%/最大68%)がNaN(全井に存在, typewellは0%NaN)。NaN行が g(x)/残差/目的関数/更新の一部でしか処理されないと尤度が崩れSVD破綻。λ初期化(L126-127)・obj(L130)も NaN 汚染。

> **fix**: 井ごと固定の `mask=isfinite(gr_eval)` を作り、`D[:,mask]`・`gr_eval[mask]` のみで残差/obj/SVD を計算(obs次元を縮約)。状態は全eval点保持・残差だけマスク。較正も finite点のみ。欠損点はGR拘束を外し persistence 事前で動かす。

### 3-8. d_j 観測摂動の欠落（severity: **major** / C1-inversion confirmed）
式13(L97)・L104 は `d_j=実測GR+ノイズ`(RML要件)と明記するが、コード(L126/130/137/144)は全メンバーに同一 `horizontal_gr_eval` を使う=**決定論的更新**。Emerick&Reynolds/Chen&Oliver の正準RML/EnRMLは `d_j=d_obs+e_j (e_j~N(0,Cd))` が必須で、無いと事後アンサンブルが過小分散→崩壊し後段反復でdD/Spが縮み更新が死ぬ。

> **fix**: 反復前に `d_pert[j] = horizontal_gr_eval + rng.normal(0,√Cd,d)` を生成し `res_j = D[j] - d_pert[j]`。obj/収束判定も同様。提出は mean だが反復健全性に必須。

### 3-9. その他（severity: major〜minor）
- **Cd白色化の位置**(major, C1): raw dDをSVD→Cdを末尾に当てるため `inner=(1+λ)I+Sp²` の Sp²がraw単位で `(1+λ)I` と不整合(Cd~140倍ズレでλダンピング無効化)。fix: SVDは `Cd^{-1/2}·dD` に対して取る。式13は `Cd^{-1/2}` だが実装L139は `res/Cd=Cd⁻¹`(指数不一致)→ `res/√Cd` に統一。
- **localization欠如+ランク崩壊**(major, C1): N=40-100 で状態m=数千。更新は ≤N-1 DOF(m=1000で3.9%)、無localizationで O(1/√N)≈0.16 の spurious相関を量産。fix: MD/TVT距離ベースのSchur積localization(Chen&Oliver)、またはN増・局所窓パッチ更新。
- **§3 type-well軸サンプリング不整合**(major, C1/prior): 型井を eval_len個の「個数index」で切るため、各増分は型井TVT-depth間隔(~0.5ft)で横坑井MDステップ(1ft)に非整列。型井サンプル数(~1296)≪eval_len(~4801)で索引飽和。fix: 事前増分テンプレートに型井TVT軸の個数indexを流用しない。

---

## 4. 誤差構造への適合（何を下げ何を下げないか）

**between/within 分解**(C4 confirmed: 支配誤差=between-well DCレベルオフセット ~60%):

| モデル | total | between | within | between% |
|---|---|---|---|---|
| flat persistence | 15.9099 | 13.0952 | 9.0354 | 67.7% |
| HGB combined_top30 | 10.4142 | 8.0823 | 6.5675 | 60.2% |
| HGB + likpf | 9.5355 | 7.2790 | **6.1597** | 58.3% |
| U2Net refined | 9.3045 | 6.9735 | **6.1598** | 56.2% |

- **between(誤差の~60%)はLM-EnRMLが原理的に触れない**: 空間 pure-nugget(NN corr≈-0.008)かつ clean GR-registration不可視(corr 0.069, 高被覆190井で0.053=純ノイズ)([[exp153]]/[[exp106]]/[[exp134]])。GR尤度を最小化しても真レベルへ収束しない。
- **within(shape)は LM-EnRMLが理論上触れる唯一の場所だが既に飽和**: HGB+likpf within(6.1597) = U2Net refined within(6.1598) で完全一致。[[exp148]] は within が lag-1自己相関0.99997=滑らか・ジャンプ領域はwithin-SSEの0.016%のみ(多峰でない)、[[exp154]] は stack残差短距離増分が白色(搾れる構造は尽きた)。
- **standalone天井 ~12.8-13ft の論拠**: [[gr-registration-standalone-ceiling]] が exp078-088 で ICP/紐/DTW/momentum-PF を網羅し、最良動作点はすべて≒persistence(15.81-18.30)で「動かすほど悪化」。free-level探索は20-26ftへ発散、`corr(oracle GRシフト, true level)=+0.019≒0`。11ft到達には level分散の77%回収が必要だがGRから回収不能。within床=9.04ft(真level既知oracleでも)。
- **likpf 前例(level も特徴で弱く回収可)**: [[exp143]] が likpf 3列をHGBに足すだけで -0.8787ft(うち70.4%が between)。これは [[exp141]]「per-well levelはirreducible」を**部分訂正**する反例で、LM-EnRMLの事後平均/分散が likpf 相当の特徴を生めれば same lever。ただし likpf がすでに飽和([[exp148]] R²0.003)で**残り余地は薄い**。
- **経路積分リスク**: [[exp154]] が誤差=PSアンカーからの経路積分(2.7→10.8ft, SSEの81%が遠方)。プラン §3 `cumsum(delta)` はΔTVT累積=経路積分で**遠方eval点で誤差を増幅**、worst5%テール井([[exp135]] 39井でSSE51%)の発散を悪化させる構造リスク。各eval点を独立に persistence へ強アンカーするパラメータ化が整合([[exp123]] flat-TVTが既に正しいパラメータ化)。

---

## 5. 適用アーキテクチャ（A>B>C）

位置づけ図 [lm_enrml_positioning.png](lm_enrml_positioning.png) 参照。

### (A) 特徴化 = 本命
- **事後平均 → likpf直交補強特徴**: HGB/U2Net への補助列として注入([[exp143]] 系譜)。
- **事後分散(seed間不一致) → confidence特徴**: [[exp125]] が設計済み。**ただし単一アンサンブルの雲幅(width/neff)は発散検知に無力**(neff vs |err| corr -0.006)、効くのは **seed間 disagree**(AUC0.73)。→ LM-EnRMLを **seed違いで複数走らせ seed間不一致を confidence特徴**にするのが唯一の新規軸。
- **正直な期待値**: 事後平均は likpf と高相関(同じGR尤度加重TVT)で新規直交成分が薄い。[[exp128]]「後から選ぶ価値関数」NO-GO(oracle天井7.80でも deployed 8.06を-0.26のみ)。

### (B) blend arm = 従（直交性天井で弱い）
- [[exp093]] 直交性天井: 最適重みは強arm側(w≈0.83-0.85)、弱armの追加精度は既存部分空間内(誤差corr~0.71)。
- **12-13ft arm はほぼ重み0**(C9 confirmed×2): deployed 8.15スタックに 10.4ft arm を混ぜても 8.15@w0.99(利得ゼロ)、9.54ft armでも -0.003ft。break-even則 `ρ* = r_cur/R` より 12.8ft arm が改善するには残差相関 ρ<0.623 が必須だが実armは ρ=0.77-0.93。[[exp124]] e116(standalone12.15)はsimplex重み正確に0。
- 凸ブレンドは `|err| ≤ max(arm)` で破滅井を新生しない**安全**だが、それは弱armを混ぜる価値が無いことの裏返し。
- **注**(C9 caveat): 直交性天井は絶対でない。[[exp152]] U2Net refined31 arm(9.30ft, corr0.767)は天井を破る(8.15→8.02, -0.13ft)。だがそれは 9.30ft かつ最低相関のCNN arm であり、12-13ftのLM-EnRML armは届かない。

### (C) standalone 提出 = 否
GR-registration天井(12.8-13ft)で blend 8.x / U2Net 9.30 を塗り替えない。CV利得は thin-tail で52井LB非転移。

---

## 6. 実装ステップ S1..S6

**ハーネス流用**: [exp135/run_pf_dist.py](../exp135/run_pf_dist.py) をコピーし、`process_well`(45-71)の `run_ens`(line 62) を LM-EnRMLソルバに差替えるのが最小実装。`aggregation`(line 101 `sqrt(sse.sum()/n.sum())`)は公式pooledと同一、`sanity persist=15.9099 / simple-PF=11.0791` が bit一致で再現する健全な土台。

| Step | 内容 | 判定/サニティ |
|---|---|---|
| **S1** | §3修正版で1井動作確認(known後半を擬似PSに)。§4更新式・broadcast・shape error を潰す。N=64/iters=10/p=99% で obj単調減少・λが1/10に収束 | shape error 0、prior単体RMSE が persistence 近傍(>>persistenceなら §3未修正) |
| **S2** | 773フル honest CV。**較正α/β/Cdは各井のknownゾーンのみ**(well-internal=leak-freeでfold外問題なし、[[exp116]]型) | **persist pooled=15.9099 一致**(集計健全性) → simple-PF 11.0791 と比較。GR-reg天井(~13ft)を超えるか第一関門 |
| **S3** | between/within分解 + 分位別(易/難五分位)per-well RMSE | within が PF/U2Net の 6.16床に並ぶか。bulk floor~5ft 平坦化 or テール膨張か |
| **S4** | **diffuse vs thin-tail 判定(必須ゲート)** | §7参照 |
| **S5** | 特徴化検証(事後平均→likpf直交 / seed間分散→confidence)。[[exp148]] §6 STEP-0 desk-check(likpf後残差への増分R²>0.10 かつ worst5%除外で生存)を必須前段 | 増分R²>0.10 & worst5%生存でのみ先へ |
| **S6** | blend検証(直交arm化)。[[exp099]]型 pf_ens 3本目凸arm(-0.055ft)が上限目安 | blend honest 値 |

**計算実現性(C6 feasibility confirmed)**: 訂正版EnRMLマイクロベンチで N=64・10反復=**約152ms/井 → 773フル2.0分 / 5-fold CV 9.8分**(N=128でも CV 24.7分、最長井m=9285でも264ms/井)。Kaggle 9hr制限の0.2%未満で PF系(70-80分)より軽い。実データ寸法: 773井、eval平均4914点(最大9285)、typewell平均1993点。推奨: **N_ensemble=64**(40は感度行列が痩せる、128は利得薄)、反復≤10(obj相対変化<1e-3で早期終了)、打切りランクp=99%分散(実測p≈12、ランク上限N-1)。重い773フルは [exp008 venv](../exp008/) で多コア並列。深層併用時はMPS。**採否は必ず773フル値**([[exp012]]の罠: seed=0の160井で honest9.45→フル11.08と -1.6ft楽観化)。プラン§6 Step5「既知ゾーン後半を擬似評価」は採否に使わない(ビルド寄りで本物の評価ゾーン分布と異なる)。

---

## 7. go/no-go（thin-tail を事前に弾く）

PF/registration系のCV利得が52井LB非転移した前科が**3連続**(同一機序: thin-tail=発散少数井救済, median≈0):

| exp | honest CV | LB | 機序 |
|---|---|---|---|
| [[exp132]] tw-ramp | -0.49 | 9.15→9.220(+0.07) | 利得~83%が10-15発散井, excl-div -0.08, median0 |
| [[exp133]] selector-PF ramp | -0.32 | 8.781→8.817(+0.036) | ~63%が11発散井, excl-div -0.12, median -0.002 |
| [[exp124]] joint gate | -0.18 | 8.399→**8.831(+0.43 逆噴射)** | top10井除外で利得+0.002, helped399/hurt374 |

（C6 verdict: data=partial / mechanism=partial — **PF/reg系3例の thin-tail非転移は強固に confirmed**。ただし正確には決定因は thin-tail/diffuse であって「PF/regクラス」ではない: 同じPF armでも diffuse blend(exp075 LB8.640)は over-transfer する。[[exp149]]は thin-tail判定で**未提出**、[[exp144]]は cross-well空間特徴の別機序失敗で、両者を thin-tail非転移群に括るのは過一般化。）

**diffuse vs thin-tail スクリーン(採否ゲート, S4)**:
- **diffuse(転移見込み)** = (a) median per-well 改善が正 かつ (b) worst5%除外でも利得生存 かつ (c) 同一分割の LM-EnRML−PF dSSEテールに**新たな破滅井なし**([[exp152]]/[[exp144]]教訓) → 提出してLBを読む。
- **thin-tail(非転移)** = 利得が発散worst5%に集中(除外で消える/median≈0) → **提出せず**、特徴(S5)/confidence用途に転用。
- **diffuseでも安心するな**(C6 caveat): [[exp144]] full64 は median per-well Δ=+0.41ft の **diffuse判定をすり抜けてLB+3.1ft失敗**(cross-well特徴 uk_dist_d/tvt116_dip_d の線形外挿発散)。→ LM-EnRMLにcross-well空間外挿特徴を**新規に載せない**。base/well-internal特徴に留める。

---

## 8. 正直なリスクと、それでも測る理由（事実として置く・ゲートにしない）

**リスク(事実)**:
- 支配誤差(~60%)は between-well per-wellレベルオフセットで、空間 pure-nugget かつ clean GR から irreducible([[exp141]]/[[exp153]]/[[exp106]])。LM-EnRMLは within/dip/divergence を触るが between を直接は下げない。
- within は likpf後すでに飽和(6.16=6.16, [[exp143]]/[[exp148]])。誤差は多峰でなく滑らか([[exp148]] MTP多峰逆問題はLB転移≈0ft)。fault jump項は eval zone断層に効きうるが [[exp150]] が「断層はPF発散の3-5%のみ」、[[exp148]]が「断層を完全解像しても≈0ft(ステップ誤差は下流DCオフセット)」を実測 → 割に合わない公算。
- 機序の新規性は本物だが「効く新規性」は未証明(C8 mechanism=refuted: 同観測オペレータ→同じ誤最小解, peak-seeking有害, 最近接プローブ exp103 replica-exchange も単峰漂流で棄却)。
- standalone天井(~12.8-13ft)は我々の blend 8.15(oracle床6.70の+1.5ft=ほぼ情報床, [[exp154]])を塗り替えない。

**それでも測る理由**:
- これまでの PF motion は手書きで over-movement する設計だった。LM damping は [[exp097]] wide-prior発散診断への **初のソルバ側修正**であり、batch平滑化([[exp126]]/[[exp127]]の premature pruning)は本コンペで未対応の構造的軸。
- 特徴化(A)は外れても安い(特徴計算のみ)。seed違い複数走の seed間不一致 confidence は [[exp125]] が「未開拓の最強信号(AUC0.73)」とした軸。
- thin-tail なら S4 で弾ける。**測ってから判断**できる(diffuseに出れば[[exp135]]が名指しした「転移するレバー」)。

→ **次アクション**: S1(§3-2/3-3 のprior修正 + §4更新式の向き修正)から着手。1井で shape error を潰し prior単体RMSE が persistence近傍に来ることを確認 → S2 で 773フル honest CV(sanity 15.9099)。GR-reg天井(~13ft)を超えなければ standalone は早期断念し、特徴化(A)/confidence(seed間)に振り替える。
