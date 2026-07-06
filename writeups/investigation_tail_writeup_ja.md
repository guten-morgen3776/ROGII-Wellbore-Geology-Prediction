# Writeup調査②: 「The Acquisition Physics of the ROGII Tail」照合調査報告

> **対象writeup**: [rogii_tail_writeup.md](rogii_tail_writeup.md)（2026-07-03, Anthony Yanza）／要約は [summary_tail_writeup_ja.md](summary_tail_writeup_ja.md)。
> **手法**: 6クラスタ並列の照合ワークフロー（tool operator / coherence / 空間 / oracle ladder / 実装系 / 否定実験）→統合。
> **自己検証済み**: 引用EXP(exp050/067/078/083/088 等)は全て実在を確認。`public 6.955` は我々の docs/cv_lb_scores.md に無い(記録上の public 最良は lb7295系 ~7.24 と exp179 推定 ~7.02、自前 honest stack は exp152 **8.160**)= **我々の環境では未到達領域**、だが作成者は別環境なので彼らの実測を否定するものではない(下記★3の扱いを参照)。
>
> **⚠️ 前提**: この writeup は**完全な第三者(競合)による独立の成果**で、作成者は我々の実験を知らず、我々も作成者の実験環境を知らない。本報告は「彼らへの添削」ではなく、**我々(読み手)が彼らの公開主張から何を学び、どれを信用し、どれを割り引くか**の競合インテリジェンス。彼らの環境固有の実測値そのものは否定できない — 物理/統計の一般論に基づく指摘(例: gain の希薄化)と、我々の独立実測との相対比較を区別して読むこと。

---
## 総括

この writeup は**別の参加者(@anthonyyanza)が独立に到達した成果**でありながら、我々の EXP 群の中核結論と**機序レベルで高い整合性**を持つ。「誤差=構造面(EGFDL)推定誤差」(exp116)、「per-well 補正は存在するが選択情報が井とともに来ない=representable not selectable」(exp127/128/105)、「近傍・アナログ特徴は CV を下げるが public/private に非転移」(exp004/144/170)は、我々の複数 EXP が独立に到達した結論と一致 = **我々の方向性が外部から独立再現された強い確証**。

一方で、我々の独立実測と照らすと**額面通り受け取るべきでない点が2系統**ある。第一に、writeup の中核「acquisition tool response operator(affine gain 0.79 / offset 17.8)が微細帯をローパス除去して情報床を作る」という物理帰属は、**統計の一般論と我々の独立実測が別の解釈を支持する**(0.79 は OLS 希薄化で真の TLS ゲインは 1.0、build 区間 hf 比 1.02=ローパス無し)。これは彼らの数値を否定するのでなく「同じデータに対する我々の解釈が違う」件で、物理/統計に基づくので誰が測っても効く指摘。第二に、彼らの「deployable classical system が public 6.955」は、honest CV 8.20 と対で並べると**LB−CV=−1.25 の favorable-draw パターン**に見え、我々の経験ではこの種の public は private で悪化しやすい(彼ら自身も §6 で public に慎重)。

最重要の**新発見(我々に無い)**は「heel 固定 oracle 直線床 7.59」(legal 寄りの床として exp087 の 6.70 より枠組みが良い)と「offset-baseline public score による hidden test 地理距離の legal デコード(~1000ft)」の2点。逆に、彼らが「有望」とする hedge 路線について、我々は発火判定を within-PF near-tie(exp121/164 で null)でなく **cross-method arm 不一致(exp168 AUC 0.98、実際に LB 8.929→8.901 転移)**で行うべきと既に測っている=**我々が一歩先を握る領域**。

---

## 新しい発見(我々のEXPに無い/取り込み候補)

### 1. heel 固定 oracle 直線床 = pooled 7.59ft(担当課題の核心・value=high)

| oracle 種別 | 値 | 出所 | 自由度 |
|---|---|---|---|
| heel 固定・傾きのみ oracle | **7.59** | writeup(NEW) | 切片=既知 heel、傾きのみ自由 |
| 自由最小二乗直線 | 6.70 | exp087/exp154 | 切片も傾きも自由(illegal) |
| 完全2次 oracle | **4.28** | writeup(NEW) | 曲率まで自由 |

- **何が新規か**: EXP は「切片も傾きも真値に合わせる」自由 fit の 6.70(exp087 linfit)しか持たない。writeup の 7.59 は切片を heel 値に固定した別 oracle。7.59 > 6.70 は自由度が1少ない分だけ整合し、差の 0.89ft は「真の切片を heel 値より正確に知る価値」=井別レベル offset のコスト。
- **なぜ価値があるか**: テスト時に heel TVT は既知なので、7.59 は **legal 寄りの直線床**として原理的に妥当。切片に eval 真値を使う exp087 linfit(illegal)より床の枠組みが良く、**取り込み価値が大きい**。ラダー順序 persistence 15.91 > 7.59 > 6.70 も整合。
- **繋がる EXP**: exp087(eval TVT is linear in MD)、exp154(問題=経路積分外挿)。上位陣 ~5.35 が 6.70/7.59 を下回るのは非線形 wiggle(曲率)を当てているから、という解釈は exp154 の「非線形 wiggle を読めば線形床を下回れる、5.6<6.70 は矛盾でない(2026-07-01 訂正済)」と一致。

### 2. offset-baseline public score による hidden test 地理距離の legal デコード(value=high)

- **何が新規か**: EXP は hidden test 距離を直接測れなかった(input/test は提出確認用3井のみ、CLAUDE.md 明記)。我々が持つのは (a) 可視3井の直接測定 nbr 937/961/1261ft(exp005、ただし hidden 非代表)、(b) exp175 の CV↔LB 統計逆推定のみ。writeup の「offset 付き baseline の public score で地理配置を合法デコード → hidden test → 最近傍 train median ~1000ft、test-test 最近傍 1–3kft」は**別手法の初の legal 直接測定**。
- **なぜ価値があるか**: hidden test 200井全体の実距離を初めて legal に与える。~1000ft は exp005 の可視3井(937–1261ft)と整合方向、test-test クラスタ性は exp112(同 typewell-group 内 6,631ft のコンパクトフィールド)と定性整合。
- **留保**: メトリック単井デコードの信頼性・分散が writeup 側で未定量。取り込み時は不確実性の明示が必要。

### 3. whole-toe NCC joint 2-param 探索の定量ダメ押し(value=medium)

- pooled 81ft、正 alias 枝を 31% しか選べず、family oracle 6.4ft。EXP はこの特定の目的関数(全 toe 同時 dip+datum NCC)をこの形では未測。方向・機序は exp128(best-of-K oracle 7.80 vs 実現選択器 9.5–11=representable not selectable)、exp122(ΔGR 谷 oracle でも 3.5ft 外す)、exp159(NCC 窓 rank-of-truth 0.506=ランダム)と完全一致。破綻規模 81ft は exp095(motion-only 94–107)/exp158(AMCL 34–61)と同型。

### 4. deployed stack 残差の自己 oracle 二次補正 = 8.20→3.29(value=high の確証)

- 各井を自身の oracle 二次で補正すると 8.20→3.29。数値は NEW だが、「2係数/井が test 時に何からも回帰不能(全 model 族で負の OOF R²、縮約は全 cohort 悪化)」という結論は exp105/exp100/exp148/exp153 が別角度で独立到達した中心結論と機序まで一致。**取り込みというより我々の複数 EXP 結論の外部独立再現**。

### 5. その他の NEW 定量(補強候補)

- 断面解像 correlation: heel 0.81 / full 0.755 / toe 0.665(EXP は単一 0.81 のみ、exp142 matched corr 0.81 と厳密一致)。
- hz-tw magnitude-squared coherence の断面別スペクトル表(125ft=0.62→5ft=0.12)。
- pad-mate 救済の失敗定量: consensus dip 脱相関 0.0023 vs 単井自身 0.0016 ft/ft、log-to-log datum 3ft 以内 20%、誤差は 7ft 倍数に集中。
- pooled レバーアーム(heel 以降 MD の RMS)=3,124ft、5.35↔残差 dip 1ft/1000ft の換算。

---

## 我々の独立実測と食い違う/額面通り信じるべきでない主張(CONTRADICTED)

> 第三者の writeup なので「彼らへの訂正」ではなく、**我々(読み手)がどの主張を信用し、どれを割り引くか**の判断材料。★1/★2 は物理・統計の一般論に基づくので誰が測っても効く指摘、★3–★5 は「彼らの環境の実測は否定しないが、我々の環境/経験なら額面通りに扱わない」という相対比較。

### ★1. tool operator gain 0.79 は希薄化(dilution)の疑い — 真の振幅ゲインは 1.0(最重要・value=high)

| 量 | writeup 主張 | EXP 実測 | 正しい解釈 |
|---|---|---|---|
| affine gain | **~0.79(物理ツールゲイン)** | OLS slope 0.80、**TLS slope 1.00**、std比 hz/tw=0.99(std_hz22.1/22.4 API)、matched corr 0.81(exp142 T2/T3a) | gain=corr×std比=0.755×~1.0≈0.79=**decorrelation の言い換え**。真の振幅ゲインは型井と同一 |
| affine offset | ~17.8 GR units | 大域加法 offset **−0.44 API**(井別 std 3.02、exp142 T1) | OLS 切片 b=(1−0.79)×平均GR≈0.21×85≈17.8=**gain と結合したアーティファクト**。実在レベルシフトではない |
| build 区間振幅 | ローパス減衰 | **hf比 1.02**(exp157、共通 TVT 系) | build 区間で振幅一致=ローパス無しの直接反証 |

- **なぜ物理/統計として効く指摘か**: OLS slope は cov/var=ρ×(σ比) なので、x 側(型井)に地質ノイズが乗ると必ず 1 未満へ縮む(errors-in-variables 希薄化)。これは測定者に依らない**統計の一般事実**であり、我々は独立に TLS=1.00/std比0.99(振幅同一)を実測している。よって「gain 0.79 は物理ツールゲイン」という帰属は、彼らの環境でも同じ落とし穴の可能性が高い。
- **我々の扱い / 彼らへの含意**: 我々は 0.79 を振幅補正係数として使わない(TLS=1.00 を採る)。もし彼らが operator を synthetic 生成に使い 0.79 を掛けて型井振幅を縮めるなら、**振幅を過小にする実害**が出る恐れがある(§3/§7)。これは相手環境に依らない指摘。

### ★2. 「instrument ローパスが情報床を作る」機序帰属は全面修正(value=high)

- writeup: 微細帯コヒーレンス崩壊 = acquisition physics / instrument information floor。
- EXP(exp142 T3b/exp157 A2): hz/tw 同スペクトル傾き(hz −1.52 / tw −1.60、追加ローパス無し)。細スケール hf-std比 0.45 の分解 = **走向幾何 ~90% + サンプリング ~10% + 装置 ~0%**。build 区間 hf比 1.02 が決定打(hz が縦断すれば微細構造は完全保存)。
- **正しい機序**: toe の低コヒーレンスは「装置が信号を消した」のではなく、(1) 水平坑井が層理に沿って走り微細鉛直周期を縦断しない**走向幾何**、(2) GR が自己相似赤色雑音(exp090、スペクトル傾き −1.5)で**非一意**、が真因。

### ★3. public 6.955 は否定せず「favorable-draw の可能性」として割り引く(value=medium・当初の断定を撤回)

> **訂正**: 当初この項は「6.955 は我々の記録に無い→系の取り違え」と書いたが、**作成者は別環境なので彼らの system が 6.955 を出すこと自体は否定できない**。断定を撤回する。以下は「額面通り受け取らない」相対比較に限定する。

| 指標 | writeup | 我々の記録 | 我々の扱い |
|---|---|---|---|
| honest CV(stack) | 8.20 | 我々の同型 stack は exp094=8.236 / exp152~8.07(clean) | 妥当な水準(CONFIRMED方向) |
| public | **6.955** | 我々の public 最良は lb7295系 ~7.24 / exp179 推定 ~7.02、honest stack は exp152 **8.160** | 我々の環境では未到達。彼らの実測は否定しない |

- 彼らが honest CV 8.20 と public 6.955 を**対で**並べると、LB−CV=**−1.25** という favorable-draw パターンに見える。我々は同種の gap(PF/selector 重テール手法で LB−CV −1.6〜−1.9)を「public 52井 draw の蜃気楼で private ~9–10 に回帰」と実測しており(exp162/exp175/exp179)、**彼らの public も同様に private では悪化しうる**と割り引く。彼ら自身 §6 で public に慎重なので、この見方は writeup とも矛盾しない。
- 我々にとっての含意: 彼らの 6.955 を「private でも 6.955」と誤読しない。最終選択は public でなく honest CV を主指標に(我々の既定方針)。

### ★4. synthetic scale「残るレバー」は我々の独立実測(NO-GO)と食い違う(value=high)

- writeup §7: synthetic 事前学習(measured operator 経由)は残る2大レバー、transfer 曲線はまだ降下中(19.97→15.93)、上位陣 ~1000 倍規模。
- 我々の独立実測(synthetic-data-nogo): 物理合成は offset 復元(10NN R² −0.093)も汎化(正則化 1000 倍で OOF ≤0.12ft 不動、within 床 6.16 で HGB=U2Net タイ飽和)も **NO-GO**。期待効果 ~0.00ft。指標を支配する tail(worst5%=SSE40%)の 72.5% が between=合成が触れないチャネル。唯一の勝ち介入=特徴 likpf −0.88ft(合成の ~9 倍価値)。
- **見解の相違(どちらが正しいかは未決)**: 我々の環境では「レバーは**データ量でなく情報(特徴)**」で、19.97→15.93 は劣化ベースライン内の body 改善に見え classical stack 8.2 に桁違いに遠い。ただし彼らの合成規模・手法は我々と違うので、彼らの環境で transfer が続く可能性を断定的に否定はしない。**我々自身は** synthetic 拡大へは投資せず likpf 型の直交特徴を優先する、というのが我々の取る側。

### ★5. PF+beam 単独「median 4.74 / pooled ~8.5」は我々の経験と食い違う(value=medium, 要確認)

- **median 4.74 は要確認(断定はしない)**: 4.74 は偶然にも、我々の input/test 隠れ3井の smoke RMSE(**4.7403/4.7449**, exp011/178/179。CLAUDE.md が分布推定への使用を禁じるサンプル)とほぼ一致し、我々の comparable な per-well median は **5.63**(exp135 simple PF)。彼らのより精緻な多様PFなら 4.74 が本物の可能性もあるので**断定はしない**が、我々が同種の数字を読むときは「well-median なのか、隠れ3井のような小標本値なのか」を必ず区別する、という注意点。
- **pooled ~8.5 も我々の経験と差**: 我々の環境では PF 系**単独** honest は ~10.7 止まり(exp166 selector 10.17 / exp160 numba 10.72 / exp011 11.08)で、~8.5 は UK+GBDT を足した **stack** で初めて出た。彼らの「多様PF+beam」がより精緻なら単独で 8.5 に届く可能性は否定しないが、我々の実装天井とは食い違う(metric/harness 差の可能性も含め要確認)。

---

## 補強できる点(REFINED)

### 1. 「6地層面は平行=物理」→ ラベル生成物(exp025)

- writeup は平行を**物理的性質**として提示するが、exp025/exp106: 平行は**丸め精度**で成立(井内 form 差=厳密 0.01ft=格納丸め床、affine slope a=1.0 で max|a−1|=2e-5、相互相関 0.980)。1マイル横引きの実地質 isopach 変化 1–60ft に対し観測 0.004ft は 250–10,000 倍小=**地質的に不可能=単一面+6固定 offset+0.01ft 丸めのラベル生成物**。
- 誤差=面推定誤差という帰結は彼らも我々も同じだが、我々の実測では**平行性は物理でなくラベル生成の帰結(単一面の剛体平行移動+0.01ft 丸め)**。彼らが平行性を acquisition physics の物証として読むのは、我々のデータ解釈とは食い違う(彼らの主張を割り引く材料)。

### 2. 「構造面は約99%線形」→ 井内では約45%(exp087)

- exp087: 井内 TVT の linfit 残差 6.70ft vs within 床 9.04ft ⇒ 線形が説明するのは**井内分散の約45%**、非線形残差 6.70ft は無視できない。分解は level 13.1 ⊕ MD 線形傾き 6.1 ⊕ 非線形残差 6.70。
- 彼らの「99%線形」は 98.98%(等方性、exp025)や 0.980(6面相互相関)を linearity と**取り違えた可能性**があり、我々の実測(井内では線形が約45%説明)とは食い違う。「per-well drift+datum で表せる」という定性方向は我々も同意だが、「99%線形」という数字は我々の測定では支持されない。

### 3. 残差 std ~11 の機序帰属を correspondence へ(exp142/073)

- 数値 ~11 は exp073 の eval 残差 std 11.6 API、exp142 の横引き地質ミスマッチ ~13 API とほぼ一致。ただし writeup は「ツール(演算子)の構造化残差」とするが、EXP は**横引き地質ミスマッチ(井別 level offset+横方向地質変化)**と同定し、除去可能な一貫ノイズ層は無いと結論。
- **task ヒントの exp029 √c0≈8ft 対応は単位違い(TVT ft vs GR API)で無効**、対応先は exp142 の ~13 API。

### 4. deployable「anchored continuity decode ~0.3」→ 実測 ~0.1ft(exp094)

- heel アンカーを lateral へ伝播する連続性デコードは exp094 projection(cell20 robust deg-4 多項式)と同一機構で、LB へ転移するのは正しい(方向 CONFIRMED)。ただし実測 deployable 利得は **honest CV −0.076 / LB −0.095 ≈ 0.1ft** であって「near 0.3」は約3倍過大。0.3 は別部品(exp152 多様性 blend −0.24LB 等)との混同の疑い。

### 5. 井間 dip ばらつき 34ft/1000ft のラベル精査(exp067)

- 34ft/1000ft は field 平均 dip 2.1°=37ft/1000ft(exp067、R²0.92 の一様単斜)と数値近似。ただし exp067 は**一様単斜の平均 dip magnitude** であり、writeup が言う「井間 dip ばらつき(spread)」とは概念が別。数値 34≈37 は整合だが「natural well-to-well variation」のラベルは平均 dip との取り違えの可能性。

### 6. selection AUC 0.673 は「どの alias 枝が正か」、exp168 の 0.98 は「崩壊するか」

- 両者は矛盾でなく**ターゲット差**。exp164 の序列(C/max_absdrift 0.75 > seed 不一致 0.69–0.76 ≫ z_span/n_eval 0.5)に彼らの 0.673 は中位で収まる。彼らの「selection is information bound」は我々も同意。**我々にとっての含意**: hedge 発火の判定は選択 AUC(どの枝が正か=0.673)でなく検出 AUC(崩壊するか=exp168 の 0.98)で行う — この2つのターゲットを混同しない。

### 7. coherence スペクトルの先行測定(exp050)を相互参照

- 彼らの hz-vs-tw セクション別測定は**我々に無い新規**だが、Welch coherence² で「低波長ほど落ちるローパス形状」自体は我々も exp050(観測 GR 変化 vs 連鎖律 movement 信号)で先行測定していた(128ft=0.49→32ft=0.35→11ft未満<0.1)。32ft でほぼ一致(0.35 vs 0.38)= 彼らの結論は我々の別測定とも独立整合。断面別(heel/toe)分解の部分が真に新しい所。

---

## 裏が取れた点(CONFIRMED、要約)

- **S = TVT + Z 恒等式**: exp116 の pos=TVT+Z=EGFDL+C_well(残差 0.0066ft)と完全一致。Z は誤差ゼロ寄与で相殺、誤差=面推定誤差に帰着(exp106 裏付け)。
- **datum は heel/PS アンカーで pin、誤差が距離累積**: exp154(経路積分、PS で ≈0→RMS 2.7ft<500→10.8ft@4-8k)、exp106(アンカーでズレ0)。
- **アーキ構成**(数百粒子 PF+beam+マルチスケール NCC+ordinary kriging → 3HGB+2GBT → 非負 ridge → 4次平滑): lb7295 公開 NB/exp094 stack recipe と同型。
- **近傍/アナログ特徴 = CV 改善だが public 悪化**: exp004(CV12.29→LB14.419)、exp144(CV8.60→LB11.673)、exp170(UK+PF 特徴 LB+0.43)、exp005(spatial ~2pt 楽観)。我々の最頻出パターン。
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

## 同じ問いに我々が独立に持つ、彼らに無い結果(我々の差別化点)

> 彼らはこれらを知り得ない(我々の非公開実験)。「彼らの writeup に足すべき」ではなく、**同じ問いを我々の方が先に/深く測れている=競合優位**の整理。彼らが「有望」とする路線の天井を我々が既に測っている点に価値がある。

1. **hedge の検出根拠は within-PF near-tie でなく cross-method arm 不一致(我々は既に測定済)**
   彼らは §5 で「ambiguous core は near-tie probe で detectable」とするが、我々の実測では within-GR/PF の多峰性・near-tie 系は per-well 崩壊を**予測しない**(exp121 二峰率 Spearman −0.07=null、exp164 bimodality AUC −0.07、z_span/n_eval AUC≈0.5)。一方 **exp168 の cross-method arm 不一致 dis_ab は崩壊を AUC 0.98 で leak-free 検出し、実際に LB 8.929→8.901 に転移**(易井を割らず崩壊井のみ base+combined/kde 共発火で rescue)。「detect→hedge」の方向は彼らと一致するが、**我々は検出器を near-tie でなく arm-disagreement で握っている**=実装可能な優位。

2. **exp169C(selector-PF+異手法 UK rescue)が全 PF 系提出を総なめ(LB 8.593)**
   rescue は同手法内でなく**異手法 UK** で thin-tail を頑健化するのが転移安全、gate は AUC でなく「易井で誤発火しない」で選ぶ、CV 最小 ≠ LB 最良(CV8.34 の A は LB8.966、CV9.77 の C が LB8.593)。writeup の hedge 設計に直結する実 LB 実績。

3. **exp143/likpf が「U2Net>HGB」の正体(我々の主レバー)**: 128-seed lik-PF 特徴を HGB に足すだけで −0.88ft(corr_target 0.748)。synthetic より ~9 倍価値。彼らが「残るレバー」を synthetic に置くのに対し、**我々の残レバーはこの直交特徴軸**=方針の違いとして明確に持っておく。

4. **CV 比較は同一分割で測れ**(exp141): U2Net>HGB は fold map 差し替えで反証し「CV 人工物でなく実差」。writeup の各種 CV 値(8.02→7.68 等)を並べる際、分割の同一性が担保されないと比較不能。

5. **exp010/exp104: 律速軸は絶対最近傍距離でなく片側性/PS 距離×型井信頼度 knerr**。writeup は ~1000ft(絶対的に近い)から「近傍問題が再オープン」と結論するが、絶対距離は元々 operative 軸でない(exp010=遠×片側の角のみ LB14.4、exp104=精度は凸包深さ h に非依存 spearman +0.007)。よって ~1000ft と「周縁/spatial shift」は矛盾せず両立し、~1000ft は近傍問題を**何ら再開しない**。

6. **距離減衰曲線は我々の側では健在(彼らは撤回したが我々は独立に保有)**: 彼らは「近傍構造相関の距離減衰 curve を script/log 再現不能で撤回」としたが、我々は同種の曲線を独立実測で保有(exp067 corr 0.74(<300ft)→0.19(>2kft)、exp066 <300ft で |Δρ|7.5ft 共有・between 説明 31%、exp154 局所 dip 300ft で 0.411→0.007)。survey-density 説(誤差=dip-rate×井間距離)も discussion-stop-reforking/exp104 で CONFIRMED。**彼らの writeup で失われた数値を我々は握っている**=我々の空間解析は撤回不要。

---

## あなた(我々)の戦略への含意 — この writeup をどう使うか

第三者の公開 writeup から、我々の campaign に活かす形での含意:

1. **取り込む(採用候補)**: 彼らに固有の**新規測定**で、我々に無いもの — heel 固定 oracle 直線床 7.59(legal 床として exp087 の 6.70 より枠組みが良い)、offset-baseline による hidden test 距離 ~1000ft の legal デコード。前者は我々の oracle ラダーに legal 床として加える価値、後者は手法自体(offset baseline の public score で距離を合法デコード)が我々の未保有ツール。取り込む際は不確実性を明記。

2. **外部裏付けとして安心する(独立収束)**: 「誤差=面推定誤差」「representable not selectable」「近傍特徴は CV改善・public悪化」「per-well 形状は回帰不能(8.20→3.29 oracle だが選択情報が来ない)」「GR は絶対 dip を運ばず dip は Z/切片に宿る」— 全て我々の複数 EXP と独立収束。我々の方向性は正しいと確認でき、継続の安心材料。

3. **割り引く(額面通り信じない)**: 
   - **gain 0.79 / 「instrument ローパスが情報床」** — 統計の一般論(OLS 希薄化)+我々の TLS=1.00・build hf 比 1.02 により、真の振幅ゲインは 1.0・機序は走向幾何+自己相似赤色雑音の公算。彼らの物理帰属は我々の解釈と食い違うので鵜呑みにしない(誰が測っても効く指摘)。
   - **public 6.955** — favorable-draw の可能性として private では悪化前提で読む(彼らの実測は否定しない)。
   - **synthetic が残るレバー** — 我々の実測は NO-GO。我々は synthetic 拡大に投資せず likpf 型直交特徴(−0.88ft, ~9倍価値)を優先する。
   - **99%線形 / 6面平行=物理** — 我々の測定では井内線形は約45%、平行はラベル生成の丸めアーティファクト。

4. **我々が先行している領域(過投資しない/優位を活かす)**: hedge の検出器は near-tie でなく **arm 不一致(AUC0.98, exp168, LB8.929→8.901 転移)**、rescue は同手法内でなく**異手法 UK**(exp169C LB8.593)、path-level confidence は「信号強いが net-gain 小」。彼らが「有望路線」とする所を我々は既に天井まで測っている。

5. **読解上の注意(他者 writeup 一般)**: median 4.74 が well-median か小標本値かを区別する、CV 値の比較は分割の同一性を確認する(exp141)、絶対最近傍距離(~1000ft)と「周縁/spatial shift」(exp010/exp104)は別軸で矛盾しない。

（対象 writeup 原文: [rogii_tail_writeup.md](rogii_tail_writeup.md)）