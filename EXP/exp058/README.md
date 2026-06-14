# exp058 — KNN を PF の「推論過程」にポイント単位で注入(persistence アンカーを KNN へ)⇒ 🔴 NO-GO

## 施策(ユーザー提案)

[exp041](../exp041/README.md) は **井ごと**に selector-PF(selPF)と offset-UK/KNN(UK)の最適配分を割る
(`pred = last + a·sel_delta + b·uk_delta`)。ユーザー提案:

> PF は時系列的な逐次推論なので、井ごとではなく **ポイントごとにどの程度 KNN に寄せるか**でブレンドしては。
> つまり PF の推論「結果」でなく「**推論過程**」に KNN を組み込む。KNN は一括推論なので先に算出可能。
> 例えば PF は flat persistence をアンカーにしているが、**ほとんどの地点で persistence より KNN の方が精度が良い**はず。

これは **per-point**(点単位)の機構であり、design memory の「**結合器不変性**」(井ごとの線形再結合は
lin2 が provably 吸収=寄与0)を**唯一すり抜けうる**クラス。だから検証の価値がある。一方 [exp039](../exp039/README.md)
は「UK を固定σで PF の GR尤度に乗算」を試して NO-GO(body害)だった。本exp はユーザー案の **2つの未検証な差分**
=(1)**per-point 適応的**な寄せ量、(2)UK を **dynamics のアンカー/ドリフト**として使う(尤度ペナルティでなく)を実機検証。

## 検証(全て 773井 leak-free / 3,783,989 評価点。UK は cached k4 LOWO=リークなし)

### Phase 1 — per-point ヘッドルーム(`phase1_headroom.py`, `phase1_headroom.png`)
ユーザー前提と「点単位 vs 井単位」の余地を cache から直接測定:

| 予測 | pooled RMSE |
|---|---|
| flat persistence | 15.9099 |
| selPF / UK | 10.586 / 10.641 |
| lin2 global(.627/.707) | 8.5676 |
| **per-well** oracle convex(selPF,UK) | 6.8998 |
| **per-POINT** oracle convex(selPF,UK) | 6.2169 |
| per-well oracle 2-weight(=exp041) | 3.9876 |

- ✅ **ユーザー前提は正しい**: UK は **72%** の点で persistence に勝つ(selPF も 70%)。KNN は persistence より良いアンカー。
- ✅ **点単位の余地は実在**: per-point oracle 6.22 < per-well 6.90 = **+0.68ft の「点単位でしか取れない」oracle ヘッドルーム**。
  さらに「どちらのアームが良いか」は **約45%の井で井内反転**(mixed) = 点単位が効く構造はある。
- ⚠ だが per-well **2-weight** oracle(3.99)はこの per-point convex(6.22)**より richな枠**。点単位ブレンドの天井は意外と低い。

### Phase 2 — その点単位ウェイトは leak-free に予測可能か(`phase2_realizable.py`)= 🔴 検出の壁
exp031/039 の情報理論的壁。利用可能な leak-free per-point 信号(seed_std, md_since, exp055 R/h/gap, exp029 h,
disagree, |sel|, |uk| 等)で oracle の点別選好を予測:

- **井内demean後の相関はほぼ全てゼロ**(seed_std 0.106→**0.021**, 幾何信号 |r|<0.04, 最良 |sel| −0.10)。
  = exp051「per-point信号は between-well 産物で井内demeanで消える」と一致。
- honest GroupKFold(typewell 54群)の point単位ブレンド = **8.84**(lin2 global OOF **8.62** より +0.22 **悪化**)。
  **点単位の重みを当てられない** → +0.68 の oracle ヘッドルームは取れない。

### Phase 3 — UK を PF 過程に注入(固定強度)(`phase3_ukpf.py`, `phase3_cfg.npz`)
modified `run_particle_filter`(強度0 で原PF を **bit再現** max|Δ|=0 を実証):
- **D(drift-anchor)**: 各ステップのドリフトを momentum外挿 ↔ UKのTVT増分でブレンド(κ)。**UKの形だけ**使い levelは GR が決める=exp039の level-bias 蓄積を回避する設計。
- **L(level-reversion)**: 各ステップ tvt を UK level へ割合λ で引き戻す(=「persistenceでなく KNN をアンカー」の直訳)。

| config | standalone | **refit-lin2 stack** | corr w/ UK | Δtail(worst10%) | Δbody |
|---|---|---|---|---|---|
| control(κ=0) | 11.78 | **8.96**(最良) | 0.54 | 0 | 0 |
| D κ=0.3 | 11.92 | 9.14 | 0.56 | −0.4 | +0.4 |
| D κ=1.0 | 11.28 | 10.51 | 0.90 | −9.9 | +2.2 |
| L λ=0.03 | 10.65 | 10.52 | 0.98 | −11.2 | +1.7 |
| L λ=0.08 | 10.63 | 10.57 | 0.996 | −11.8 | +1.8 |

- **注入すると standalone は改善**(UK は自由PF より良い予測子)**が stack は単調悪化**。理由 = **selPF を UK 化すると
  selPF⊥UK の直交性(=selPF の唯一の stack価値, exp034/038)が壊れる**。corr↑ と stack↑ がほぼ完全対応。
- λ=0.03(3%/step)でも数千ステップで複利的に corr 0.98 = ほぼ UK に潰れる。
- **body害 vs tail救済**は exp039 と同一(tail −9〜12ft / body +2ft)。SSE質量は body(95%)が支配 → net 悪化。

### Phase 3b — **適応的** in-process ゲート(`phase3b_adaptive.py`, `phase3b_cfg.npz`)= ユーザー案の最強形
「ポイントごとにどの程度寄せるか」を**過程の中で** GR の情報量で決める:
- **GA1**: ゲート = そのステップの GR尤度の n_eff(GR が平坦=エイリアス→ UK へ寄せる)
- **GA2**: ゲート = 型井 GR 勾配 |dGR/dTVT|(平坦→ UK へ寄せる)

| config | standalone | stack | corr w/ UK |
|---|---|---|---|
| control | 11.78 | **8.96** | 0.54 |
| GA1(尤度n_eff) | 10.57 | 10.43 | **0.999** |
| GA2(型井勾配) | 10.41 | 10.23 | 0.95 |

- **GA1 は corr → 1.000 で UK に完全崩壊**: GR は**ほぼ全ステップで弱情報**(gs 10–60 + aliasing)なのでゲートが
  **どこでも発火** → UK へ寄り切る。= exp039 の事後分析「実GR尤度は鋭くなく、毎ステップ雲幅ゲートは救済と害を分離できない」を実証。
- GA2 も corr 0.95 で stack 悪化。**tail だけ発火し body を温存するゲートは作れない**(aliasing が遍在)。

## 結論 🔴 NO-GO(全変種で realizable 利得 0/負)

**点単位ヘッドルームは実在するが取れない**。機序を3層で確定:
1. **検出の壁**(Phase 2): 点別の「どちらが良いか」を当てる leak-free 信号が井内で**ゼロ**(exp031/039)。
2. **直交性トレードオフ**(Phase 3, exp038): stack は UK の価値を**既に UK アームで持つ**。selPF へ UK を注入すると
   selPF が UK と冗長化(corr↑)し、**stack の唯一の利得源=直交性**を失う → 注入ゼロの control が最良。
3. **適応ゲートも不可**(Phase 3b): 「GR がエイリアスか」の信号は遍在的に高い → ゲートが全域発火し UK へ崩壊。

exp039(固定σ尤度乗算)を **2つの新機構(drift-anchor・適応GRゲート)+ stack/直交性レンズ**で再確認・一般化。
本命の底上げは依然 **オフセット井空間**([[rogii-key-lever-offset-well]])。

### 何が新しいか(vs exp039)
- exp039 は「尤度に UK を乗算」1機構の body害を net-SSE で示した。本exp は **dynamics アンカー化**(形だけ使う安全設計含む)
  と **過程内適応ゲート**でも閉じることを示し、失敗を **「standalone↑ ⊥ stack↓(直交性崩壊)」** という
  **結合器不変性と接続した一般原理**で説明。**point単位は invariance をすり抜けるが、すり抜けた先に realizable 信号が無い**。

## ★敵対検証(5エージェント workflow, 監査2+steelman2+統合)= 全会一致 NO-GO / 確信度HIGH

全主要数値を**生キャッシュから独立再現**(discrepancy ゼロ・両監査 code_correct/leak_free=true・強度0 bit再現 max|Δ|=0・
UK アンカーが truth でないこと[corr 0.746/mean|Δ|7.3ft]を確認)。**勝てる正直な variant は1つも発見されず**:

- **steelman①(より強い物差し)**: exp041流 per-well **gated GBDT** yardstick を構築(control を lin2 8.96→**8.86**へ改善=
  lin2 が取りこぼす per-well 構造を実際に拾う)。**それでも control が最良**・全注入は悪化(D_k1.0 11.21 / L_l0.08 12.16)。
  **物差しを強くするほど罰則は拡大** = 強い結合器ほど selPF⊥UK 構造を多く換金するので、それを壊す注入の損が顕在化。
- **steelman②(より強い基底)**: 注入の点別シフトを **64-seed sp45 selector(8.6179)** に移植して再stack → **符号反転せず損が拡大**
  (D_k0.3 +0.26 等)。**直交性崩壊は基底非依存**(corrUK を ~0.55 超へ押し上げた量の関数)。
  **決定的クリンチャー**: UK への**線形**混合は **stack の no-op**(全 g<1 で 8.6179, standalone は 9.20 まで下がるのに転移ゼロ
  =結合器不変性)。実 inside-PF 注入が stack を動かすのは**非線形成分のみ**で、その非線形成分が**直交 selPF 信号を殺す**
  (span(sel,uk) への R²: control 0.838→L_l0.03 0.963, 直交残差 5.86→2.03)。

→ 物差し・基底・特徴/ハイパラのいずれを強くしても NO-GO は反転しない。`phase4_gated_yardstick.py`/`phase4b_y3_robustness.py`。

## ファイル
- `phase1_headroom.py` / `phase1_plot.py`(`phase1_headroom.png`) … 点単位ヘッドルーム
- `phase2_realizable.py`(`phase2_oof.npz`) … 検出の壁・honest point単位ブレンド
- `phase3_ukpf.py`(`phase3_cfg.npz`) … 固定 in-process アンカー D/L
- `phase3b_adaptive.py`(`phase3b_cfg.npz`) … 適応 GR ゲート GA1/GA2
- `phase3_diag.py`(`phase3_diag.png`)/`phase3_summary_plot.py`(`phase3_summary.png`) … body/tail と直交性崩壊
- `phase4_gated_yardstick.py`/`phase4b_y3_robustness.py` … 敵対検証(より強い gated 物差し・強基底移植)
- 関連: [exp041](../exp041/README.md)・[exp039](../exp039/README.md)・[exp034](../exp034/README.md)・[exp038](../exp038/README.md)
