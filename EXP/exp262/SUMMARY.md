# exp262 総括 — yiyu ModelB パイプラインの HMM/WARP 構造的対称化

**全数値は 773井 honest OOF・drift空間 pooled RMSE の実測値**（走らせて得た値のみ）。
詳細は [FINDINGS.md](FINDINGS.md) / [IMPLEMENTATION.md](IMPLEMENTATION.md)、設計は [README.md](README.md)。

---

## TL;DR

1. **⑦b「HMM アンカーの sg pass 追加」は本物** — ModelB を **7.5529 → 7.3204（−0.233, P=1.000, 5/5 fold, 95%CI [−0.346, −0.122]）** 改善。これが exp262 の確定成果。
2. **⑦a「WARP アンカーの sg pass」は無効** — e207 で **−0.002（P=0.54, fold符号バラバラ）**。設計書 §2「HMM≡WARP だから対等」は sg pass では成り立たず、**HMM だけが情報を足す**。
3. **⑨ゲート（アンカー vs ModelB を井ごと選択）は限定的** — PairGate（2択）は ModelB 直出しに**負ける**。Scheme2（5択＋緩margin）だけ e207 で僅かに勝つ（後述、ただし leaky 候補依存）。
4. **WARP は必ず exp207 raw を使う** — exp229(multi-seed) は単体は良いが blend で負ける（脱相関が死ぬ）。当初 e229 で組んでしまい e207 に作り直した。
5. **yiyu の絶対値（modelb_v2=6.4145, LB6.012 等）とは比較不能** — 向こうは surface prior 自井leak + WARP ensemble-replay 込み。honest 同士でしか優劣を言えない。

**このパイプラインの最終 honest CV**：保守的には **ModelB v4 直出し = 7.3204**。ゲート込み最良は **7.2287**（Scheme2@0.10, ただし leaky 候補依存で上限寄り）。full249 単体 7.877 から −0.65、exp249 blend 7.483 から −0.25。

---

## 1. 材料アーム（すべて honest OOF）

| アーム | RMSE | full249との誤差相関 | HMMとの相関 |
|---|---:|---:|---:|
| full249 (exp242移植) | 7.8770 | — | 0.4938 |
| HMM (exp223/224) | 11.0444 | 0.4938 | — |
| **WARP exp207 raw（★採用）** | **11.3089** | **0.5047** | **0.2586** |
| WARP exp229 S=3 ens（不採用） | 10.8941 | 0.5674 | 0.2923 |

- **HMM×WARP 相関 0.259** = 両者が full249 と持つ相関(0.50)より低く、分散低減が加法的に効く理想形
- exp229 は単体 0.41 良いが相関が上がる → blend で負ける（[[blend-gains-come-from-decorrelation-not-arm-polish]] の実例）

**アンカー exp249 = 0.60·full249 + 0.20·WARP + 0.20·HMM**（重み固定＝スコープ外）
- e207版 = **7.4831** / e229版 = 7.5343 → **e207 の方が良い**

---

## 2. ModelB standalone（4変種 × WARP実体）

| 変種 | 特徴数 | 構成 | e207 | e229 |
|---|---:|---|---:|---:|
| v2repro | 329 | full249アンカー土台 | 7.7921 | 7.7921 |
| ablation_no_warpsg | 296 | exp249土台・warp_sg も削除 | 7.5552 | 7.6666 |
| v3base | 329 | exp249土台・hmm_sg 無し | 7.5529 | 7.5922 |
| **v4（★本命）** | 368 | exp249土台・**hmm_sg 追加** | **7.3204** | 7.2163 |

※ e229→e207 で v4 が悪化(7.2163→7.3204)・v3base 改善(7.5922→7.5529)。理由は §6。

---

## 3. ★中心結果 — ⑦b HMM sg pass（v4 − v3base）

`hmm_sg_*` 22列 + cross(hmm系) を足しただけの clean A/B（両側とも同じ exp249 土台）。

| WARP実体 | Δ RMSE | 95%CI | P(v4<v3base) | fold符号 | paired-t |
|---|---:|---|---:|---|---:|
| **e207（採用）** | **−0.2325** | [−0.346, −0.122] | **1.0000** | **5/5** | −4.03 (p=0.016) |
| e229 | −0.3758 | [−0.572, −0.209] | 1.0000 | 5/5 | — |

- **CI が 0 を跨がず、5 fold 全勝、P=1.000。プロトコル(e207/e229)によらず本物。**
- 利得の内訳: **level −0.246 / swing −0.078**（井別 offset が主）。井別 456/773 で v4 勝ち
- fold間RMSE sd = v4 0.467 / v3base 0.536（[[warp-ab-variance-floor]] の WARP 1.57 より遥かに小＝GBDT は安定）
- **機序（gain）**: hmm_sg_base_d が gain **9位**、hmm_sg ブロックは warp_sg の約2倍。
  ★設計書が「最重要」と予想した `warp_sg − hmm_sg` は104位で予想は外れ。効いたのは **HMM アンカーの素の露出**。

---

## 4. ⑦a WARP sg pass（v3base − ablation）— 無効

| WARP実体 | Δ RMSE | 95%CI | P | fold符号 |
|---|---:|---|---:|---|
| **e207（採用）** | **−0.0024** | [−0.060, +0.060] | 0.542 | 3/5（バラバラ） |
| e229 | −0.0745 | [−0.163, +0.011] | 0.956 | 4/5 |

**e207 では完全に消滅。** 両方 favorable かつ相互脱相関(0.259)なのに、sg pass では **HMM だけが効き WARP は効かない**。
設計書 §2「HMM≡WARP だから対等に扱え」は **blend/アンカーとしては正しいが sg pass の文脈では成り立たない**。
理由（HMM の状態空間トラッカー経路が候補生成と組み合わさると WARP の積分器型と別情報を出す？）は **未解明**。

---

## 5. ★ゲート後の最終 CV（アンカー exp249 × ModelB v4）

ユーザーが最後に問うた「アンカーと ModelB を井ごとに使い分けた後の CV」。**我々の honest ModelB を通した値**。

| ゲート | 動作 | e207版 | e229版 | (e207)発火 |
|---|---|---:|---:|---:|
| アンカー exp249 単体 | ModelB 不使用 | 7.4831 | 7.5343 | — |
| **direct** | ModelB そのまま | **7.3204** | 7.2163 | 0 |
| capped | 全井 ModelB へ±12移動 | 7.3096 | 7.2128 | 773 |
| **PairGate** | **アンカー vs v4 井ごと2択** | **7.3575** | 7.4356 | 313 |
| Scheme2@0.75 | 5択・厳margin(現行相当) | 7.3103 | 7.4097 | 101 |
| Scheme2@0.00 | 5択・margin=0 | 7.2423 | 7.2713 | 478 |
| **Scheme2@0.10** | 5択・緩margin | **7.2287** ←最良 | 7.2796 | 455 |

**読み方が WARP実体で反転する:**
- **e229**: ModelB(7.2163)が強すぎて全ゲートが direct に負ける → 「ゲートは有害」
- **e207**: ModelB(7.3204)とアンカー(7.4831)の差が縮み、**Scheme2 が direct を −0.09 上回る**（混合に価値が出る）

**ただし2点の留保:**
- ★**PairGate（あなたが言う井ごと2択）は e207 でも direct に負ける**（7.3575 > 7.3204）。効くのは2択でなく Scheme2 の5択＋緩margin。
- ★Scheme2 の追加候補（upf_level/sg_prop/upf_sg_modelb）は **yiyu の leaky 版**。honest に組み直すと利得は縮む → **7.2287 は上限寄り**。保守的な最終値は **direct 7.3204**。

---

## 6. なぜ e229→e207 で数字が動いたか

正しい WARP は exp207 raw（deploy が読む warp_raw_bundle.pt も単一seed）。e229 は誤り。切替で：

- **アンカー改善** 7.5343→7.4831（v3base も 7.5922→7.5529 と改善）
- **v4 悪化** 7.2163→7.3204（v4 内の warp_sg と cross `warp_sg−hmm_sg` が e207=単体11.31 の悪い側になった）
- 結果 ⑦b の効果量が −0.376→−0.233 に縮小（両側が差を詰める向きに動いた）

**教訓**: multi-seed 平均(e229)は単体を磨くが脱相関を殺し、blend/特徴で負ける。
実装上、`build_sidecars.py` に**2つ目の隠れた e229 フォールバック**(`_load_arms_fallback`)があり、
`arms.py` が e207 を返しても等価性ゲートが fallback(e229) を採用していた。修正済み。

---

## 7. ゲート機構そのものの評価（gate_lab 150セル）

※ここは **yiyu の leaky modelb_v2(6.4145) をチャレンジャーにした** gate_lab 実験。§5 の我々の honest ModelB とは別物なので混同しないこと。

- **選択は無選択に負ける**: 全井強制採用 6.3855 < PairGate 6.8531 < アンカー 7.2385。
  [[exp189]](leak-free選択0%回収)/[[exp128]](選択が天井)が yiyu 機構でも再現。
- **margin は非単調**: warp35 は m=0.10 最小(7.0506)、現行 m=0.75(7.1017) は +0.05 の損。
- **アンカー統一は支持**: 土俵を揃えると 6条件すべてで exp249 が warp35 に勝つ（−0.10〜−0.18）。

---

## 8. 留保の解消（3件すべて決着）

| 留保 | 結末 |
|---|---|
| v2repro 再現ゲート失敗(Δ+1.378) | 🟢 **我々の実装にバグ無し**。真因=yiyu の surface prior 自井leak(`EXCLUDE_SELF=0`, 層トップMAE 14.25→0.33ft) + base取り違え(yiyu は full249 でなく upf_level)。両方揃えると **7.4543 vs yiyu 7.4536 = 残差0.0007ft** で再現。**6.41454 は到達不能・合わせにいってはならない** |
| early stopping 不安定 | 🟢 **REFUTED**。premature_stop_cost=0.0（best_iter=177 は真の大域最小）、学習量を揃えても差は残る |
| bootstrap 未実施 | 🟢 実施（井別復元抽出 n=10000, seed固定） |

再現ゲート（全通過）: persistence **15.90985**（公式15.9099一致）/ repro pack EXP1 **6.9571191788** / EXP2 **7.1017385894** / 我々 full249 vs yiyu full249 誤差相関 **0.99999**。

---

## 9. 確定結論と次手

### 確定したこと
- ⑦b **HMM sg pass は堅牢に有効**（−0.233, P=1.0, 5/5, 2プロトコル再現）→ **yiyu 本番に入れる価値あり**
- ⑦a WARP sg pass は無効（−0.002）→ 追加しない
- WARP は **e207 raw** 固定
- ⑨ゲート: PairGate(2択)は無益。Scheme2(緩margin)のみ限定的、しかも leaky 候補依存
- yiyu 絶対値との比較は全て無効

### 次手候補
1. **⑦b を yiyu の本番パイプラインに提案**（彼らの deploy は既に sg pass 機構を持つので hmm アンカー pass を1本足すだけ）
2. Scheme2 候補（upf_level/sg_prop/upf_sg_modelb）を **honest 版に組み直して** §5 の 7.2287 が残るか検証
3. ⑦a=無効・⑦b=有効の非対称の機序解明（HMM トラッカー経路 vs WARP 積分器）

---

## 付録: 実行環境・ファイル

- Python **3.13.0**（lightgbm 4.6.0 / pyarrow）。3.12.8 には無い
- 特徴表 = exp242 の `Xy.parquet`（3.06GB, 3,783,989行×252列）を再利用
- sidecar 0.955 s/well（773井12.4分/アンカー）、学習 ES版 ~30-40分/変種、ピークRSS 8-10.7GB（RAM 16GB）
- 旧 e229 成果物は `artifacts/_e229_archive/` に退避（参照専用）
- 主要 artifacts: `artifacts/final/significance_e207.json`（検定）/ `e207_gate/matrix.csv`（ゲート後）/ `blend/`（ブレンド分解）
- ★既知バグ（未修正）: `train_modelb.py --features ablation_no_warpsg` は sg sidecar 既定が full249 になる。
  exp249 で回すには `--sg-sidecar exp249_sg_path_features.parquet --member-sidecar exp249_member_path_features.parquet` を明示

---

## 10. CV の信頼性（リーク監査）

★全文 → [LEAK_AUDIT.md](LEAK_AUDIT.md) / 図 `artifacts/leak_audit/leak_audit_summary.png`

**結論: v4 の honest CV 7.3204 は信用してよい。**5経路 + shuffled-target probe から実質的なリークは検出されず、
検出分を全部足しても **0.12 ft 以下**。

| 経路 | 判定 | v4 CV への楽観寄与 | 決定的な実測 |
|---|---|---:|---|
| A selector 全井学習（≈706-719井, 依存列 gain 31.1%） | 🟢 実質ゼロ | ≤ **0.020**（CI上端） | 指紋列 blanking Δ = **−0.0002 ft**（全効果は 0.700ft だが汎化 prior `mean_level_delta` gain 70%） |
| B imputer 全井構築（55列, gain 19.2%） | 🟢 検出されず | ≈ **0** | CV vs NOSELF **0.030ft** ⇔ CV vs LEAK **5.90ft**（比 0.005）。fold-mate は Wilcoxon p 0.16-0.43 |
| C full249 の fold honest 性 | 🟢 honest | ≈ **0** | in-fold RMSE own **7.887** / other **1.259** = 比 **6.27** |
| D target 由来列 | 🟢 検出されず | **0** | 最良の単独特徴 RMSE = **7.4831**（= leak-free アンカー）、RMSE<7.0 は 0件、\|r\|>0.95 も 0件 |
| E WARP fold不一致 + epoch選択 | 🟡 小さな楽観 | **0.05-0.10** | warp 除去でアンカー 7.4831→7.6555。HMM は未調整 base（11.04443）で選択リークなし |

**shuffled-target probe（250井）**: 対照 gain **+8.608** に対しシャッフルは **+0.159 / −0.002**（CI が 0 を跨ぐ、ES が 1-20 iter で停止）。
陽性対照で検出力を証明 — **fold 破壊 → 0.449（gain +15.72）** ＝ 分割不一致・行重複があれば必ず見える。
★較正値: 理想的 level リーク（井平均 target 注入）でも **−0.611 ft** しか買えない。

**yiyu との乖離**: 6.4145 は leaky（surface prior 自井 leak, 価値 **0.843 ft**）。honest 等価は **7.7921** で、
**honest 同士なら v4 が 0.47 良い**＝符号が逆転する。leak は train 側にしか効かないので yiyu の LB 6.012 は honest、
その gap −0.40 が我々の族（−0.62〜−0.78）より小さいのは leak で CV が楽観化した向きと一致。

**LB 予測 = 6.4〜6.65（点推定 6.5）**。3通りの独立外挿（アンカー相対 6.395 / 生UKなし族 6.631 / 成分加重 6.40）が一致し、
既に実測済みの exp255 = 6.412 と同帯＝**内挿**。生UK族 0列・cross-well 空間 gain 4.93% で exp248 型の毒は構造的に無い。
⚠️ 提出は **direct 7.3204**（Scheme2@0.10 の 7.2287 は leaky 候補依存 + 発火455井で exp124 型リスク）。

**残る不確実性**: leak-free selector の fold 別再学習は**走らせていない**（memorization 0.03% のため優先度最下位）／
指紋列テストは「同定は絶対深度列でのみ可能」の仮定に依存／yiyu の selector ハイパラ選択バイアスは測れない／
測定は部分集合（selector 120井・probe 250井・imputer 5-100井）で 773フル再実行なし／**v4 は未提出で LB 実測ゼロ**。

---

## 11. ★LB 実測（2026-07-21 提出）— team public LB 最良更新

| 版 | honest CV | **Public LB** | gap | 判定 |
|---|---:|---:|---:|---|
| **v4 direct (e207 WARP)** | 7.3204 | **6.385** | −0.935 | 🟢🟢🟢 **team 最良更新**（exp257 6.556 / exp249 6.558 → **−0.171**） |
| v4 direct (e229 WARP) | 7.2163 | 6.640 | −0.577 | 🔴 CV では良いのに LB で負ける |

### ★ CV と LB で順位が逆転した — e207 採用の判断が実証された

**CV は e229 が −0.104 良い**（7.2163 < 7.3204）のに、**LB は e207 が −0.255 良い**（6.385 < 6.640）。

機序は §1/§6 の通り。multi-seed 平均（e229）は WARP 単体を良くする（11.3089→10.8941）が、
**full249 との誤差相関 0.5047→0.5674 / HMM との相関 0.2586→0.2923 と脱相関を殺す**ため、
アンカー exp249 が e207 7.4831 < e229 7.5343 と逆転する。

これは [[blend-gains-come-from-decorrelation-not-arm-polish]] / [[exp257]] の
「既存アームの精度改善は blend に転移しない（3.3%）」の **LB での決定的実証**であり、
今回は**転移しないどころか害になる**ことまで示された。

★[[exp253]] の「multi-seed は LB に転移する（45%）」と一見矛盾するが**両立する**:
- multi-seed は **standalone アームとしては転移する**
- **blend/特徴の材料としては脱相関を殺して負ける**

→ **材料アームは単体スコアで選ぶな。blend 内の同僚との相関で選べ。**

### ⑦b は「転移する側」だった

[[exp257]] の一般則（**新しい脱相関軸の追加は転移 91% / 既存アームの磨きは 3.3%**）に照らすと、
⑦b HMM sg pass は **新しい脱相関軸の追加**であり転移する側。実際 CV −0.233 が LB でも乗り、
team 最良を更新した。§4 の ⑦a（既存 WARP アームの別経路）が無効だったのとも整合する。

### リーク監査の LB 予測は的中

[LEAK_AUDIT.md](LEAK_AUDIT.md) の予測 **6.4〜6.65（点推定 6.5）** に対し、
実測 e207 **6.385**（わずかに下限を下回る好結果）/ e229 **6.640**（範囲内）。
gap −0.935 も GBDT 系（full249 −0.78）と整合し、監査の「CV は honest」という判定を裏付ける。
