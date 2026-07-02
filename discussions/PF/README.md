# Discussion 抽出: PF（Particle Filter）手法の亜種アイデア + hengck23 の投稿

ROGII コンペの Kaggle discussion 全 **105 トピック**を CLI で取得し、
**「PF（粒子フィルタ）の亜種・代替デコーダのアイデアを出している投稿/コメント」**と
**「hengck23 の PF/inversion 関連投稿」**を全抽出・整理したフォルダ。

- 生データ: [raw/](raw/)（`table/`=OP本文+ツリー, `json/`=コメント全文, 取得スクリプト）
- スレッド別クリーン全文: [threads/](threads/)（主要スレッドを Markdown 整形）
- hengck23 投稿の横断まとめ: [hengck23_posts.md](hengck23_posts.md)（全投稿を投稿順に）
- 要約図: [fig_pf_variants.png](fig_pf_variants.png)（左=hengck23のトピック別投稿数, 右=各亜種アイデアの報告RMSE）

![PF亜種サマリ](fig_pf_variants.png)

> 抽出方法: `kaggle competitions topics show` で全105トピックの table(OP本文)+json(コメント) を両取りし、
> `particle filter / PF / k-beam / beam search / viterbi / dynamic program / DTW / MDN / forward sim / inversion / trajectory`
> 等のキーワードで OP本文・全コメントを横断 grep → 該当スレッドを人手で精読して分類。整形は [raw/dump_thread.py](raw/dump_thread.py)、
> hengck23 抽出は [raw/extract_hengck.py](raw/extract_hengck.py)。

---

## 0. 一行サマリ

> **PF の亜種アイデアは核心 6 スレッド（+補助5, §1）に集中**し、その大半を **hengck23** が牽引している。
> 核心の主張は共通で —— **「PF / k-beam / DP / Viterbi / DTW は "GR で線（＝TVT軌跡）を1本または多峰で探索する" 同一問題の別実装にすぎない。
> 律速はデコーダの巧拙ではなく "観測モデル（点GR尤度）が弱すぎること" と "軌跡の選択（scorer）"」**。
> 提案された亜種は大きく **①尤度/scorerを学習化, ②多峰化(MTP/MDN/k-beam), ③大域条件付けへの再定式化, ④DP/Viterbi全状態探索,
> ⑤DTWアライメント(Soft-DTW等), ⑥forward生成器で学習データ増強, ⑦全軌跡追跡を回避する reframe(offset分類), ⑧traceback/reset, ⑨構造ガイド+局所マッチのhybrid, ⑩メタ観察(定式化の問い)** の10系統。
> **我々の EXP 群（exp011/095-099/139/148/149/159/160/171）はこれらの多くを既に実測しており、結論はおおむね一致**（§4）。

---

## 1. PF 亜種アイデアを出している投稿（対象スレッド一覧）

| id | タイトル | OP | votes/コメ | PF的中身 | 整形全文 |
|---|---|---|---|---|---|
| **707613** | PF baseline got LB 8.863 — any ideas to make it learnable with NN? | NobelK | 11 / 8 | ★PFをNN化する相談。hengck23の性能測定フレーム、Tomの選択肢、GeorgyのNN全敗報告 | [707613](threads/707613_pf_baseline_got_lb_8_863_any_ideas_to_make_it_lear.md) |
| **699853** | multi-trajectory prediction (MTP) with deep CNN for welllog inversion | **hengck23** | 53 / 93 | ★★本命。MDN多峰(k-beam)/CNN+SDF/PF+CNN尤度/Lattice Transformer/traceback+chunk-DP/学習型DTW を網羅 | [699853](threads/699853_multi_trajectory_prediction_mtp_with_deep_cnn_for_.md) |
| **702474** | ML to learn generator for forward simulation | **hengck23** | 26 / 27 | ★forward生成器(CVAE/diffusion)、物理制約の粒子生成、線形plane oracle 4.82ft | [702474](threads/702474_ml_to_learn_generator_for_forward_simulation.md) |
| **702919** | Dynamic Programming for TVT Tracking | Matteo Niccoli | 7 / 0 | ★DP/Viterbiアンサンブル。PF/beam/DP/Viterbi/DTW/HMMの同一性を明示。OOF改善→LB不変(CV過学習) | [702919](threads/702919_dynamic_programming_for_tvt_tracking_what_worked_w.md) |
| **697431** | besides regression, also dwt (time warping)! | **hengck23** | 39 / 36 | ★DTW/time warping(逆index, drop-DTW, 学習型warp)、forward model、alphaSteer(蛋白折り畳み類推) | [697431](threads/697431_besides_regression_also_dwt_time_warping.md) |
| **700424** | Share an UI visualizer | Tom | 77 / 63 | PFアイデアの出典スレッド。C5でhengck23が「PFは局所逐次→大域条件付けに再定式化」提案 | [700424](threads/700424_share_an_ui_visualizer.md) |
| 699289 | Paradigm Shift: pure Tabular Models hitting a wall | Amged Alfaqih | 24 / 4 | C1でhengck23がROGII StarSteerの Viterbi/beam-search 特許を提示 | [699289](threads/699289_paradigm_shift_why_pure_tabular_models_might_be_hi.md) |
| 699326 | stage.1: global search using linear prior tvt=linear(md,z) | **hengck23** | 23 / 5 | 大域探索の linear prior（PF初期化の事前）。多段パイプの stage.1 | [699326](threads/699326_stage_1_global_search_using_linear_prior_tvt_linea.md) |
| **701041** | Why naive XGBoost hits a wall — literature suggests instead | Nicolas Bridelance | 25 / 0 | ★DTW亜種の文献カタログ: Sakoe-Chiba/Subsequence-DTW(断層)/**Soft-DTW**(微分可能)/FastDTW/phase-corr/PatchTST。段階的アライメント設計 | [701041](threads/701041_why_naive_xgboost_hits_a_wall_here_and_what_the_li.md) |
| 703883 | [practical notes] from reproducing and stress-testing notebooks | Jiayi Du | 4 / 0 | 公開の "PF/physical系" ノートは予測が同一に収束。有望方向= segmented alignment + PF/beam/Viterbi路径探索 | [703883](threads/703883_practical_notes_from_reproducing_and_stress_testin.md) |
| 716289 | Pointwise GR Makes No Sense | Rajul_Y | 1 / 0 | 問題を「rowwise GR misfitでなく constrained sequence-alignment / path-likelihood」と定式化する問い。失敗要因=aliasing vs path-prior | [716289](threads/716289_pointwise_gr_makes_no_sense.md) |

> 参考: 702131「geophysicist's take」は PF 系ではない（明示的に "no particle filters" の LightGBM 単体解）。誤検出として除外。

---

## 2. ★PF 手法の亜種アイデア カタログ（A=基盤 + B〜K の10亜種系統）

各アイデアを「誰が・どのスレッドで・何を主張したか」で列挙。引用は原文パラフレーズ（[ ]は出典 topic/comment）。

### A. PF そのもの ―― まず性能を「測れ」（hengck23 の測定フレーム）
出発点は公開 PF ノート（sunnywu27 `rogii-wellbore-tvt-physical-model`、LB ~8.63/8.86）。
- **hengck23 [707613 C3]**: NN化の前に PF を2軸で測れ。
  **(1) generator の的中確率** = 「500粒子で rmse<10 の真軌跡を最低30本、全wellの100%で得られるか / rmse<4 を最低3本、90%で得られるか」。
  **(2) scorer のランク誤差** = 「score が tvt-rmse とどれだけ相関するか（**GR-rmse は tvt-rmse の良い相関子ではない**）」。
  → 改善策は ①generator確率を上げる ②scorer相関を上げる ③scorerを直せないなら generator が FP を出さないようにする、の3択。
- **Georgy Mamarin [707613]**: NN路線（CNN/GRU/GBM/typewell cross-attention seq2seq）は**全て multi-scale PF に負けた**（学習系 ~13-14 vs PF ~10）。勝負は modelより上流＝generator と scorer の測定。
  bad-GR-overlap well では真TVTでのGR誤差が1層ズレたdecoyより平坦/悪い → **legalなテスト時トリガで "収束 vs decoyでスタック" を分離できない＝天井**（GRは16→10には効くがfine slopeをpinできない）。

### B. PF 変種 ―― 尤度/scorer を学習モデルに置換
- **hengck23 [699853 C16]**: 公開PFの点GR尤度を **CNN 窓マッチャ**に差し替える完全擬似コード（pos/vel運動 + resample はそのまま、`gr_likelihood = net(t_win_gr, h_win_gr)`、学習目標 `sdf = t_win_tvt - h_win_tvt`）。
- **Tom [707613 C2]**: ①N粒子をサブサンプル→窓を広げ **N-way分類**（回帰→ブロック推論に転換）②粒子ベクトルを記録し **offsetを予測して較正** ③各粒子ステップに**生成モデル**。
- **hengck23 [699853 C12]**: 「汎用相関でなく **ranker/scorer を学習**すべき」。
- **sleep3r [699853 C17]（反例）**: CNN窓マッチャ（sdf学習+noise aug, fold-safe）を頑張ったが**点GR尤度を超えられず**。マッチャのピークは真TVTから~200ftズレ、AUC~0.7。GRが自己相似で窓を局在化できない。
  → **PF枠自体は優秀（oracle尤度を差せば α=30ftでも~1ft）。全ては尤度センタリング、GR単独では無理**。実際にスコアを動かしたのは **PF×GBM のブレンド（誤差テールが脱相関、大幅減）**。

### C. PF の再定式化 ―― 局所逐次 → 大域条件付け
- **hengck23 [700424 C5]**: 公開NB(LB8.63)は meta-heuristics で **k-beam か PF か**を決めており、well全体レベルの情報（csv長・well z の min/max 等）が埋め込まれている。
  **PFの弱点は局所・逐次で誤差累積: `p(s_t|s_{t-1})`**。→ **`p(s_t | s_{t-1}までの分布)`** あるいは **`p(s_t | s_{t-1}を除く分布)`** への再定式化を提案。参照: DiffusionBlocks（block-wise NN training via diffusion, sakana.ai）。

### D. 多峰/多軌跡（MTP）―― MDN で k-beam を出す
- **hengck23 [699853 OP/全体]**: 本命アイデア。`[2D Heatmap] → [Regression Head(CNN)] → [MDN Predictor(MLP)] → [Multi-Trajectory Output]`。
  **MDN（混合密度網）で複数パス仮説（k-beam的）**。出典論文 **Alyaev 2022 "Direct Multi-Modal Inversion of Geophysical Logs Using Deep Learning"**（arxiv 2201.01871）。
  - top-k パス（確率つき、top6-8で十分、C65/66）。長horizonでは発散するが真経路は低スコア候補として残る（→救済余地）。
  - **CNN+SDF**（signed distance function `sdf=t_tvt-h_tvt`）で表現学習（C55/57）。well dip tangent(sin/cos dmd/dz)+geology dip tangent(sin/cos dx/dy)+GR heatmap を足すと steering を学習（C05）。
  - transformer MTP は dz prior を学習（GRなしでも history から dtvt を予測、C37/38）。「良い verifier さえあれば」（C08）。
  - U-Net で "blood vessel" セグメンテーション的に match を出す（双方向・非連続でも可, C68/69）。

### E. DP / Viterbi ―― 全状態を保持する枝刈りなし探索
- **Matteo Niccoli [702919 OP]**: DP は PF/beam の brute-force 代替。**全TVTパスを評価し GR整合+平滑ペナルティで大域最適**（±200ft窓を~400状態に離散化）。5つの平滑度設定をアンサンブル。
  **PF/beam/DP/Viterbi/DTW/HMM は同一の Bellman DP**（Hale2013 dynamic warping / Sakoe-Chiba1978 DTW / Viterbi1967 / seismic horizon extraction）。
  結果: Viterbi平均が LightGBM gain #1特徴、OOF 14.8→14.3。**だが LB は 14.081 vs 14.082 でほぼ不変＝教科書的CV過学習**。教訓＝**アーキ(DP)は正しい、律速は観測モデル(点GR)が noise regime**。
- **hengck23 [699853 C64]**: 「**PF, k-beam, DP, Viterbi 等の探索は結局 "線 or 多峰の線仮説" を検出しているだけ**」。ただし ancc plane anchoring だと geological plane が水平＝GRパターンが無い時に tvt 範囲が極小になる問題（anchoring の修正が要る）。
- **hengck23 [699289 C1]**: ROGII StarSteer 製品は **Viterbi/beam-search + dip方程式**（特許 **US20190106974A1 / US20230019126A1**）。大segment size選択→dip range選択…の手順。
- **hengck23 [699853 C47]**: chatgpt推奨の **Lattice Deduction Transformer**（mixture/DP transformer, arxiv 2605.08605）。`keep_logits(候補TVT binを生かすか) + move_logits(segment間移動)`。

### F. DTW / time-warping アライメント
- **hengck23 [697431 全体]**: DTW で reference(typewell) と input(horizontal) の GR を整合。
  - **通常のDTWでない: drillhead の上下で index が逆行**しうる。ノイズ大→**局所探索に制限**（C[07/07]）。
  - **piece-wise fitting DTW**: segmentごとに (start,end,dTVT/dMD slope) を予測。ただし元の cost-matrix DP の方が良い。
  - MDが長距離動いても地質位置がほぼ不変な区間はアライメント困難（"geological movement" が乏しい）。
  - **drop-DTW**（無効segmentを落とす）はノイズで不発 → **DP でなく dropping と warping を "学習" せよ**（C79）。
  - 参考実装: `luthfigeo/DTW-Stratigraphic-Correlation`。
- **Nicolas Bridelance [701041 OP]**: DTW亜種の体系的文献カタログ（段階アライメント設計）。
  - naive cross-corr が最初に失敗する理由 → **DTW(Sakoe-Chiba1978)** で弾性アライメント（(1,1)→(N,M)、単調性、O(NM) DP）。1点が複数点にマッチ可。
  - **断層/欠損岩には vanilla DTW の単調性が破綻** → **Subsequence-DTW（片側 free start/end）** で対応。
  - **Soft-DTW(Cuturi & Blondel 2017)**: `min` を平滑近似 `min_γ` に置換し**微分可能→NN loss に埋め込み end-to-end 学習可**（tslearn）。
  - FastDTW（>10k点で線形メモリ、coarse-to-fine）、phase correlation（粗い断層/offset検出）、MDTW（多変量）。
  - 推奨レイヤ設計: cross-corr(粗)→NCC(anchor検出)→phase-corr(断層/offset)→DTW(局所弾性)→PatchTST/TimesFM(深層特徴)。

### K. メタ観察 ―― "PF/physical 系は同一に収束"・問題の正しい定式化
- **Jiayi Du [703883 OP]**: 見た目の違う公開ノートが **"physical / PF-style family" では予測がほぼ同一に collapse**。有望方向は
  **segmented alignment**（GR自己相関 + typewell/time-warp マッチ + 近傍well/dip整合 + **PF/beam/Viterbi 的 path search**）。
  スコアを上げるが well-level 挙動が不自然になる post-processing への注意喚起。
- **Rajul_Y [716289 OP]**: **"Pointwise GR Makes No Sense"** —— 有望な per-well-only 信号の正体は
  **rowwise GR misfit でなく constrained sequence-alignment / path-likelihood 問題**では? 既知prefixは anchor / GR振幅offset較正域 / 局所template のどれか。
  naive GR マッチの主な失敗は **aliasing か、それとも物理 path prior が誤りか?**（＝PF観測モデルの本質を問う framing。§4 の [[exp171-pf-miss-anatomy-by-band]] が実測回答）。

### G. Forward モデル/生成器 ―― 学習データ増強と解の検証
- **hengck23 [702474 全体]**: chatgpt に forward simulation の生成器を書かせる。
  - **2つの条件付き CVAE**（trajectory用 + GR用）で拡張・解の良さ検証。latent 空間で train/val/hidden-test の被覆を見る。
  - **物理制約の粒子生成**（piecewise 制御点, `h_geo_dtvt-h_dtvt = -(h_geo_dz-h_dz)`, C12）。
  - **線形/区分線形 geo-plane oracle**: linear で 4.82ft（expected LB ≈ +2）、区分線形でさらに柔軟（C13/15）。
  - **最悪PF結果は OOD軌跡（min-max幅最大＝地層厚が common noise range から外れる）→ end を制約すれば容易に解ける**（C10）。
  - **sim→real の GR gap は diffusion(DDPM/PDDM)で noise=observed-simulated をモデル化**して埋める（C27）。「augmentation は MAX rmse を減らす、+noise modeling で val rmse を oracle に寄せる」（C15）。
  - **forward も backward も両方の物理モデルを持てる**（C22, "h_gr = interp(h_tvt, tw_tvt, tw_gr)" は完全相関だが多峰FP）。

### H. 全軌跡追跡を"回避"する reframe（offset を選ぶだけ）
- **hengck23 [699853 C53]**: cheat method。**軌跡を追わず、`TW_GR(a*tvt+offset)` が horizontal で一致する max/min offset を検出 → 予測=(max_tvt+min_tvt)/2 で ~8.5 rmse**。
- **hengck23 [699853 C25-C35]**: **annotation leak**。`dtvt ≈ -dz + offset`（StarSteer の疎な dip 注釈で dz と dtvt が同スケール）。**offset は離散値集合**に限られる → `cumsum(-dz - offset)` で **Tom [C41] が 7.7 rmse**。「あとは global offset を選ぶ **classifier** だけ」。
  - sleep3r [C43]: offset-grid oracle ~7.64。だが **offset選択が難所**（known-prefix offset は 37-39、fold-safe selector は 14.8）。→ 直接TVT回帰でなく **offset/state を cumulative-TVT loss で学習**する定式化へ。
  - sleep3r [C29]: ANCC(formation top)を train-time teacher に `sign(dANCC)` を予測 → OOF hidden方向精度 ~0.927（formation-top注釈は test-safe state model に蒸留可能）。

### I. Traceback / reset-anchor 機構
- **hengck23 [699853 C51]**: **迷ったら prominent な GR パターン（高/低値）に向かって動き → 既知位置に reset → 迷った地点に back-track**。
- **Tom [699853 C52]**: "Trace Back" 機構。**bag-of-signals 辞書**を強リファレンスに matching。
- **sleep3r [699853 C54]**: 1枚の大域GRヒートマップでなく **局所GR-event候補 + chunk-level DP policy** で滑らかパスを stitch/select。oracle traceback bands で 9.99→8.76、chunk-DP smoke test で 9.47→9.24。ただし shuffled/zero-GR sanity は未達（純粋なGRマッチではない、reset anchor として有用）。

### J. 構造ガイド + 局所マッチャの hybrid
- **Matteo Niccoli [702919 OP後半]**: 上位公開解は「より良いデコーダ」でなく **第2の独立情報チャネル＝近傍wellの空間構造**で稼ぐ。
  **FormationPlaneKNN（滑らかな地域面＝dip-flattening）+ GRマッチ autotracker（局所snap）**。どちら単独も <10 に届かず、組合せで届く（Gogia2020 の hybrid horizon tracker 類推）。~14→~9 の 5ft gap は特徴/推論でなく **spatial structure** の追加。
- **sleep3r [699853 C17]**: スコアを実際に動かしたのは **PF × GBM ブレンド**（誤差テールが脱相関）。

---

## 3. hengck23 の PF/inversion 関連投稿まとめ

> hengck23 は本コンペ discussion の **PF/inversion 議論の中心人物**。全文横断で **13+トピック・134+投稿**（[hengck23_posts.md](hengck23_posts.md) に投稿順で全収録）。
> 主催スレッド3本（**699853 MTP / 702474 forward-sim / 699326 stage.1 global-search**）が方法論の柱。

**思想の骨子（時系列でほぼ一貫）:**
1. **問題は逆問題** [697431]: `h_gr = interp(h_tvt, tw_tvt, tw_gr)` は完全相関だが**多峰FP**。"best solution" でなく **data が好む "preferred solution" を学習**せよ。地図上のA→B経路推定に似る（規則はあるが厳密でない）。
2. **数学的相関 vs 機械学習相関** [699853 C79]: 不完全なものは学習で完全化できる（DTWの逆indexも drop も "学習" せよ）。
3. **良い表現を探す** [699853 C55]: CNN+SDF、geology plane(ANCC=tvt-z)予測（面は線形で planar 正則化が効く, C59）。
4. **多峰性は必須** [699853 C03]: 予測が数モードを飛び回る → mixture model(MDN)/k-beam でしか表現できない。
5. **generator と scorer を分けて測れ** [707613 C3]: GR-rmse ≠ tvt-rmse。scorer/ranker を学習し、generator の FP を抑えよ。
6. **GR は "少し押す" だけ** [702474 C10]: 予測の大半は軌跡の記憶で、GR は steering に "a little push"。tvt は dip(z)/well長/dz-dtvt関係/train prior で**思うより強く制約**される。z prior >> gr prior [699853 C89]。
7. **forward生成器で増強** [702474]: physics制約サンプリング + diffusion noise modeling で sim→real gap を埋め、oracle rmse に寄せる。「これが LB<7.0 の magic（?か!）」[702474 C1]。
8. **cheat/reframe** [699853 C53/C25]: (max+min)/2 で8.5、`cumsum(-dz-offset)` の annotation leak で 7.7。あとは offset を選ぶ分類器。

**hengck23 が配布したコード/参照:**
- notebook: `hengck23/cnn-mtp-example`, `hengck23/cnn-sdf-example`, dataset `hengck23/hengck23-rogii-cnn-mtp-demo`
- 論文/資料: Alyaev2022 (arxiv 2201.01871) / inversion school `geosteering-no/inversion_school_geosteering` / ROGII特許 US20190106974A1・US20230019126A1 / Lattice Transformer(arxiv 2605.08605) / DiffusionBlocks / `hhschumann/LWD_inversion` / `luthfigeo/DTW-Stratigraphic-Correlation`

---

## 4. 我々の EXP との突合（軽い照合）

これらのアイデアの多くは我々が既に実測済み。おおむね **discussion の "難所" 認識と一致**する。

| discussion のアイデア | 我々の実測 | 出典 |
|---|---|---|
| MTP/MDN 多峰（Alyaev2022） | MTP を実測 → **LB転移利得 ≈ 0ft**（誤差は多峰でなく between DCオフセット+within滑らか散布） | [[exp148-mtp-multimodal-paper-no-go-measured]] |
| PF尤度をCNN/学習化（B系） | 逐次ML-in-PF は測定MLで頭打ち・運動模型混入で悪化。standalone改善余地なし | [[exp098-hgb-motion-pf-gr-hurts-good-prior]] [[exp099-pf-gr-correction-to-ml-no-standalone-gain]] |
| PF×GBMブレンド（sleep3r/Georgy） | 直交ブレンドは実装済（pf_ens を3本目凸arm）。per-well gate で崩壊救済 | [[exp099-pf-gr-correction-to-ml-no-standalone-gain]] [[exp168-per-well-blend-gate]] [[exp169-pf-uk-blend-two-philosophies]] |
| PF発散＝迷子/選択問題 | 発散78%は無断層の過少決定+momentum漂流。真は雲内でも scorer が選べない | [[exp151-nonfault-divergence-is-underdetermination-plus-motion]] [[exp126-pf-divergence-rescue-selection-vs-gr]] |
| 点GR尤度は noise regime（Niccoli/sleep3r shuffled-GR） | GRスペクトルはスケール不変赤色雑音、マッチ非一意。standalone天井 ~12.8-13ft | [[gr-registration-standalone-ceiling]] [[exp090-gr-spectrum-is-scale-free-redbnoise]] |
| forward生成器/合成増強（G系） | 物理合成はオフセット復元も汎化も NO-GO（within6.16で飽和） | [[synthetic-data-nogo-both-uses]] |
| annotation leak `dtvt=-dz+offset`（H系） | TVT=EGFDL-Z+C を厳密証明。offset は空間 pure-nugget で legal 回収不能（近似式天井11.9） | [[exp116-tvt-egfdl-z-identity]] [[exp153-approximation-formula-ceiling]] |
| KDE/diffusion 提案分布（C/G系） | 論文KDE提案PFを実装 → LB8.993 で baseline 改善（thin-tail予想は反証） | [[exp149-kde-proposal-pf-thin-tail]] |
| 構造ガイド+局所マッチ hybrid（J系） | UK(面)+PF を単一HGB特徴化で honest 10.41→8.43。ただし UK spatial 楽観の LB転移は未証明 | [[exp170-uk-pf-features-in-hgb]] [[exp169-pf-uk-blend-two-philosophies]] |
| PF高速化・標準版 | numba grid PF が標準（exp011の高速版, Kaggle LB8.929） | [[exp160-pf-speedup-numba-grid]] |

**要旨**: discussion 勢が独立に辿り着いた結論（**GRは粗く効くが fine slope/offset を pin できない、デコーダより観測モデルと第2チャネル(空間)が律速**）は、
我々の 160+ 実験の到達点と収束している。**未消化で見るべきは (a) hengck23 の forward生成器+diffusion noise modeling（"LB<7 magic" 主張、我々は synthetic を NO-GO 判定済だが noise modeling 込みの端到端は未実施）、
(b) 大域条件付け `p(s_t|全分布)` 再定式化（exp未着手）、(c) sleep3r の offset-state を cumulative-TVT loss で学習する定式化**（[[exp153-approximation-formula-ceiling]] の別ルート）。

---

## 付録: ファイル

- [threads/](threads/) … 主要スレッドの整形全文（OP本文+全コメント）
- [hengck23_posts.md](hengck23_posts.md) … hengck23 の全投稿を投稿順に
- [raw/](raw/) … `table/`(OP本文+ツリー), `json/`(コメント全文), `topics_p*.json`(一覧), 取得/整形スクリプト
