# exp269 — ModelB **v5**: exp265 アンカー × ⑦d CNN-SDF sg pass【パイプライン計画書】

**状態: ★完走(2026-07-23)。実測結果は [SUMMARY.md](SUMMARY.md) を参照。**
**作成: 2026-07-22 / 更新: 2026-07-23**

> ★**実測の要点**: ⑦d(SDF sg pass)を deploy アンカー exp265 に足すのは **CV null**(v5−v5base=+0.007, P=0.44)。
> 理由は exp265 が SDF を w=0.40 で既に内包しているため(交互作用 +0.73 有意)。**v5(6.790)≈ v5base(6.783)≈ exp265(6.795)**。
> 詳細・変種テーブル・bootstrap → [SUMMARY.md](SUMMARY.md)。以下は計画書(設計時の想定。予測 −0.09〜−0.17 は外れた)。

> ★**2026-07-23 の方針決定(ユーザ)**: **CNN-SDF の再学習(fold 揃え)はせず、既存の geo-fold OOF のまま v5 を組む。**
> 有意性は **v4 との A/B(bootstrap)で検証**する。理由は「refit は SDF を v5 に入れる前提条件ではない」から(→ §0.5)。
> refit ツール一式は**実装済み**で、やるなら Kaggle 上の**並行タスク**として回せる(クリティカルパスに乗せない)。

---

## 0. 依頼と本計画の対応

| ユーザ指示 | 本計画での実装 |
|---|---|
| exp262(**e207 版**)の ModelB **v4** を土台にする | v4 = 368列 / anchor=exp249 / honest CV **7.320382**([artifacts/modelb/v4_full773/summary.json](../exp262/artifacts/modelb/v4_full773/summary.json) 実読)を対照に置く |
| [exp264](../exp264/README.md) の CNN-SDF アームを組み合わせて **v5** を作る | ⑦b(HMM sg pass)と**完全に対称**な **⑦d(生 SDF アンカーの sg pass)** を新設 + cross を三原点化 |
| exp262 で HMM を組み込んだのと**同じやり方**で | `build_sidecars.py --anchor sdf --mode sg` → `sdf_sg_*` 17列 + cross(sdf 系)25列 + `sdf_base_d` 1列 = **+43列** |
| アンカーは [exp265](../exp265/README.md) を使う | `EXP265_W = (0.40, 0.05, 0.15, 0.40)`(full249 / WARP e207 raw / HMM e224 / SDF argmin)、773 CV **6.7946**(本計画のfull773再計算。exp265 headline 6.7947) |
| CV は exp262 のやり方を踏襲 | `GroupKFold(5, groups=well)`(`train_modelb.py:597`)。**refold(typewell_group_5fold)はしない** → §5 に比較可否表 |
| **★SDF OOF の出所** | **既存の [arm264_canonical.npz](../exp264/arm264_canonical.npz)(geo-fold, best-epoch)をそのまま使う。再学習しない**(§0.5) |
| 実装は exp269 | `EXP/exp269/` に exp262 の 4 スクリプトを fork(§4) |

★**本計画は「作る」ことを前提に書いている。**途中で打ち切る事前ゲートは置かない。
ただし §7 に「学習ゼロ・数分〜1時間で先に分かること」を**並走タスク**として列挙してある(打切り判断用ではなく、
結果の読み方を事前に固定するため)。採否をどう決めるかは §9 でユーザに選択肢として提示する。

---

## 0.5 ★方針: refit せず既存 SDF OOF で v5 を組む(2026-07-23 決定)

### 決定
**CNN-SDF を fold 揃えで再学習(refit)することは v5 を作るための前提条件ではない。**
v5 は既存の [arm264_canonical.npz](../exp264/arm264_canonical.npz)(wody の geo-fold・best-epoch OOF)を**そのまま**使う。
有意性は **v5 − v5base / v5na − v4 の bootstrap A/B**(§6)＋ **P4/P5**(§7)で検証し、**最終判定は LB**(exp262 の哲学どおり CV は嘘をつく・LB が決める)。

★ただし **「refit しない = ノーリスク」ではない**。これは fold-mismatch + best-epoch の楽観を持つ SDF を
**学習される GBDT 特徴として全井露出する初のケース**であり、CV を private 選定に使うなら §7 の安価な probe で
残存 confound を上界づける必要がある(下記「正直な限界と採否ルール」)。**作る/測るは refit 無しで完結するが、CV を信じるには手当てが要る**、が正確な位置づけ。

### fold 一致は「作れるか」には効かない。ただし「CV をそのまま信じられるか」には効く

**(a) v5 を作れるか — fold 一致は不要:**
- 粒度は完全に同じ(§5): ModelB は `groups=well`(773群)、SDF は `md5(typewell GR)`(**752/773群 = 実質 well**)。
  「SDF の fold が緩い」わけではない。
- exp264 の OOF は 773 井すべてが自分の fold のモデル(=その井を未学習)で採点済み。train/val の品質非対称は無い(§8-2)。
- → **fold がズレていても v5 は問題なく組める**。⑦d の sidecar 生成もアンカー差替も fold と無関係。

**(b) v5 の CV をそのまま信じられるか — ★ここは fold 一致が効く。楽観する側の証拠しか無い:**

★**「exp265 が転移した/v4 が WARP を特徴に使った → だから同型で安全」は成立しない**(初版の誤り。敵対レビューで訂正)。
理由: **転移の前例2本はどちらも当該の CV 膨張チャネルを作動させていない**。
- **exp265 の LB 6.004 は「固定線形ブレンド」としての転移**。固定係数の線形和は全井に同じ重みを掛けるだけで、
  **fold 同一性 peer 経路や best-epoch 由来の CV 特異構造に構造的にアクセスできない**。v5 は SDF を **43列の sidecar =
  学習される GBDT 特徴**として露出するので、これらのチャネルを**初めて開く**。
- **v4 の WARP sg-pass(⑦a)は効果 −0.0024 ≈ ゼロ**(SUMMARY §4)。実信号を運んでいなかったので、
  「WARP を特徴にしても大丈夫だった」は「実信号のある sg-pass アームを露出しても大丈夫」の証拠にならない。
- **⑦b の HMM は純トラッカーで fold の概念が無い**ので、この楽観を一度も持ち込んでいない。

→ **SDF は「実信号(ρ_level 0.826・予測 −0.12〜−0.17)を持つ sg-pass アームを、mismatched-fold + best-epoch のまま
学習モデルに全井露出する初の該当例」**。しかも **「blend では転移するのに feature 化すると転移しない」は favorable アームで
実測済み**: [exp221](../exp221/README.md) は blend アームとして LB 8.040(favorable)だったが、
[exp248](../exp248/README.md) で生の全井 GBDT 特徴にすると **CV 最良 = LB 最悪(gap +0.390)**、
[exp250](../exp250/README.md) が「転移しない CV 利得の教科書例」と結論した(機序は UK の public 不利で SDF とは別だが、
**blend 転移 ≠ feature 転移**という meta 教訓は favorable アームで成立する)。

### ★正直な限界と採否ルール(v5 の CV をどう読むか)

v5 − v5base(⑦d 純効果、本 exp の中心量)に乗る楽観を、**common-mode(相殺)** と **残存** に分けて正確に:

| 楽観源 | v5base にも入るか | v5 − v5base での扱い |
|---|---|---|
| **アンカー経由**(exp265 内の 0.40·SDF が best-epoch/peer 楽観を運ぶ) | **入る**(v5base も exp265 アンカー) | ★**common-mode = 相殺**。差分にはほぼ残らない |
| **sidecar 経由**(sdf_sg 43列が SDF の fold 別品質 f0 8.53…f3 9.06 を鋭く露出) | **入らない**(v5base に sdf sidecar 無し) | ★**片側 = 無相殺でフル残存**。これが中心量を汚す本体 |

- したがって **§8-3 の best-epoch 相殺論・§8-2 の「WARP と同クラス0.05-0.10」は v5-vs-v4 のアンカー分にしか効かない**。
  中心量 v5 − v5base に残るのは **sidecar 43列の限界寄与ぶんの楽観**で、これは +0.269ft でも重み2倍スケールでもない**未測定量**。

★★**ただし「残存 confound の大部分は LB に転移しない純リーク」**(2026-07-23 ユーザ指摘・合意):

| 残存経路 | 正体 | LB への影響 | 理由 |
|---|---|---|---|
| **fold-id peer**(§8-2) | 測定リーク | **~中立** | デプロイは 5モデル平均で fold 概念が無い=学習した補正は本番で発火しない |
| **best-epoch OOF 非対称** | 測定リーク | **~中立** | best 重みはデプロイにも載る(SDF 単体 LB 6.3 が良いのはこのため)。CV↔deploy の差分だけが二次的 |
| 学習/deploy の特徴分布ズレ(単一fold誤差8.08 vs 5平均~5) | regime shift | 軽微・両方向 | GBDT が誤差8.08 の SDF 特徴で学習し deploy で~5 を見る |
| **★exp248型 population mismatch** | **本物(非リーク)** | **逆転しうる** | 難井(CV母集団)を助け public52 の易井を壊す。唯一の実 LB リスク |

- ★**純リーク(上2行)は「CV は嘘をつく・LB が決める」の典型で、LB を測れば無害**。exp262 全体がこの前提の上に建っている。
- ★**唯一 LB を逆方向に動かしうるのは exp248 型 population mismatch**(リークではない)。SDF は利得がテール集中([exp264](../exp264/README.md) §6.5、上位50井=87.5%・213井悪化)で形は同型だが、
  **exp265 が既にブレンドアームとして LB 6.004 に順方向転移**(52井模擬 P=0.913)=**アームとしてはこのテストを通過済み**。feature 化では未検証。
- ★**採否ルール(合意版)**: **本当に必要なゲートは「private 選定に入れる前に v5 の LB を1本測る」だけ**(exp269 は最初から最終判定=LB)。
  - **P4(seed 床)/ P5(fold-peer 上界)/ Q5(終盤20ep OOF)/ P6(λハンディ)は「LB を測らずに CV だけで判断したい場合」の診断であって、LB を測る前提なら任意。**
  - exp236 の通り public LB は予測可能でどのみち測るので、これらは**ゲートではなく解釈補助**。過剰にゲートしない。
  - refit(§0.5 末尾)は peer 経路を構造的にゼロにするが、**LB 中立の経路を消すだけ**なので LB 目的では不要。CV 数値の見栄えを綺麗にしたい時だけ。

### refit ツールは実装済み(やるなら Kaggle 並行タスク・クリティカルパス外)

「CV 数値まで綺麗にしたい/8.0830 が fold 固有の当たりでないことを確認したい」場合に**そのまま回せる**状態:

| ファイル | 役割 |
|---|---|
| [foldmap_modelb.json](foldmap_modelb.json) | ModelB の well→fold 割当(155/155/154/155/154) |
| [train_sdf_foldaligned.py](train_sdf_foldaligned.py) | ローカルdrv `--check-map`/`--smoke`/`--fold k`/`--split {aligned,geo}`/`--collect` |
| [train_exp269_sdf_refit.ipynb](train_exp269_sdf_refit.ipynb) | ★Kaggle 学習NB(6セル・自己検査 PASS・本人コード未パッチで全セル実行確認済み) |

★wody のコードは1文字も変更せず `list_well_cv_splits` を monkeypatch するだけ。`fold_k_last.pth`/`fold_k_log.csv` も
保存されるので、回せば best-epoch 楽観も**追加コストゼロ**で外せる(終盤20ep平均)。

**★実測コスト(私が実機で測った確定値)** — refit をどこで回すかの判断材料:

| 実行環境 | s/step | 1 epoch | 1 fold(60ep) | 5 fold |
|---|---:|---:|---:|---:|
| **CPU(8スレッド)** | 6.22 | 40 分 | 40 h | **200 h ≈ 8.4 日**(論外) |
| **ローカル MPS(fp32)** | 1.33 | 8.6 分 | 8.6 h | **43 h**(fold 単位で 5晩に分割は可) |
| **Kaggle T4(AMP fp16)** | 0.465(≈3分/ep, ユーザ実測) | 3 分 | 3.0 h | **15 h** → 2セッション |
| Kaggle T4 x2(2並列) | — | — | — | **9 h** → 1セッション(recipe 再現ゲートも同乗可) |
| (参考)wody 本人の GPU | 0.21 | 1.4 分 | 1.4 h | ~7 h |

→ **回すなら Kaggle**(MPS が fp32 で回るぶん T4 の 2.9倍遅い)。ただし本決定ではこれを**待たない**。

---

## 1. 何を作るか — v4 → v5 の差分

```
【材料アーム】すべて 773井 honest OOF(exp262 の正準行順 N=3,783,989)
  full249    7.8770        HMM(e224)  11.0444
  WARP(e207) 11.3089       ★SDF(exp264 argmin)  8.0830   ←【新規】
        ↓
  v4:  anchor = exp249 = 0.60·full249 + 0.20·WARP + 0.20·HMM      → 7.4831
  v5:  anchor = exp265 = 0.40·full249 + 0.05·WARP + 0.15·HMM + 0.40·SDF → 6.7946  ←【変更】
        ↓
┌──────────── sidecar 生成(アンカーごとに ①〜⑥ を一周)────────────┐
│  ① live_v2 候補生成(150-200本) ② selector(ET+LGB) ③ KEEP=24     │
│  ④ segmented posterior ⑤ apply_ramped_move(α=0.64, clip=±12)     │
│                                                                   │
│  (b) **exp265** アンカー sg+member  ←【再生成が必須。§4-3】        │
│  (c) 生 WARP  アンカー sg     … ⑦a(既存を再利用・不変)          │
│  (d) 生 HMM   アンカー sg     … ⑦b(既存を再利用・不変)          │
│  (e) 生 SDF   アンカー sg     … ★⑦d【新規】                     │
└───────────────────────────────────────────────────────────────────┘
        ↓
  ⑦c cross:  warp 17 + hmm 21 + ★sdf 25【新規】 = 63列
        ↓
  ⑧ ModelB v5 = LightGBM 5-fold GroupKFold(groups=well)、**411列**
        ↓
  ⑨ ゲートは通さない(direct)。 tvt = last_tvt + drift
```

**v4 との差分は 2 つ**: (A) アンカー exp249→exp265、(B) ⑦d の追加。
この 2 つが同時に動くので、§6 の変種ラダーで分離して測る。**SDF OOF は refit せず既存 arm264 を使う**(§0.5)。
⑦d の SDF アンカーは ⑦a(WARP)/⑦b(HMM)と同じく **弱いアンカー**(単体 8.08)であって、exp265 アンカー(6.79)ではない
— sg pass は「別原点から候補を洗って不一致を測る」仕組みなので、アンカーには生 SDF を渡す。

---

## 2. ★事前に実測した数値(本計画の根拠。すべて 773井フルで再計算済み)

計画立案時に 7 本の調査エージェントを並列で走らせ、**リポジトリを一切変更せずに**以下を実測した。

### 2.1 再現ゲート(exp269 の第 1 ゲートにそのまま使う)

| 量 | 実測値 | 期待値(出典) | 判定 |
|---|---:|---|---|
| flat persistence | 15.9099 | exp001 | ✅ ハーネス検算 |
| `exp264_argmin` 773 CV | **8.083019** | exp264 8.0830 | ✅ |
| `exp264_viterbi` 773 CV | 8.194609 | exp264 8.1946 | ✅ |
| exp265 anchor(0.40/0.05/0.15/0.40) | **6.794628**(full249=yiyu 版)/ 6.794660(exp242 版) | exp265 `weights.json` cv_round **6.794670** | ✅ Δ≤4e-5 |
| exp249 anchor | 7.483105 | exp262 7.4831 | ✅ |
| **行順の恒等式** | `arm264_canonical.npz["_true_abs"]` vs exp223 `true` = **bit 一致(max\|Δ\|=0.0)** | — | ✅ 決定的 |

★`arm264_canonical.npz` は **`well`/`target` キーを持たない**(3キーのみ)ので、RMSE 一致だけでは行順崩れを検出できない。
上の `_true_abs` bit 一致 assert を必ず入れる。exp265 の `sweep_weights.py:67-68` でも SDF だけが well 順 assert を欠いている。

### 2.2 ⑦d の期待効果量(★学習前に事前登録する)

⑦b(HMM sg pass)が効いた条件と、⑦d が置かれる条件を同じ物差しで測った:

| 条件 | アンカーを線形除去した残差 sd | var_left | ρ_level(=√(1−var_left)) | 実測 Δ |
|---|---:|---:|---:|---:|
| **hmm vs exp249**(⑦b が −0.233 を出した条件) | **6.34 ft** | 0.550 | 0.671 | **−0.2325** |
| warp vs exp249(⑦a が実質ゼロだった条件) | 6.49 ft | 0.526 | 0.688 | −0.0024 |
| **sdf vs exp265**(★⑦d が置かれる条件) | **3.37 ft** | **0.318** | **0.826** | ? |
| (参考)sdf vs exp249 | 5.00 ft | 0.700 | 0.548 | — |

★**ρ の参照先に注意**: 「SDF は full249 と ρ_level 0.516 だから脱相関している」(exp264 §4)は **blend にまだ居ないアームを足すか**の判定基準。
v5 では SDF は既に w=0.40 の同僚なので、**参照すべきは実際に model に入るアンカー = 0.826**。
[exp259](../exp259/README.md) の無利得水準 0.690 は blend 判定用であって feature 判定には使わない。

補助指標(別エージェントが独立に計算):

| 指標 | hmm @ exp249 | **sdf @ exp265** | exp259 の無利得水準 |
|---|---:|---:|---:|
| ρ_level(アーム, アンカーから自分を抜いた残り) | 0.441 | **0.529** | 0.690(cseg) |
| 井別 oracle blend headroom | −2.360 | **−1.687** | — |
| 参考: hmm @ **exp265** の headroom | — | −2.285 | — |

★★**事前登録する点推定**:
- 残差 sd 比から: Δ(⑦d) ≒ −0.2325 × (3.37/6.34) = **−0.124**
- oracle 実現率(v4 は headroom −2.360 の 9.85% を実現)から: Δ(⑦d) ≒ −2.360 → −1.687 の同率で **−0.166**
- → **予測帯 Δ(v5 − v5base) = −0.09 〜 −0.17**。実測がこの帯に入れば機序理解が正しい。
  **帯を大きく超える改善が出たら喜ばずに §8 の楽観経路(best-epoch / fold 不一致)を疑う**運用にする。

★重要な副産物: **exp265 アンカー下でも sg pass の余地は依然 HMM の方が大きい**(−2.285 vs −1.687)。
→ **⑦b は絶対に外さない**(v5 は ⑦a/⑦b を据え置いて ⑦d を足す構成)。

### 2.3 アンカーに対する ModelB の上積み(v5 の実質的な評価軸)

| | アンカー CV | ModelB direct CV | 上積み | LB(実測) |
|---|---:|---:|---:|---:|
| v4(exp249) | 7.4831 | **7.3204** | **−0.163** | 6.558 → **6.385**(−0.173) |
| **v5(exp265)** | **6.7946** | ? | ? | **6.004** → ? |

★**v5 が越えるべき棒は v4 の 7.3204 ではなく、exp265 アンカー単体の 6.7946 / LB 6.004。**
アンカーを差し替えれば v4 の 7.3204 は自動的に破れるので、それは何も証明しない。

---

## 3. 列仕様 — v5 = **411列**(v4 368 + 43)

v4 の 368列は実測で以下の内訳(`artifacts/modelb/v4_full773/features.json` を index で確認):

| 区分 | index | 列数 |
|---|---|---:|
| base(exp242 full249 特徴) | 0-248 | 249 |
| `sg_*`(アンカーの sg sidecar) | 249-265 | 17 |
| `memb_*`(アンカーの member sidecar) | 266-294 | 29 |
| `warp_sg_*` | 295-311 | 17 |
| `hmm_sg_*` | 312-328 | 17 |
| cross(warp 系) | 329-345 | 17 |
| cross(hmm 系) | 346-366 | 21 |
| `hmm_base_d` | 367 | 1 |
| **計** | | **368** |

★設計書段階でよくある誤り「sg 18 / warp_sg 22 / hmm_sg 22」は**不正確**。実体は 17/29/17/17。

### v5 で追加する 43列(v4 の全列と名前衝突ゼロを実測確認済み)

| グループ | 列数 | 列名 |
|---|---:|---|
| **(A) sdf_sg sidecar** | 17 | `sdf_sg_base_d`, `sdf_sg_prop_d`, `sdf_sg_move_d`, `sdf_sg_abs_move_d`, `sdf_sg_move_x_frac`, `sdf_sg_abs_move_x_frac`, `sdf_sg_abs_move_x_mdsqrt`, `sdf_sg_prop_minus_{ext50,ext200,extall,pf_ancc,beam_mean,sc_ens,cal_proj,noc_proj}`, `sdf_sg_candidate_disagree_{std,range}` |
| **(B) sdf_symmetric** | 9 | `sdf_sg_minus_sg_prop`, `abs_…`, `sdf_sg_minus_memb_best`, `abs_…`, `sdf_sg_minus_memb_mean`, `abs_…`, `sdf_sg_minus_exp265_base`, `abs_…`, `sdf_sg_minus_sdf_base` |
| **(C) 三原点不一致(追加分)** | 8 | `warp_sg_minus_sdf_sg`, `abs_…`, `warp_base_minus_sdf_base`, `abs_…`, `hmm_sg_minus_sdf_sg`, `abs_…`, `hmm_base_minus_sdf_base`, `abs_…` |
| **(D) quad_stack** | 6 | `blend_quad_sg_d`=(sg+warp_sg+hmm_sg+sdf_sg)/4, `blend_quad_minus_exp265_base`, `abs_blend_quad_minus_sg_prop`, `src_stack_quad_{std,range,mean}` |
| **(E) sdf_raw** | 2 | `sdf_base_minus_exp265_base`, `sg_prop_minus_sdf_base` |
| **(F) 生アンカー** | 1 | `sdf_base_d` |
| **計** | **43** | → **v5 = 411列** |

`S13 = [sg, warp_sg, hmm_sg, sdf_sg, memb_best, memb_mean, anchor, warp_base, hmm_base, sdf_base, pf, beam, sc]`

★**`*_minus_{anchor}_base` 系は anchor_label でパラメータ化される**: 上の列名は anchor=exp265 時のもの(`sdf_sg_minus_exp265_base` /
`blend_quad_minus_exp265_base` / `sdf_base_minus_exp265_base`)。**v5na(anchor=exp249)では同じ列が `_exp249_base` になる**。
LGB のスコアには無影響(§4-2 の Q3)だが、features.json を名前で v4 と突き合わせる際は置換が要る。

**据え置く(exp262 の資産互換方針を踏襲)**:
- 既存 `dual_origin` 4列(warp×hmm)、`tri_stack` 6列、`src_stack_warp_sg_*` — **名前も値も変えない**。group ラベルだけ `dual_origin`→`origin_disagree` に改名。
- `blend035 = 0.65·sg + 0.35·warp_sg` — **触らない**。v4 実測で gain 0.357%(**368列中20位**)= 残骸だが死んでいない。
  係数を 4アーム化するのは別レバーなので v5 では封印。

**軽量案(408列)**: `src_stack_quad_*` 3列は作らない。v4 実測で `src_stack_*` 6列は gain_pct **5.5e-8〜1.9e-6 / split 2〜17** の**完全デッド**。
→ §9 でユーザに選択肢として提示(既定は exp262 前例踏襲の **411列**)。

---

## 4. 実装 — exp262 の 4 スクリプトを exp269 に fork し、改修点は限定的

`EXP/exp269/` に `common.py` / `arms.py` / `build_sidecars.py` / `build_cross_features.py` / `train_modelb.py` /
`significance.py` / `run_all.py` を fork(exp262 は**一切変更しない**)。

### 4-1. `build_sidecars.py` — 改修 5 箇所

| # | 箇所 | 内容 |
|---|---|---|
| 1 | :141 付近 | `P_SDF = REPO/"EXP/exp264/arm264_canonical.npz"` |
| 2 | :165 直後 | `EXP265_W = (0.40, 0.05, 0.15, 0.40)` (`EXP249_W` と対称。**和=1 の assert** 必須) |
| 3 | `_load_arms_fallback` :233 直後 | SDF 注入 + `_true_abs` 経由の行順 assert |
| 4 | `_load_arms_via_module` :265 付近 | 同じブロック(★**片方だけだと等価ゲート :301 を素通りして KeyError**) |
| 5 | `resolve_anchor` :400 / argparse :575 | `"sdf"` / `"exp265"` の分岐と choices 追加 |

★等価ゲート :301 の比較キー `("full249","hmm","warp")` に `"sdf"` を追加する。

### 4-2. `train_modelb.py` — 改修 6 箇所(★2つは landmine)

| # | 箇所 | 内容 |
|---|---|---|
| 1 | :387-388 | `need_warp_sg` / `need_hmm` / **`need_sdf`** の分岐に `"v5"` を追加(★feature-set 名のハードコード分岐が **6箇所**に散在。spec テーブルに集約する) |
| 2 | **:390 ★landmine** | `anchor_path = Path(a.exp249_oof if anchor_label=="exp249" else a.full_oof)` は**二値分岐**。`--anchor-label exp265` を渡すと**黙って full249_oof.npy を読む**。dict 引きに直す |
| 3 | :456 の直後 | `sdf_sg = read_sidecar(path, prefix="sdf_")`、`df["sdf_base_d"] = load_anchor(a.sdf_oof, …)` |
| 4 | :467-472 | 整合ゲートに `("sdf_sg_base_d", "sdf_base_d")` を追加(v4 実測は4本とも **max\|Δ\|=0.0**。v5 も 0.0 を合格条件に) |
| 5 | :487 の後 | `add_cross_sdf(work, anchor_label)` を追加(25列) |
| 6 | :723 | `--anchor-label` choices に `"exp265"` を追加。★**`sdf`/`hmm`/`warp` を anchor_label として禁止する assert**(`sg_prop_minus_{a}_base` が `sg_prop_minus_sdf_base` と完全同名衝突する) |

★**`check_features` の duplicate 検出は実質デッドコード**: `feats` は :498 で `list(dict.fromkeys(...))` を通っており、
重複は**黙って除去済み**。一方 `work[name] =` は同名列を**上書き**するので、衝突すると base249 の値が静かに壊れて列数だけ 1 減る。
→ **`--expect-cols 411` を全 run に必須化**する(唯一の防波堤)。

### 4-3. ★アンカーを exp265 にすると sidecar の再生成が**必須**

`sg_base_d` / `memb_base_d` は**アンカーそのもの**なので、exp249 用の sidecar を流用するとゲート(:467)で確実に落ちる。

```bash
PY=~/.pyenv/versions/3.13.0/bin/python3
cd EXP/exp269

# 0) 3井スモークで配線確認(スコアは判断に使わない ← CLAUDE.md の鉄則)
$PY build_sidecars.py --anchor sdf --mode sg --wells 3 --workers 4

# 1) ⑦d = 生 SDF アンカーの sg pass  … 実測外挿 0.73 s/well → 約 9.4分
$PY build_sidecars.py --anchor sdf --mode sg --workers 4 --dump-anchor
#    → artifacts/anchors/sdf_oof.npy(期待 RMSE 8.0830)
#    → artifacts/sidecars/sdf_sg_path_features.parquet(17列, **prefix なし**)

# 2) ①〜⑥ を exp265 アンカーで再生成  … 0.99 s/well → 約 12.7分
$PY build_sidecars.py --anchor exp265 --mode sgmember --workers 4 --dump-anchor
#    → artifacts/anchors/exp265_oof.npy(期待 RMSE 6.7946)
#    → artifacts/sidecars/exp265_{sg,member}_path_features.parquet
```

- **`--prefix` は付けない**。v4 の本番 sidecar は全て prefix="" で作られており、prefix は trainer 側の
  `read_sidecar(..., prefix="sdf_")` が付ける。付けると `sdf_sdf_sg_prop_d` の二重化。
- `--mode` は SDF が **sg のみ**でよい(⑦a/⑦b と同じ。下流が `memb_*` を prefix 付きで消費していない)。
- `warp_sg` / `hmm_sg` sidecar は**アンカー非依存なので exp262 のものをそのまま再利用**できる。

---

## 5. CV プロトコル(exp262 踏襲)と比較可否

**分割**: `GroupKFold(5, groups=well)`、shuffle 無し・決定論的(`train_modelb.py:552,597`)。
→ v2/v3/v4/v5 で fold は完全に同一。**同一分割で A/B できる。**

### ★比較可能 / 比較不能(必ず SUMMARY 冒頭に再掲する)

| | 対象 |
|---|---|
| 🟢 **比較可能** | exp262 の v4 **7.320382** / v3base 7.552869 / ablation 7.555239(すべて e207 系列)、アンカー単体(exp249 7.4831 / exp265 6.7946 / full249 7.8770 / SDF 8.0830 / HMM 11.0444 / WARP 11.3089)、exp264 の blend 表、exp265 の重み sweep 表 |
| 🔴 **比較不能** | **exp266/267/268 の refold 値**(full249 8.3426 / WARP 11.6469 — 不採用の `typewell_group_5fold` 系列。ARI=**0.00036** = 別分割なので数値を並べられない、というだけの意味)/ yiyu の 6.4145(surface prior 自井リーク込み。honest 等価は 7.7921)/ exp262 の**固定1200 系列**(そもそも成果物が現存しない)/ public LB の絶対値 |

### ★well 単位 GroupKFold を「リーク」とみなさない(2026-07-23 ユーザ方針)

`typewell_group` でグループ化すると **CV も LB も悪化する**ため、typewell_group fold は**不採用**。
→ **well 単位が現行標準**であり、旧 fold 系列の値どうしは普通に比較してよい。exp266/267/268 の値は
「もし typewell_group にしていたら」を測った**別系列の参考値**であって、こちらが正解というわけではない。

粒度も揃っている(実測):

| 系列 | グループ定義 | 実効的な群の数 |
|---|---|---:|
| exp262 ModelB(= v4/v5) | `groups = well` | 773 |
| exp264 CNN-SDF | `md5(round(typewell GR, 2))` | **752 / 773**(= 実質 well) |
| (不採用)チーム案 | `typewell_group` | 54 |

→ **exp264 の fold を「緩い」と評してはいけない。exp262 と同じ粒度である。**

★**残る本物の論点は粒度ではなく fold map の割当不一致**(§8-2)。粒度が同じでも、どの井がどの fold に入るかが
アームごとに違うと peer 経路が開く。これは v4 の WARP が既に持っている構造で、SDF は重みが倍という量の差。

---

## 6. 変種ラダー(A/B 設計)

v5 は v4 に対して 2 つ変わるので、2×2 factorial で分離する。

| 変種 | anchor | sg pass | 列数 | 意味 | 学習 |
|---|---|---|---:|---|---:|
| **v4** | exp249 | main/warp/hmm | 368 | 既存 e207 結果 **7.320382** を流用 | 0分 |
| **v5base** | **exp265** | main/warp/hmm | 368 | アンカー(+⑥⑦再生成)だけ変える | ~45分 |
| **v5** | **exp265** | main/warp/hmm/**sdf** | **411** | ★本命 | ~52分 |
| **v5na** | exp249 | main/warp/hmm/**sdf** | 411 | ⑦d だけ変える(**弱アンカー下＝余地が大きく検出力が高い**。★楽観は v5-v5base と同量) | ~52分 |
| (option) v5lite | exp265 | main/warp/hmm + `sdf_base_d` 1列 | 369 | 「生アーム露出」vs「sg 機構」の分解 | ~45分 |
| (option) v5null | exp265 | sdf 43列を**井内シャッフル** | 411 | 情報効果 vs 容量/RNG 効果の分離 | ~52分 |

| ペア | 測る効果 |
|---|---|
| v5base − v4 | アンカー差替(+⑥⑦再生成)の主効果 |
| **v5 − v5base** | ★**本 exp の中心量 = ⑦d の純効果**(予測 −0.09〜−0.17) |
| v5na − v4 | ⑦d の主効果 @ 弱アンカー(**⑦d が最も出やすい条件**) |
| (v5−v5base) − (v5na−v4) | 交互作用 = 「強アンカーは上積み余地を食うか」の直接推定量 |
| v5lite − v5base / v5 − v5lite | 生 SDF 露出 / sg 機構 の内訳 |

★**v5na は落とせない。**これが無いと「⑦d が弱い」と「exp265 が強すぎて余地が無い」を区別できない。
★v4 の流用可否は「exp269 のビルダが (anchor=exp249, sdf無し) セルで生成する列集合が既存 `features.json` と集合一致するか」を自動判定する。
★**v5na も v5-v5base と同じ sidecar 楽観(best-epoch + fold-peer)を持つ**(同じ 43列・同じ SDF-fold 不一致)。
v5na が「clean」なのではなく「余地が大きい=検出力が高い」だけ。**§0.5 の採否ルール(残存 confound < |Δ| を担保)は v5na にも同様に適用する。**

### 学習プロトコル

- **主プロトコルは ES 版**(early_stopping=200)。固定 n_estimators は使わない。
  理由: exp262 §6.4 の実測で固定 1200 は変種ごとに非対称な過学習ペナルティを載せた(v4 +0.012 / v3base +0.037 / **ablation +0.470**)。
  v5 は v4 より列が多いので最適 best_iter は増える方向 → 固定値は**仮説と同じ向きのバイアス**を入れる。
- **`n_estimators` の上限は 4000 → 6000 に上げる**。v4 の fold2 が best_iter=3995/4000 と cap に張り付いた前科がある。
- ★**`lgb.record_evaluation` を callbacks に1行足して fold 別 val 曲線を保存する。**
  pooled RMSE は `sqrt(Σ nf·rmsef² / Σ nf)` で厳密に再構成できるので、**任意の共通反復数での比較が追加学習ゼロで事後に読み出せる**。
  これで「ES vs 固定 iter」のジレンマが消える。ただし **読み出す反復数は学習前に本 README に固定して書く**
  (後から最良の点を選ぶと best-over-iterations = 選択バイアス)→ **共通反復数 = 2000** と事前登録する。
- **検定**: exp262 の `significance_fixed.py` を fork。`VARIANTS` / `COMPARISONS` / `fold_ids` の 3 箇所だけ差し替える。
  `compare()`(:285-300)が同一 bootstrap index の paired 差を取る実装なので**交互作用検定はすでに実装済み**。
  n=10000、seed=**20260722**、別 seed でも CI が 0.005ft 以内で安定することを確認。**level/swing 分解は必須**
  (⑦b の利得は 96% が level 側だった。v5 の利得が swing 側に出たら機序が違う)。

---

## 7. 学習前・並走で取る測定(打切り判断用ではなく、結果の読み方を固定するため)

いずれも **既存資産だけで完結し、v5 の実装をブロックしない**。§2 で既に取れているものは記載済み。

| # | 測定 | コスト | 何が分かるか |
|---|---|---:|---|
| P1 | **凸ブレンド λ 掃引**: `λ·exp265 + (1−λ)·v4_oof` を λ∈[0,1] で掃く(v4 の `oof.npy` は現存) | 5-10分・学習ゼロ | ModelB 層が exp265 に対して独立情報を持つかの下限側代理。★**λ*<1 なら、そのブレンド自体が再学習ゼロで提出可能な副産物になる** |
| P2 | **sdf_sg_* 各列を v5base 列集合に線形回帰した R²** | sidecar 生成後・数分 | 中央値 R²>0.95 なら ⑦d は既存列の張る空間に落ちている |
| P3 | **4本のアーム−アンカー差分列の rank 検証**(SVD 最小特異値) | 数分 | `Σ wi·(armi − anchor) ≡ 0` の恒等式。★差分列 4 本のうち **1 本は他 3 本の完全な線形結合**。作る差分列を 3 本に制限するか、恒等式を README に明記する |
| P4 | **LGB seed 複製**(v5base を seed 42 に加えもう1本 seed 202607) | +52分(1本) | 学習ノイズの床。RNG 実現差だけで CV が ±0.04〜0.09 動く(exp186/254)。CV で判断する時のみ要 |
| P5 | **SDF fold id ワンホット5列を v5base に足す probe** | +52分 | fold 同一性チャネル(§8-2)の**上界を測る leak-free 手段**。改善量 ≒ この経路の上界。level+spread 両方を拾う |
| P6 | **λ ハンディ版 sidecar**(SDF 誤差を 1.1/1.2 倍に劣化) | +52分/本 | best-epoch 楽観に対する耐性。Q5(終盤20ep OOF)が入手できなければこちらで代替 |

★**P4/P5/P6 は「LB を測らずに CV だけで判断したい場合」の診断**(§0.5 採否ルール)。純リーク(peer/best-epoch)は LB 中立なので、
**LB を1本測る前提なら任意**。exp236 の通り public LB はどのみち測るので、これらはゲートではなく解釈補助。
- CV の効果量を有意と主張したい/LB を節約したい場合だけ P4(seed 床)を回す(exp253: 有意でない CV 改善は LB 0% 転移)。
- fold-peer の上界を数値で見たい場合だけ P5。best-epoch を割り引きたい場合だけ Q5/P6。
- ★**唯一の実 LB リスクは exp248 型 population mismatch**(§0.5)で、これは probe でなく **LB 実測**でしか決着しない。

---

## 8. リスクと対策

### 8-1. 🔴 最上位: **CV 用 SDF アンカーに 5fold 平均を使ってはならない**

exp265 のデプロイは **5fold 平均の SDF 場**を復号する(`exp265/README.md:116` 罠2)。
これを「デプロイ忠実性」を理由にローカル CV にも持ち込むと、**全 773 井が自分を学習に使った 4 モデルの平均**で
予測されることになり、完全な自己リークになる。規模: exp264 実測で他fold モデル **2.750** vs 自fold **5.814**。
CV が数 ft 単位で偽物になり、LB では一切再現しない。

→ **「CV は自fold OOF のみ(`arm264_canonical.npz`)/ デプロイは 5fold 平均。この非対称は意図的」**を明記し、
`build_sidecars.py` に `sdf 773井 RMSE == 8.0830 ± 1e-3` の assert を置く(既存の persistence 15.9099 ゲートと同じ流儀)。
**これはバグではないので、後から誰かが「デプロイと違うので直そう」として踏む可能性が高い。**

### 8-2. fold-mismatch の peer 経路(★受け入れる confound。refit しない前提)

`ARI(ModelB GroupKFold, exp264 geo-kmeans fold) = −0.00038` = **完全独立**(実測)。
→ ModelB の各 val 井に対し、**同一の SDF fold モデルで採点された ModelB 学習井が平均 122.9 本**存在する。
fold 別の SDF 品質は不均一(f0 8.53 / f1 7.51 / f2 7.20 / f3 9.06 / f4 7.97)なので、
ModelB は「この SDF 予測はどの fold モデル産か」を co-fold peer 経由で学習でき、本番(5モデル平均・fold同一性なし)には転移しない。

**★これは refit すれば消えるが、本決定では受け入れる**(§0.5)。ただし帰属を正確に:
- ★**前提の訂正**: 「SDF が train 井を学習に使っているので train 側だけ楽観化する」型は**成立しない**。
  exp264 の OOF は 773 井すべてが自分の fold のモデル(=その井を未学習)で採点されている。train/val の品質非対称は無い。
- ★**この経路を主に運ぶのは sdf_sg sidecar**(特に `sdf_sg_candidate_disagree_{std,range}` 等の disagree/spread 系列)。
  fold 別 SDF 品質が **RMSE 7.20〜9.06 とばらつく**ので、ModelB は「どの fold モデル産か」を disagree/spread の値差から読む。
  → **中心量 v5 − v5base は片側(v5base に sdf sidecar 無し)なので相殺しない**(§0.5 の残存表)。
- ⚠ **正しいスケールは fold 別品質の不均一度であって「アンカー重み 2倍」ではない**(初版の「0.1〜0.2ft = WARP×2」は撤回)。
  WARP の 0.05〜0.10 ft は warp_sg sidecar 経由の実測(LEAK_AUDIT)で、参照値としては使えるが、正しい上界は下記 P5 で直接測る。
- ⚠ **`ANOVA F=0.590, p=0.670` は fold 別 signed *level* bias のみを検定**している。fold-peer が実際に通るのは
  上記 disagree/spread 系(=分散/スプレッド差)で、level ANOVA では捕捉できない。**この免責は level チャネル限定**。
- → **§7 の P5(SDF fold-id ワンホット probe)を回せば、この経路(level+spread 両方)の上界を1 run で直接測れる**
  = refit しない前提では **P5 が上界測定の主手段**。構造的にゼロにしたければ refit(§0.5、Kaggle 15h)。
- full249 は ModelB と fold が一致しているのでこのチャネルは構造的に閉じている。**⑦系の sg-pass アームでは SDF が初の該当例**
  (⑦b の HMM は純トラッカーで fold の概念自体が無い / ⑦a の WARP は効果ゼロだったので実信号を運んでおらず問題化しなかった)。

### 8-3. best-epoch on val の選択バイアス(未定量)

`fold_k_best.pth` は val RMSE argmin の epoch で保存されたもの(exp264 §7-1)。**重み固定の exp265 アンカー**でのハンディ実測:

| λ(誤差を λ 倍) | anchor CV | Δ | | σ(井別 level ノイズ) | anchor CV | Δ |
|---:|---:|---:|---|---:|---:|---:|
| 1.00 | 6.7946 | — | | 1 | — | +0.014 |
| 1.10 | 7.0634 | **+0.269** | | 2 | — | +0.048 |
| 1.20 | 7.3366 | +0.542 | | 3 | — | **+0.104** |

★exp264 §6.4/§6.6 の表は**各行で重みを再最適化**しているので甘い。v5 のアンカーは重み固定なので上表を使う。

★**相殺論の適用先に注意(初版の取り違えを訂正)**: 上の +0.269ft は**アンカー(exp265 内の 0.40·SDF)経由**の楽観。
- **v5 vs v4** の比較では、v4 のアンカー(exp249)は SDF を含まないので相殺しない…と思いきや **v4 の WARP も best-epoch 選択済み**
  なので、アンカー由来の best-epoch 楽観どうしは**部分的に相殺**する。
- ★**中心量 v5 − v5base では相殺しない**。v5base のアンカー(exp265)の 0.40·SDF ぶんは common-mode で消えるが、
  **v5 だけが持つ sdf_sg sidecar 43列の best-epoch 楽観は無相殺でフル残存**する(§0.5 の残存表)。
  → **中心量の解釈には Q5(終盤20ep平均 OOF)or P6(λ=1.1 ハンディ版 v5)を必ず添える**。best を選ぶ限り refit しても残るので、
  fold とは独立に手当てが要る。どちらも v5 の実装をブロックしない。

### 8-4. exp265 の重みが 773井 in-sample 最適(exp249 には無かった新規バイアス)

exp249 の 0.60/0.20/0.20 は CV 最適(0.66/0.15/0.19)ではない丸め値なので、exp262 の LEAK_AUDIT は重み選択リークを免責していた。
**exp265 の 0.40/0.05/0.15/0.40 はこの免責が効かない**(773井 pooled RMSE の最小化解 0.3872/0.0630/0.1299/0.4199 の丸め)。
実測: 井を半分に分けて fit → held-out で採点すると **+0.048 の楽観**、n=773 換算で **+0.02〜0.03 ft**。
→ **重みは 0.40/0.05/0.15/0.40 に凍結し、v5 で再最適化しない**(再最適化するとバイアスが積み上がる)。

### 8-5. 実装事故(exp262 で実際に踏んだもの)

| # | 罠 | 対策 |
|---|---|---|
| 1 | `ROGII_SURFACE_PRIOR_EXCLUDE_SELF` が **`setdefault`** なので親シェルの export に負ける。0 が混ざると 0.843 ft 級の自己リークが静かに入り、A/B が丸ごと leak 設定差になる | **無条件代入に変える** + **各 sidecar の meta に leak 設定値を書き込み、trainer で全 sidecar の一致を assert** |
| 2 | `build_sidecars.py` の**隠れフォールバック** `_load_arms_fallback` が e229 を掴んだ前科(arms.py は e207 を返していたのに等価ゲートが fallback を採用) | 等価ゲートの比較キーに `sdf` を追加。全 sidecar meta に arms 系統(e207/e229)を記録 |
| 3 | `pseudo_root` に**列検証が無い**。同じ artifacts 配下に `pseudo_root_fullcols/`(真値 TVT + 全地層列入り)が存在し、混同すると `live_v2_candidate_generator` が自井の層トップを素通しする | `ensure_pseudo_root` 直後に **hw 列が test 6列であることを assert**(LEAK_AUDIT が推奨したが**未実装**) |
| 4 | SDF 復号の既定は **viterbi**。CV 差は −0.111 だが **LB 差は −0.643** | sidecar 生成側・デプロイ側の両方で `argmin` を明示 assert |
| 5 | `--drop-cols` のグロブは非対称。`sdf_*` は `abs_sdf_*` / `*_sdf_sg` / `*_sdf_base` / `blend_quad_*` にマッチしない | ablation は `@file` の明示リストで指定 |
| 6 | 学習の**並列実行**(16GB に 2 プロセス)で fold 時間 420s→1000s(2.4倍)+ swapout + bit 一致未検証の傷 | **学習は必ず逐次** |
| 7 | `train_modelb.py` に **`--resume` が無い**。fold ループは常に 1 から回り、正常終了時に partial を削除する。exp267 で PC 落ちにより fold0 の OOF を失った実害あり | `--resume`(`model_fold{k}.txt` があればスキップ)/ fold 別 val index 保存 / importance の fold 別追記保存 / sidecar の 100井チャンク保存 |

### 8-6. リソース

| | v4 実測 | v5(411列)予測 |
|---|---:|---:|
| memmap | 5.57 GB | **6.24 GB** |
| fold 学習スライス | 4.46 GB | 4.99 GB |
| ピーク RSS | 7.32 GB | **8.0〜10.5 GB** |

搭載 17.2GB なので**単独プロセスなら安全**。★**ディスクの方が緊迫**(実測 空き 34GB / 使用率 93%)。
**着手前に 15GB 以上の空きを確保する**。学習が異常終了すると memmap 6.24GB が残留する(unlink は正常系のみ)。

---

## 9. コストと実行順序

### 実測に基づく単価

| 処理 | 単価 | 出典 |
|---|---:|---|
| sidecar sgmember 1アンカー(773井, workers=4) | **12.7分**(0.99 s/well)、RSS 3.89GB | `exp249_full773_e207.log` |
| sidecar sg-only 1アンカー | **9.4分**(0.73 s/well) | 同 |
| cross 生成 | 数秒 | — |
| ModelB 学習 1変種(368列, ES版) | **46.8分**、RSS 7.32GB | `v4_full773.log` |
| 検定・作図 | ~20分 | — |

### 実行順序

```
0. コード fork + 改修 + 再現ゲート               … 30-40分
   ★ゲート: persistence 15.9099 / sdf 8.083019 / exp265 6.794628 / exp249 7.483105
             / _true_abs bit 一致 / 3井スモークで sg_base_d vs anchor max|Δ|
1. sidecar 生成(exp265 sgmember + sdf sg)      … 22分  ※逐次
2. P1(凸ブレンド λ 掃引, 学習ゼロ)             … 10分  ※並走可
3. cross 生成 + P2/P3 の代数スクリーン          … 10分
4. ModelB 学習 v5base / v5 / v5na               … 2.5h  ※逐次・1プロセス
   ＋ ★P4(v5base seed 複製 1本)＋ ★P5(fold-id probe 1本) … +1.7h ※refit しない前提では必須(§7)
   (+ option: v5lite / v5null / P6 λハンディ)
5. 検定・level/swing 分解・thin-tail スクリーン  … 30分
6. 図・SUMMARY・all_exps.md 追記                … 30分
────────────────────────────────────────────────
  ★合計  最小(3変種のみ・CVは判断に使わずLB裏取り前提)  約 4.5h
          ★推奨(+P4+P5=CVを private 選定に使える)      約 6.5h
          手厚い(+v5lite/v5null/P6)                      約 8-9h
```

★見積りの信頼度(exp262 の実績で層別): **実測から線形外挿した項目(sidecar)は ±6% で的中**、
**実測の無い学習時間は 1桁過大に外した**(6-12h 推定 → 実測 40分)。
今回の学習見積りは 368列の実測 46.8分 に基づくので、**幅は 35〜90分/変種**(best_iter に支配される)。
★exp262 の教訓「**推定が高すぎて着手が遅れることのコストに注意**」。

---

## 10. 出口(deploy)— ゼロから作らない

★**前提の訂正**: 「exp262 v4 は提出 NB になっていない/LB 未取得」は 2026-07-20 時点の記述で**古い**。
v4 は 2026-07-21 に提出され **public LB 6.385**(当時 team 最良)を実測済み。
[EXP/exp262/deploy/](../exp262/deploy/) にエンジン・NB・自己完結アセット zip(113MB)が現存する。

### `infer_modelb_v4.py` を fork して改修 6 箇所

| # | 改修 |
|---|---|
| 1 | **SDF アーム関数の追加** — exp265 `build_submission_nb.py:276-374`(CELL_SDF)を**逐語移植** |
| 2 | アンカー式を **0.40/0.05/0.15/0.40** に差替 |
| 3 | **4本目の sg pass** — `base_source="sdf_base_d"` → `.add_prefix("sdf_")` |
| 4 | cross を `with_sdf=True, anchor_label="exp265"` に。列数 assert を更新 |
| 5 | 特徴数 assert を 368 → **411** |
| 6 | **GPU 実行順**: SDF(torch)を HMM(numba.cuda)より**前**に置き `del` + `empty_cache()`。exp265 は `assert _i_sdf < _i_hmm` で明示的に守っている |

**絶対に落としてはいけないもの**: ET selector の `_install_simpleimputer_shim`(`infer_modelb_v4.py:741`)。
無いと Kaggle の新 sklearn で `et.joblib` が **silent skip** され、学習時と別物のスコアリングになる。

**exp265 が確定させた SDF の 3 つの罠**(全て継承する):
1. 🔴 anchor は `df_w["TVT_input"].dropna().iloc[-1]` から取る(`orig_tvt` は test に無く **0 埋め**になる)
2. fold 平均は **SDF/seg の場**で(復号後の TVT を平均するのは別物)
3. 復号は **argmin** を明示(既定 viterbi は LB +0.643 の損)

### アタッチ(3つ)

| # | データセット | サイズ |
|---|---|---:|
| 1 | コンペデータ | — |
| 2 | `rogii-exp269-v5-e207-assets`(v4 zip の modelb/cross を差し替え) | ~113MB |
| 3 | **既存の** `rogii-cnn-sdf-v31`(exp265 と共有。新規アップロード不要の見込み) | 314MB |

### Kaggle 9時間制限

ボトムアップ見積り **2.5〜4.5h**(律速は full249 特徴生成で 1.5-2.5h、SDF 推論は 2-5分、sg pass 3→4 本の増分は全体の **1-3%**)。
最強の根拠は「**sg pass 3本の v4 NB が既に完走して LB 6.385 を出している**」こと。
★ただし **v4 の実 wall clock がリポジトリに記録されていない**(NB は `total_elapsed` を print する)。
**Kaggle の Run history から v4(e207)の実測時間を取るのが、9h 判定を推定から実測に変える最も安い1手**。

---

## 11. ★ユーザに確認したいこと(この計画書のチェックポイント)

★**決定済み(2026-07-23)**: **refit しない**。SDF OOF は既存 arm264(geo-fold)。有意性は v4 比較で検証(§0.5)。
残りは実装前の小さな選択のみ:

| # | 論点 | 選択肢 | 私の推奨 |
|---|---|---|---|
| **Q1** | **変種を何本回すか** | (a) **3変種のみ**(4.5h、判断は LB で) / (b) +P4/P5 診断(6.5h) / (c) +v5lite/v5null/P6(8-9h) | **(a)**。純リークは LB 中立なので、v5 の CV を出したら **LB を1本測って決める**のが最短で正しい(§0.5)。CV だけで判断したい/LB を節約したい場合のみ (b) の P4/P5 を足す |
| **Q2** | **列数** | (a) **411列**(exp262 前例踏襲・`src_stack_quad_*` あり) / (b) 408列(デッド3列を落とす) | **(a)**。前例踏襲を優先。実測でデッドだが害も無い |
| **Q3** | **`anchor_label`** | (a) `"exp265"` に変える(9→13列がリネーム。名前と中身が一致) / (b) `"exp249"` 据え置きで中身だけ差替 | **(a)**。LGB のスコアには**無影響**(列名は metadata のみ)。(b) は exp262 が明示的に避けてきた「名前と中身の不一致」 |
| **Q4** | **v5 の出口** | (a) **direct**(`tvt = last_tvt + v5_drift`)/ (b) 凸ブレンド `λ·exp265 + (1−λ)·v5` / (c) ⑨ゲート経由 | **(a) を本命、(b) を併記**。(c) は exp262 §11.5 で**ゲート後 WASH**(v4 の −0.40 が真ゲート20セルで 11勝9敗・\|Δ\|≤0.085 に消えた)が実証済みで、アンカーが強くなるほど非発火が増えて悪化する |
| **Q5** | **wody_wody への依頼を今出すか** | (a) 出す(**終盤20ep平均の OOF** だけ。refit は不要になったので正準 fold 再学習は依頼しない) / (b) 出さない | **(a)**。待ち時間ゼロで、返れば §8-3 の best-epoch 楽観割引が解決する。返らなくても計画は進む |
| **Q6** | **full249 のソース** | (a) yiyu 版(exp262 既定、anchor 6.794628) / (b) exp242 版(exp265 が重み探索に使った版、6.794660) | **(a)**。下流のゲート/特徴が yiyu 側に組まれている。差は 3.2e-5 で無害 |

**Q1〜Q6 に回答をいただければ、そのまま実装に入ります。**
指示があれば計画を修正します(§6 の変種ラダーは A/B の方法論であって打切りゲートではありません。
「まず v5 だけ 1 本」等のご指定があればそれに従います)。

---

## 12. 参照

- 土台: [exp262](../exp262/README.md) / [SUMMARY](../exp262/SUMMARY.md) / [IMPLEMENTATION](../exp262/IMPLEMENTATION.md) / [FINDINGS](../exp262/FINDINGS.md) / [LEAK_AUDIT](../exp262/LEAK_AUDIT.md) / [deploy](../exp262/deploy/README.md)
- 材料: [exp264](../exp264/README.md)(CNN-SDF 移植・773CV 8.0830・LB 6.3) / [exp265](../exp265/README.md)(4-arm blend・CV 6.7947・**LB 6.004 = team 最良**)
- fold 方針: [exp266](../exp266/README.md) / [exp267](../exp267/README.md) / [exp268](../exp268/README.md)(★本 exp は refold **しない**。typewell_group は CV/LB 悪化で不採用)
- refit ツール(実装済み・任意): [foldmap_modelb.json](foldmap_modelb.json) / [train_sdf_foldaligned.py](train_sdf_foldaligned.py) / [train_exp269_sdf_refit.ipynb](train_exp269_sdf_refit.ipynb)
- 教訓: [exp259](../exp259/README.md)(冗長判定)/ [exp247](../exp247/README.md)(favorable アームでも特徴化で public が死んだ)/ [exp250](../exp250/README.md)(露出量が gap を決める)/ [exp257](../exp257/README.md)(脱相関追加は転移・磨きは転移しない)/ [exp236](../exp236/README.md)(LB 事前予測)
