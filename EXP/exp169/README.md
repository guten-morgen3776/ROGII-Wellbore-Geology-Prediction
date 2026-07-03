# exp169 — exp041 の後継ブレンド: パーツ最良化 ×「CV最小(攻め)」と「崩壊救済(守り)」の2本立て

> ユーザ依頼: exp168 の 2-blend を base にしつつ、他手法(persistence / beam / exp117 UK)とのブレンドを探す。
> exp041(PF_selector × UK)の**ブレンドパーツを最良のものに差し替えた版**を作る。かつ、今までの
> 「ローカル CV を最小化」に加え、**PF は CV>LB / UK は CV<LB という一貫傾向**を踏まえ、
> **「PF ができている井を悪化させず崩壊井を救う」**方針の 2 種類を模索する。実装は本フォルダ。

## 核心の道具 — PF 再実行ゼロで全ブレンドを探索する残差 Gram

任意の **affine ブレンド**(重み w, Σw=1, 実数)の残差は `Σ_a w_a r_a`(r_a=pred_a−true)なので、
per-well 残差 **Gram**`G_well[a,b]=Σ_pts r_a·r_b` があれば

  SSE_well(w) = wᵀ G_well w   (真値は相殺=leak-free)

で **PF を一切再走らせずに** 全 affine ブレンドの honest 773 pooled RMSE が出る([[exp168]] と同枠組)。
exp166 の Gram は {base,combined,beam,selector,pers} を持つが **UK が無い**。UK を足すには UK×PF-arm の
cross 項が要り、per-point PF 残差が要る(exp166 は Gram のみ保存)。そこで [build_gram6.py](build_gram6.py) が
**exp166 の pf_engine を bit 一致で再利用**して 6 arm の per-point 残差を well ごとに計算し、
**6-arm 残差 Gram** `per_well6.csv` を作る。

- **UK arm** = **exp117 `augment_k4_a1`**(ユーザ指定: 距離 K=4 近傍 + 同 typewell-group 最近傍 1 本追加, honest CV **10.6217**)。
  build_gram6.py が exp117 `group_uk.py` の harness を LOO honest CV でそのまま呼び、eval 点を PF arm と同順に整合させて計算。
  **検証**: distance-k4 変種は exp034 uk_delta(=exp029 K=4=10.6414)を **max\|Δ\|=1.9e-6 で再現**、augment は境界井のみ差(exp117: 19/773)。
- **parity(全 773)**: base 10.7248 / combined 10.5195 / beam 15.6972 / selector 10.1683 / pers 15.9099(全て exp166 と 0 誤差)、
  **uk 10.6217 = exp117 augment_k4_a1 と完全一致**(alignment max 9.4e-4)。
- **枠組の独立検証**: exp034 配列から {pers,sel,uk} の Gram を組み、exp041 の lin2(a=.627,b=.707)を
  **8.5676 で厳密再現**・大域最適が a\*=.627/b\*=.707 を復元([verify_parity.py](verify_parity.py))= affine-Gram は exp041 実装と数式一致。

実装: [blend_lib6.py](blend_lib6.py)(Gram ロード / affine pooled / 大域 affine 最適 / per-well oracle QP / leak-free 特徴 / PF-blend gate)。

## ブレンド地形([landscape.py](landscape.py))

| 大域 affine 最適(Σw=1, box[-0.5,1.5]) | in-sample | tw-OOF | weights |
|---|---|---|---|
| pers+uk | 10.576 | — | uk が単独では last と反相関せず伸びない |
| **pers+selector+uk(exp041 analog)** | 8.350 | 8.389 | pers −0.34 / selector +0.67 / uk +0.67(exp041 と同型) |
| **pers+combined+uk** | 8.290 | **8.329** | pers −0.20 / combined +0.53 / uk +0.67 |
| **pers+base+combined+beam+uk** | 8.283 | 8.345 | — |
| **ALL6** | **8.233** | **8.297** | base −0.40 / combined +0.40 / selector +0.68 / pers −0.34 / uk +0.66 |

- **UK が主役**(どの構成でも重み ~0.67)。exp041 と同じく last を負係数の shrink アンカーにして PF と UK を足す。
- exp041 の 8.5676(旧 selector 10.586)→ **パーツ最良化で 8.30**(−0.27)。upgraded selector(exp166 10.168)/ combined / exp117 UK が効く。

**leak-free 不一致信号(AUC)**: PF vs UK 不一致 `dis_base_uk` / `dis_selector_uk` は
**崩壊(base>18)を AUC 0.85、UK が救済するかを AUC 0.86** で当てる。54 崩壊井 / 49 井で UK が実際に救済。
→ 「PF が崩れ UK が効く井」を **truth を覗かず** 検出できる(rescue の基盤)。

## Blend A(CV最小 / 攻め)= exp041 後継 min-CV ブレンド

[blendA_mincv.py](blendA_mincv.py)。exp041 アーキ(per-well oracle affine → GBDT(leak-free 特徴)→ λ 縮小 → OOF)を
upgraded parts で再構築。**大域 affine が既に最良**で per-well 学習の上積みは僅か(exp041 の diffuse 利得が
強いパーツで大域最適に内包された)。

| 版 | honest tw-OOF | 易井(<8)harm | 備考 |
|---|---|---|---|
| exp041(旧 parts, LB 既知) | 8.396 | — | LB **8.907** |
| **ALL6 大域 affine** | **8.297**(well 8.293 / bank 8.328 で安定) | **+0.76** | 解析上の最良 |
| pers+combined+uk 大域 affine(**deploy 版**) | 8.329 | +0.82 | combined PF+UK のみ = クリーン |
| pers+selector+uk 学習 λ0.3(exp041 faithful) | 8.337 | +0.79 | exp041 と同型 |

- **CV は exp041 を −0.05〜−0.09 更新**。しかし **易井(527 井=68%)を +0.76〜0.81 悪化**させる
  (UK に重み 0.67 → PF が優秀な易井 4.79 を UK 側へ引く)= **CV<LB の UK 楽観がそのまま出る転移リスク**。
- 層別: 発散 18-30 を 22.96→15.4、>30 を 39.8→27.2 と**難井は激減**、易井だけ犠牲。**exp041 と同じ攻めの構造**。

## Blend B(崩壊救済 / 守り)= exp168 2-blend ⊕ 崩壊井 UK 救済 ★推奨

[blendB_rescue.py](blendB_rescue.py)。anchor = **PF-blend(exp168 2-blend, base+combined gate, 10.4696)**。
leak-free 崩壊信号でゲートし、**崩壊井でのみ** UK へ救済(易井は PF-blend のまま=no-harm)。

**ゲート信号の選択が肝**: 高 AUC の `dis_base_uk`(0.86)は **97 井で発火し易井を +0.57 悪化**
(PF と UK は易井でも別物ゆえ乖離)。対して **PF 内部不一致 `dis_base_combined`(exp168 の信号)は
崩壊 54 井だけに発火し易 harm ≤ 0**。rescue 標的も pure UK が最良(uk+combined 等は崩壊井で PF を混ぜ戻し悪化)。

```
z    = (dis_base_combined − μ)/σ        # μ=1.4844, σ=3.3104(exp168 と同一)
g_pf = clip(0.15·(z−1), 0, 1)  → PF_blend = (1−g_pf)·base + g_pf·combined   # = exp168 2-blend
g_r  = clip(1.00·(z−1), 0, 1)  → pred = (1−g_r)·PF_blend + g_r·UK           # 崩壊井のみ UK 救済
```

| | honest CV | 易井(<8)harm | 発散18-30 | bootstrap |
|---|---|---|---|---|
| PF-blend(exp168 2-blend, anchor) | 10.470 | 0 | 22.96 | — |
| **Blend B(rescue, α=1.0)** | **10.128**(well 10.131 / tw 10.128 / bank 10.108 で安定) | **−0.04(改善)** | **21.12(−1.84)** | **P(改善)=1.00 / mean −0.34 / p95 −0.18** |

- **易井を悪化させず(むしろ −0.04)、崩壊層を −1.84ft 救済**。ユーザ原則を厳密達成。
- **全 bootstrap ドローで改善(P=1.00, p95=−0.18)** = exp168 の rescue(P=0.80, thin-tail)より遥かに頑健。
  理由: **UK は PF と異なる手法**なので 54 崩壊井で独立に効き、救済が少数 whale 依存でない。
- **CV>LB の PF を主役に保ち UK を崩壊限定で使う** → 攻めの Blend A(UK に全面依存)と違い **PF の favorable draw を壊さない転移志向**。
  ⚠ ただし gain 自体は thin-tail(top3 崩壊井 = 全 gain の 42%, 45/773 改善)= public 52 井の draw 依存は残る(下振れは P=1.00 で保護)。

## UK の恩恵の分解 + Blend C(selector + UK rescue)★ユーザ質問「Blend B≒selector, UK効いてない?」への回答

**UK は効いている。むしろ大きい。** Blend B(10.128)が selector(10.168)と並んで見えたのは、
**anchor に弱い方(PF-blend 10.470)を使った**ため = UK の −0.34 が「PF-blend→selector の 0.30 の遅れ」を
埋めるのに消えたから。証拠:

- **崩壊52井での arm 別 pooled**: PF-blend 15.99 / selector 16.17 / base 18.37 / **UK 11.38** / pers 16.84。
  → 崩壊井では PF 系全て 16-18ft に対し **UK だけ 11.4ft**(PF が発散する所で空間クリギングは PS にアンカーし崩れない)。
- **救済先 ablation**(PF-blend anchor): rescue→**UK −0.34** / rescue→**pers +0.04(悪化)** = UK 固有の情報が効く(fallback 一般でない)。
- **UK の寄与は anchor によらず一定 ~−0.37**: PF-blend 10.470→10.128 / selector 10.168→**9.772**。

→ anchor を **最強 PF(selector)** にすると UK の価値が出る:

| **Blend C = selector + UK rescue** | honest CV | 易(<8) | 8-12 | 12-18 | 18-30 | >30 | bootstrap |
|---|---|---|---|---|---|---|---|
| selector(anchor) | 10.168 | 5.247 | 9.29 | 13.46 | 20.73 | 40.11 | — |
| **Blend C(α=1.0)** | **9.7727**(well 9.778/tw 9.772/bank 9.754) | 5.228 | 9.21 | 12.98 | 19.10 | 38.24 | **P(改善)=1.00 / p95 −0.20** |

**全難易度層で改善**(vs selector: 12-18 −0.47 / 18-30 −1.63 / >30 −1.87)。Blend B(10.128)から **−0.36**、selector から **−0.40**。
**★ただし selector は hold で易井を base より僅か使う**(易 5.25 vs base/PF-blend **4.79**)= 「PF の易井を一切触らない」厳守からは外れる
(selector 比の易 harm は −0.02 で無害だが、base 基準では +0.44)。**易井厳守=Blend B / CV 重視=Blend C** の選択。

## 検証 = SHIP(4-lens 独立敵対ワークフロー, [wf 記録])

blend_lib6 を**一切 import せず** per_well6.csv から再実装した 4 エージェントが全数値を機械精度で再現:

- **Blend A**(exp117-UK Gram) tw-OOF **8.2971** / in-sample 8.2329、単一 arm parity 完全一致、uk=10.6217 一致。
- **Blend B** anchor 10.4696(厳密)/ rescue **10.1278** / 易 harm −0.037 / 発火 54 井 — 全一致。
- **leak-free 確認**: gate 信号 `dis_base_combined` は不一致(D_ab=Σ(p_a−p_b)²≥0, min=−1.16e-10=丸め)で truth 相殺。
  truth 依存の self-SSE `g_aa` は Blend A の train 重み fit と easy-harm **レポート**にのみ登場し、**test 予測経路には一切入らない**。
- **転移 stress**: P(改善)=0.9995〜1.000(well-iid/group bootstrap × seed 1/7/42/2026/123)。thin-tail は既知の exp168 系リスクで defect でない。
- **ship-blocker: ゼロ。SHIP。**(skeptic が指摘した NaN トラップ=coincident-arm 井の sqrt→blend_lib6 は `np.maximum(·,0)` で既にクランプ済 / SLSQP box-QP 停滞→`_box_affine_qp` の multi-start で解決済。)

## 提出 NB(自己完結・CPU・出力 `submission.csv`, [build_submission.py](build_submission.py))

エンジンは exp166 build_submissions.py の共有セル(numba_grid PF)を再利用、UK は **exp117 make_submission_nb.py の
deployable augment-UK**(exp117 augment_k4_a1, test は typewell を train group プロファイルへ照合→未照合は exp029 fallback)を
verbatim インライン。deploy=可視井 物理 / 隠し井 PF(+UK)。全 NB で **UK 参照 773 井 + group profiles 54** を構築。

| NB | 内容 | honest CV | コスト | 位置づけ |
|---|---|---|---|---|
| [submission_blendA_nb.ipynb](submission_blendA_nb.ipynb) | `W_pers·last + W_comb·combined + W_uk·UK`(固定 affine) | tw-OOF **8.329** | combined PF 1本 + UK | **攻め**(CV 最小・易井犠牲・UK 転移リスク) |
| [submission_blendB_nb.ipynb](submission_blendB_nb.ipynb) | PF-blend + dis_base_combined→UK 救済 gate | **10.128** | base/combined PF 2本 + 崩壊井のみ UK | **守り**(易 no-harm 厳守・崩壊救済・P(改善)=1.00) |
| [submission_blendC_nb.ipynb](submission_blendC_nb.ipynb) ★CV重視 | selector-PF + dis_base_combined→UK 救済 gate | **9.7727** | base/combined PF 2本 + beam + 崩壊井のみ UK | **バランス**(selector 最強 anchor に UK 救済・易井は selector hold で僅か使う) |

**smoke(FORCE_HIDDEN, ローカル sample)**: 3 NB とも 14151 行・NaN/inf 無し・UK 参照 773 井構築・numba_grid 動作。
**parity**: Blend B は g_r=0 で `pf_predict == exp168 2-blend`(max|Δ|=0)、Blend C は g_r=0 で `== exp166 selector`(max|Δ|=0)、両者強制 g_r=1 で `== UK`(max|Δ|=0)= anchor 保持と救済経路を構造保証。

## 結論・推奨

ユーザの 2 方針を両方 deliver した:

1. **Blend A(CV最小)**= exp041 のパーツ最良化。honest CV **8.30**(exp041 8.396 → −0.10)。**だが UK 依存で易井 +0.76 = CV<LB 転移リスク**。
   exp041(LB 8.907)から CV は僅か改善だが、易井犠牲の性質は同じ → LB も exp041 近辺(~8.8)と推定、劇的更新は見込み薄。
2. **Blend B(崩壊救済)**= exp168 2-blend(LB 8.902 実績)を **崩壊井のみ UK で救済**。honest CV **10.128(−0.34)**、
   **易 harm −0.04**、**P(改善)=1.00**。**PF の CV>LB favorable gap を保ちつつ独立手法 UK で頑健に崩壊救済** → private で崩れにくい。

3. **Blend C(selector + UK 救済)**= 最強 PF anchor(selector 10.168)に同じ UK 救済 → honest **9.7727**(Blend B −0.36 / selector −0.40)、
   全層改善・P(改善)=1.00。**UK の恩恵が最も出る版**。ただし selector は hold で易井を base より僅か使う(易 5.25 vs 4.79)。

→ **易井厳守なら Blend B / CV を優先するなら Blend C**(UK 救済は同一・anchor の差)。Blend A は CV 最小の攻め筋(UK 全面依存=転移リスク大)。
3 本とも提出可・public 高分散ゆえ go/no-go は honest CV=private 期待で判断([[exp166]]/[[exp168]] 方針)。
**筆者推奨順(private 期待)**: Blend C(9.77, 最良CV+頑健救済)> Blend B(10.13, 易厳守)> Blend A(8.30 だが易+0.76 で LB 転移不安)。

## ★public LB 結果(2026-07-01/02 提出)= 2方針テーゼを実LBで確定・Blend C が最良

| NB | honest CV | **public LB** | LB−CV | 読み |
|---|---|---|---|---|
| **Blend A(min-CV)** | 8.344/8.329 | **9.185**(exp029K4)/ **8.966**(exp117) | +0.84/+0.64 | ★**転移リスク的中**: CV は exp041(8.396)より良いのに LB は exp041(8.907)より悪化(+0.28/+0.06)。min-CV が UK(CV<LB 楽観)に寄った代償。exp117 augment で LB −0.22 改善するも依然 exp169 内最下位 |
| **Blend B(rescue)** | 10.128 | **8.892** | −1.24 | ★exp168 2本 gate(LB 8.902)を **−0.010 改善**。exp029K4 版 / exp117 augment 版とも **LB 8.892 で同値**(augment は境界19井=LB でも noise) |
| **Blend C(selector+UK rescue)**(UK=exp117)★最良 | 9.773 | **8.593** | −1.18 | ★★**exp169 3方針で最良・全 PF系提出を総なめ**(selector 8.670/exp168 8.901-8.902/Blend B 8.892/exp170 8.853 を全て下回る)。B と同 rescue 設計+強 anchor(selector)が両軸で効いた |

- **実LBで C(8.593)< B(8.892)< A(8.966, exp117 / exp029版 9.185)= 事前推奨順(C>B>A)を確定**。しかも **CV 順(A 8.33<C 9.77<B 10.13)と LB 順が逆転** = 「CV最小化(A)は UK 楽観で LB悪化、PF主役+UK崩壊救済(C/B)が転移安全」という exp169 核心テーゼが public で裏付いた。
- **Blend C 8.593** は当チーム PF系で最良、本命 blend(exp094 blend+proj 8.545)にも肉薄。**selector を anchor にした rescue が「UK の恩恵を最大化しつつ PF の CV>LB draw を保つ」最良点**。
- ⚠ public 52井は高分散 draw ゆえ private の主指標は honest CV。C(9.77)は B(10.13)より CV も良く、LB も最良 → **private でも C が本命**。

## ファイル

- [build_gram6.py](build_gram6.py) … 6-arm 残差 Gram(exp166 engine bit 一致 + UK/pers を exp034 から, alignment 照合)→ `per_well6.csv`
- [blend_lib6.py](blend_lib6.py) … affine pooled / 大域 affine 最適 / per-well oracle QP / leak-free 特徴 / PF-blend gate
- [landscape.py](landscape.py) … 地形(単一 arm / 大域最適 / oracle 天井 / AUC)
- [blendA_mincv.py](blendA_mincv.py) … Blend A(exp041 型学習 combiner + 大域 affine, 全 subset)
- [blendB_rescue.py](blendB_rescue.py) … Blend B(rescue gate 探索 + operating point + bootstrap)
- [blendC_selector_uk.py](blendC_selector_uk.py) … Blend C(UK 寄与分解 + selector anchor + UK 救済 = 9.77 を全 fold 確定)
- [results.py](results.py) … 両ブレンド全 fold 確定 + `deploy_params.json`
- [verify_parity.py](verify_parity.py) … exp041 の 8.5676 独立再現 + Gram leak-free 恒等式
- [make_figs.py](make_figs.py) → [fig_blends.png](fig_blends.png)(3 パネル: CV 比較 / rescue フロンティア / 層別)
- [build_submission.py](build_submission.py) … 提出 NB 3 本生成(A/B/C)/ [smoke_nb.py](smoke_nb.py) … end-to-end smoke
