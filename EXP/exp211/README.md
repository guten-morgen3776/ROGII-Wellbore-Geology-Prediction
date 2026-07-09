# exp211 — exp201 decorrelated-PF blend を exp169 Blend C に組み込む

> ユーザ依頼: exp201 の decorrelated PF blend(base + stiff(pn0.7) を 0.65/0.35, ★実 LB 8.604 で
> 転移確認済 = [[exp201-decorrelated-pf-blend-reproduces]])を採用し、**exp169 Blend C**
> (selector-PF anchor + 崩壊井 UK 救済, honest 9.7727 / ★LB 8.593 = 当チーム PF系最良,
> [[exp169-pf-uk-blend-two-philosophies]])に組み込む。**「PF selector の base を blend 版に
> 置き換える」**のが有力だが、**ブレンド方法は色々模索**する。元ネタ `writeups/wiggle_is_free_writeup.md`。

## 結論(★honest CV −0.20 / ★public LB 8.271 = PF系最良 / 4-lens 敵対検証 CONFIRMED)

**GO 確定**: honest CV −0.202 が **public LB で −0.322 に favorable 転移**(Blend C 8.593 → **8.271**)。
事前予測 −0.14〜−0.20 を上回り、PF系提出の LB 最良を更新。詳細は末尾「★public LB」節。



**GO**。selector の base 成分を decorr blend に置換し(ユーザ仮説)、さらに崩壊 gate も
base→decorr に置換(writeup『base sp45 を丸ごと置換』の忠実版)した **winner**:

| 構成 | anchor | gate 崩壊信号 | honest CV(tw-OOF) | Δ vs Blend C |
|---|---|---|---|---|
| **exp169 Blend C**(基準) | selector | `dis(base,combined)` | 9.7727 | — |
| ユーザ仮説(最小変更) | **selector_decorr(0.35)** | `dis(base,combined)` | 9.7273 | **−0.045** |
| gate のみ置換 | selector | `dis(decorr,combined)` | 9.6340 | −0.139 |
| **★winner(両方置換)** | **selector_decorr(0.35)** | **`dis(decorr,combined)`** | **9.5710** | **−0.202** |

- **全難易度層で改善・易井 harm 無し**(<8: −0.02, 8-12: −0.11, 12-18: −0.32, 18-30: −0.06, **>30: −1.76**)。
- **bootstrap P(改善)=1.00 / 95%CI[−0.33,−0.08]**(well/group 全 seed で上端も負)= **thin-tail でない頑健な利得**
  (exp201 の raw decorr blend が p95 +0.018 の thin-tail だったのと対照 → Blend C の強 anchor 上では利得が締まる)。
- 提出 NB: [submission_exp211_blendC_decorr_nb.ipynb](submission_exp211_blendC_decorr_nb.ipynb)(GATE_MODE='decorr')。

## 手法 — 8-arm 残差 Gram(PF 再実行ゼロで全 affine ブレンドを探索)

exp169 と同じ残差 Gram 枠組。任意 affine ブレンド `Σ_a w_a r_a`(Σw=1)の per-well SSE = `wᵀ G_well w`
(真値相殺 = leak-free)。exp169 の 6 arm に **2 arm 追加**:

| idx | arm | 定義 | pooled |
|---|---|---|---|
| 0-5 | base/combined/beam/selector/pers/uk | exp169 と bit 一致 | 10.7248 / 10.5195 / 15.6972 / 10.1683 / 15.9099 / 10.6217 |
| **6** | **stiff** | pn_mult=0.7 の stiff PF(exp201 の相手) | **11.0844**(= exp201 と一致) |
| **7** | **selector_decorr** | selector の base を 0.65·base+0.35·stiff に置換 | **10.0835**(selector −0.085) |

- **decorr blend(exp201)** = `0.65·base+0.35·stiff` は arm{0,6} の affine → 重み比を自由に掃引。
- **selector_decorr(r)** = arm{3,7} の affine `(1−r/0.35)·selector + (r/0.35)·selector_decorr`(r について線形)→ 置換比も掃引。
- **gate 崩壊信号 `dis(decorr,combined)`** = `√(dᵀGd/n)`, d=decorr−combined(Σd=0 ゆえ **truth 相殺=leak-free**)。

### エンジン忠実性(bit 一致の担保)
- base(exp166 `pf_engine`)と stiff(exp201 `pf_numba_pn`, pn_mult でノイズ VN/PN/RP/RR を一律スケール)は
  同一 numba_grid コア・同一 seed `SeedSequence(12345)`。検証済: **stiff(pn1.0)==base(bit=0.0)** /
  stiff(pn0.7)==exp201 cache(1e-11) / **arm0-5 Gram == per_well6.csv(rel diff=0.0)**。

## なぜ効くか(2 レバーの分解)

`build_gram8` の 2x2 分解(anchor × gate, tw-OOF):
- **anchor 効果**(selector_decorr, gate 据置)= **−0.051**: selector の base を variance-reduced な decorr blend に
  置換 → anchor 自体が強くなる(10.1683→10.0835)。= exp201 の分散削減(テール救済)が selector に乗る。
- **gate 効果**(dis_decorr_combined, anchor 据置)= **−0.139**: **より正確な崩壊検出**。decorr blend は
  分散削減済なので `dis(decorr,combined)` は `dis(base,combined)` より綺麗な崩壊信号
  (AUC(base>18): **0.754 vs 0.701**)。UK 救済を正しい井に発火できる。
- 両方でほぼ相加(交互作用 −0.005)。

**発火は依然 narrow**(dis_decorr_combined 62 井 vs base 52 井, +10 のみ・うち崩壊井 19 vs 15)。
易井 pooled は 5.21(winner)vs 5.23(Blend C)で **悪化なし** = exp169 の「PF主役 + UK崩壊救済」の
安全パターンのまま(Blend A の「UK 全面適用」アンチパターンではない)。

## 4-lens 敵対検証(workflow, 全 CONFIRMED)

blend_lib8 を使わず per_well8.csv から再実装した独立エージェント群が全数値・機序を検証:

1. **leak 監査 → CONFIRMED**: 各井の truth を摂動して Gram を組み直しても gate 信号・ブレンド重みは
   ~1e-13 しか動かず(metric は正しく動く)= 各井の重みは自井ラベルに非依存 = **leak-free**。
   唯一の注意: r/gate を 773 全体で選んだ標準的 model-selection optimism(truth leak ではない・plateau で軽微)。
2. **gate 正当性 → CONFIRMED**: gate 信号を shuffle/random/無関係 arm ペアに替えると全て bare anchor(~10.17)へ
   戻るか悪化(10.79-10.83)= **どの井を発火するかが本質**。matched #fire でも decorr が全 operating point で勝つ
   (利得の 79% が targeting, 21% が +10 井)。→ 「UK を広く撒くだけ」ではない。
   ★リード: UK 参照 gate(dis(uk,pers)=9.34 等)は更に低 CV だが exp175 軸2 の public 罰リスク(別途)。
3. **recompute 頑健性 → CONFIRMED**: 独立 OOF ループで Blend C 9.7727 / winner 9.5710 を 4 桁再現。
   3 fold 方式 × 5 seed で全て負(−0.18〜−0.21, bank fold は −0.16 と穏やか)、CI 全負、r/α は plateau(overfit spike でない)。
4. **転移リスク → CONFIRMED(safe pattern)**: Blend-A の「UK 全面」アンチパターンは REFUTED。winner の UK 露出量は
   Blend A の **8.3%**(43.2 vs 517.9 well-equiv)・発火 61 井・易井 harm 無し。**利得の 69% が崩壊井(base≥18)**
   (UK=13.7 vs PF=23-47 で救済方向が一意)= Blend C が LB 8.593 で転移実証済の narrow パターン。★注意 2 点:
   (1) 利得の 71% が **未 LB 検証の gate 置換**由来(anchor-decorr −0.045 は exp201=8.604 で LB 実証済)、
   (2) 利得の 27%(−0.055)が medium 8-18 帯(Blend A の CV 利得が転移失敗した帯)に乗る。

**総合判定(4-lens synthesis)= CONFIRMED-WITH-CAVEAT: winner を推奨提出**。全 4 critic CONFIRMED
(独立 failure mode を網羅: leak-free / 真の崩壊検出 / narrow-safe / 独立再現+plateau)。単一の最重要注意 =
**−0.20 の 71%(−0.139)が新規・未 LB の gate 置換に乗る**ので、実現 LB 改善は **概ね −0.14〜−0.20**
(頑健な崩壊コア + LB 実証済 decorr anchor)と見込む。narrow UK ゆえ **反転(悪化)はほぼ無い**。
→ **提出推奨・Blend C(LB 8.593)を fallback**。medium 帯の転移は実 LB A/B でのみ確定。

## ★public LB(2026-07-10 確定)= 8.271 = PF系最良

- **submission_exp211_blendC_decorr_nb.ipynb → public LB 8.271**。
- **clean A/B vs exp169 Blend C(honest 9.7727 / LB 8.593): CV −0.202 → LB −0.322 = LB>CV の favorable 転移**
  (exp201 の CV−0.177→LB−0.325 と同パターン、PF重テール favorable-draw 系譜 LB−CV=−1.30)。
- **★事前予測「実現 LB −0.14〜−0.20」を上回った**。最重要注意だった「利得の 71% が未 LB 検証の gate 置換由来・
  27% が medium帯(Blend A 転移失敗帯)」は **public で favorable に転移(caveat 解消)**。
- **PF系提出の LB 最良を更新**(exp169 Blend C 8.593 / exp201 8.604 / exp170 単一HGB 8.853 / exp160 8.929 を全て下回る)。
  本命 blend 線(exp209 balanced 7.773 / exp178 8.014)には未満だが、その **PF arm(現 exp169C=8.593)を exp211 に差し替える芽**あり(下記)。
- ⚠ public 52 井 favorable draw ゆえ private は honest CV 9.57 帯へ回帰見込み(判断軸は honest CV = private 期待, [[exp185-favorable-blend-uk-removal]])。
- [docs/cv_lb_scores.md](../../docs/cv_lb_scores.md) に記録。

## 次手

- **★exp178/exp209 balanced の PF arm を exp211 に差替**: 現 balanced は `0.374·exp169C(PF)+...`。exp169C(LB8.593)を
  exp211(LB8.271, −0.32強)に差し替えれば **team 最良 7.773 を更新できる公算**(PF arm が単体で −0.32 改善)。
  ただし exp211 は exp169C と残差が近い(同 selector+UK 系)ので blend 内の限界利得は縮む可能性 → 要実測。
- gate 信号のヘッドルーム(検証で発覚: UK 参照 gate dis(uk,pers)=9.34 は更に低 CV だが exp175 軸2 public 罰リスク別途)。

## ファイル

- `pf_stiff.py` … exp201 pf_numba_pn を per-seed 出力で呼ぶラッパ(stiff arm)
- `build_gram8.py` … exp169 build_gram6 継承 + stiff(6)/selector_decorr(7)追加 → `per_well8.csv`(773, 5611s)
- `blend_lib8.py` … 8-arm Gram ロード + affine/rescue/掃引/bootstrap
- `explore.py` / `explore2.py` … 網羅探索(anchor/gate/global affine)+ anchor×gate 分解・発火解析・掃引
- `verify.py` … blend_lib8 非依存の独立再現(Blend C 9.7727 / winner 9.5710)
- `make_figs.py` → `exp211_blend_methods.png`(2 レバー / decorr 単体 / 層別 / 井別)
- `build_submission.py` → `submission_exp211_blendC_decorr_nb.ipynb`(GATE_MODE='decorr'=winner / 'base'=最小変更版)
- `test_engine.py` … エンジン bit 一致検証 / `smoke_nb.py` … NB end-to-end smoke(14151行, NaN無)

## 提出（アタッチ）

コンペデータ本体のみ(`/kaggle/input/rogii-wellbore-geology-prediction/`)。外部データ不要(自己完結:
PF/stiff/beam/selector は numba+numpy インライン、UK は exp117 augment-UK verbatim)。CPU / Internet Off /
出力 `submission.csv`。隠し井あたり PF 3 arm(base+stiff+combined)+ beam + 崩壊井のみ UK ≈ exp201 同水準(~2.5h, 9h 内)。
