# exp219 — C_segment_pf(exp212 軸C)を exp211 本線に組み込む最適ブレンド戦略

> ユーザ依頼: exp211(selector に decorr blend を注入 ⊕ 崩壊井 UK 救済, honest 9.5710 /
> ★public LB 8.271 = PF系最良, [[exp211-decorr-blend-into-blendc]])を本線とし、exp212 の
> **C_segment_pf**(区分線形セグメント SMC, base⊕C blend が LB 8.562 = pure-PF系 blend 最良,
> [[exp212-backbone-decorrelation-axis-decomposition]])を組み込む。**最適ブレンド戦略を模索**する。

## 中心の問い(★非冗長性)

exp211 winner は既に **stiff arm**(pn0.7 の process-noise 抑制 PF)を anchor(selector_decorr =
selector の base_s を 0.65·base+0.35·stiff に置換)と gate 両方で使っている。exp212 の敵対検証は
**「C_segment_pf の脱相関機序は exp201/203 の stiffening/tail-rescue の再パラメータ化ゆえ、stiff に
冗長の公算」**と警告し、直接測定は保留していた(per-well 残差が factorial.npz に無かった)。

→ **exp219 = その直接測定**。exp211 と同じ残差 Gram 枠組に cseg を arm 追加し、
**cseg が winner の stiff の上に限界利得を持つか**を honest CV で確定する。

## 手法 — 10-arm 残差 Gram(PF 再実行ゼロで全 affine ブレンドを探索)

exp211 の 8-arm 残差 Gram(任意 affine `Σ_a w_a r_a`(Σw=1)の per-well SSE=`wᵀG_well w`=leak-free)に
**2 arm 追加**:

| idx | arm | 定義 | pooled |
|---|---|---|---|
| 0-7 | base/combined/beam/selector/pers/uk/stiff/selector_decorr | exp211 と bit 一致 | 10.7248 / 10.5195 / 15.6972 / 10.1683 / 15.9099 / 10.6217 / 11.0844 / 10.0835 |
| **8** | **cseg** | exp212 C_segment_pf(区分線形セグメント SMC, mean scale5)| **10.6820**(exp212 LB提出アーム)|
| **9** | **selector_cseg** | selector の base_s を Cseg_s に全置換(r=1)= selector_decorr の Cseg 版 | (build 後記載)|

- **selector は base slot に affine** ゆえ、`tri_anchor(w_b,w_s,w_c)` = selector の base_s を
  `w_b·base + w_s·stiff + w_c·Cseg` に置換した anchor = `w_b·selector + w_s·selector_stiff + w_c·selector_cseg`
  (`selector_stiff=(arm7−0.65·arm3)/0.35`)を全て arm{3,7,9} の affine で張れる。
  → exp211 winner の anchor は `tri_anchor(0.65,0.35,0)`(cseg 比 w_c=0)。**w_c を開けて限界利得を測る**のが核心。

### エンジン忠実性(bit 一致の担保)
- arm0-7 は exp211 `build_gram8` の実装を **verbatim 再利用**(同一 seed `SeedSequence(12345)`)→
  `per_well8.csv` と **bit 一致(0 誤差)** で parity 担保(`merge_shards.py` で検証)。
- cseg は exp212 `seg_pf` の njit カーネルを **verbatim import**(`seg_engine.py`)し同一 seed/500 粒子/scale5 →
  standalone pooled が exp212 の **10.68195 を EXACT 再現**(smoke で max|ref−mine|=0.0 確認済)。

## 探索戦略(explore.py)

| 戦略 | 内容 |
|---|---|
| S1 最終 anchor mix | anchor=(1−λ)·selector_decorr + λ·{cseg, selector_cseg}, winner gate+UK |
| S2 tri-decorr anchor | selector base_s → w_b·base+w_s·stiff+w_c·Cseg(w_c=cseg 注入比)|
| S3 gate 変種(cseg)| dis(cseg,combined)/dis(tri,combined) 等が崩壊検出を改善するか(AUC(base≥18))|
| S4 global affine | cseg/selector_cseg を含む subset の affine 上界 + 重み(冗長性)|
| S5 非冗長 extra-arm | winner に (cseg−base)/(selector_cseg−selector) 方向を微小注入 |
| RED 冗長性核 | 2-way(base+stiff)vs 3-way(+cseg)anchor の限界利得 = cseg 固有価値 |

判定軸 = honest CV(773 フル tw-group fold)。thin-tail は bootstrap(well/group)+ block-HO で評価
([[feedback-thin-tail-is-variance-not-zero-expectation]])。

## 結論(★honest CV −0.219 raw / −0.20 nested → ★public LB 8.098 = PF系最良 / 4-lens 敵対 = SHIP-WITH-CAVEAT)

**★public LB 確定(2026-07-11, CPU numba 版)= 8.098**(exp211 winner 8.271 → **−0.173**)= **PF系提出の LB 最良を更新**。
実行 ~3-4h。**事前予測「~8.05-8.15」的中**: SHIP-WITH-CAVEAT の tail-weighted 賭け(exp201/212 と同 PF-family favorable-draw 系譜)が
奏功。honest CV Δ−0.219(nested −0.20)→ LB Δ−0.173 で favorable 転移(LB−CV=−1.25)。詳細 [docs/cv_lb_scores.md](../../docs/cv_lb_scores.md)。
team 最良 exp213 7.348 / 単一 exp218 CB 8.011 未満だが、**改善 PF arm ゆえ exp213/exp209 balanced の PF 成分(現 exp211=8.271)を
exp219(−0.17強)に差替で team 最良更新の芽**。


**★winner = S1「anchor に cseg を混ぜる」最小変更**:

| 構成 | anchor | gate 崩壊信号 | rescue | honest CV(tw-OOF) | Δ vs exp211 winner |
|---|---|---|---|---|---|
| **exp211 winner**(基準) | `selector_decorr` | `dis(decorr,combined)` | UK | 9.5710 | — |
| **★exp219 winner(S1)** | **`0.65·selector_decorr + 0.35·cseg`** | `dis(decorr,combined)`(**不変**) | UK(**不変**) | **9.3519** | **−0.219** |

- **gate も UK 救済も exp211 winner と完全に同一**(narrow UK: 61 井発火 / Σg=43.2 / g-array bit 一致)。**変えたのは anchor だけ**
  = exp201/exp212 系と同じ「PF-family アンカー改善」で、exp211 の LB 安全パターン(public LB 8.271)を保つ。
- **honest deploy 値 = ~−0.195〜−0.199**(nested-CV, λ を eval fold を見ずに選ぶ)。raw −0.219 の最後 ~0.024ft は
  λ-selection optimism(L1 が nested で pricing)。**λ=0.35 は plateau [0.26,0.47] の中心・16 fold-seed の argmin**。
- 全難易度層で改善(strata: <8 −0.37 / 12-18 −0.33 / >30 −0.36, 18-30 のみ +0.05 無視可)。

### なぜ効くか / 冗長性の核(★exp212 の「stiff に冗長」予測を反証)
- **cseg は stiff に冗長でない = additive**。同一 anchor で cseg を stiff に替えると **−0.027 のみ**(cseg は −0.219 = **8 倍**)。
  stiff-family(selector+selector_decorr)だけ再重み付けは winner で飽和(9.5722, Δ−0.0004)、raw stiff を足しても
  −0.053 が上限。**−0.22 は cseg を入れて初めて出る**(RED / V3 matched-control で確定)。
- 機序: cseg(区分線形セグメント PF)は stiff との per-well 残差相関 ρ=0.72 < base-stiff の 0.88 = 別方向を運ぶ。
  cseg の marginal-beyond-stiff(−0.26〜−0.30)≫ stiff の marginal-beyond-cseg(−0.11)= 純冗長でなく相補。
  = exp212 の「cseg は accurate かつ脱相関」を exp211 winner の上で再確認。

### 探索した他戦略(いずれも S1 に劣る)
- **S2 tri-decorr anchor**(base_s→base+stiff+**Cseg** を selector に注入): 最良 9.417。selector 経由より **raw cseg 直混ぜ(S1)が優**。
- **S3 gate 変種**(dis(cseg,combined)等): winner gate(dis(decorr,combined), AUC 0.754)を超えず(cseg gate は AUC 0.71-0.72)。
- **S4 global affine ALL10**: tw-OOF **8.27** だが uk 重み +0.57 = exp175 軸2 の public 罰リスク(Blend A アンチパターン)→ **採らない**。
- **S5 extra-arm**(winner に cseg 方向注入): −0.12(S1 に劣る)。
- 冗長性の逆側: 「何でも脱相関を混ぜれば下がる」も一部真(uk 直混ぜ −0.74・乱数凸 blend 9.02)。cseg は **SAFE(PF-family)
  な脱相関源として最良**、というのが正確な位置づけ(L2 の指摘を反映)。

## 4-lens 敵対検証(workflow 5 agent, SHIP-WITH-CAVEAT)

独立に per_well10.csv から Gram を組み直した 4 critic が全数値を bit 再現(pers 15.9099 / cseg 10.6820 / winner 9.5710 / S1 9.3519):

1. **L1 leak/optimism → CONFIRMED**: gate は 2 つの Σw=1 予測の contrast ゆえ truth 相殺(weight sum 0.0, dis-identity 8e-14)。
   anchor Σw=1。**nested-CV で λ 自由度を pricing → −0.195〜−0.199(利得の 89% が nested 選択後も残存)**。gate は exp211 から byte 一致で再調整なし。
2. **L2 additivity → CONFIRMED**: matched-control で cseg −0.219 vs stiff −0.027(8×)。stiff 軸飽和。cseg は相補(非対称 marginal)。
   dent: 「cseg 固有」は言い過ぎ(脱相関注入は一般レバー)だが **stiff-冗長仮説は明確に反証**。
3. **L3 recompute/robust → WEAKENED**: 10 seed+tw+bank 全て Δ∈[−0.20,−0.23]、bootstrap P=1.00、**p95<0(well/group 両方)**。
   但し **tail-weighted**: SSE 削減は ~20-30 発散井に集中(片側 drop-30 で +0.004 に反転)= exp201/203/212 と同じ fat-tail 署名。
   ただし **exp212 より ~10× 穏やか**(+0.004 vs +0.045)・per-well 中央値 −0.23(486/745 井改善)= 5 井 artifact ではない。
4. **L4 transfer → CONFIRMED**: S1 vs exp211 の gate g-array bit 一致 = **UK 露出凍結**。利得の **92.8% が非救済 712 井**(PF-family=
   exp201 CV−0.177→LB−0.325 / exp212 −0.367 の favorable 転移クラス)。危険な ALL10 affine(uk 0.62)とは別物。

**総合(synthesis)= SHIP-WITH-CAVEAT**: real / leak-free / partition-robust / UK 構造安全だが **tail-weighted な tail-rescue**。
単一最大リスク = 利得が ~20-30 発散井に乗る favorable-draw の賭け(但し UK 凍結ゆえ最悪でも neutral 寄り、public 罰への反転は
構造上不可能)。**期待 LB = −0.10〜−0.30 vs exp211 base 8.271 → 点推定 ~8.05-8.15**。**λ=0.35 で提出推奨**(要 LB 実測で転移確定)。

## 提出 NB(LB 転移確認用)

- [submission_exp219_cseg_anchor_nb.ipynb](submission_exp219_cseg_anchor_nb.ipynb) — anchor=`0.65·selector_decorr+0.35·cseg`(LAM_CSEG=0.35)。
  gate/UK/stiff/selector は exp211 winner と同一。**end-to-end smoke PASS**(14151 行, NaN/inf=0)。
  **NB の run_seg_pf は Gram arm8 と bit 一致(max diff 0.0)** = deploy が honest CV に忠実。
- コスト: 隠し井あたり PF **4 arm**(base+stiff+combined+cseg 各128seed)+ beam + 崩壊井のみ UK ≈ exp211 の 1.33x(推定 ~3h, 9h 内)。
- 自己完結(コンペデータ本体のみ)。CPU / Internet Off / 出力 `submission.csv`。gate 定数 μ=1.904763 σ=3.259808 α=1 τ=1(exp211 と同一)。

## GPU 化(`gpu/`, 2026-07-11 ユーザ依頼)

exp213 統合や更なる PF 級アーム追加で 9h が怪しくなるため、**PF系統(base/stiff/combined/cseg)を numba.cuda batched に GPU 化**
(exp181 の 128-seed cuda_f32 batched がベース + **cseg は新規 CUDA segment kernel**)。**blend 機構は numba 版と完全同一・λ だけ微調整**。
numba 4 PF ≈ 6h → GPU ≈ 20 分。詳細 [gpu/README.md](gpu/README.md)。

- `gpu/submission_exp219_gpu_cv_nb.ipynb` … **λ を GPU 実現 773 CV でサーチ**(anchor-only + full rescue-OOF, leak-free UK)。
- `gpu/submission_exp219_gpu_cseg_anchor_nb.ipynb` … **GPU 提出**(λ=0.40=GPU CV argmin, GPU 例外時 numba 全面フォールバック)。
  **★実測(2026-07-11): public LB 8.143 / 推論 20分**(CPU 8.098, 3-4h から +0.045=RNG 帯内, **~10倍高速化を実機確認**=exp213 統合の計算余地確保)。
- ★RNG(xoroshiro)ゆえ CV は numba から ~+0.09 レベルシフト([[exp186-cap-precision-not-the-shift-rng-is]]、GPU 化自体はスコア非影響)。
  判断軸は **λ の argmin/plateau が numba(0.35)と一致するか**(level でなく)。
- 検証(ローカル): CUDASIM で 4 kernel compile+run PASS / **提出 NB の numba-fallback = exp219 numba NB と bit 一致(max|Δ|=0.0)** /
  **CV harness の rescue-OOF が numba Gram で 9.5710(λ=0)/9.3519(λ=0.35)/argmin 0.35 を厳密再現**。実正しさは Kaggle T4(base≈10.81 健全性で確認)。

## 次手
- **★exp213/exp209 balanced の PF arm(現 exp169C/exp211 系)を exp219 に差替**: exp219 は exp211 winner を −0.22 更新した PF-family アンカー
  ゆえ、team 最良 blend(exp213 LB 7.348)の PF 成分を差し替えれば更新の芽(要 stack 増分実測=残差近接ゆえ限界利得は縮む可能性)。
- λ の per-well 適応や cseg の scale-routing は探索済で S1(raw 直混ぜ)を超えず。冗長性は決着。

## ファイル

- `seg_engine.py` … exp212 seg_pf カーネルを per-seed 出力で呼ぶラッパ(scale-routing 用)
- `build_gram9.py` … exp211 build_gram8 継承 + cseg(8)/selector_cseg(9)追加 → `per_well10.csv`(773, 3 shard)
- `merge_shards.py` … shard 結合 + parity 検証(arms0-7 bit 一致 / cseg=10.68195 / persistence=15.9099)
- `blend_lib.py` … 10-arm Gram ロード + affine/tri-anchor/rescue/掃引/bootstrap
- `explore.py` … S1-S5 + RED 網羅探索 → `explore_results.json`
- `verify.py` … blend_lib 非依存の独立再現 + 敵対検証
- `make_figs.py` → `exp219_*.png`
- `build_submission.py` → 提出 NB(winner 確定後)
