# exp212 — backbone(STRIDE writeup)は我々PFと何が違うから脱相関するか / 最小の別クラス性

## 問い（2026-07-09, ユーザ依頼）

writeup(STRIDE, LB5.7)の主エンジンは **track6 blend**(backbone × PF系の脱相関ブレンド, ρ=0.32, −1.07)。
backbone は `(h_len, ΔTVT)` セグメント上の**離散ビームサーチ(MAP)**、我々のPF([[exp160]])は
per-row 連続状態(pos,rate)の**逐次モンテカルロ(事後平均)**。両者は velocity-persistence prior は同種だが
推論クラス/尤度/パラメータ化が違う。

**backbone がなぜ我々PFと脱相関するのかを3軸に分解し、最小構成で「別クラス性(=低ρ かつ実利ブレンド)」を
出すには何を変えるべきかを、統制ファクトリアルで実測する。**

軸:
- **A. 推論クラス**: MAP/beam ↔ posterior-mean/MC
- **B. 尤度**: Cauchy 重テール ↔ Gaussian
- **C. パラメータ化**: `(h_len,ΔTVT)` 可変セグメント ↔ per-row 連続(pos,rate)
- (D. typewell reference term は [[exp208]] 済＝副次)

## 判定軸（★重要な落とし穴）

低ρは「真に別クラス」でも「単に壊れた/ノイズ変種」でも出る。後者は無価値。よって各変種で
**standalone pooled RMSE(773) が健全帯にあること**を確認し、**ρ だけでなく 2-arm blend の実利**
(pooled RMSE 最小化 + bootstrap CI)で判定する。集計健全性は flat persistence=15.9099 / base PF=10.7248 で検算。

## 設計・スクリプト（設計WF 4エージェント synthesis で確定）

統制ファクトリアル: base PF から**1軸ずつ**変えて ρ(base,variant)・blend gain を測る。全変種で
gs/clip/lo/hi/ir/SeedSequence(12345)/init spread/grid補間 を同一化し、変えた軸だけを差分にする。

| 変種 | 分離軸 | 変更点 | 実装 |
|---|---|---|---|
| **base** | — | Gaussian+mean+per-row(pos,rate) = exp160 PF | `mc_variants`(grid=exp160 numba_grid, base=10.7248 EXACT) |
| **base_altseed** | — RNG null floor | base の seed だけ 99999 | 〃 seed_root |
| **B_cauchy** | B 尤度 | emission を Cauchy 1/(1+d²)(d=0 で Gaussian一致, scale=gs) | `mc_variants` use_cauchy |
| **A_lite_argmax** | A(probe) | ensemble を lik加重mean→across-seed argmax | `mc_variants` ensemble |
| **C_segment_pf** | C パラメータ化 | SMC+mean+Gaussian のまま状態を区分線形セグメント(pos,dip,md_rem, LogNormal長, persistence) | `seg_pf`(numba) |
| **A_beam_perrow** | A 推論クラス | PF と同一生成モデル上の per-row(pos,rate) Viterbi/beam を **MAP出力** | `beam.beam_perrow` |
| **full_backbone** | A+B+C | TVT区分線形セグメント beam MAP + Cauchy(≈writeup backbone) | `beam.seg_beam` |
| **full_backbone_gauss** | A+C | 〃 Gaussian | 〃 |

判定 guard(WF): ①base=10.7248 検算 ②RNG null floor ρ(base,altseed)≈0.88 を各軸が有意に下回るか
③accuracy gate(standalone <~12; 壊れ変種の偽低ρ排除)④blend gain は bootstrap CI(well-resample)で判定
⑤easy/hard(E+F尾)別ρ=集中度。スクリプト `run_factorial.py`(1パス全変種→factorial.npz)/`analyze_factorial.py`。

## 中間: 予備(smoke)で見えた挙動 ★重要な発見

- **★純MAP(beam_perrow/seg_beam)は GR alias を追って発散**(standalone 15-19ft, K↑で悪化=真のMAPに近づくほど悪)。
  PF の事後平均は alias を平均するので頑健。**「MAP vs mean」(軸A)が最大の脱相関源だが、pure MAP は
  "正しく違う"のでなく"間違って違う"**(degraded)。writeup backbone が 9.99 で PF を上回るのは、我々が
  安価に再現できない強い prior(offline-fit LogNormal長 + drilled-trend centering)ゆえ。
- mean-readout 保持の軸(B_cauchy/C_segment_pf)は accurate だが 12井では ρ が floor 近く。
- 本判定は **773 フル + bootstrap** で(smoke は標本ノイズ)。

## 結果（773 honest, 確定）

**H1 検算 PASS**: base=**10.7248**(exp160 numba_grid EXACT 再現)/persist=**15.9099**(exp001一致)。
→ ハーネス健全、全 ρ/blend 信頼可。**RNG null floor ρ(base,base_altseed)=0.974**(exp203の0.966再現)。

| 変種 | 軸 | RMSE | ρpt | ρeasy | ρhard | blend gain | CI | block-HO(8) |
|---|---|---|---|---|---|---|---|---|
| base_altseed | RNG floor | 10.90 | **0.97** | 0.94 | 0.98 | −0.011 | ∋0 | — |
| B_cauchy | B 尤度 | 11.02 | 0.88 | 0.79 | 0.90 | −0.192 | 有意 | mean−0.16, 3/8害 |
| A_lite_argmax | A probe | 11.64 | 0.92 | 0.81 | 0.95 | 0 | — | — |
| **C_segment_pf** | **C** | **10.68** | **0.85** | 0.71 | 0.90 | **−0.431** | **[−0.70,−0.17]** | **mean−0.384, 6/8改善** |
| A_beam_perrow | A(MAP純) | 17.45 | **0.61** | 0.32 | 0.76 | **0** | — | — |
| full_backbone | A+B+C | 21.69 | **0.30** | 0.14 | 0.49 | −0.218 | 有意 | mean−0.221, 7/8改善 |
| full_backbone_gauss | A+C | 20.71 | 0.31 | 0.15 | 0.51 | −0.239 | 有意 | mean−0.232, 6/8改善 |

### 結論(要点)

1. **脱相関の強さ順=軸A(MAP)最大**: full 0.30 < A_beam 0.61 < C 0.85 < B 0.88 < floor 0.97。
   **3軸すべて floor(0.974)を割る**=どれも実際に脱相関する。**full_backbone ρ=0.30 は writeup の 0.32 を再現**。
2. **★但し pure MAP は"間違って違う"**: MAP は GR alias を追い standalone 17-22ft に劣化(mean は alias を平均)。
   A_beam_perrow は ρ=0.61 と脱相関するが劣化しすぎて blend gain=0。writeup backbone が 9.99 で PF 超えるのは
   強 prior(offline-fit LogNormal長+drilled-trend)ゆえで、我々は未再現。
3. **★使える最小の別クラス=軸C(セグメント化)+ mean readout 維持**: C_segment_pf のみ
   **脱相関(0.85)かつ accurate(10.68<base)かつ有意 blend gain(−0.431)かつ空間的に頑健(6/8 block改善)**。
   pure MAP でなく「事後平均は保ったまま軌道多様体を区分線形に変える」のが正解。
4. **注意(deployment)**: gain は fat-tail(top2%=88%)・block-HO 2/8害=exp201 と同プロファイル。
   honest CV では有意だが LB 転移は要提出([[exp124]]/[[exp133]] のthin-tail前例)。

`analyze_factorial.png`(ρ×gain, easy/hard集中度)/`verify.json`(thin-tail+block-HO)。

### 敵対検証(4エージェントWF, verdict=**weakened**)→ 結論の訂正

3独立監査で **bug/leak なし・数値ビット再現(base=10.72482, C=10.68195, ρ=0.85114, gain−0.4314)**、
seed root も base と同一(12345)＝ρ=0.851 は純 dynamics 脱相関で本物。**但し主張は弱まる**:

1. **−0.431 の実体はほぼ発散尾 rescue**: top~15井=SSE削減の86-88%、**fattest30井を落とすと +0.045(害に反転)**。
   standalone C は **~95%の井で base より悪く**、10.68<10.72 の見かけ優位は 7-15 の尾井が担ぐ。
2. **★機序は"新しい情報クラス"でなく trajectory STIFFENING**: セグメント内で dip r を凍結(sig_r=0.01)する
   ため base の per-step 拡散のような momentum-runaway が起きない=**[[exp201]]/[[exp203]] の
   process-noise/stiffness tail-rescue と同一クラス**の再パラメータ化。novel 軸ではない。
3. **robust core は ~−0.19〜−0.26**(尾5-7井を除いた残り)。−0.431 は楽観上界。
4. **exp201 と逆プロファイル(転移リスク)**: 転移した exp201 は base worst-10(72%)を救ったが、
   C の gain は base-worst10=10.6% のみで**散在する mid-hard 井**に乗る。ρ_hard=0.90=**Cは base の
   壊滅尾を触れない**。[[exp124]]/[[exp133]] の非転移署名。空間 2/8 fold で害(+0.85, [[exp197]]署名)。
5. **exp178 スタックに冗長の公算**: C は exp201 stiff-PF の最近縁。増分価値ほぼ0の見込み(但し
   exp201/204 の per-well 残差が factorial.npz に無く**直接測定できず=要 stack-incremental 実測**)。

**deployment 判定**: 🟡 leak-free で脱相関は本物ゆえ **2-arm clean A/B(base⊕C, w≈0.49)を1回 LB 提出する価値はある**
(exp201 前例)。但し期待値は robust core ~−0.19〜−0.26。**より高価値なのは exp178 への stack 増分 +
exp201 との rescue 井重複**の実測(それ無しに新軸扱いは不可)。

## 提出ノートブック(LB 転移確認用)

- [submission_exp212_C_segment_pf.ipynb](submission_exp212_C_segment_pf.ipynb) — **C_segment_pf 単体**(隠し井を segment PF で予測)
- [submission_exp212_blend_base_C.ipynb](submission_exp212_blend_base_C.ipynb) — **base ⊕ C_segment_pf**(`W_BASE=0.485` 凸ブレンド)

`build_subs.py` で生成(エンジンはインライン, `@njit` は `cache=True` 外し済)。CPU/numba prange、出力 `submission.csv`。
可視井(train重複 3 井)は物理モデル共通、隠し井のみエンジン差。ローカル(venv)で両ノート end-to-end 実行検証済。

**★LB 実測(blend版, 2026-07-10 提出)= 8.562**:
- **clean A/B vs exp160 base PF LB 8.929(同engine・同seeds)= −0.367 で LB 転移確認**(honest CV −0.431 → LB −0.367)。
- **exp201(base⊕stiff-PF decorr, LB8.604)を −0.042 上回り pure-PF系 blend LB 最良**(但し±1.6井ノイズ内=実質タイ)。
- ★敵対検証は「exp201と逆プロファイルで転移五分」と警告したが**実測は良転移=賭け奏功**。但し機序は exp201/203 の
  stiffening 再パラメータ化ゆえ exp201 と実質タイ。team最良 exp209 7.773(HGB/WARP系)未満で、本命 blend への
  上積みは冗長公算=要 stack 増分実測。**C 単体版は未提出**。

## 最終結論(ユーザ問いへの回答)

- **backbone が我々PFと脱相関する主因=軸A(MAP推論)**。full_backbone ρ=0.30≈writeup 0.32 を再現。
  但し **pure MAP は GR alias を追って劣化**(17-22ft)、blend 実利ゼロ。writeup backbone が accurate(9.99)
  なのは強 prior ゆえで未再現。
- **使える最小の別クラス=軸C(区分線形セグメント + mean readout 維持)**。唯一 accurate かつ脱相関かつ
  有意 gain。**但し敵対検証で "新情報でなく exp201/203 と同じ stiffening/tail-rescue の再パラメータ化"**
  と判明。→ **真に新しい脱相関軸は本ファクトリアルでは見つからず**。writeup の backbone 優位は
  「MAP+強prior の accuracy」で、その脱相関価値(degraded を除くと)は既知の stiffness レバーに帰着。
