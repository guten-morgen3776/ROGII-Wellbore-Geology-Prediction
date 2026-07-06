# exp178 — LB最適 3アームブレンド(exp169C ⊕ exp170 ⊕ exp176_r31)+ 後処理

> ユーザ依頼(2026-07-03): LB最良(現状 exp152 **8.160**)を更新しに行く。CV最小でなく **LBのスコアを
> 考慮**して、3手法 **exp169 Blend C**(LB主力 8.593)/ **exp170 aug_top50 単一HGB**(CV<LB 傾向 8.853)/
> **exp176_r31**(LB≒CV 9.158)を LB 最適にブレンドする。後処理も含め最適法を模索。実装は本フォルダ。

## 3アームの性質([[exp175]] の2軸で理解する)

| arm | family | honest CV | public LB | LB−CV | exp175 軸 | private 期待 |
|---|---|---|---|---|---|---|
| exp169C(selector-PF ⊕ 崩壊井UK救済) | PF | 9.773 | **8.593** | −1.18 | 軸1 favorable **sampling** | private で ~CV(9.77)へ回帰(縮む) |
| exp170(aug_top50 単一HGB) | GBDT | **8.428** | 8.853 | +0.43 | 軸2 UK spatial **shift** | CV楽観、private でも継続(縮まない) |
| exp176_r31(U2Net refined31 + exp160 likpf) | CNN | 9.259 | 9.158 | −0.15 | ほぼ中立 | private ≒ CV ≒ LB |

- モデルクラスが直交(PF / GBDT / CNN)。凸ブレンドは誤差 ≤ max(arm) で **破滅井を新生しない**([[exp152]] 構造保証)。
- **CV最小を追うと exp169A の轍**(CV最良→LB最悪)。→ CV(=private期待の代理)と **推定public LB** の
  両方を算出し **Pareto frontier** 上で操作点を選ぶ。推定public LB は [[exp175]] の逆推定(per-well残差 + 3 LBアンカー)を移植。

## パーツ(全て exp034 canonical 点集合 3,783,989点 / 773井 に整列, target=true−last, persist=15.9099)

| arm | 取得 | 整列 |
|---|---|---|
| exp169C | per-point 未保存 → `build_arms_pointwise.py` で **selector/uk を ~1h PF 再走**(exp169 engine bit一致)+ `per_well6.csv` の gate `g_r` で `(1−g_r)·selector + g_r·uk` を再構成 | exp034 順(_SLICE) |
| exp170 | `EXP/exp170/oof_aug_top50.npz['d_sub1']`(delta, apply_pp後) RMSE 8.4275 | exp034 順(1:1) |
| exp176_r31 | `EXP/exp176/retrain/r31_pf160/oof.csv`(pred_tvt−last_tvt) RMSE 9.2589 | exp034 順(1:1) |

## 手順

0. `build_arms_pointwise.py`(exp169 build_gram6 engine 再利用, per-point **delta** を dump)→ 773井 ~1h(exp008 venv)。
   parity: base 10.7248 / combined 10.5195 / selector 10.1683 / uk 10.6217(exp169 期待値)。gate `g_r` = `per_well6.csv` の
   `dis_base_combined`(=√((g00+g11−2g01)/n))を μ1.4844/σ3.3104 で標準化 → `clip(1.0·(z−1),0,1)`。Blend C 再構成 pooled ≈ 9.77。
1. `blend178.py` — 3アーム + persistence を整列 → 残差 Gram(3×3)→ 凸/affine ブレンド探索(CV=wᵀGw)。
2. `lb_estimate.py` — [[exp175]] 移植: per-well SSE → `pooled_w(sse,n,w)`(s2 w_klt / s3 inc_prob / 3アンカー fit_klt)→
   推定public LB + `s1_boot` ブートストラップ不確実性。private proxy = 773 CV。
3. blend 探索: CV最適 / 推定LB最適 / Pareto frontier。
4. `postproc.projection`(exp094, deg4/raw_w0.45)を **最終ブレンドに1回だけ**適用(double-apply 禁止)。
5. 敵対検証(leak-free / alignment / parity / LB推定の頑健性)。
6. 提出NB(推奨操作点)+ docs 追記。

## 結果(2026-07-03, 773 honest CV + 較正済み推定LB)

### parity(全て厳密一致)
- standalone: **pf(Blend C deploy)9.7776 / hgb 8.4275 / cnn 9.2589 / pers 15.9099**。
- exp169C per-point arm は exp169 `per_well6.csv` Gram を再現(max rel 1.1e-4=float32)、gate g_r=deploy と完全一致(52井発火/26井飽和/250,747点)。
- 3アームは exp034 grid に 3,783,989点 1:1 整列(hgb/cnn は保存OOF、pf は再構成)。

### 較正済み LB 推定(anchored-correlation モデル)
- **各アームの観測LBを marginal、full-773 残差相関 ρ を cross項**: `LB_blend² = Σ w_a w_b ρ_ab LB_a LB_b`(w=e_a で LB_a を厳密再現)。
- ⚠ exp175 の逆推定(min-KL/mcmc/boot)は PF系アンカー fit で **batch arm に楽観バイアス**(hgb を 8.15 と予測=実8.853を−0.7外す)→ 絶対推定に使えず。anchored-corr は観測アンカー較正で頑健。
- **検証**: exp152(stack LB8.399 ⊕ cnn LB9.158, ρ0.767, 0.75/0.25)を **8.188 vs 観測 8.160(+0.028)** で再現=モデル信頼可。
- 残差相関 ρ ≈ 0.75(pf-hgb-cnn 中程度相関)→ 多様性利得は実在するが有界。

### 操作点(+projection deg4/raw_w0.30、`fig_exp178_blend.png`)
| 操作点 | w(pf/hgb/cnn) [pers] | 773 CV | 推定public LB | 推定private LB(2軸) |
|---|---|---|---|---|
| public_max | 0.575/0.345/0.230 [−0.15] | 8.26 | **7.76** | 8.40 ⚠private risk |
| **balanced**(推奨) | 0.374/0.418/0.308 [−0.10] | 8.08 | **7.82** | 8.23 |
| private_safe | 0.198/0.528/0.374 [−0.10] | **7.99** | 7.97 | **8.18** |
| min_CV | 0.132/0.682/0.286 [−0.10] | **7.95** | 8.08 | 8.22 |
| *(参考)exp152* | — | ~8.07 | **8.160** | ~8.1-8.3 |

- **全 Pareto 点が推定 public LB で 8.160 を下回る**(7.945〜8.129, raw)。**純凸(pers=0)でも min-pub 8.115** → de-shrink 依存でない。
- **ρ+0.10 ストレス(多様性利得が縮む最悪ケース)でも balanced raw 8.19 / +proj ~8.02** = ほぼタイ以上で頑健。
- projection は無料 −0.16〜0.18(exp094/152 で ~1:1 転移実績)。best raw_w≈0.30。
- **2軸(exp175)**: pf は public favorable(private で CV≈9.78 回帰)、hgb は UK 楽観継続(private≈8.85)、cnn 中立。
  → **public最大化(pf寄せ)は favorable-draw の蜃気楼で private 損**。private安全は hgb/cnn 寄せ。
- ⚠ **正直な留保**: public 52井は ±1.6 ノイズ。balanced の raw 改善(~0.17 vs 8.160)はノイズ内、projection込み(~0.34)+ρ頑健+exp152検証 で「public 改善は実在の公算大」。CV(私的代理)は blend+proj 7.95-7.99 = exp152 clean 8.07 と同等〜僅か上。

### 提出NB(3変種、各30セル、full merged smoke PASS 222s)
3アームを1回計算 → 最終セルで delta ブレンド + projection。3変種 `submission_exp178_{public_max,balanced,private_safe}_nb.ipynb`。
アタッチ: コンペデータ + `exp170_train_aug50.parquet` + `sca-u2net-r31-pf160` 重み。Accelerator=GPU 推奨。

### ★★public LB 実測(2026-07-03 提出)= 狙い通り exp152(8.160)更新・2軸テーゼ実証

| NB | CV(blend+proj) | **public LB** | LB−CV | 読み |
|---|---|---|---|---|
| **balanced ★team public 最良** | 8.078 | **8.014** | −0.064 | ★**exp152 8.160 を −0.146 更新**。素直な転移(−0.064)。3操作点で public 最良 |
| public_max | 8.252 | **8.050** | **−0.202** | exp152 −0.110 更新。**最も favorable な gap**=pf(favorable draw)寄せが public で最も効いた |
| private_safe | **7.987**(CV最良) | 8.342 | **+0.355** | ⚠ public 最悪(CV最良なのに)。**unfavorable gap=hgb(UK楽観)寄せが public で顕在** |

- ★**balanced(8.014)が team public LB 最良を更新**(exp152 8.160 → −0.146)。**狙い(LB更新)を実 LB で達成**。
- ★**2軸(exp175)を実 LB で実証**: LB−CV は public_max −0.202(pf=favorable)→ balanced −0.064 → private_safe **+0.355**(hgb=UK unfavorable)と、pf寄せほど favorable / hgb寄せほど unfavorable。private_safe が CV 最良(7.987)なのに public 最悪(8.342)=**UK spatial 楽観が public で顕在**。
- **モデル較正**: 推定 public(balanced 7.81 / public_max 7.73 / private_safe 7.95)に対し実測は +0.20〜+0.39 楽観。=[[exp178]] 検証が予告した「public ρ<full-773 で多様性利得が縮む」通り(**方向・「8.160 更新」・private_safe=public最悪 は的中、magnitude が ~0.2-0.4 楽観**)。anchored-correlation は順位・符号は当てるが絶対値は楽観に出る。
- **private 示唆(未確定)**: public で最も沈んだ private_safe が、2軸では private で最も強い設計。最終 private まで不明だが、public 好成績の public_max/balanced は favorable-draw 依存ゆえ private 回帰リスク大([[exp175]] 軸1)。**最終2枠の一方に private_safe(or exp152)を残す価値**。

## ★敵対検証(4エージェント workflow, `wf exp178-verify`)= FIX_FIRST → 修正済み

- **leak = SOUND**: 真値は honest-CV 採点/解析(残差Gram/ρ)のみ、deploy 予測経路は3アーム予測を固定重み+幾何 projection でブレンドし PS前既知 anchor のみ。test に eval-zone TVT 列は無く物理的にリーク不能。gate g_r も arm 不一致(真値相殺)。
- **NB correctness = BLOCKER 発見→修正済み**: 🔴 CAP_PF が `submission`(=exp170 Part1 の残留)を読み `pf_df`=hgb 複製になっていた(exp169C DEPLOY の出力変数は `sub`)。smoke は shape 有効ゆえ見逃したが、pf_df mean==hgb_df mean で発覚。**修正**: `pf_df = sub[...]` + `pf_df≠hgb_df` guard assert。再smoke で pf/hgb/cnn の mean が全て相異=修正確認。他(3 arm byte一致・id整合・projection幾何 exp094一致・lik_pf override 解決・delta空間重み)は SOUND。
- **LB-model = MINOR_ISSUES(重要)**: ★「**推定 public LB < 8.160**」は反証不能(exp152 検証 +0.028 は genuine、ρ安定性攻撃は**逆に backfire**=public 再重み ρ 0.72-0.76 < full-773 0.75-0.79 → モデルは**保守的**、public 再重みで balanced pubLB は 7.88-7.91 へ下降)。**しかし headline「exp152 を超える」は public 限定**。

## ★戦略の結論(最重要・要判断)

**exp178 は public LB では exp152(8.160)を堅く超える見込み(balanced +proj ~7.81 / public_max ~7.73、ρ頑健)。だが private では exp152 に全操作点で負ける公算。**

- **private(=最終順位を決める指標)**: 2軸推定で exp178 は全操作点 **≥8.34**(+proj 8.18-8.38)、対して exp152 は2軸中立ゆえ private≈CV **~8.07**。→ **exp178 は private で exp152 に +0.27〜0.32 劣る**。
- 機序: exp178 の public 優位は **exp169C(PF)の favorable-draw anchor 8.593 が全て**(pf を CV 9.778 に置くと pubLB 8.395>8.160)。これは [[exp169]]A「CV最小→LB最悪」/[[exp124]]/[[exp132]]/[[exp133]] の **thin-tail 非転移トラップ**そのもの([[exp175]] 軸1=favorable sampling は private で縮む)。
- honest CV の近似タイ(private_safe +proj 7.99 vs exp152 8.02)も **見かけ**: exp178 の CV は hgb arm(UK軸 LB−CV=+0.43, private でも継続)を 773 水準で過小評価。like-for-like private では exp178 が負ける。
- **→ 使い分け**: **public LB を今すぐ更新したい** → exp178(public_max/balanced)を提出(狙い通り 8.160 を割る)。**最終 private を最大化したい** → **exp152(8.160)を最終選択に残す**のが安全。exp178 を「public 更新+多様性の実験」として出しつつ、最終2枠の一方は exp152 を保持する運用を推奨。

## ファイル

- `build_arms_pointwise.py` … exp169C の per-point selector/uk(+base/combined)delta を dump(engine bit一致, ~57分/773井)→ `arm_cache/`。
- `blend178.py` … 3アーム整列 + 残差Gram + Blend C 再構成(gate g_r)+ eval_point(projection込み)。
- `lb_estimate.py` … exp175 逆推定移植(recon weights + bootstrap)。★batch arm に楽観バイアスの注意。
- `calib178.py` … ★anchored-correlation モデル(観測LB marginal + ρ)+ 2軸 public/private + Pareto。exp152 検証。
- `search_blend.py` … 凸/affine grid 探索(exp175 recon版)。`finalize178.py` … 操作点 projection + 頑健性(ρ膨張/private anchor/recon比較)。
- `make_figs.py` → `fig_exp178_blend.png`(Pareto / 2軸 / 操作点 bars)。
- `build_submission_nb.py` → `submission_exp178_{public_max,balanced,private_safe}_nb.ipynb`。`_smoke_nb.py` … end-to-end smoke。
</content>
</invoke>
