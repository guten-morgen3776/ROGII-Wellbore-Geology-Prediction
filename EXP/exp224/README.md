# exp224 — GPU port of the exp223 HMM forward–backward smoother

## ✅ STATUS / 実測(2026-07-11) — 実装済み & 数値検証済み

**考察の結論: GPU化は可能**(HMMは密な帯ステンシル+logsumexp、RNG/resample無し=PFより素直)。実装して検証済み:

| 項目 | 結果 |
|---|---|
| v0 (B=1, 全alpha保持, PyTorch) | 実装 [hmm2_gpu.py](hmm2_gpu.py) `run_hmm2_gpu`。**CPU(numba)と CV等価**: 6井(T=407〜4840, P=1481/1502含む)で **maxΔ≤3.9e-3 ft**、RMSE は CPU と4桁一致(例 cdc31d65 cpu4.0199/gpu4.0198)。 |
| v1 (batched, ragged T=恒等パッド / ragged P=Pwマスク) | 実装 `run_batch`/`_fb_torch_batch`。**混在バッチ(T407-1731, P1481+1502)で CPUと maxΔ3.7e-3=等価**。var/std も出力(検証者B2指摘反映)。 |
| 速度(M5 MPS, B=1) | 中央値井 T=4840 で **14.3s vs numba(全スレ)31.8s = 2.2x**。 |
| 数値 | メッセージ f32・テーブル f64(検証者F1)。敵対検証WF(8エージェント)で forward/backward の index/符号を「NO BUG FOUND」独立確認。 |

### ⚠ ここが肝(PFの37xとは違う): **launch-bound であって compute-bound でない**
HMMの FB は **時刻T(〜5000)が逐次**で、各ステップは小さな計算(P×R≈6万セル)。GPUでは1ステップは速いが
**1ステップ=torch演算〜7回のディスパッチ**が律速。PFが37x出たのは seeds×粒子×井を**1個の融合CUDAカーネル**で
処理し launch を最小化したから。HMMで同じ規模の高速化を得る主レバーは2つ:
1. **バッチ**(井を束ねて1ディスパッチの仕事量を増やす)= 実装済みだが **alpha履歴(1-2.5GB/井)がメモリ律速** →
   large B には **√T チェックポイント**(v2, +1.5x計算でメモリ20-40x減)が必要。ローカルMPSは他アプリで18GB占有され
   実効2GBしか無く、B=8のバッチ実測は今回不可(短井でしか載らず本数不足)。
2. **ステップ融合**(1ステップ=1カーネル化)= これは **numba.cuda(PFと同じ流儀)が最も直接的**。PyTorchでは
   CUDA Graphs / torch.compile が **CUDA(T4)でのみ** launch を削れる(MPSでは効きにくい)。

### ✅ ベクトル決定 = **numba.cuda(PF流儀)**(2026-07-11 ユーザ回答)→ v2 実装済み
exp180/181 と同じ「1ステップ=1融合カーネル」で launch を最小化する方針。**実装 [hmm2_cuda.py](hmm2_cuda.py)**:
- **forward/backward 各1融合カーネル**: 出力セル(p2,r2)ごとに 15項(5 pos-tap × 3 rate)を直接 gather して
  logsumexp(中間 tmp 不要)。+ logjoint/readout カーネル。ragged T=恒等パッド, ragged P=Pwマスク, var/std 出力。
- **カーネル論理を CUDASIM×numpy参照で検証済み**([verify_cuda.py](verify_cuda.py)): 合成 ragged ケースで
  **cuda vs CPU等価torch の mean maxΔ=2.3e-5**(std 2.9e-3=f32分散丸め)。index/符号 OK。
- **773 CV+速度ドライバ [run773_cuda.py](run773_cuda.py)**: T ソート+メモリ予算で動的 B バケット化。
  `--engine torch`(MPSローカル駆動検証)/`--engine cuda`(T4デプロイ)を同一スクリプトで切替。
- **PyTorch v0/v1 は正しさ実証済みの参照**として保持(cuda の cross-check 用)。

### ✅ Kaggle T4 実測完了(2026-07-12)
**pooled HMM(cuda) = 11.0503**(CPU 11.0444 と **Δ+0.0059**, gate±0.02内=**CV等価✅**)/ **persist=15.9099**(集計健全✅)/
**2.487 s/well・32分/773**(128バケット, sizes 3-13, BUDGET_GB=8)。
速度倍率(HMM単体CPU≈45 core-s/well基準): 1スレッド換算 **18x** / **Kaggle 4コアCPU比 ≈4.5x**(~145分→32分)/ M5 8procCPU比 ~2.3x。
**予想通りPFの37xには届かず**(密FB格子=compute律速, バッチ3-13で既にT4飽和)だが**デプロイ十分**: test 200井推論≈8分。
HMM を本線ブレンド(exp222)に投入可能な高速CV基盤が完成。

### GPU HMM standalone 提出NB(LB確認用)
★**[submission_exp224_hmm_gpu_nb.ipynb](submission_exp224_hmm_gpu_nb.ipynb)**([build_hmm_submission_nb.py](build_hmm_submission_nb.py)生成, 自己完結)。
GPU版HMM**単体**(ブレンドなし)の LB を測る。exp223 CPU版 standalone NB の GPU版(CV等価 11.05)。Part=HMM(numba.cuda)を test全井推論
→ **id照合で submission.csv**(順序貼付なし, 欠損はpersistenceフォールバック)。アタッチ=COMP_DIRのみ, GPU必須, ~8-15分。
ローカル検証: 4セル/GPU accel/名前解決/driver mock exec で submission14151行 NaN0 id一致。
★**実測 public LB = 8.604(2026-07-12)**。honest CV 11.05 に対し **LB−CV=−2.44 = PF-family最大の favorable draw**(HMM=最も純粋な坑井内トラッカー
=近傍密度非依存で spatial CV楽観を受けず public favorable を最大享受, exp175軸1。exp201 PF blend LB8.604・exp160 LB8.929と同圏)。★**private忠実指標はCV11.05**(LB8.604に釣られない)。

### KaggleベンチマークNB
★**[bench_exp224_cuda_nb.ipynb](bench_exp224_cuda_nb.ipynb)**([build_bench_nb.py](build_bench_nb.py)生成, 自己完結)。
コンペデータのみアタッチ + **Accelerator=GPU(T4)** で Run。冒頭「🗂️ 設定」セルで `N_WELLS=20` にして smoke → `0`(全773)で本番。
- **合否ゲート: pooled CV が CPU 11.0444 と |Δ|≤0.02 かつ persist=15.9099**、速度は s/well を出力。HMM OOF 予測を
  `/kaggle/working/cv773_cuda.npz` に保存(後段ブレンド突合用)。
- (CLI派は `run773_cuda.py --engine cuda --budget_gb 8` でも同じ。依存: exp160/pf_common.py + exp224/hmm2_gpu.py + hmm2_cuda.py)
- PF(exp180)は T4 で 37.6x だったが HMM は launch-bound ゆえ融合カーネルでもそれ未満の見込み(kernel-per-step の launch は
  T×2×バケット数 ≈ 数十万で実コスト数秒=無視可、compute律速に寄せた)。

---

# HMM 改善案カタログ(2026-07-14, 診断付き)

HMM の現在価値 = **blend の脱相関アーム**(exp226 制約付き α0.16 → balanced LB6.897 team最良)。
したがって改善の判断軸は standalone CV 単独でなく **3点セット**:
(a) standalone honest 773 CV、(b) exp226 制約付き枠(α 1DOFのみ再fit)での blend proj + bootstrap、
(c) **ρ(HMM′, pf/warp) の維持**。⚠ [[exp216]]/[[exp229-idea1]] の教訓(WARP): standalone を改善しても
corr_PF↑ なら本線 net負。sharpening 系はPFに近づく方向なので特に (c) 監視必須。
評価基盤は本exp の GPU エンジン(**773 CV=32分/config**)= sweep が初めて現実的になった。

## 診断([diagnose_hmm_errors.py](diagnose_hmm_errors.py) → [exp224_hmm_diagnosis.png](exp224_hmm_diagnosis.png), diag_wells.csv)

| 仮説 | 結果 |
|---|---|
| H1 帯域切り詰め(band_pad=150/tw±40クランプ) | **完全否定**: 真TVTがグリッド外の井=0、最小マージン~45ft。band_pad は非レバー |
| H2 GR欠損(eval 31.7%を線形補間でemission使用) | **無相関** ρ=0.03(高欠損井の方がむしろ僅かに良い)。emission masking は非レバー([[exp200]]と整合) |
| H3 どこで負けてどこで勝つか | **easy(PF<5, 335井): HMM5.35 vs PF3.36 / mid(5-15, 342井): 11.43 vs 8.55 / hard(PF>15, 96井): 20.27 vs 25.02**。HMMはeasy/midで過平滑に負け、hardで大勝(=blend価値の源泉)。easy+midをmin(HMM,PF)化できれば standalone 11.04→**8.73** |

→ 改善ターゲットは明確: **easy/mid井の過平滑を締める(hard井の救済とρを保ったまま)**。
締まれば blend の α も 0.16 より上げられる(nested安定域 0.09-0.22 はeasy井ノイズとのトレードオフ)。

## Tier 1(高優先: 機序が診断と整合、コスト低)

1. **ハイパラの honest-CV 初チューニング(GPU sweep)** — deploy config は公開NB設定そのままで773 honest CVで未チューニング。
   第一波ノブ: `lam`(GR信頼度↑=締める方向)、`sig_r`(rate拡散)、`mom`、`start_sig`/`r0_sig`、`rate_span`。
   ⚠コード事実: **`sig_p=0.02` は不活性**(`spe=max(sig_p, 0.35*step)=0.07ft` でグリッド床が支配。0.07未満へは step 縮小が必要)。
   先行知見: 格子分解能系(step, n_rates)は飽和公算([[exp181]]類推)、process-noise 系が本命ノブ([[exp203]])。
   帯別RMSE(easy/mid/hard)をconfig毎にモニタし、hard悪化configは棄却。
2. **readout sharpening(事後平均→分位数/power posterior)** — 診断H3の直接対策。事後mean は多峰/歪み事後で
   モード間の谷に落ちる。案: median(50%分位)/power posterior(`post^γ`正規化, γ=1で現行復元の連続ノブ)/trimmed mean。
   ★**FBパスは共通で readout だけの差** → 1回のGPU実行で全readout変種のOOFを同時出力できる(実質無料)。
   ⚠PFに近づく方向ゆえρ監視。[[exp121]](二峰平均null)はPF雲の話でHMM事後には未検証。
3. **断層ジャンプ混合(transition に rank-1 ジャンプ成分)** — TVT断層ステップは188井24%([[data-tvt-contains-fault-steps]])、
   現行 motion(OU rate+5-tap Gauss)はジャンプ表現力ゼロ。ε~1e-4/step の uniform 混合は rank-1 なので O(P) 追加で
   banded構造を壊さない。hard井をさらに強くする方向でblend価値と同軸。[[exp150]](断層はPF発散の3-5%)だが
   HMMは厳密推論ゆえ「ジャンプ後の再定位」を活かせる余地がPFより大きい。
4. **HMM内部アンサンブル(config 2-3本の決定論的ブレンド)** — PF族で stiff+base −0.18([[exp201]])の前例。
   HMMは決定論なので多様性軸=ハイパラ(lam弱/強×sig_r小/大)。sweep の副産物(上位configs同士の残差相関→凸ブレンド)で無料。

## Tier 2(中優先)

5. **emission 参照の較正改善: a=1固定 + b=robust offset + MAD σ** — 現行 `sigma_mode="std"` は a=1,b=0 の無較正で、
   well↔typewell の定常GRオフセットが gs(ノイズσ)に膨らんで入る=emissionが鈍る。`mad` モードは OLS polyfit で
   a≈0.8 希薄化トラップ([[exp142]])。第三の道 = a=1固定(TLS知見)+bのみ推定+MAD σ(levelは~1API一致まで可, [[exp073]])。
6. **combined reference を gr_grid に**([[exp131]]②: 自ビルド×typewell距離ブレンドでマッチRMSE 11.66→11.12 のleak-free前例)。
7. **prefix warm-start** — pre-PS末尾K点を位置ピン留めemissionで流し、PS時点の(p,r)結合事後をデータ駆動で作る
   (現行は r0=末尾30点median, r0_sig=0.01固定)。⚠[[exp182]]/[[exp131]]①は較正系net負の前例=期待薄め、rate限定なら別機序。
8. **Student-t emission(df=4, 実装済み未使用)** — GR外れ値へのrobust化。[[exp159]](PFのt8: honest−0.36だがthin-tail)。
   sweep に df ノブとして混ぜるだけ。

## Tier 3(非推奨: precedent逆風 or 脱相関毀損)

9. GR欠損 emission masking — 今回H2で否定 + [[exp200]]。
10. UK/exp195ドリフトの motion 注入 — [[exp173]]/[[exp193]] 直撃 + HMMの価値=純坑井内トラッカー(ρ(HMM,uk)=0.226)を毀損。
11. per-well/per-point α適応(std_eval) — [[exp194]] NO-GO。※別枠で「HMM std_eval を exp211 gate の特徴に足す」は
    blend側の検討課題として残す(HMM本体でなくgate改善)。
12. step細分/n_rates増 — 0.2ft≪誤差11ft、飽和公算([[exp181]]類推)。

## 推奨実行順(新exp、番号は all_exps.md 確認後)

1. **sweep NB**(bench NB 流用): 第一波 = `lam × sig_r` 粗グリッド(~8 config)+ t-emission + readout変種同時出力
   (1 T4セッションで完了)。各configのOOF npz保存。
2. ローカルで 3点セット評価(exp226 [optimize226.py](../exp226/optimize226.py) 流用: α 1DOF再fit + bootstrap + ρ + 帯別RMSE)。
3. 勝ちconfigの上に **断層ジャンプ混合**(Tier1-3)を第二波で。内部アンサンブル(Tier1-4)は sweep 副産物で判定。

---
（以下は設計WF(8エージェント)が生成した詳細 DESIGN DOC。実装はこれに準拠済み。）

# exp224 — GPU port of the exp223 HMM forward–backward smoother (DESIGN DOC)

**Goal.** Reproduce `EXP/exp223/hmm2.py` / `EXP/exp224/hmm2_cpu.py` `_hmm2_fb` on GPU
(MPS local + CUDA Kaggle T4), **CV-equivalent to the CPU reference at f32**, batched
and fast enough to run the full 773-well honest CV in minutes instead of the CPU's 97 min
(numba, 8 proc). This doc integrates 4 design sections (MEMORY / FORWARD / BACKWARD / VEHICLE)
and their 3 adversarial verifications, folds in every bug/inaccuracy the verifiers found, and
is the spec for implementation.

**Deployed config (authoritative).** `step=0.20, band_pad=150.0, n_rates=41 (R=41),
rate_span=0.10, sig_r=0.002, sig_p=0.02, mom=0.998, lam=1.0, emission="gauss",
sigma_mode="std"`. CPU pooled 773 CV **RMSE = 11.0444** (this is the ship gate).
exp223 context: HMM standalone 11.04 (>PF 10.72, non-improving alone) but **HMM+PF
blend ≈ 9.68** with residual corr **0.58** — HMM's value is as a *qualitatively decorrelated
arm* for the exp213/exp219/exp222 blend, so a fast honest-CV engine is what exp224 must deliver.

**Existing scaffold in this folder.** `hmm2_gpu.py` (v0, B=1, full-alpha, torch) and
`verify_equiv.py` (CPU↔GPU per-well `mean` diff harness) already exist and are faithful to the
designs below. This doc's "corrected" section says exactly what to keep and what to add for v1.

---

## 1. FEASIBILITY VERDICT — **YES, GPU-accelerable like the PF, more cleanly.**

The HMM is a **dense banded stencil + logsumexp** with no RNG, no resampling, no scatter — the
exact op class PyTorch is built for (unlike the PF, whose RNG streams / irregular resampling
justified numba.cuda in exp180). Core reasons it ports:

- **P is effectively constant (Pmax = 1501–1502).** With `step=0.20, band_pad=150`, the position
  grid span is `2·150/0.20 + 1 = 1501` cells — hard-capped by `band_pad`. So grids are `[B,P,R]`
  with `R=41` fixed and only mild P-padding (see correction C1: P is per-well ragged *below* Pmax,
  not literally constant). One `[P,R]` f32 frame = `1502·41·4 = 246 328 B = 0.235 MiB`.
- **The recursion is a small fixed stencil per step.** Rate mix = a **tridiagonal** (3-tap)
  log-matmul over R; position shift = a **5-tap** shifted reduction over P with a per-rate integer
  offset `b0[r2]`; emission = one add; everything reduces with `torch.logsumexp` (which does the
  max-subtraction internally, i.e. the *same* algorithm as the CPU's explicit `m2`-subtraction).
- **Parallel over wells × the 61 582-cell `(P,R)` grid; sequential only over T.** Ample
  within-well parallelism means speedup even at B=1; batching wells multiplies throughput.
- **Memory bottleneck = the `alpha[T,P,R]` history** the backward pass needs
  (**1.15 GiB/well @ T=5000, 2.31 GiB/well @ T=10052 f32**). The forward recursion is strictly
  first-order (`alpha[t]=f(alpha[t-1], em[t], dm[t], dz[t])`, lines 59–125), so this is **solved
  exactly by √T-checkpointing**: store `alpha` every `C=⌈√T⌉` steps, recompute each segment once
  in the backward pass. Cost = **+1 forward sweep (1.5× compute, C-independent)**; peak memory
  drops **20–40×** to **< 0.4 GiB for a whole B=8 batch even at max T**. Memory ceases to bind.

**Bottom line:** feasible and a *better* fit for torch than the PF was for numba.cuda; the only real
caveat is that T is sequential so the port is launch/latency-bound (fuse per-step ops), not a 37.6×
throughput story.

---

## 2. RECOMMENDED VEHICLE — **PyTorch, f32 messages / f64 tables, MPS-local + CUDA-Kaggle**

Decisive over numba.cuda on four axes:

- **(a) Local verifiability — the deciding factor.** No local NVIDIA GPU ⇒ numba.cuda runs only
  under CUDASIM: too slow for T≈5000 × 61k-cell recursions and it does **not** reproduce real-GPU
  f32 reduction order, so a CUDASIM pass certifies nothing. PyTorch runs the **identical** code on
  the M5's MPS at GPU speed, so we A/B against the numba-CPU reference locally and iterate to
  CV-equivalence before ever submitting. (exp180's "CUDASIM scramble trap" is RNG-specific and does
  **not** apply here — HMM has no RNG — but CUDASIM's other two problems remain.)
- **(b) Natural tensor op.** Banded stencil + `logsumexp` with a numerically-careful built-in
  primitive; the reasons that favored numba.cuda for the PF *invert* here.
- **(c) Composability.** U2Net (exp176) and WARP (exp207) are already torch, version-pinned and
  proven on T4 — zero new dependency/environment risk, reuses device/precision plumbing.
- **(d) T4 deploy risk — low, one bounded residual:** MPS-f32 ≠ CUDA-f32 (different transcendental
  libs / reduction order), closed by one final Kaggle smoke test (§7 R6). The acceptance bar is
  CV-equivalence (±0.02), not bit-parity.

### ⚑ "SAME MANNER" FLAG — needs your explicit OK before v1

You pointed at the PF's **numba.cuda** port as the pattern ("same manner"). This doc recommends a
**vehicle change to PyTorch.** The defensible reading of "same manner" is the PF port's *goal* — a
**batched GPU port that is f32 CV-equivalent to CPU with a large speedup** — which PyTorch satisfies,
and it is the better fit here for reasons (a)–(c). But this is a swap from the literal thing you
referenced, so per your working rule (`feedback-instructions-are-absolute-flag-before-deviating`)
**I am flagging it, not silently swapping.** If you want literal numba.cuda parity with the PF arm,
say so and I'll port it that way (accepting no local verification and a Kaggle-only test loop).
**My recommendation: PyTorch.** (v0 `hmm2_gpu.py` is already written this way.)

---

## 3. CORRECTED forward + backward vectorized transition

All three verifiers reached **NO BUG FOUND** on the core math: forward rate-band indexing,
position-shift sign (`p1 = p2 − (b0−2+k)`), single-emission placement; backward opposite sign
(`p2 = p1 + (b0−2+k)`, ADD), emission INSIDE the k-sum, rate transpose (contract `r2`), and
softmax-over-`p` marginal are all faithful to `_hmm2_fb`. The corrections below are the specific
fixes the verifiers surfaced — apply all of them.

### Corrections folded in (state explicitly)

| # | Source | Correction |
|---|--------|-----------|
| **F1** | VERIFY-FORWARD / VEHICLE / VERIFY-MEMORY-R1 | **Build `logM`/`lrk`, `lp`, `mu`, `b0` in float64, then cast messages to f32** (CPU does f64 kernel math, f32 storage). Critical for `b0 = floor(mu/sp+0.5)`: an f32 rounding flip at a half-integer `mu/sp` boundary is a **whole-grid off-by-one position shift**, not a rounding error. (v0 `_build_tables` already does this — keep it.) |
| **F2** | VERIFY-FORWARD | The all-5-taps-invalid forward cell gets `≈NEG + lam·em` vs CPU's bare `NEG`. **Numerically inert** (`exp(−1e18)=0` in any float, never affects a posterior) — leave as is, documented. |
| **B1** | VERIFY-BACKWARD | The rate sub-step must add an explicit **all-invalid → NEG guard** (`bcur.masked_fill(~any_valid_r2, NEG)`) to be bit-faithful; without it a fully-`NEG` row yields `NEG+log(3)`. Immaterial to CV but keeps Tier-2 tight. Forward and backward-position steps already have it via the `masked_fill(~valid, NEG)` before `logsumexp`. |
| **B2** | VERIFY-BACKWARD | The mean-only readout **cannot produce `std_eval`** as written. Fix: **accumulate both `E[x]` and `E[x²]` on the fly** (`mean[t]=post_p@grid`, `ex2[t]=post_p@grid²`), so `std=sqrt(max(ex2−mean²,0))` is free and `post_p[T,P]` is still never stored. Do this even if the current blend only uses `mean` (cheap insurance; see R9). |
| **C1** | VERIFY-MEMORY | **P is NOT literally constant.** Grid is per-well (`gmin/gmax` clamped by `tw_tvt.min−40 / tw_tvt.max+40`, lines 260–262). ~98% of wells sit at Pmax≈1502; a few % are smaller (down to ~77% of Pmax for the rare short-typewell well). For **batched** `[B,P,R]`, **pad each bucket to its Pmax and mask** (memory figures using P=1502 are then correct worst-case upper bounds). At B=1 (v0) this is a non-issue. |
| **C2** | VERIFY-MEMORY | Position shift `src = p_idx ∓ (b0[r2]−2+k)` is **uniform over p** (independent of the output cell), so it's a translation along P, not a data-dependent gather. v0's `gather` is correct and verified; for v1 the `[P,R,5]` index tensor is a **per-step transient** (≈2.5 MiB/well, rebuilt each t from `b0[t]`), **not** a `[T,·]` buffer — don't materialize it over T. (Optionally replace with per-tap shift/`narrow`+pad to cut the index build; gather is fine.) |

### Forward step (log-space, one step over `A[B,P,R]`) — faithful + F1/F2

Per-t tables (f64 → f32), `NEG=-1e18` (finite sentinel, **never `-inf`** → avoids `NaN` on fully-masked rows):

```
# rate kernel (lines 60–73): floor-to-1e-12 BEFORE the tot>0.9 OU clip; stay uses SCALED pp,pm
sgr=sig_r*sqrt(dm); v_r=(sgr/sr)^2; m_r=-(1-mom)*rates*dm/sr
pp=0.5*(v_r+m_r); pm=0.5*(v_r-m_r); pp=max(pp,1e-12); pm=max(pm,1e-12)
tot=pp+pm; s=where(tot>0.9, 0.9/tot, 1); pp*=s; pm*=s; stay=1-pp-pm
logM[r,r-1]=log(pm); logM[r,r]=log(stay); logM[r,r+1]=log(pp)   # boundary diagonals DROPPED (mass lost), off-band=NEG
# position (lines 91–105): spe=max(sig_p,0.35*sp); mu=rates*dm-dz; b0=floor(mu/sp+0.5)  (f64!)
d=(b0-2+k)*sp-mu; lp=-0.5*(d/spe)^2; lp-=logsumexp_k(lp)        # normalize over k
```

Recursion (matches v0 `_fb_torch` forward):

```
tmp = logsumexp_r( A[:,:,r,None] + logM[:,None,r,r2] )          # [B,P,R] contract SOURCE r (dim of logM's row)
src = p_idx - (b0[r2]-2+k)                                      # [B,P,R,5]  p1 = p2-(b0-2+k)  (SUBTRACT)
val = gather_P(tmp, clamp(src)) + lp[:,None,:,:]                # add normalized tap logprob
val = val.masked_fill(src<0 | src>=P, NEG)                      # OUT-OF-RANGE = skip (NOT clamp-to-edge)
cur = logsumexp_k(val) + lam*em[t][:,:,None]                    # emission added ONCE per p2, OUTSIDE k-sum
A = cur ; alpha[t] = cur                                        # (v1: checkpoint every C steps instead)
```

### Backward step (reverse loop `t = T-1 … 1`, order **position → rate**) — faithful + B1/B2

```
# position sub-step (lines 187–202): OPPOSITE sign, emission INSIDE the k-sum (p2 varies with k)
src2 = p_idx + (b0[r2]-2+k)                                     # [B,P,R,5]  p2 = p1+(b0-2+k)  (ADD)
contrib = lp[:,None,:,:] + lam*em_gathered(src2) + beta_gathered(src2)
contrib = contrib.masked_fill(src2<0 | src2>=P, NEG)
btmp = logsumexp_k(contrib)                                     # [B,P,R]
btmp = btmp.masked_fill(~valid.any(k), NEG)                     # all-invalid -> NEG  (already present)
# rate sub-step (lines 203–217): contract r2 (transpose of forward), lrk indexed by OUTPUT r
bcur = logsumexp_r2( btmp[:,:,None,:] + logM[:,None,:,:] )      # [B,P,R]  logM[r,r2]
bcur = bcur.masked_fill(~any_valid_r2, NEG)                     # <-- B1: ADD this guard
beta = bcur
# marginal at t-1 (lines 218–231): softmax over p of logsumexp over r of (alpha[t-1]+beta)
J = alpha[t-1] + bcur ; lp_p = logsumexp_r(J) ; post_p = softmax_p(lp_p)
mean[t-1] = post_p @ grid ; ex2[t-1] = post_p @ grid**2        # <-- B2: accumulate 2nd moment too
```

Init (`t=T-1`, β=0): `post_p = softmax_p(logsumexp_r(alpha[T-1]))`; `mean[T-1]=post_p@grid`,
`ex2[T-1]=post_p@grid²`; `beta=0`.

**Emission-counting invariant (verified):** `β_t` carries `em[t+1..T-1]`; step `t` adds `em[t]` →
`β_{t-1}=em[t..T-1]`; `α_{t-1}=em[0..t-1]` ⇒ each emission counted exactly once in `α_{t-1}+β_{t-1}`.
Sub-step order position→rate is the correct reverse of forward's rate→position(+em).

---

## 4. Memory / checkpointing / batching config

Atom `U₁ = 0.235 MiB` (one `[P,R]` f32 frame). Full alpha = `T·U₁` = 1.15 GiB @T5000 / 2.31 GiB
@T10052 (reproduces the measured 1204 / 2478 MB). T distribution (773 wells, verified from data):
**min 407 / mean 4895 / p90 6348 / p99 9251 / max 10052.**

### Checkpointing (v1 memory lever — f32, NOT half precision)

- Store `alpha` only every `C=⌈√T⌉` steps; in the backward pass reload the boundary checkpoint and
  **recompute the ≤C forward frames of the current segment** into scratch, consume in reverse.
- Peak (backward phase): `(n_ck + C + K)·B·U₁`, `n_ck=⌈T/C⌉`. `n_ck+C` minimized at `C=⌈√T⌉`
  (≈`2√T`). **Compute overhead is +1 forward sweep = 1.5×, independent of C** (each frame recomputed
  exactly once) — C trades **only** memory.
- **Correction C4 (VERIFY-MEMORY):** use **K≈8** working frames (stacked-shift port holds a
  `[5,B,P,R]` transient + ~3 persistent frames), not 4–5. Memory impact immaterial (~+11 MiB @B=16).
- **Keep `alpha` in f32.** Half precision is rejected: `NEG=-1e18` overflows f16; bf16's 8-bit
  mantissa wrecks marginals; even normalized-f16 perturbs the result off bit-exact for **zero**
  benefit (checkpointing already drops memory 20–40×). The exp180 f32-CV-equivalence bar rules it out.

Peak (checkpoint, f32, in-kernel em, K=8), MiB:

| B | T=5000 (C=71) | T=10052 (C=101) |
|---|---|---|
| 1 | 37 | 50 |
| 4 | 140 | 196 |
| 8 | 279 | 390 |
| 16 | 555 | 778 |

Even B=16 at max T is **< 0.8 GiB** — memory is not the binding constraint. (Full-alpha, no
checkpoint, OOMs at B≈8 @T10052 on a 16 GB card and forces the tail cap onto every batch.)

### `em` tensor (correction C3)

Recompute `em[t,p] = -0.5·min(zsc², 600)` **in-kernel** from `gr[t]`, `gr_grid[p]`, `gs` (1 sub,
1 mul, 1 min) to drop the `[B,T,P]` tensor entirely and keep memory pure-frame. **If kept instead**,
the tensor is `B·T·1502·4` = **0.90 GiB at B=16,T=10052 (total ≈1.66 GiB)** — corrected from the
design's mis-stated "~0.5 GiB / 1.3 GiB". At B≤8 keeping it (≈0.45 GiB) is also fine. v0 keeps it
(trivial at B=1); v1 default = recompute in-kernel.

### Ragged-T batching (sort, don't random-batch)

1. **Sort all 773 wells by eval-length T ascending; bucket into contiguous groups of B**; pad each
   bucket to its own `T_max` and mask padded steps (write nothing, exclude from `mean`).
2. `C = ⌈√(T_max^bucket)⌉` per bucket. Also pad P to the bucket's Pmax (C1) and mask.
3. Scatter `mean[B,T]`/`std[B,T]` back to well order.

Padding waste — sorted contiguous telescopes to `≤ B·(T_max−T_min)`:

| B | sorted waste (bound) | random/unsorted waste |
|---|---|---|
| 4 | ≤ 0.8% | ≈22% |
| 8 | ≤ 1.7% | ≈29% |
| 16 | ≤ 3.4% | ≈50–57% |

Cost of sorting: one `argsort` on a 773-vector + a scatter. **Always sort.** Log the exact waste.

### Concrete configs

| Target | mode | dtype | B | C | peak @T10052 | compute | pad waste |
|---|---|---|---|---|---|---|---|
| **T4 (default)** | checkpoint | f32 msg / f64 tables | **8** (up to 16) | ⌈√T⌉ | **0.39 GiB** (0.51 w/ per-step kernels) | 1.5× | ≤1.7% |
| T4 (alt, simpler) | full-alpha | f32 | 4–8 var (8 if T≤6000, 4 if T>8000) | — | ≈9.4 GiB | 1.0× | ≤1% |
| **MPS (M5 local)** | checkpoint | f32 (MPS f64 unsupported → tables on CPU-f64→f32) | **4** | ⌈√T⌉ | **0.19 GiB** | 1.5× | ≤0.9% |

- **T4 default = checkpoint@B=8.** Enormous headroom (≈30× on 16 GB) → may raise to B=16 (≤1 GiB)
  or run 2–3 CUDA streams; robust to any T and to future step reductions (halving step doubles P →
  full-alpha would OOM, checkpoint merely doubles to ~0.8 GiB).
- **MPS = checkpoint@B=4** for validation/parity; run the full 773 CV on T4. Precompute tiny tables
  (`[B,R,R]`,`[B,R,5]`) on **CPU-f64** and `.to(mps, f32)` each step to maximize parity (MPS has no
  f64). If MPS gather/launch latency dominates at B=4, raise to B=8 (peak still <0.4 GiB).

---

## 5. Numerical-equivalence acceptance plan

Reference: CPU pooled **773 CV RMSE = 11.0444**. Three tiers, all must pass; run on the **full 773**
(no subset — honest-CV rule). Oracle ladder isolates bug vs device-drift vs MPS-op-bug.

**Tier 3 — pooled CV (ship gate):** `|RMSE_gpu − 11.0444| ≤ 0.02` (hard fail line); target ≤ 0.006
(exp186 f32 precision level).

**Tier 1 — per-well spot check (~6 wells):** `max|Δmean_eval| < 0.05 ft`, `median|Δ| < 1e-3 ft`;
`max|Δstd_eval| < 0.05 ft`. Well selection: short T≈2000, median ≈4840, p90 ≈6350, max ≈10052, one
fault well (discrete TVT steps), one high-loglik + one low-loglik/divergent well.

**Tier 2 — message-level (1–2 short wells):** `max|Δpost_p| < 1e-4`, every row sums to 1 (±1e-5), no
NaN/Inf; `|Δloglik| < 1e-3·T`.

**Oracle ladder (test order):**
1. **torch-CPU-f64 vs numba-CPU** — must match ~1e-6 (isolates algorithm bugs; run tables *and*
   messages in f64 here).
2. **R1/R2 discrete parity:** dump `b0[t,r2]` integer arrays — assert **bit-identical**; dump
   `lrk[t]`,`lp[t]` — `max|Δ|<1e-6`.
3. **MPS-f32 vs torch-CPU** — a gap here = MPS op bug, not algorithm.
4. **Full-773 MPS CV** (Tier 3).
5. **Kaggle CUDA smoke** (6 spot wells) **+ full-773 CUDA CV** — the real ship gate (R6).

**Parity recipe (replicate CPU's mixed precision):** (1) tables `logM`/`lp`/`mu`/`b0` in f64
→ cast messages to f32; (2) per-tap 3-/5-term `logsumexp` promoted to f64 then cast (matches lines
87/119/200/215); (3) big normalization reductions (loglik 128–136, posterior 142–154/218–231) =
f32 `exp` accumulated into an **f64** scalar; (4) `NEG=-1e18` finite sentinel + reproduce the
`m2>NEG/2` guard (B1); (5) init/clip verbatim: `lp0<-60→NEG`, `spe=max(sig_p,0.35*sp)`, OU floors
`1e-12`, `tot>0.9` clip. `verify_equiv.py` already implements the per-well `mean` diff — extend it
to the oracle ladder + Tier-1/2 dumps.

---

## 6. Staged implementation plan

**v0 — correctness (EXISTS; finish the gate).** `hmm2_gpu.py`, **B=1, full alpha[T,P,R]**, torch
f32 messages / f64 tables, MPS + CPU. Already faithful to §3. **Remaining work:** apply B1 (rate
all-invalid guard) and B2 (accumulate `ex2` for `std`); run the **oracle ladder** via
`verify_equiv.py` — torch-CPU-f64 vs numba-CPU to ~1e-6, then MPS-f32 to Tier-1/2, dump `b0`
bit-parity. **Exit criterion:** Tier-1 max|Δmean|<0.05 on the 6 spot wells on MPS, `b0` bit-identical.
No batching, no checkpointing yet.

**v1 — speed (batched + checkpointed).** Add: (a) sort-and-bucket by T (§4), pad T *and* P to bucket
max with masks (C1); (b) leading `B` axis on `A/alpha/beta` and per-well tables; (c) **√T
checkpointing** (store alpha every `C=⌈√T⌉`, recompute segments in backward, K≈8); (d) in-kernel
`em` recompute; (e) on-the-fly `mean`+`ex2` reduction, scatter to well order. Default **B=8 on T4,
B=4 on MPS**. **Validation:** batched result must equal the v0 per-well loop **exactly**
(deterministic, no RNG) — assert `max|Δ|` machine-eps; then full-773 MPS CV (Tier 3); then the
**Kaggle CUDA smoke + full-773 CV** ship gate (R6). Benchmark wall-clock; log padding waste and peak
memory. **Exit criterion:** `|RMSE − 11.0444| ≤ 0.02` on CUDA, full 773.

---

## 7. Top risks + expected speedup

| # | Risk | Test | Mitigation |
|---|------|------|-----------|
| **R1** | `b0` off-by-one (f32 flip at half-integer → whole-grid shift) | dump `b0[t,r2]`, assert bit-identical | compute `mu`,`b0` in **f64** (F1) |
| **R2** | OU / position kernel drift (`tot>0.9` threshold flip) | dump `lrk`,`lp`, `max|Δ|<1e-6` | build tables in **f64** (F1) |
| **R3** | logsumexp masking → NaN | scan `post_p` for NaN, rows sum→1 | `-1e18` sentinel + all-invalid→NEG guard (B1) |
| **R4** | f32 `exp`/`log` lib drift over ~5000 steps × 2 | per-well `max|Δmean|` short vs max-T; confirm sub-linear | f64 tables + f64 normalization; gate on CV |
| **R5** | alpha OOM (2.48 GB max/well) | run max-T=10052 end-to-end on MPS+T4, watch peak | **√T checkpointing** (§4) — memory non-issue |
| **R6** | **MPS-f32 ≠ CUDA-f32** ("passes local, drifts on Kaggle") | **final Kaggle CUDA CV** on 6 wells + full 773 | don't declare done until CUDA CV ≤ bar; residual bounded ±0.02 |
| **R7** | MPS op bug / silent CPU fallback (gather/logsumexp) | oracle ladder: torch-CPU-f64 vs numba (~1e-6), then MPS | `PYTORCH_ENABLE_MPS_FALLBACK=1`, `.contiguous()` on expanded gather view, pin torch |
| **R8** | big-reduction f32-vs-f64 accumulation (loglik / posterior over 61k) | compute in f64, `|Δloglik|<1e-3·T` | f32 `exp`, f64 accumulate |
| **R9** | downstream `loglik`/selection sensitivity (winner-take-all is a known codebase sensitivity) | confirm whether deploy weights configs by `loglik`; if so add loglik + selection-agreement to acceptance | verify loglik parity (R8); B2 keeps `std` available |
| **R10** | ragged-T/P batching corrupts a well via padded steps | batched result == per-well loop exactly | mask each well at its true T and Pmax (C1); prefer contiguous sorted buckets |

**Expected speedup (benchmark to confirm — do not over-promise).** T is **sequential** (T steps × 2
passes, small per-step kernels) ⇒ **launch/latency-bound, not the PF's throughput-bound 37.6×**.
The win comes from within-well 61k-cell parallelism **plus** well-batching, not from T. Anchors:
CPU = 97 min for 773 (numba, 8 proc). Estimate **B=1 fused ≈ 20–30 min baseline / ≈30–45 min
checkpointed** (1.5×); **batched B=8–16 (sorted) should bring full-773 honest CV to ~5–15 min** on
T4. **Fuse the per-step shift+logsumexp to minimize launches** — this is the dominant performance
lever, and it is a performance caveat only, never a numerical one.

---

## TL;DR decision list

1. **Feasible — YES**, cleaner than the PF (dense banded stencil + logsumexp, no RNG).
2. **Vehicle = PyTorch** (f32 msg / f64 tables, MPS-local + CUDA-Kaggle). **⚑ flagged as a vehicle
   change from the numba.cuda PF you referenced — awaiting your OK.**
3. **Math is verified correct**; folded fixes: f64 `b0`/tables (F1), rate all-invalid→NEG guard (B1),
   accumulate `ex2` for `std` (B2), ragged **P** padding not just T (C1), per-step index transient (C2),
   `em`-kept = 0.90 GiB corrected (C3), K≈8 (C4).
4. **Memory solved by √T checkpointing in f32** (1.5× compute, <0.4 GiB/batch) — never store `post_p`,
   recompute `em` in-kernel, sort-and-bucket by T.
5. **Acceptance = 3-tier oracle ladder**, ship gate `|CV−11.0444|≤0.02` on full-773 CUDA.
6. **v0 (exists) → finish correctness on MPS; v1 = batched+checkpointed for speed.**
7. **Speedup ~5–15 min full-773 (batched), launch-bound — benchmark; fuse per-step ops.**
