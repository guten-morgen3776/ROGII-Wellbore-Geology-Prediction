# exp226 — exp222 本線に HMM アームを追加して多アーム再最適化

## 目的
[[exp225]] で HMM が PF系(と全アーム)から脱相関&上積み実証。これを **exp222 本線5アーム**
(pf=exp219 winner / hgb=exp218 CB / cnn=exp176 / warp=exp207 / pers)に **6本目 HMM** として加え、
多アーム再最適化して honest CV を出す(ユーザ依頼)。判断軸=honest 773 CV + exp094 projection(deg4/raw_w0.30, exp222同一)。
HMM は提出でGPU版だが CV等価([[exp224]] Δ+0.006)ゆえローカル最適化は **CPU版OOF**(exp223 cv773_hmm.npz)。

枠組みは exp222/exp213 machinery 流用([optimize226.py](optimize226.py)/[nested_alpha.py](nested_alpha.py))。
HMM arm delta = (hmm−true)+target(exp034 canonical 3,783,989点, well順一致検証済)。

## 結果

### ① baseline 再現(HMM=0)= exp222 と一致
safe **7.586** / private **7.540**(proj)。← 機械正しく配線(exp222 swap後値と一致)。

### ② HMM は全アームから脱相関
残差相関 ρ(HMM, ·): pf **0.51** / hgb 0.43 / cnn 0.47 / warp **0.26** / pers 0.24。
= pf/hgb/cnn 内部(0.74–0.77)を大きく下回る。**PF系にもCNN/WARPにも冗長でない別軸**。

### ③④⑤ 追加方法で結果が割れる — 「制約付き追加」が正、「full再最適」は過学習
| 方式 | in-sample proj | nested OOS(raw, vs base 7.6825) |
|---|---|---|
| exp222 safe(HMM=0) | 7.586 | 7.6825(基準) |
| **制約付き追加**(比率固定+α_HMM=0.16, **1DOF**) | **7.4325**(−0.153) | **7.610(−0.072)** ✅transfer |
| full 再最適(convex5+pers, 6DOF) | 7.409(−0.177) | 7.679(−0.003)🔴非transfer |

- **full 再最適は pf を 0.016 まで落とす**(exp219 winnerを捨てる)= [[exp222]]/[[exp210]] の
  「base重み再チューニングは anti-transfer」を再現(OOS利得ほぼ0)。**採用不可**。
- **制約付き追加(exp222比率固定, HMMだけα追加)は 1DOF ゆえ OOS で −0.072 残る**(α_folds 0.09–0.22で安定)。
  = HMM は「足す」が「base は動かさない」が正解。
- private も同様: 7.540 → 制約付き 7.3798(in-sample) / nested OOS 相当。

### ⑥ 頑健性(制約付き safe α0.16 vs base, raw)
bootstrap Δ mean −0.178, CI95 [−0.381, **+0.013**], **P(改善)=0.964**。tail集中(top10井=SSE削減128%, 改善井66%)。
= exp219/exp222 と同じ **PF-family favorable-draw / tail-weighted** クラス。

## 結論・採用値
🟢 **HMM を exp222 に「制約付き追加」で採用**(base重みは動かさない)。

**deploy 重み(safe, 制約付き α_HMM=0.16)**:
```
pf=0.1848  hgb=0.4158  cnn=0.1848  warp=0.1386  pers=-0.084  hmm=0.16   (Σ=1)
= 0.84 × exp222_safe(0.22/0.495/0.22/0.165/-0.10) + HMM 0.16
```
**CV: in-sample proj 7.4325 / honest 期待(nested OOS 約4割transfer)≈ 7.51–7.54**(exp222 7.586 から −0.05〜−0.15)。

private 版: `0.84×(0.1725/0.5175/0.23/0.23/-0.15)+HMM0.16` → in-sample proj **7.3798**。

### 判断の要点([[feedback-thin-tail-is-variance-not-zero-expectation]])
- gain は **tail-weighted**(HMMがPF発散~10井を救済, [[exp225]]機序)= 即断せず honest CV+bootstrap で判断 → **P(改善)0.964 は GO 相当**。
- in-sample(7.43)は favorable draw 時、nested OOS(~7.52)が private 期待。public LB(52井)はこの間のどこか。
- **本線は tail-weighted PF-family gain がこれまで LB へ favorable 転移**(exp219 9.35→LB8.098, exp222→exp213 LB7.348)。同率なら team最良 7.348 更新余地。**LB は要提出**(ユーザ指示待ち)。

## 次手(ユーザ指示待ち)
CV 確定ゆえ、指示があれば提出NB作成(HMM は GPU版=[[exp224]] `bench/run773_cuda` の per-point OOF を本番生成、
他5アームは exp222 の提出構成流用)。α は safe0.16 本命 / 保守なら 0.10–0.12(tail依存減)も選択肢。

## 提出NB(3 variant, HMM=GPU版)
[build_submission_nb.py](build_submission_nb.py) → **safe/private/balanced の3 NB**(exp222同様):
- [submission_exp226_safe_nb.ipynb](submission_exp226_safe_nb.ipynb)(本命, CV 7.4325 → **public LB 7.115**)
- [submission_exp226_private_nb.ipynb](submission_exp226_private_nb.ipynb)(積極, CV 7.3798 → LB 実測待ち)
- [submission_exp226_balanced_nb.ipynb](submission_exp226_balanced_nb.ipynb)(public特化, CV 7.4179 → **★★★public LB 6.897 = team最良更新**)

## ★★提出実測(2026-07-12)
| variant | honest CV+proj | public LB | LB−CV |
|---|---|---|---|
| **balanced** | 7.4179 | **6.897** ★★★team最良更新(exp222 balanced 7.074→−0.177, 初の7.0割れ) | −0.52 |
| safe | 7.4325 | **7.115**(exp213 safe 7.348→−0.233) | −0.32 |
| **private**(best CV) | **7.3798** | **7.160** | −0.22 |

**HMM追加(α0.16制約付き)が public LB に転移**= [[exp225]] のGO判断 + [[exp224]] のHMM favorable-draw体質(単体LB−CV−2.44)が
blend でも効いた実証。

★**2軸(exp175)の綺麗な反転**: 3variant の順位が honest CV と public LB で**完全反転**—
**honest CV(=private期待): private7.3798 < balanced7.4179 < safe7.4325 / public LB: balanced6.897 < safe7.115 < private7.160**。
public は warp/pf/HMM の favorable-draw 露出を報酬化(balanced 最厚→最良 public)、private variant は露出最小ゆえ public 最悪だが
**private 148井の期待は honest CV で最良**。★**最終 private 選定は honest CV=private variant(または safe)が筋**、
public 6.897 の balanced は 52井 draw ゆえ選定根拠にしない。

構成(exp222の4モデルアームNBに HMM を6本目追加): **Part1=HMM(exp224 numba.cuda, ★clean GPUで先行, ~8-15分)**
→ Part2=CB(exp218) → Part3=PF(exp219) → Part4=CNN(exp176) → Part5=WARP(exp207) → Part6=5モデルアーム delta ブレンド+projection。
- **アタッチは exp222 と同一**(HMM は COMP_DIR のみ=外部重み不要)。GPU(T4)必須・Internet Off可・出力 submission.csv・推定~4-6h(PF律速)。
- delta重み=exp226 制約付き追加(0.84×exp222 + HMM0.16)。HMM は Part1 で numba.cuda を clean GPU に先行させ torch 競合回避、失敗時は persistence フォールバック(crashしない)。
- **ローカル検証済**: 41セル/GPU accel、HMM inline名前解決、3 variant 重み Σ=1−pers、HMM driver の id が sample_submission と完全一致(14151)、名前衝突なし。driver+blend セルを mock engine で end-to-end exec(submission 14151行/NaN0)。
- **★4エージェント敵対検証WF**: BLEND MATH/WEIGHTS/HMM ARM =CORRECT。★**実バグ1件検出=HMM driver で `os` 未 import**(冒頭CONFIGは `import os as _os` で os名未束縛, HMMがPart1で先頭)→**修正済**(`import os` 追加, 再検証で解消)。
- **残 Kaggle側リスク(要watch)**: ①GPU共存(HMM numba.cuda を Part1 clean GPUで先行, run_batch_cuda はバケット毎に device array 解放→torch arm前に解放される想定, budget6GB) ②whole-run fallback(1井でも _prep/CUDA が throw すると HMM arm全体→persistence に劣化=0.84×exp222相当, crashはしない。bench NBは773井success済ゆえ低リスク) ③PF(exp219 CPU numba ~3-4h)律速で~4-6h(9h内, 逼迫時 exp219 GPU版20分へ)。

## 生成物
- [optimize226.py](optimize226.py)(6アーム最適化: baseline再現/相関/制約付き/full再最適/nested/bootstrap)
- [nested_alpha.py](nested_alpha.py)(制約付き 1DOF の nested transfer + bootstrap + tail)
- [build_submission_nb.py](build_submission_nb.py) → 提出NB 3種(HMM=exp224 GPU版)
