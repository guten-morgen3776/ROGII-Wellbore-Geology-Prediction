# exp219/gpu — exp219 blend の PF系統 GPU 化(deploy 高速化 + λ の GPU-CV サーチ)

> ユーザ依頼: exp219(cseg anchor blend)を exp213 と統合したり更に PF 級を足すと 9h が怪しくなるので、
> **PF系統を GPU 化**(exp181 の 128-seed cuda_f32 batched PF がベース)しておく。1 PF が数分で終わるので
> **ブレンド比率 λ を 773 井 CV でサーチするコード**も用意。**blend 機構は numba 版(`../submission_exp219_cseg_anchor_nb.ipynb`)
> と完全に同一・比率(λ)だけ微調整**。GPU 化で ~+0.1 悪化見込み(exp186: RNG stream 差)だが計算は圧倒的に速い。

## 何を GPU 化したか

exp219 winner = `anchor=(1−λ)·selector_decorr + λ·cseg` + gate `dis(decorr,combined)` + 崩壊井 UK 救済。
このうち重い **PF 4本を numba.cuda batched** に移植(他=beam/selector/UK/pers は CPU のまま):

| arm | GPU 実装 | 出典 |
|---|---|---|
| base | momentum kernel(pn_mult=1.0)| exp180/exp184 verbatim(Kaggle 実測 base=10.8123)|
| stiff | momentum kernel(**pn_mult=0.7** で VN/PN/RP/RR をスケール)| exp201/exp211 stiff の GPU 版 |
| combined | momentum kernel(REF=1, 自ビルド×型井 ramp)| exp184 combined |
| **cseg** | **新規 CUDA segment kernel**(pos,r,md_rem; 境界で r 再抽選+LogNormal 長, 区間 r 凍結)| exp212 seg_pf の CUDA 移植 |

1 block=1 seed / 1 thread=1 particle, TPB=512, xoroshiro128p, f32(pos fp64 / 尤度 fp32 / cap120)。

## ★重要: GPU は numba から ~+0.09 レベルシフト(exp186)

RNG が numba MT→xoroshiro128p ゆえ honest CV は **絶対値が ~+0.09 ずれる**(exp181: base 10.7248→10.8123)。
これは **制御不能な seed 実現 draw で GPU 化自体はスコア非影響**([[exp186-cap-precision-not-the-shift-rng-is]])。
よって **λ は GPU 実現の 773 CV で測り直す**。判断軸は **λ 依存の形状/argmin が numba(0.35 plateau)と一致するか**
(level でなく)。numba 本線: exp211 winner 9.5710 → exp219 S1 9.3519(λ=0.35, Δ−0.219)。

## ファイル

- `pf_gpu_engine.py` … GPU 4-arm エンジン(`build_momentum_engine(variant,pn_mult)` = base/stiff/combined /
  `build_seg_engine()` = **新 cseg kernel**)。batched, multi-scale combine(selector の scale-routing 用)。
- `build_cv_nb.py` → **`submission_exp219_gpu_cv_nb.ipynb`** … ★**λ サーチ**。773 train を GPU 4-arm precompute +
  leak-free UK(tw-group 5-fold, REF を fold 除外)で per-well 残差を作り、**①anchor-only λ 掃引 ②full rescue-OOF
  λ 掃引**(deploy 一致)を出力 + `exp219_gpu_lambda_cv.png`。submission.csv は作らない(CV 専用)。
- `build_submit_nb.py` → **`submission_exp219_gpu_cseg_anchor_nb.ipynb`** … ★**提出**。隠し井 PF 4本を GPU batched
  precompute → exp219 blend 組立(λ=0.35 既定)→ `submission.csv`。GPU 例外時は numba CPU に全面フォールバック。
- `test_cudasim.py` … CUDASIM で 4 kernel の compile+run 確認(scramble ゆえ値は不問, crash 無しのみ)。
- `smoke_gpu_nb.py` … 提出 NB を numba fallback で end-to-end(ローカル CUDA 無し）。

## 検証(ローカルでできる範囲は全て PASS。実正しさは Kaggle T4)

1. **CUDASIM compile+run**: 4 engine(base/stiff/combined/cseg)が crash 無く完走・有限値(`test_cudasim.py`)。
   ※runtime-built kernel は CUDASIM で scramble する既知アーティファクト(exp180/184)ゆえ**値は当てにしない**。
2. **★提出 NB の numba-fallback = exp219 numba NB と bit 一致**(max|Δ|=0.0, 14151 行)= GPU 版の blend 組立が
   numba 本線と完全一致(GPU では PF の値だけ RNG で変わる)。
3. **★CV harness の rescue-OOF 式が numba Gram(per_well10.csv)で 9.5710(λ=0)/9.3519(λ=0.35)/argmin λ=0.35 を
   厳密再現** = λ サーチのロジック正当。
4. ⚠ 小標本(40 井)smoke は λ=0.2/cseg 悪化と出るが **CLAUDE.md 鉄則どおり部分集合は不可信**(773 フルが判断軸)。

## ★GPU 提出実測(Kaggle T4x2, 2026-07-11)= public LB 8.143 / 推論 20分

`submission_exp219_gpu_cseg_anchor_nb.ipynb`(λ=0.40)→ **public LB 8.143 / 推論ちょうど 20 分**。
- **CPU numba 版(LB 8.098, 3-4h)から +0.045**([[exp186-cap-precision-not-the-shift-rng-is]] の numba↔GPU RNG 実現帯 ±0.09 内)
  = **GPU 化自体はスコア非影響**、engine 健全(base=exp181 bit 一致)どおり 8.098±RNG に着地。
- **~10倍高速化を実機で確認**(numba 4 PF ≈6h → GPU ≈20分)= **exp213 統合や更なる PF 級アーム追加の計算余地を確保**(本来の目的達成)。
- LB 差 +0.045 は base の RNG シフト(+0.09)を GPU cseg の −0.13 が一部相殺した結果と整合。**PF系は CPU 8.098 が最良、GPU 8.143 が僅差2番手**。

## ★GPU CV 実測(Kaggle T4x2, 773 井, 2026-07-11)

`submission_exp219_gpu_cv_nb.ipynb` 実測(PF precompute 1039s ≈ 17分 / 4 arm batched):

- **engine 健全性 = 確定**: `base pooled = 10.8123`(**exp181 GPU base と完全一致**)。`cseg = 10.5511`(numba 10.6820 より −0.13
  = f32 cap120 の thin-tail clip + RNG 実現差, 健全範囲)/ `selector_decorr = 10.1420`(numba 10.0835 +0.058)。
- **① anchor-only λ 掃引(UK 交絡なし=clean)**: selector_decorr(λ=0)10.1420 → **λ=0.40 で 9.7822(Δ−0.36)**, plateau 0.375-0.425。
  → **cseg additive を GPU でも確認・argmin λ=0.40**(numba 0.35 から僅か上昇=GPU cseg が強アームゆえ最適混合比↑, 両者 plateau 重複)。
- **② full rescue-OOF λ 掃引**: argmin λ=0.40 で 9.9625(λ=0=exp211 winner 10.2507, Δ−0.288)。
  ⚠**絶対値は numba(9.3519)と比較不可**: CV harness の leak-free UK(`uk_eval` を fold 除外, test 用 group 再割当)が
  numba build_gram9 の exp117 augment(per-well LOO, 既知 group)より**弱く**、rescue が anchor を悪化(10.14→10.25。numba は 10.08→9.57 で改善)。
  **これは CV harness だけの問題で deploy は無関係**(提出 NB は全 train 参照 `uk_eval`=CPU 版 LB8.098 と同一 UK)。**Δ と λ-argmin は有効**。
- **→ 提出 λ = 0.40**(`build_submit_nb.py` の `LAM_CSEG=0.40` 反映済; 0.35 でも plateau 内・差 0.004)。
  GPU deploy の LB は CPU 版 8.098 近辺 ± RNG 見込み(PF arm 健全・blend 組立 bit 一致)。GPU の価値は **deploy 速度**(exp213 統合の計算余地)。

## Kaggle 実行手順(T4x2)

1. **λ 確認 → `submission_exp219_gpu_cv_nb.ipynb`**: Accelerator=GPU T4x2 / Internet Off / コンペデータのみ / Run All。
   - 健全性: `base pooled≈10.81`(exp181 一致)・`persist=15.9099` を確認(出れば engine 健全)。
   - **②full rescue-OOF λ 掃引の argmin/plateau** を読む。numba と同じく **λ≈0.35 plateau** なら確定、
     ずれれば その λ を採用。**実行ログ(.log)を共有 → こちらで λ を確定**。
2. **提出 → `submission_exp219_gpu_cseg_anchor_nb.ipynb`**: 同設定で Run All → `submission.csv`。
   λ を変えるなら env セルの `LAM_CSEG`(既定 0.35)を1箇所直すだけ。
   - 目安: 隠し井 PF 4本 batched ≈ 数分(exp181: 128seed=4分/1本)+ beam/UK。9h に余裕。
   - ★これで exp213 統合や更なるアーム追加の計算余地が確保される(numba 4 PF ≈ 6h → GPU ≈ 20分)。
