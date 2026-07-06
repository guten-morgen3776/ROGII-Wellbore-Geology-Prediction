# exp184 — PF 亜種(base/t8/combined/kde)GPU batched CV

## 目的
[exp160]/[exp166] で扱った PF 亜種3種を **[exp180](../exp180/) の GPU batched base**(fused kernel, 128 seed/512 particle)
で honest 773 CV 計測する。exp166 は numba(CPU, 500粒子)で測ったので、GPU 高速版で測り直す(反復を4分に短縮)。

| 亜種 | 変える軸 | 内容 | exp166 numba CV(500粒子) |
|---|---|---|---|
| **base** | — | gaussian 尤度・型井参照・gauss-momentum 提案 | **10.7248** |
| **t8** | 尤度 kernel | Student-t `(1+d²/8)^(-4.5)`(誤mode collapse 抑制) | **10.6324** |
| **combined** | 尤度 参照 | 自ビルド×型井 ramp `eg=w·GR_build+(1-w)·GR_tw`(w=clip(1-d/2400)) | **10.5195** |
| **kde** | 提案分布 | データ学習 heavy-tail dip innovation(leave-one-fold-out bank) | **10.6930** |

seed=128 / particle=512 / scale=5 固定。base 以外は各1軸のみ変更(exp166 と同枠組み)。

## 手法(exp166 の3軸を GPU batched に忠実移植)
- `build_variant_engine(variant)`: 3軸を **closure 定数**で焼き込んだ per-well + batched カーネルを生成([exp180](../exp180/)
  の kernel に追加):
  - **KERNEL**: 0 gaussian `exp(-0.5·min(d²,cap))` / 1 Student-t `(1+d²/8)^(-4.5)`
  - **REF**: 0 型井 grid / 1 combined(型井 grid と自ビルド grid を w_steps で blend、[a0,a1] 内かつ w>0 のみ)
  - **PROP**: 0 gauss-momentum / 1 KDE-bank(`rate=mom·rate+innov[rand]`, clip[rlo,rhi])
- prep:
  - **combined build_setup**(自ビルド grid + 距離 ramp): 傾斜≥85°の水平部より前=build 区間の known-only GR で grid、
    eval点ごと `w=clip(1-d_min/2400)`。leak-free。
  - **kde bank**(exp149 protocol): 5-fold(i%5)・**leave-one-fold-out** で dip innovation を KDE(Scott/2)200k resample、
    train から自己完結再構築。faults 不要(deployed kde は innov/mom/rate_lo,hi のみ使用)。
- 安全網 = batched⇔per-well **parity gate**(median|Δ|>30ft で per-well fallback=誤値を出さない)。

## 検証(prep は BIT-MATCH、GPU カーネルは Kaggle で照合)
- **combined build_setup = exp166 と BIT-MATCH**(`validate_prep.py`: max|Δw_steps|=0 / max|Δggb|=0、4井)。
- **kde bank = exp149 dist_banks.npz と一致**(innov mean/std/p1/p99 一致、mom/rate_lo/rate_hi Δ=0、fold 割当一致)。
- **base カーネルは exp180 GPU batched と byte 一致**(`_dbg` で確認)、t8/combined/kde 軸は exp166 pf_engine の忠実移植(コードレビュー済)。
- **★GPU 亜種カーネルはローカル CUDASIM で検証不可**: runtime-built kernel が simulator で scramble する既知アーティファクト
  ([exp180](../exp180/) の batched と同種。**byte 一致の pf_cuda カーネルは sane・私の runtime kernel は同一 process で scramble**
  =CUDASIM per-kernel-object 固有で **コードバグでない**、実 T4 の NVVM は無害)。→ 検証は上記 prep bit-match + base byte一致 +
  **Kaggle CV を exp166 実測値と照合**(下記)で行う。notebook 非GPU部(prep/bank/engine定義)は CUDASIM で完走確認済。

## ファイル
- `pf_variants_gpu.py` … GPU 亜種エンジン(`build_variant_engine`: per-well + batched, 3軸)。
- `pf_variants_prep.py` … combined build_setup + kde bank(exp166/exp149 と BIT-MATCH)。
- `build_variants_nb.py` → **`submission_exp184_variants_nb.ipynb`**(自己完結ノート、上記を埋め込み)。
- `validate_prep.py` … prep が原典と一致するか検証(BIT-MATCH 済)。`test_nb184_prep.py` … 非GPU部 CUDASIM 完走確認。

## Kaggle 実行手順(T4x2)
1. アップ → **Accelerator = GPU T4 x2**、コンペデータのみ attach、Run All。
2. cell5 で kde bank 構築 → prep(773井)。cell6 で **base/t8/combined/kde の CV** + gate + exp166 との Δ が出る。
3. **★判定**: 各亜種の GPU CV が **exp166 numba CV(base10.72/t8 10.63/combined 10.52/kde 10.69)と seed 実現帯
   ±0.2〜0.35ft(+512 vs 500 粒子差)内**なら移植正しい。**base が ~10.7〜10.9 に出れば engine 健全**(最優先チェック)。
4. cell7 が `exp184_variants.png` を保存。**実行ログ(.log)を共有 → こちらで照合**。
- 目安時間: kde bank ~1-2分 + 4亜種 × ~4分(batched) = ~20分。

## 結果(Kaggle T4x2, seed128/particle512, batched)

| 亜種 | GPU CV(512粒子) | exp166 numba(500粒子) | Δ | gate median\|Δ\| | time |
|---|---|---|---|---|---|
| base | **10.8123** | 10.7248 | +0.0875 | 0.15ft→batched | 237.8s |
| **t8** | **10.6047** | 10.6324 | −0.0277 | 0.19ft→batched | 386.2s |
| **combined** | **10.6276** | 10.5195 | +0.1081 | 0.19ft→batched | 271.9s |
| kde | **10.7092** | 10.6930 | +0.0162 | 0.29ft→batched | 262.5s |

### 判定 = ✅ GPU 移植は忠実(4亜種すべて exp166 numba と一致)
- **全亜種 Δ が seed 実現帯 ±0.2〜0.35ft(+512 vs 500 粒子差)内**(max|Δ|=combined +0.108)。3軸(KERNEL/REF/PROP)の GPU 移植は正しい。
- **★engine 健全性(最優先)= 確定**: `base=10.8123` は **[exp181](../exp181/) の seed128 base(10.8123)と完全一致**。variant notebook の base 経路が exp181 GPU batched と **bit 一致**で、亜種カーネルの土台が健全と裏付け(CUDASIM で検証できなかった穴を Kaggle 実測で埋めた)。
- gate は全亜種 median|batched−perwell|=0.15〜0.29ft(≪30ft threshold)で **PASS→batched**=誤値なし。

### 亜種の順位(exp166 と整合)
- GPU: **t8(10.60)≈combined(10.63) < kde(10.71) < base(10.81)** 。numba: combined(10.52)<t8(10.63)<kde(10.69)<base(10.72)。
- **3亜種すべて base を ~0.1〜0.2ft 改善**、t8/combined が最強2つ・kde は marginal(+0.10)=**exp166 と同じ結論**。t8↔combined の入替は両者ノイズ帯内(GPU で 10.60 vs 10.63)の見かけ。

### ★ただし全て thin-tail(LB 非転移予想)
- これらの改善(~0.1〜0.2ft)は **[exp135] 重テール(発散井支配)の範囲外の易井側 gain**=過去実測で **LB 非転移**が確定している路線:
  combined=[exp132] LB 改善せず / t8=[exp159] thin-tail / ramp=[exp133] LB 改善せず。CV 上の亜種優劣は本物だが **private 期待値(=honest CV pooled)を動かすレバーではない**。
- **実効レバーは相変わらず発散井 rescue**([exp168] gate / [exp169] PF×UK rescue=異手法 blend のみ LB 転移実績)。本 exp は「揃った GPU base で亜種を測り直す第一段」で、組み合わせ(blend/gate)は扱わない。

**位置づけ**: exp166 の GPU 高速再測。移植の忠実性を確定(base=exp181 bit一致)し、亜種 CV 序列(t8≈combined>kde>base)を再現。次段の組み合わせは exp168/169 路線。
