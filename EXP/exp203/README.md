# exp203 — stiff 相手に seed decorrelation を追加すると blend 利得は伸びるか

## 動機

[[exp201]] で writeup の decorrelated PF ensemble を 773 フルで再現(base 10.7248 →
blend 10.5480, −0.177ft)。その stiff 相手は **base と同 seed**(SeedSequence 12345)で
process noise スケールだけを変えた忠実版で、誤差相関 corr=0.88 だった。

ユーザの問い: **stiff の seed も base と変えれば(seed decorrelation を追加)corr が
さらに下がり、blend 利得は伸びるか?** decorrelation ↑ = 分散相殺 ↑ の期待。

ただし stiff は persistence 寄りに**バイアス**した推定器なので、seed を変えても bias は
不変・variance だけ独立化する。bias-variance のトレードオフで利得が伸びるとは限らない
(exp201 の decorrelation 図でも、corr を下げる方向=pn を下げる方向は利得を**減らした**。
seed で corr を下げるのが pn で下げるのと違う効き方をするかが本 exp の争点)。

## 手法(exp201 資産を再利用)

- base = exp201 の pn1.0/seed12345(= exp160 正準, CV 10.7248)。**blend の相手を差し替えて比較**。
- stiff = pn0.7(exp201 の勝ち stiffness)固定。**seed_root だけを変える**:
  - **A. stiff_same**(pn0.7, seed12345) … exp201 = process-noise decorr のみ 【基準】
  - **B. stiff_s777**(pn0.7, seed777) … process-noise + seed decorr ★本命
  - **C. stiff_s2024**(pn0.7, seed2024) … 同上・別 seed(安定性確認)
  - **D. base_s777**(pn1.0, seed777) … 対照: 純 seed decorr のみ(dynamics 不変)
  - **E. stiff seed 平均**(A,B の平均を相手に) … seed 平均で stiff の MC 分散も削減
- 全構成を base(seed12345)と 2-way 凸ブレンドし、w_base∈[0.40,1.0] 掃引で最良 pooled を比較。
- 判定は 773 フル。persist=15.9099 で集計健全性検算。A vs B の利得差は well 単位 bootstrap で有意性評価。
- pf エンジンは exp201 `pf_numba_pn.py`(`seed_root` 対応済, pn=1.0/seed12345 で exp160 bit 一致)。

## ファイル

- `run773_seed.py` … 新規構成(B,C,D)を 773 で走らせ `seed_cache.npz` に保存(A は exp201 cache 再利用)。
- `analyze_seed.py` … exp201 cache + exp203 cache を突き合わせ、corr・重み掃引・bootstrap・作図。

## 結果(773 フル, 128 seed, 4303s)

アンカー一致: persist=**15.9099**✓, base=**10.7248**✓。base@777=10.8308(seed 違いで
±0.1 は seed 実現ノイズ[[exp181]])。

| 構成 | 相手単体 | 誤差相関 corr | 最適 w_base | 最良 pooled | Δbase |
|---|---|---|---|---|---|
| **A. stiff_same** (pn0.7, seed12345) | 11.0844 | **0.8800** | 0.65 | 10.5480 | **−0.1768** |
| **B. stiff_s777** (pn0.7, seed777) | 11.0481 | **0.8922** | 0.65 | 10.5660 | −0.1589 |
| C. stiff_s2024 (pn0.7, seed2024) | 11.0104 | 0.8859 | 0.60 | 10.5369 | −0.1880 |
| D. base_s777 (純 seed decorr 対照) | 10.8308 | **0.9660** | 0.65 | 10.6784 | −0.0464 |
| E. stiff seed 平均 (A,B)/2 | — | 0.8935 | 0.60 | 10.5433 | −0.1816 |

bootstrap A(同seed) vs B(別seed): B−A pooled Δ mean **+0.0178** 95%CI[−0.067,+0.106]
**P(別seed が良)=0.344** = 有意差なし。

### ★答え: NO — seed を変えても corr は下がらず、blend 利得は伸びない

- **seed decorrelation は誤差相関を下げない**。stiff の seed を変えても corr は A0.880 /
  B0.892 / C0.886 と **~0.88 の床に張り付く**(むしろ B は僅かに上昇)。純 seed 対照 D は
  base 同士(dynamics 同一)で **corr 0.966** = 2 つの別 seed run の誤差は 96.6% 相関。
  → **seed(RNG 実現)は誤差のわずか ~3.4% しか説明しない**。
- 利得も伸びない。A(−0.177)/B(−0.159)/C(−0.188) の散らばりは decorrelation で説明されず
  (corr は全て ~0.88)、**単なる ±0.02 の seed 実現ノイズ**([[exp181]]/[[exp184]] の重テール draw)。
  bootstrap でも別 seed が良い確率 0.344 = 五分五分未満。
- 純 seed decorr(D)は corr 0.966 → 利得 −0.046 のみ = 実効 seed 倍増による尾のわずかな
  分散削減([[exp181]]「seed 増は CV 非改善」の尾救済成分)。

### 機序: corr の床は「共有された問題構造」が決めており RNG では割れない

base と stiff の誤差が相関するのは**共有 RNG のせいではなく、共有された決定論的構造**の
せい: 同一 PS アンカー・同一 GR・**井別 level offset(既約 nugget, [[exp029]]/[[exp153]])**。
このバイアス成分は seed 不変なので、seed を変えても誤差は decorrelate しない。
唯一 corr を 0.966→0.88 に下げられたのは **dynamics(process noise スケール)を変えた
とき**([[exp201]])であり、それは既に pn=0.7 で飽和。

## 結論

- **NO-GO: stiff 相手への seed decorrelation 追加は無効**。corr は ~0.88 の床(共有 nugget
  構造由来)から seed では動かず、blend 利得も exp201 の −0.177 を超えない(A/B/C の差は
  seed 実現ノイズ ±0.02)。→ **[[exp201]] の同 seed・process-noise decorr 版が最善で確定**、
  提出ノートもそれを採用済みで正しい。
- decorrelation の効くレバーは **dynamics の差(process noise スケール)だけ**で、それは既に
  飽和。RNG 実現差は誤差の ~3.4% しか占めず、分散削減の追加余地はない([[exp181]] と整合)。
- 図: `seed_blend_sweep.png`(A〜E 重み掃引, A/B/C/E がほぼ重なる) /
  `corr_vs_gain.png`(A/B/C/E が corr~0.88 に密集, D のみ 0.966)。