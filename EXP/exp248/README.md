# exp248 — full249(exp242)に「強い level 特徴」(exp221系 + geo M2/M3)を足して再学習

> ユーザ依頼: exp247 で UPF-level(生GRマッチPF)は **level 精度が低く**(corr(move,needed)0.37)、
> 重テール井だけ改善し良い井(=public 52)を悪化させ **LB 非転移**(7.474)だった。
> **もっと強い level 特徴を使えば転移するのでは?** 候補は **exp221**(PF亜種 + exp195 救済, PF系 LB 最良 8.040 =
> 生 PF より明確に強い)とその中間出力、および **geo(M2, M3)**。exp242(full249 249特徴)をベースに
> これらを level 特徴として入れて再学習し、CV と推定LB を出す。

## 手法

[exp242](../exp242/README.md) の base249 Xy は canonical(exp034=arms178)順であることを利用し
(exp242 correlate.py が assert 済)、我々のアーム OOF を **位置連結**。18個の level 特徴を追加:

- **exp221系**(全て per-point drift + 主要 arm の per-well level broadcast):
  `f221`(=exp219 winner の UK→exp195 救済), `f221_anchor`(0.65·sel_dc+0.35·cseg), `sel_dc`, `cseg`,
  `uk`, `exp195`(k16), `winner211`(exp211/exp219系), `combined`, `stiff`, `gate`(崩壊 gate g)
- **geo**: `m2_d`, `m3_d`([exp233](../exp233/README.md) 局所線形/回転場)

**parity 検証済**(build_level_feats.py): k16=9.777(exp195 EXACT)/ f221=9.235(exp221)/ winner211=9.579(exp211)/
m2=9.335・m3=9.358。全て canonical well 順一致を assert。

再学習は **full249 出荷レシピ**(LGB lr0.02 8000本 ES200, GroupKFold5, seed42+fold)を verbatim。variant:
`base`(249, 7.877 再現=harness整合)/ `geo` / `e221` / `all`。

**推定LB = exp247 で検証済の best-level-52 代理**(public 52 = full249-favorable = full249 の level が良い井,
[[exp236-public-lb-is-predictable-fixed-52-wells]])で予測: `est_LB = 7.093 + (best52_pooled − full249_best52)`。
exp247 で UPF はこの代理が +0.32 → 実測 LB +0.38 とほぼ一致し検証済。

## 結果 — ★CV は大幅改善(e221 −0.55)だが public は依然 非転移

| variant | 特徴数 | honest CV | level | swing | Δbase | best52代理 | **推定 public LB** |
|---|---:|---:|---:|---:|---:|---:|---:|
| full249(参照) | 249 | 7.877 | 5.834 | 5.293 | — | 2.985 | **7.093**(実測) |
| base(再学習) | 249 | 7.884 | 5.841 | 5.295 | +0.007 | 2.980 | 7.088 |
| geo | 253 | 7.670 | 5.740 | 5.087 | −0.214 | 3.285 | 7.393 |
| **e221** | 263 | **7.337** | 5.434 | 4.931 | **−0.547** | 3.176 | **7.284** |
| all | 267 | 7.407 | 5.503 | 4.958 | −0.477 | 3.319 | 7.427 |

- ★**e221 が最良 CV 7.337(full249 から −0.55)**。geo を足した `all`(7.407)は e221 単体より悪い=**geo は exp221 と冗長**。
- ★**しかし全 variant で public 代理(best52)は full249 より悪化**(e221 +0.19 / geo +0.31 / all +0.33)→
  **推定 public LB 7.28〜7.43 = full249 raw 7.093 より悪い = 依然 非転移**。UPF(実測 7.474)よりはマシだが本質同じ。

## なぜ「強い」exp221 でも public は転移しないか — ★機序

### 1. GBDT が抽出する level 補正の精度は特徴の強弱に依らず ~0.37 で頭打ち

per-well の「GBDT が動かした level 量(move)」と「必要だった補正(needed)」の相関:

| | corr(move,needed) | \|move\| | \|needed\| | 同符号 | level誤差 |
|---|---:|---:|---:|---:|---:|
| UPF(exp247) | 0.369 | 1.19 | 3.95 | 63% | 5.834→5.484 |
| **e221(exp248)** | **0.377** | 1.52 | 3.95 | 62% | 5.834→**5.434** |

★ **exp221 は standalone では生 PF より遥かに強い(9.24 vs ~9.6, LB8.040)のに、full249 の特徴として食わせると
GBDT が引き出す level 補正の精度は UPF と ほぼ同じ 0.377**。move は needed を大きく undershoot(1.5≪4.0ft)、
37% は逆符号。→ **律速は level 特徴の品質ではなく、「full249 の井別 level offset(nugget)を補助特徴から
予測する」こと自体の天井**([[exp029-variogram-nugget-sill]]/[[exp228-raw-warp-error-is-level-offset]]/
[[exp153-approximation-formula-ceiling]] の「井別offsetは式回収不能」)。どんなアームを足しても corr≈0.37 の弱い
level 補正しか出せず、これは分散追加ギャンブル([[feedback-thin-tail-is-variance-not-zero-expectation]])。

### 2. exp221 が UPF に勝つ分は level でなく **swing(形状)**

- UPF: level −0.35 / **swing −0.07**(level のみ)→ CV −0.30
- e221: level −0.41 / **swing −0.36**(level+形状)→ CV −0.55

exp221 は full path アームなので GBDT は **形状**を直せる(swing 5.29→4.93)。**CV の上積み(UPF比 −0.24)は
ほぼ全て swing 由来**で、level 補正精度は改善していない。

### 3. public 52 = full249-favorable(既に level が良い井)→ 弱い level 補正は純害

public 52 は full249 の best-level 井(best52=2.985ft)。そこでは直すべき level が無いので、corr0.37 の弱い
level 補正はノイズを乗せるだけ(best52 e221 +0.19)。形状改善が一部相殺して UPF(+0.32)よりマシだが net 悪化。
→ 図 [exp248_transfer.png](exp248_transfer.png)(best-level-k で e221 は best400 で交差)/ [exp248_mechanism.png](exp248_mechanism.png)。

## 結論

1. **ユーザ仮説(強い level 特徴なら public 転移)は否定**。exp221/geo は生 PF/UPF より遥かに強いが、
   **full249 の特徴として食わせた時に GBDT が出す level 補正の精度は corr≈0.37 で頭打ち**(井別 offset nugget の壁)。
   public = full249-favorable なので弱い level 補正は純害 → 推定 LB 7.28〜7.43 = full249 raw 7.093 より悪化。
2. **ただし private/honest CV では e221 は −0.55 の実利**(7.877→7.337)。改善は **level(弱)+ swing(強)** で、
   private 200井は full249-favorable でない(重テール井を含む)ので **private では明確に効く見込み**。
   → **これは public を犠牲に private を取る施策**([[exp236-public-lb-is-predictable-fixed-52-wells]] の逆位相)。
   private 本命(honest CV 判定)としては exp221-as-feature は有望。
3. **public も取りたいなら「良い井を触らない」保守ゲートが必須**。full 再学習は easy 井を perturb するので不可。
   yiyu の scheme2(full249 アンカー堅持 + 崩壊井だけ候補で上書き, LB6.858)型 = 補正を hard 井に限定する設計が筋。
4. **単純な blend アンカーとしては UPF 無し full249 が依然安全**(exp247 と同じ)。exp221 を足すなら
   **full retrain でなく、崩壊 gate で hard 井限定の補正**として入れること。

## 生成物

| ファイル | 内容 |
|---|---|
| `build_level_feats.py` | exp221系+geo の level 特徴を canonical 順で組立(parity 検証) → `artifacts/level_feats.parquet` |
| `run.py` | 4 variant を full249 レシピで再学習 → `artifacts/cv_variants.csv` / `oof_variants.npz` |
| `diag.py` | best-level-52 代理で推定LB → `artifacts/transfer_est_lb.csv` / `exp248_transfer.png` |
| `plot_mechanism.py` | UPF vs e221 の level/swing/corr 分解 → `exp248_mechanism.png` |
