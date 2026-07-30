# exp288 — geo_v5na に yiyu arm D の `cons_*`(4経路の median + 符号一致)を足す

> ユーザ依頼(2026-07-30): [exp276](../exp276/README.md) の ModelB **geo_v5na(411列)**
> — [exp287](../exp287/README.md) がこれを4アームブレンドの1本目として使っている —
> をベースに、yiyu arm D の **`cons_*` の median + 符号一致を4経路(sg / warp_sg / hmm_sg / sdf_sg)で作って**
> 追加し、CV を比較する。
>
> ★**スコアの帰属を混同しないこと**:
> **geo_v5na 単体** = 773 CV **6.7735** / public LB **5.939**。
> **public LB 5.822(team 最良)は [exp287](../exp287/README.md) の4アーム線形ブレンド**
> (geo_v5na + WARP + HMM + CNN-SDF、CV 6.4932)の値で、geo_v5na 単体の値ではない。
> 本 exp が動かすのは **geo_v5na 側(= ブレンドの1本目)だけ**なので、
> 比較の基準は **6.7735** であって 6.4932 ではない。

```bash
VENV=EXP/exp008/.venv/bin/python
$VENV EXP/exp288/build_cons_features.py    # 11列を生成 + 重複検定(数分)
$VENV EXP/exp288/train_cons.py --variant msign   # 415列 (~30分)
$VENV EXP/exp288/train_cons.py --variant msr     # 418列 (~30分)
$VENV EXP/exp288/train_cons.py --variant full    # 422列 (~30分)
$VENV EXP/exp288/evaluate.py
$VENV EXP/exp288/plot_results.py
```

---

## 0. 結論 — **NO-GO**

1. ★**3変種すべて悪化**。geo_v5na 6.7735 → msign **6.8013(+0.028)** / msr **6.7970(+0.024)** /
   full **6.8147(+0.041)**。いずれも [[exp282-redundancy-pruning-is-pure-noise]] の
   MDE 0.0132 を超えており、「効かない」ではなく**わずかに害**。
2. ★**ブレンドにも救済されない**。事前登録 P7 で測ったところ、単体の劣化が
   [exp287](../exp287/README.md) の4アームブレンドへ **msign 89% / full 55% 転移**し、
   6.4932 → 6.5180 / 6.5160 に悪化。SDF との残差相関も 0.7418 → 0.7433 で**脱相関も増えていない**。
   [exp287](../exp287/README.md) の savgol(単体は良いのにブレンドで逆転)の**逆パターンは起きなかった**。
3. ★★**gain と価値の乖離を最も鮮明に示す例になった**。`cons_all_median` は
   **gain 5.30% で全 415列中 5位**(木が最重要級に使う)なのに、CV は +0.028 **悪化**。
   [[exp283-attribute-by-control-not-gain]]「gain で帰属するな」の決定的な再実証。
   → **D 内で `cons_*` が gain 43% を占めていたのは、D の中で価値がその族にあった証明ではない**。
4. ★**符号一致は完全な死列**。`cons_sign_agree` gain **0.00%** / `cons_sign_positive_count` **0.02%**。
   D の 15列のうち我々の土台で木が使ったのは median 2列だけ。
5. ⚠️ **ただし悪化の機序は「特徴が悪い」ではなく early stopping の可能性が高い**。
   msign は **fold0/1/2 で改善**(−0.061 / −0.034 / −0.026)しているのに fold3/4 が全部食っている
   (+0.129 / +0.104)。そして **fold3 の `best_iteration` が 1261 → 385 に崩壊**した
   (msr では 1254 のまま維持され fold3 の劣化も +0.025 に留まる)。
   [[warp-early-stopping-kills-hard-folds]] と同型で、[[exp282]] の
   「セル間分散の 62% は fold3(0-indexed)が持つ」とも整合する。
   → **「cons_* に情報が無い」と断定はできない**。断定するには固定 iteration 数での再測が必要(§7-4)。

**判定**: 現行の early-stopping プロトコルの下では **採用しない**。
[exp286](../exp286/README.md) が指した「D との差 0.148 の主因は A2 `cons_*`」という見立ては、
**少なくとも「median と符号一致を足す」形では回収できない**。

![exp288 結果](exp288_cons_transplant.png)

---

**以下 §1-§5 は実行前に書いた設計と事前登録した予測。書き換えていない。**

---

## 1. 動機([exp286](../exp286/README.md) の特徴差分解析から)

D(354列)と geo_v5na(411列)は **full249 249列が集合も順序も完全一致**で、差分は綺麗に切れる。
両者はどちらも「経路を集約する層」を持つのに、**設計が違う**:

| | D の `cons_*`(15列, D内 gain **43.0%**) | geo_v5na の `blend_*`/`src_stack_*`(13列, gain 8.3%) |
|---|---|---|
| 集約の対象 | **4経路だけ** | **11〜13の異種ソース**(sg/warp_sg/hmm_sg/sdf_sg + memb + pf + beam + sc + 生アーム) |
| **median** | ✅ `cons_all_median` は **D 最強列(単体 gain 31.5%)** | ❌ **1列も無い** |
| **符号一致** | ✅ `cons_sign_agree` / `cons_sign_positive_count` | ❌ **1列も無い** |
| mean/std/range | ✅ | ✅(異種混合で薄まる) |

→ **median と符号一致は我々に等価物が本当に存在しない**。ここが最も安い未試行の軸。

## 2. 移植の定義(D のコードに忠実)

出所: [a2_deploy.py:137-162](../../yiyu_/ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729/code/a2_deploy/a2_deploy.py)。
D の 4経路スロットを我々の4経路に対応させる:

| D のスロット | D の中身 | 本 exp の対応 |
|---|---|---|
| `paths[:,0]`(= anchor 役) | full249 | **`sg_prop_d`**(exp249 anchor の sg pass) |
| `paths[:,1]` | WARP | `warp_sg_prop_d` |
| `paths[:,2]` | HMM | `hmm_sg_prop_d` |
| `paths[:,3]` | **STRIDE** | **`sdf_sg_prop_d`**(我々の4本目は SDF) |

`whs` = slot 1..3(D では WARP/HMM/STRIDE、本 exp では WARP/HMM/SDF)。

### 生成する 11列(D の 15列から**既存の重複4列を除いたもの**)

```
cons_whs_mean        = mean(warp_sg, hmm_sg, sdf_sg)
cons_whs_median      = median(同3本)                      ★median
cons_whs_std         = std(同3本)
cons_whs_range       = max−min(同3本)
cons_all_median      = median(sg, warp_sg, hmm_sg, sdf_sg) ★median
cons_all_std         = std(同4本)
cons_all_range       = max−min(同4本)
cons_whs_minus_sgbase = cons_whs_median − sg_prop_d        ※D も median を使う(mean ではない)
cons_all_minus_sgbase = cons_all_median − sg_prop_d
cons_sign_positive_count = (4本のうち drift>0 の本数)       ★符号
cons_sign_agree      = (|Σ sign| == 4) ? 1 : 0             ★符号
```

### ★除外した重複4列(生成時に数値で検定する)

| D の列 | v5na の既存列 | 判定 |
|---|---|---|
| `cons_all_mean` | `blend_quad_sg_d` = mean(sg,warp_sg,hmm_sg,sdf_sg) | **完全同一** |
| `cons_warp_minus_hmm` | `warp_sg_minus_hmm_sg` | **完全同一** |
| `cons_warp_minus_stride` | `warp_sg_minus_sdf_sg` | **完全同一** |
| `cons_hmm_minus_stride` | `hmm_sg_minus_sdf_sg` | **完全同一** |

[[exp282-redundancy-pruning-is-pure-noise]] の `dup` 効果(双子は軸の当選確率を 0.60→0.84 に上げ、
除去すると swing −0.011)があるので、重複列は**足さない**。
★「重複だと思っていたが違った」を防ぐため、[build_cons_features.py](build_cons_features.py) は
**4列すべてを実際に生成して既存列と `max|Δ|` を取り**、閾値を超えたら異常終了する。

## 3. variant 設計(要因計画)

`full = msign + msr` の和になっているので、**加算性を検定できる**。

| tag | 列数 | 追加する列 | 答える問い |
|---|---:|---|---|
| V0 `geo_v5na`(既存) | 411 | — | **参照 = 単体 CV 6.7735**(単体 public LB 5.939) |
| **B** `msign` | **415** | median 2 + 符号 2 | ★**ユーザ仮説の最小形**。「median と符号一致が本当に効くか」 |
| **C** `msr` | **418** | mean/std/range 5 + minus 2 | ★**対照**。「4経路だけに絞った統計」の効果を median/符号から切り離す |
| **A** `full` | **422** | 上記 11列すべて | 加算的か / 交互作用があるか |

すべて **exp276 train_modelb.py を 1バイトも変えずに呼ぶ**(列追加は wrapper 側で `build_matrix` を包む)。
fold = [exp276/foldmap_geo.json](../exp276/foldmap_geo.json)、seed=42、LGB ハイパラ既定、n_splits=5。

## 4. 検証ゲート

1. **再現ゲート**: 追加列ゼロで走らせたとき geo_v5na の OOF と **max|Δ|=0**(= wrapper が既存経路を汚していない)。
   → `--variant none` で確認する。
2. **重複検定**: §2 の4列が既存列と一致すること(上述)。
3. **リーク検定**: 追加11列と target の相関が |ρ| < 0.8(経路の集約なので当然だが機械的に確認)。
4. **行順ゲート**: sidecar の行数一致 + `sg_base_d ≈ public_lgb_base_d`(exp276 の既存ゲートがそのまま働く)。
5. **列数ゲート**: `--expect-cols` で 415/418/422 を強制。

## 5. 事前登録した予測(★実行前に書いた。書き換えない)

- **P1**: **B(median+符号)の効果は −0.02 未満**、つまり測定限界近傍。
  根拠: [exp286](../exp286/README.md) で「再構築した集約5列は gain 26.8% を取ったのに RMSE は +0.009 で動かなかった」。
  D 内 gain 43% は [[exp283-attribute-by-control-not-gain]] の帰属の罠である可能性が高い。
- **P2**: **C(4経路だけの mean/std/range)も −0.02 未満**。src_stack の異種混合版が既にあるため。
- **P3**: **A ≈ B + C(加算的)**。交互作用は無い。
- **P4**: ★**gain は大きく出る**(追加列が上位 10 に入る)が **RMSE は動かない**、という
  exp286 と同じパターンになる。gain と価値の乖離を再確認する形。
- **P5**: seed 1本で判定する。[[exp282]] の σ_run 0.0188 / MDE 0.0132 に対し、
  期待効果が MDE 未満なら **「動かなかった」以上のことは言えない**と最初から認める。
  有意差が出た場合のみ 3seed に拡張する。
- **P6**: ★仮に CV が改善しても **public LB への転移は期待しない**。
  [exp287](../exp287/README.md) で転移率 42% が出たのは「ModelB を1アーム化する」という**最終段の構造変更**で、
  本 exp は [[exp285-arm-gain-transfer-decays-by-exposure-layer]] の言う
  「411列スタックへの列追加」= 転移率 7% の階層。
- **P7**: ★**評価は2段で見る**。(a) geo_v5na 単体 CV(6.7735 起点)が動くか、
  (b) 動いた場合に [exp287](../exp287/README.md) の4アームブレンド(6.4932 起点)へ何%残るか。
  [[exp285]] の階層(アーム単体 → 線形 27% → GBDT スタック 7%)からすると、
  **(a) の改善が (b) にそのまま乗ることはない**。提出可否は (b) で判断する。

## 6. 結果

### 6-1. pooled CV(773井 honest / geo_kmeans 5fold / seed42 / 各 15-20分)

| variant | 列数 | CV | level | swing | Δ vs none |
|---|---:|---:|---:|---:|---:|
| `none`(再現ゲート) | 411 | **6.773527** | 4.8653 | 4.7127 | — |
| **B `msign`** | 415 | **6.801252** | 4.8777 | 4.7398 | **+0.0277** |
| **C `msr`** | 418 | **6.797033** | 4.8779 | 4.7335 | **+0.0235** |
| **A `full`** | 422 | **6.814734** | 4.8887 | 4.7478 | **+0.0412** |

**★ゲート1 PASS**: `none` は exp276 geo_v5na と **max|Δ| = 0.000e+00**。
= wrapper は既存経路を1ビットも汚しておらず、基準 6.7735 は正しく再現できている。

加算性(事前登録 P3): msign +0.0277 + msr +0.0235 = +0.0512 に対し full は **+0.0412**。
**やや劣加算**(−0.010)で、11列を同時に足すと互いに食い合う。

### 6-2. fold別Δ(vs none)と `best_iteration`

| fold | none の iter | `msign` Δ | `msr` Δ | `full` Δ | msign の iter |
|---:|---:|---:|---:|---:|---:|
| 0 | 362 | **−0.061** | +0.021 | +0.002 | 349 |
| 1 | 168 | **−0.034** | **−0.039** | **−0.035** | 146 |
| 2 | 189 | **−0.026** | +0.049 | **−0.017** | 183 |
| **3** | **1261** | **+0.129** | +0.025 | +0.076 | **385** ★崩壊 |
| 4 | 200 | +0.104 | +0.059 | +0.157 | 232 |

★**msign は 3/5 fold で改善している**。pooled が悪化するのは fold3/4 のせいで、
特に **fold3 の best_iteration が 1261 → 385 に落ちた**のが決定的。
`msr` は fold3 の iter を 1254 と維持し、fold3 の劣化も +0.025 に留まっている。

### 6-3. gain と価値の乖離

| variant | `cons_*` 合計 gain | 最上位列 | 全体順位 |
|---|---:|---|---|
| `msign` | **7.66%** | `cons_all_median` 5.30% | **5位 / 415** |
| `msr` | 2.52% | `cons_whs_mean` 2.32% | 7位 / 418 |
| `full` | **8.53%** | `cons_all_median` 5.35% | **4位 / 422** |

死列: `cons_sign_agree` **0.00%** / `cons_sign_positive_count` **0.02%** /
`cons_*_std` `cons_*_range` `cons_*_minus_sgbase` はいずれも 0.06% 以下。

### 6-4. ブレンド転移(事前登録 P7)

ModelB だけ差し替え、WARP / HMM / SDF(`e284_avg_argmin_sg`)と後処理は exp287 の P3 と同一。

| ModelB | 単体 CV | Δ単体 | ブレンド CV | Δブレンド | 転移率 | corr(res_mb, res_sdf) |
|---|---:|---:|---:|---:|---:|---:|
| `none` | 6.7735 | — | **6.4932** | — | — | 0.7418 |
| `msign` | 6.8013 | +0.0277 | 6.5180 | +0.0248 | **89%** | 0.7433 |
| `msr` | 6.7970 | +0.0235 | 6.4962 | +0.0030 | 13% | 0.7411 |
| `full` | 6.8147 | +0.0412 | 6.5160 | +0.0227 | 55% | 0.7413 |

**劣化はブレンドでも消えない**(msign で 89% 転移)。残差相関も動かないので**脱相関も増えていない**。

### 6-5. ゲート結果

| ゲート | 結果 |
|---|---|
| 1. 再現(`none` vs geo_v5na) | **max\|Δ\| = 0.000e+00 PASS** |
| 2. 重複検定(4列) | `cons_all_mean`↔`blend_quad_sg_d` ほか **4/4 が max\|Δ\| = 0** → 除外は正しかった |
| 3. leak(集約列の target 相関) | 既存の同型集約 `blend_quad_sg_d` 0.8731 vs `cons_all_median` 0.8766(+0.0035)PASS |
| 4. 行順・anchor 整合 | exp276 の既存ゲートが 5/5 max\|Δ\|=0 |
| 5. 列数 | 415 / 418 / 422 を `--expect-cols` で強制 |

★**ゲート3 は閾値を2回間違えた**。経緯は [build_cons_features.py](build_cons_features.py) にコメントで固定:
(誤1)「|ρ| < 0.8」→ 追加列は honest OOF 経路の集約なので 0.87 相関は当然。
(誤2)「入力経路の max |ρ| を超えたら異常」→ **これも誤り**。平均/中央値はノイズを減らすので
集約は個々の入力より target と強く相関する(アンサンブルの原理そのもの)。
(正)参照は **同じ4経路の平均である既存列 `blend_quad_sg_d`**。

### 6-6. 事前登録した予測の判定

| 予測 | 判定 | 実測 |
|---|---|---|
| **P1** msign の効果は −0.02 未満 | ✅ **的中**(方向) | 改善どころか **+0.028 悪化** |
| **P2** msr も −0.02 未満 | ✅ **的中** | +0.024 悪化 |
| **P3** A ≈ B + C(加算的) | 🟡 **概ね的中** | +0.0512 予想 vs 実測 +0.0412(劣加算 −0.010) |
| **P4** gain は大きいが RMSE は動かない | ✅ **的中(むしろ強く)** | gain 5位/415 なのに +0.028 悪化 |
| **P5** 単一 seed で判定 | ✅ | 効果は MDE 超だが σ_run の ~1.5倍なので §7-4 の留保つき |
| **P6** LB 転移は期待しない | — | CV が悪化したので提出せず(検証不要) |
| **P7** 2段で見る | ✅ **実施** | 劣化が 89% ブレンドへ転移。救済なし |

## 7. 考察

### 7-1. 「D で gain 43% だった族」を移植しても効かない

[exp286](../exp286/README.md) の特徴差分解析で `cons_*` は「D の gain 43% を占め、我々に median と
符号一致の等価物が1列も無い」最有力候補だった。実測すると **木は確かに median を最重要級に使う
(5位/415、gain 5.3%)のに、RMSE は改善しない**。これは exp286 の再構築 penta 族
(gain 26.8% を取って RMSE +0.009)と同じパターンで、**2例目**になる。

一般則として言えるのは: **他人のモデルの gain シェアは移植先の価値を予測しない**。
gain は「木がその列で分割したがるか」しか測っておらず、相関列の間で恣意的に配分される
([[exp283-attribute-by-control-not-gain]])。移植候補の優先順位を gain で決めてはいけない。

### 7-2. なぜ median が効かないのか

我々の土台には既に **`blend_quad_sg_d` = 同じ4経路の平均**がある(gain 6.9%、v5na 4位)。
median と mean の target 相関は 0.8766 vs 0.8731 で **差 0.0035**。
4本しかない経路の mean と median は、外れ値が1本混じったときにしか分岐しない。
D 側で median が強かったのは、D の4経路が **full249 / WARP / HMM / STRIDE** で、
**STRIDE が時々大きく外れる**構成だったからではないか(我々の4本目は SDF で単体 7.49 と強い)。
= **同じ統計量でも、入力の顔ぶれが違えば価値が変わる**。

### 7-3. 符号一致が死列だった理由

`cons_sign_agree` は「4経路の drift の符号が全一致か」の 0/1。gain **0.00%**。
TVT は評価ゾーンでほぼ一定で drift の符号は井単位でほぼ決まるため、
この列は**井レベルでほぼ定数**になり、行レベルの分割に使えない。
D 側でも `cons_sign_agree` は gain 上位に入っていない(`cons_sign_positive_count` が 0.82%)。
**「D にあって我々に無い」だけでは移植価値の根拠にならない**という例。

### 7-4. ★残っている交絡 — early stopping(次にやるならここ)

pooled の悪化 +0.028 の内訳は fold3 +0.129 / fold4 +0.104 に対し fold0-2 は **−0.061 / −0.034 / −0.026**。
そして **fold3 の best_iteration が 1261 → 385 に崩壊**している。
[[warp-early-stopping-kills-hard-folds]] と同型で、[[exp282]] の「fold3 がセル間分散の 62%」とも合う。

つまり現在の測定は **「cons_* の情報価値」と「early stopping の不安定性」が交絡している**。
切り分けるには **全 fold で n_estimators を固定**(例: none の best_iter を採用、または一律 1300 + 早期停止なし)して
再測する必要がある。1変種 30-40分 × 2(none/msign)= 約80分。
それでも改善しなければ「情報として無い」と結論できる。
**ただし優先度は低い**: 仮に fold0-2 の改善が全 fold で出たとしても pooled は −0.04 程度で、
ブレンド転移(msr の 13%〜msign の 89%)を通すと最終 CV への寄与は不確実。
[exp286](../exp286/README.md) が示した残る候補(**FG2 26列 / UPF 10列**)の方が独立な情報源で期待値が高い。
