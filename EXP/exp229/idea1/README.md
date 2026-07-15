# exp229 idea1 — 案1: クロップ再アンカー整合修正

## 🔴 結論: **案1 は両変種とも全軸 NO-GO。かつ「under-warp = 教師の汚染」仮説は反証された。**

| 判定軸 | exp207 base | 案1-A `both` | 案1 `ruler`(交絡なし本命)|
|---|---|---|---|
| standalone honest 773 CV | **11.3089** | 12.0786(+0.770)| 11.9258(+0.617)|
| bootstrap P(改善) | — | 🔴 0.005 | 🔴 0.039 |
| PF 残差 corr | 0.3778 | 0.3862 | 🔴 **0.4237(+0.046)** |
| PF×WARP 2アーム blend Δ | −1.5956 | −1.3128 | −1.2274 |
| ★**本線6アーム drop-in(safe)** | **7.4325** | 7.5200(+0.088)| 🔴 **7.5502(+0.118)** |
| ★ 同(private)| 7.3798 | 7.4912(+0.111)| 7.5190(+0.139)|
| ★ 同(balanced)| 7.4179 | 7.5479(+0.130)| 7.5733(+0.155)|
| bootstrap P(改善) drop-in | — | 0.025 | 🔴 **0.007** |

**交絡のない `ruler` の方が `both` より drop-in が悪い。** 修正は「効かない」のではなく「**逆向きに効く**」。

![summary](fig_idea1_summary.png)

---

## 1. 何を直そうとしたか

exp204 `WARPDataset.__getitem__`([train_warp.py L43-56](../../exp204/train_warp.py))はランダムクロップ後、
target の 0点を **クロップ先頭 `true[s-1]`** に取り直すのに、**特徴とルーラーは PS 基準のまま**渡している。

```
anchor    = true[s-1]                 ← target の 0点はここ
tgt_delta = true[s:e] - anchor
tw_tokens[:,1] = tgrid - last_tvt     ← ruler の 0点は **PS の TVT**(ズレる)
z_rel          = Z    - last_Z        ← level の 0点は **PS の Z**(ズレる)
```

推論は常に s=0(実 PS アンカー)なので、この 0点ズレは**学習サンプルにだけ**発生する。

### 汚染量の実測(`run_idea1.py --mode verify` → `verify.json`)

| 項目 | 実測 |
|---|---|
| クロップされる井 | **757/773 = 97.9%**(eval 点の 99.2%)|
| s=0(実 PS アンカー)が引かれる確率 | **0.081%** → 学習は事実上**一度も実 PS アンカーを見ていない** |
| ruler の 0点ズレ \|true[s-1]−last_tvt\| | 中央 **5.38ft** / p90 19.58 / max 94.54(>5ft が **52.0%**)|
| z_rel の 0点ズレ \|Z[s-1]−last_Z\| | 中央 **31.48ft** / p90 88.88 / max 252.82 |

### 修正(2変種)

クロップ確定後、**生単位で**アンカー基準へ再相対化:

```python
# MODE=both(案1-A)= level 系 2ch
z_rel[i]       -= z_rel[s-1]            #  →  Z[i]  - Z[s-1]
tw_tokens[:,1] -= (true[s-1] - last)    #  →  tgrid - true[s-1]
# MODE=ruler = ruler だけ(z_rel は触らない)
```

`md_since`/`frac`/`dxy`(along-hole 距離軸)は案2の領分なので不変。s=0 では減算量が厳密に 0
→ **推論経路は bit 恒等** = clean A/B。

---

## 2. clean A/B ゲート(本走前に全通過)

| ゲート | 結果 |
|---|---|
| ① `MODE=off` ≡ exp204 原版(全773井)| ✅ **maxΔ = 0**(RNG stream・正規化ともパリティ)|
| ② 推論(s=0)は再アンカー ON でも bit 恒等 | ✅ **maxΔ = 0** |
| ③ 再アンカーの数式が定義どおり | ✅ maxΔ ~1e-5(float32 往復誤差)|
| ⑥ flat persistence = 15.9099 | ✅ 15.9099 |
| ★決定軸ハーネス(6アーム drop-in)| ✅ exp226 deploy 参照値 safe 7.4325 / private 7.3798 / balanced 7.4179 を**完全再現**、恒等差替で **Δ=0.0000** |

学習設定は exp207 と完全同一(RMSE 損失 / seed=49+1000f / 5-fold / 100ep / batch8 / lmax2560 /
lr1e-3 / decay0.999 / EMA harness)。**唯一の差 = `te.WARPDataset` の差替**。

---

## 3. ★ 機序は実在した — ただし**効く向きが逆**だった

`ruler` の 0点を正すと、net は**実際にルーラーを level 登録に使い始める**。その指紋:

| 帯(base well RMSE)| n井 | base | `ruler` | Δ |
|---|---|---|---|---|
| [0,8) **易/平坦** | 407 | 5.348 | 7.090 | 🔴 **+1.742** |
| [8,12) | 201 | 9.746 | 9.673 | −0.073 |
| [12,18) **動く井** | 98 | 14.459 | **12.723** | 🟢 **−1.736** |
| [18,999) **最難** | 67 | 25.427 | 27.473 | 🔴 **+2.045** |

- 🟢 **動く井(98井)は −1.74 の大幅改善** = ルーラー登録が本当に働いた証拠。
- 🔴 しかし **corr_PF が 0.3778 → 0.4237(+0.046)に跳ねる**。ルーラーによる GR レベル登録は
  **PF が既に持っている信号そのもの**([[gr-registration-standalone-ceiling]] honest 天井 12.8-13ft、
  [[exp073]]「GR は level 補正用」)。つまり WARP は「PF の劣化コピー」に近づいた。
- 🔴 平坦井(407井 = 53%)を **+1.74 破壊**。登録すべきものが無い井で過剰に登録する。
- 🔴 最難井も **+2.05 悪化**。登録が誤った level にコミットする。

### ★ そして under-warp は**直らなかった**(=案1 の中核仮説の反証)

`warp_amt ≈ a·max_exc + b`(a=1 が「動くべき量どおり動く」):

| | a(傾き)| b | worst10% bias |
|---|---|---|---|
| exp207 base | **0.445** | 4.61 | −1.00 ft |
| 案1-A `both` | 0.367 | 4.56 | −0.24 ft |
| 案1 `ruler` | **0.352** | 3.97 | −5.24 ft |

**傾きはむしろ下がった(= より縮んだ)。** 「アンカー汚染がレベル手掛かりへの依存を縮めていた
(errors-in-variables attenuation)→ 直せば de-shrink する」という案1の中核機序は **反証**。

### ★ 死因: スタック全体からの脱相関の崩壊

Δρ(warp 残差 vs 各アーム残差):

| | pf | hgb | cnn | **pers** | hmm |
|---|---|---|---|---|---|
| `both` | +0.039 | +0.042 | +0.036 | **+0.074** | −0.029 |
| `ruler` | **+0.079** | +0.073 | +0.063 | **+0.122** | −0.007 |

[[exp229-idea5-multiseed-is-real-lever]] と**まったく同じ死に方**。standalone が上下する以前に、
**WARP がスタックに提供していた「独立な誤差」が消える**ので本線が悪化する。

---

## 4. ★★ 本当の教訓: **WARP のブレンド価値は「GR レベル登録をしない」ことにあった**

[[exp214]] が測った「ルーラー寄与 −0.26(弱い)」は、私は「汚染された教師の下での**下界**」だと
仮説していた。実際は違った — **汚染を取り除いてルーラーを使わせると、アームは PF に似ていき、
スタックへの寄与を失う**。

WARP は [[exp214]] が示したとおり **幾何 × GR のシーケンス相互作用**(交互作用 −2.31)で価値を出す
アームであって、**GR レベル登録アームではない**。そこが PF/HMM との直交性の源泉だった。
案1 はその直交性を壊す方向の修正だった。

→ **「アームを強くする」改善は、それが既存アームの信号に寄る方向なら本線を悪化させる**
([[exp229-idea5-multiseed-is-real-lever]] の一般則の2例目。今回は縮約ではなく**信号の重複**が原因)。

---

## 5. ★ もうひとつの発見: `z_rel` 再アンカーは **joint OOD** を生む

`joint_ood.py`。**推論点が「学習で見た support」の外に出る割合**
(`md_since` を 100ft ビンに切り、各ビンの学習 `z_rel` レンジ [min,max] の外に出る推論点を数える):

| | 推論点が support 外 |
|---|---|
| exp204 原版(baseline)| **0.196%** ← on-manifold |
| `MODE=ruler`(z_rel 触らず)| **0.196%** ← 同じく on-manifold |
| `MODE=zrel` / `MODE=both` | **11.939%**(**61倍**, 中央はみ出し 36.1ft)|

`z_rel` だけをクロップアンカーに再相対化し、**距離軸(`md_since`/`frac`/`dxy`)を PS 基準のまま残す**と、
学習は「**z_rel≈0 なのに md_since が数百〜数千ft**」= 推論軌道に存在しない組を大量に含む。
**exp204 原版は「target の 0点だけがズレ、特徴は実軌道の literal slice = on-manifold」だった。**

⚠ **教訓: marginal な range 比(私の verify⑤ は 2.04x としか出なかった)では joint の穴は見えない。**
特徴の基準点をいじる変更では **joint support のカバレッジ**を測ること。

(※ ただし最終判定では `ruler`(joint OOD ゼロ)の方が `both` より drop-in が**悪かった**ので、
joint OOD は `both` の悪さの主因ではなく、**主因は §3-4 の「PF への信号重複」**。)

---

## 6. 波及する結論

1. **案1 は clone せず終了。** 本線は exp226 のまま(warp = exp207)据え置きが最善。
2. **[[exp228]] の under-warp は「教師の汚染」由来ではない** → **情報限界(irreducible)側**が
   確定的に有力になった。de-shrink 系(案13 アンカー jitter 等)の期待値は大きく下がる。
3. **案8(ルーラー高解像度化)は期待値が下がった** — ルーラーを**もっと**使わせる方向の施策は、
   本実験が示すとおり本線を悪化させる公算が高い。
4. **案2(crop起点・積分ホライズン整合)は依然生きている**が、案1 とは機序が別物であることに注意:
   案2 は「積分距離の分布是正」であって「レベル手掛かりの整合」ではない。ただし案2 も
   「動く井を改善して平坦井を壊す」再配分になる可能性は高く([[exp216]]/[[exp228]]/本実験で3例目)、
   判定は必ず**本線 6アーム drop-in** で。
5. **z_rel を frame-coherent に再アンカーしたい場合**(案1+案2 一体)は `md_since`/`frac` はキャッシュから
   可能だが **`dxy` は生 X/Y がキャッシュに無く `build_gr_features.py` の再ビルドが必要**。
   ただし上の 2/3 より、やる価値は下がった。

---

## 7. ファイル

| ファイル | 中身 |
|---|---|
| `reanchor.py` | `ReanchorWARPDataset`(MODE = both / zrel / ruler / off)|
| `run_idea1.py` | clean A/B ドライバ(verify / smoke / full / analyze)|
| `dropin_idea1.py` | ★決定軸: exp226 本線6アームへの deploy 重み固定 drop-in |
| `joint_ood.py` | z_rel × md_since の joint OOD 測定 |
| `summary_fig.py` → `fig_idea1_summary.png` | ★総括図(判定/帯別/脱相関/under-warp)|
| `verify.json` | 汚染量・OOD・ゲート結果 |
| `joint_ood.json` / `fig_joint_ood.png` | joint OOD(0.196% vs 11.939%)|
| `res_reanchor_{both,ruler}_raw.json` / `fig_exp216_*` | standalone / corr / blend / 帯別 |
| `dropin_{both,ruler}.json` / `fig_dropin_*` | ★本線6アーム drop-in |
| `dropin_GATE.json` | ハーネス検算(恒等差替 Δ=0.0000)|
| `oof_reanchor_{both,ruler}_{raw,ema}.npz` | OOF(wid/pred/true/n)|
| `full_{both,ruler}.log` | 本走ログ(85.8min / 98.9min)|
