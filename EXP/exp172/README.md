# exp172 — PF-selector の init_spread スイープ(honest 773 CV)

> 施策(ユーザ依頼): 公開 NB `pub_nb/rogii-sel15-vc-spread5-5.ipynb`(=公開 sel15 selector, init_spread=5.5)
> が、我々の [[exp166]] 高速化版 PF-selector(init_spread=2.0)と selector ロジック逐語一致で
> **差は init_spread だけ**と判明した。exp166 が測ったのは spread=2.0(honest 10.1683)のみで、
> 公開 NB の **spread=5.5 は未測定**、[[exp162]] sp45(spread=4.5)は旧 python エンジンで 10.4452 と
> **エンジン交絡**していた。→ **同一 exp166 高速 numba エンジンで init_spread だけをスイープし、
> selector arm の honest 773 pooled RMSE を初めてクリーンに分離測定する**。

## 背景(なぜ spread が唯一の未知数か)

| 実装 | エンジン | init_spread | selector honest pooled CV |
|---|---|---|---|
| [[exp166]] selector arm | 高速 numba(`pf_engine.py`) | **2.0** | **10.1683**(実測) |
| [[exp162]] sp45_sub2 | 旧 python(PCG) | 4.5 | 10.4452(エンジン交絡) |
| 公開 `...spread5-5.ipynb` | 旧 python | **5.5** | **未測定** |

- `init_spread` = PF 初期粒子雲の σ(ft)。`pos = (last_tvt+last_Z) + init_spread·N(0,1)`。
  PS 点の既知 TVT をどれだけ信頼するか vs PS 直後の急変(断層ステップ [[data-tvt-contains-fault-steps]])
  に備えて粒子を広く撒くか、のトレードオフ。広げると易井で過剰移動([[exp096]])の懸念。
- spread 2.0 と 4.5 の比較はエンジンが違い(numba grid vs PCG, seed realization variance ~0.35 [[exp160]])
  spread 単独効果が分離できていない。**本 exp で同一エンジン・同一 seed 集合(SeedSequence(12345))で
  spread だけ変えて測る**。

## 設計(効率と厳密さ)

`pf_engine.py`(exp166)の `run_store(..., init_spread=s)` は既に spread をパラメータ化済み。
selector 予測の内訳のうち **spread に依存するのは base PF だけ**:

- **base PF**(spread 依存): `run_store(S,'base',SEEDS,init_spread=s)` → 各 scale で lik 加重
- **beam**(spread 非依存): `exp023_cv.run_beam_ensemble` は GR 追従 DP で PF 無し → **1 井 1 回計算し全 spread で再利用**
- **persistence / routing**(spread 非依存): `last_tvt` / `selector_well_code` → 再利用

selector 合成(exp166 `run_variants.process_well` と逐語同一):
```
sc = {s: combine(pb, lb, s) for s in (3,5,8,12)}
code, variant = selector_well_code(hw); scale_v, beam_w, hold_w = parse_selector_variant(variant)
base_s = sc[round(scale_v)]
sel_pred = (1-hold_w)·((1-beam_w)·base_s + beam_w·beam) + hold_w·pers
```

`SPREADS = [2.0, 3.0, 4.5, 5.5]`(CLI `--spreads` で変更可)。per-well に selector/base の SSE を
spread 別に保存 → pooled = √(Σ SSE / Σ n)。

### 健全性チェック(ハーネス忠実性)
1. **spread=2.0 の selector pooled が [[exp166]] の 10.1683 を再現**すれば、本ハーネスが exp166 と忠実一致。
2. **persistence pooled = 15.9099**([[exp001]])で公式 773CV と同集計を検算。
3. base PF pooled @spread2.0 ≈ 10.7248(exp160)。

## 実行

```
python sweep_spread.py --limit 12        # smoke(タイミング/健全性)
python sweep_spread.py                   # full 773(background 推奨)
python results.py                        # fig_spread_sweep.png + pooled 表
```
★ 採否・優劣は必ず **773 フル**で判断([[CLAUDE.md ローカルCV算出の鉄則]])。部分集合は方向確認のみ。

## ファイル

- `sweep_spread.py` … spread スイープ本体(exp166 engine/selector 再利用、PF 再実行は base のみ×spread 数)
- `results.py` … pooled RMSE vs spread 図 + selector-bin 層別
- `per_well_spread.csv` … per-well SSE(spread 別, selector/base/pers)

## 結果(full 773, 3,783,989 pts, 6096s)

**健全性 PASS**: persistence pooled = **15.9099**(exp001 完全一致=集計は公式773CV)。
spread=2.0 の selector = **10.1683** / base = **10.7248** で **exp166 を厳密再現**
(per-well SSE も g_6_6/g_0_0 と max diff **0.0**)。→ ハーネス忠実、値は信頼できる。

### selector honest 773 pooled RMSE(小さいほど良い)

| init_spread | selector | base PF(scale5) | vs spread2 |
|---|---|---|---|
| **2.0**(exp011/160/166) | **10.1683 ★最小** | 10.7248 | — |
| 3.0 | 10.2884 | 10.8357 | +0.120 |
| 4.5(exp162 sp45) | 10.6067 | 11.2899 | +0.438 |
| **5.5**(公開NB) | 10.4510 | 11.0714 | **+0.283** |

→ **init_spread を広げると honest CV は悪化**。canonical の **2.0 が最小**(テスト範囲内)。
公開 NB の 5.5 は **+0.283ft 悪い**。4.5 が最悪で 5.5 で僅かに戻るが 2.0 には届かない(非単調だが最小は 2.0)。
※ 同一エンジンなので、exp162 sp45(旧python 10.4452)と本 4.5(numba 10.6067)の差 0.16 は
seed realization variance([[exp160]])で、これで **spread 効果を初めてエンジン交絡なしに分離**できた。

### 帯別(難易度=persistence RMSE でterciles, spread 非依存)

| band | nwell | sp2 | sp3 | sp4.5 | sp5.5 | Δ(5.5−2) |
|---|---|---|---|---|---|---|
| easy | 258 | 7.000 | 6.900 | 7.396 | 7.024 | +0.024(ほぼ平) |
| mid | 257 | 7.507 | 7.866 | 8.110 | 8.316 | **+0.810(最も損)** |
| hard | 258 | 14.162 | 14.265 | 14.577 | 14.299 | +0.137(ほぼ平) |
| **ALL** | 773 | **10.168** | 10.288 | 10.607 | 10.451 | +0.283 |

- **広げても hard(発散尾)は救えない**(14.16→14.30 でほぼ不変)。worst5%井(SSE48%)も sp2 30.89 ≒ sp5.5 30.90 で**完全フラット**。
- 損は **mid 帯に集中**(+0.81)。per-well 勝敗 = spread2 が **453井** / spread5.5 が 320井。
- selector-bin(code)別でも spread2 が全 bin で最良〜同率(bin1 の sp4.5=11.40 は n=60 の単井発散ノイズ)。

![spread sweep](fig_spread_sweep.png)

## 結論

🔴 **init_spread を広げるのは honest CV で NO-GO。canonical の 2.0 が最良。公開 NB の spread=5.5 は
honest 773 pooled で +0.283ft 悪化**(selector 10.1683→10.4510)。

- **公開 NB の主張「wider init spread が PS 直後の急変(断層ステップ)井を救う」は 773 honest で反証**:
  発散尾(hard/worst5%)は spread に対し**完全フラット**(救えていない)、損は mid 帯に集中。
- 機序は既知の知見と整合:
  - [[exp171]] 尾=「確信的コヒーレント運動漂流・真は粒子雲の外」→ **初期雲を広げても真は雲内に戻らない**(hard フラット)。
  - [[exp096]] 過剰移動が改悪 → 広げると mid が最も損。
  - [[exp158]] 雲拡張(AMCL)は無効/有害 と同型。
- **thin-tail の逃げ道も無い**: 尾がフラットで easy も損しないが全く改善しないため、favorable-draw で効く余地(尾の細り)も観測されない=純損。
- ⚠ 未検証: **spread < 2.0**(1.0/1.5)。最小が下端(2.0)にあるので、より狭い spread が更に良い可能性は残る(安価な追試候補)。

**採否**: 公開 NB の spread=5.5 は採らない。deploy PF は **spread=2.0 据え置き**が honest 最良。

