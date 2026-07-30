# exp275 — exp265 の4アームブレンドを「全アーム geo_kmeans fold に揃えて」重み取り直し

> ユーザ依頼(2026-07-23): [exp270](../exp270/README.md)(full249 を geo で再学習)/ [exp271](../exp271/README.md)(WARP を geo で再学習)で
> full249・WARP を SDF と同じ geo_kmeans fold に載せ替えられるようになった → [exp265](../exp265/README.md) の線形ブレンドを
> **全アーム同一 fold** の土台で sweep し直す。

## 0. 結論

| ブレンド土台 | opt CV | 重み full249/WARP/HMM/SDF | 丸め0.05 |
|---|---:|---|---|
| misaligned(exp265)= full249:well / WARP:legacy / SDF:geo | 6.7888 | .387/.063/.130/.420 | .40/.05/.15/.40 → 6.7947 |
| **★geo-aligned(exp275)= 全アーム geo** | **6.8017** | .379/.062/.131/**.428** | .35/.05/.15/.45 → 6.8073 |
| Δ(geo − misaligned) | **+0.0128** | ほぼ不動 | |

1. ★**重みは fold を揃えてもほぼ動かない**(full249 −0.008 / WARP −0.001 / HMM +0.001 / SDF +0.008)。
   = **exp265 の採用重み(.40/.05/.15/.40)は fold 揃えでも妥当**と確認できた。SDF が co-leader のまま僅かに上がる。
2. **geo-aligned CV = 6.8017**(丸め 6.8073)は misaligned より **+0.013 だけ高い**。これは「バラバラ fold が脱相関を
   微妙に過大評価していた分の楽観が取れた」もので、**線形ブレンドではその楽観は二次的**(0.013ft)だと実測できた。
3. 🟢 **脱相関はほぼ不変**。アーム誤差の Pearson 相関は揃えると僅かに上がる程度(full249×WARP +0.505→+0.518、
   WARP×HMM +0.259→+0.284 等)。= exp265 の「SDF/WARP の脱相関で稼ぐ」構造は fold 揃えでも保たれる。
4. grid(step0.005, 137万点)と SLSQP の |Δ|=0.00003([[simplex-grid-must-be-cross-checked-with-slsqp]])。
   flat persistence=15.9099、exp265 再現(opt 6.7888)を学習前ゲートで通過。

★**含意**: fold を揃えても **重みも CV も脱相関もほとんど変わらない** = exp265 の線形ブレンド(LB6.004)は
**fold misalignment の産物ではない**ことが確認できた。geo-aligned は「より deployment 忠実な測定」で、
数値 6.80 は exp265 の 6.79 と**直接比較する値ではない**(fold を変えた測定値の移動)。
★これで **メタ学習器(SDFアンカーを GBDT に入れる=[[exp269]] ModelB)を自己リークなしで組む前提**(全アーム同一 fold)も整った。

![exp275 結果](exp275_geo_aligned_blend.png)

## 1. 方法

- アーム(すべて drift 空間・canonical 行順、[exp242/correlate.py](../exp242/correlate.py)::`load_arms`):
  - **full249**: misaligned=exp242 well GroupKFold の OOF / geo=[exp270 oof_geo.npz](../exp270/artifacts/main/oof_geo.npz)
  - **WARP(exp207 raw)**: misaligned=[exp207 oof_raw.npz](../exp207/oof_raw.npz)(legacy fold)/ geo=[exp271 oof_raw_geo.npz](../exp271/oof_raw_geo.npz)
  - **HMM(exp224)**: [exp223 cv773_hmm.npz](../exp223/cv773_hmm.npz)(学習なし=fold非依存、両者同一)
  - **SDF(exp264 argmin)**: [exp264 arm264_canonical.npz](../exp264/arm264_canonical.npz)(元から geo_kmeans、両者同一)
- 重み最適化 = exp265 と**同一関数を verbatim 移植**(per-well Gram → SLSQP 多点 + 全列挙 grid 突合)。
- ★geo OOF は 2つとも **canonical 行順と完全一致**を assert 済(full249_geo well==canonical / warp_geo repeat(wid,n)==canonical)。
  standalone も 7.9543 / 11.0542 で exp270/exp271 と一致(=正しく載せ替え)。

```bash
VENV=EXP/exp008/.venv/bin/python
$VENV EXP/exp275/sweep_geo_aligned.py   # ゲート→misaligned再現→geo-aligned sweep(数秒)
$VENV EXP/exp275/plot_results.py
```

## 2. 結果

### 2.1 geo-aligned ブレンドの fold 別 CV(丸め重み .35/.05/.15/.45)

| fold | blend CV | n_rows |
|---:|---:|---:|
| 0 | 7.7244 | 733,914 |
| 1 | 6.2912 | 739,998 |
| 2 | 5.6681 | 774,283 |
| 3 | 7.4735 | 780,194 |
| 4 | 6.6899 | 755,600 |
| **pooled** | **6.8073** | 3,783,989 |

全アーム同一 fold なので、この fold 別 CV は「同じ 4/5 で全アーム学習→同じ 1/5 予測」= 本番の忠実なミニチュア。
fold2 が最も低い(5.67)のは full249/WARP/SDF いずれも fold2 が易しい井集合だったことと整合(exp270/271)。

### 2.2 アーム誤差 Pearson 相関(misaligned → geo-aligned)

| ペア | misaligned | geo | Δ |
|---|---:|---:|---:|
| full249×WARP | +0.505 | +0.518 | +0.013 |
| full249×HMM | +0.494 | +0.490 | −0.003 |
| full249×SDF | +0.511 | +0.502 | −0.009 |
| WARP×HMM | +0.259 | +0.284 | +0.026 |
| WARP×SDF | +0.428 | +0.442 | +0.014 |
| HMM×SDF | +0.309 | +0.309 | +0.000 |

揃えると相関はごく僅か上がる傾向(WARP 絡みが顕著)。これが +0.013 の de-optimism の源。

## 3. 留保

- **fold を変えた測定値の移動**であって優劣ではない。geo-aligned 6.80 と exp265 misaligned 6.79 を「悪化」と読まない。
- 線形ブレンドは各井 OOF が個別に leak-free なので **exp265 の 6.7947 も誤りではない**。exp275 は「より信頼できる測定」。
- LB は未測(本 exp は CV 土台の検証)。重みが動かない以上、**geo-aligned の実 LB は exp265(6.004)とほぼ同じ**と予想。
  デプロイ重みを変える動機は無い(exp265 の .40/.05/.15/.40 のままでよい)。
- 次手候補: これで全アーム同一 fold が揃ったので、**線形でなくメタ GBDT スタック**([[exp269]] ModelB 型、SDFアンカー)を
  自己リークなしで試せる。線形の頭打ち(脱相関はほぼ枯れている)を超える余地があるか。
