# exp030 — offset-UK(exp029, K=4)の self-ensemble は効くか

> 依頼(2026-06-07):exp029 の offset Universal-Kriging(K=4, 全773 CV=10.641)について
> 「**seed / パラメータを少し変えた予測を平均する self-ensemble**」がどれだけ効くか検証する。
> (1) **seed が関係する工程の特定**と、そのばらつきが**予測のばらつき**にどれだけ伝播するか。
> (2) **主要パラメータ**の最適点とその周辺での(予測の)ばらつき。

```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp030/exp030_compute.py --procs 9     # 29 config × 全773 × 全eval点 → exp030_preds.npz (~10分)
$PY EXP/exp030/exp030_analyze.py               # 分散分解・感度曲線・ensemble利得 → exp030_report.txt
```
全数値は **leak-free 全773 honest CV**(eval 3,783,989点)。pooled RMSE。production = `partA_variogram.json`(K=3 fit を凍結)+ K=4 = **10.6414**(exp029 と一致)。

---

## 結論(先に)

**self-ensemble はこの手法では実質ゼロ。** seed 平均も、主要パラメータの近傍平均も、**最良単体を一度も超えない**。

| 軸 | self-ensemble の結果 | 判定 |
|---|---|---|
| **seed** 8本平均 | 10.6408（最良単体 10.6317 に **+0.009 悪化**, diversity=0.034 ft²） | ✗ 利得ゼロ |
| **K** {3,4,5}平均 | 10.6857（最良単体 K=4 10.6414 に **+0.044**, diversity=1.08 ft²） | ✗ |
| **N_CAP** {150,200,300} | 10.6466（最良 10.6414 に +0.005） | ✗ |
| **BLEND_L** {30k,40k,60k} | 10.6412（最良 10.6235 に +0.018） | ✗ |
| **DRIFT_CAP** {80,100,150} | 10.6454（最良 10.6311 に +0.014） | ✗ |
| **DAMP_DEN** {15,20,25} | 10.6359（最良 10.3772 に +0.259）※最良は de-damp 過学習 | ✗ |
| 複合(seed×K 等の全探索) | 最良でも prod と同値（−0.0006, ノイズ） | ✗ |

→ **平均(self-ensemble)で得られる余地は無い。最適パラメータの「単体」を当てるのが最善。**

**到達可能 ensemble の天井(skeptic の悲観探索, 過学習レバー dampden25/30・blend60/80k・drift150/200 を除外):**
honest な equal-weight 平均は最良でも 10.6294(prod 比 **+0.012**, しかもその大半は単一最良 seed の運で ensemble 効果ではない)。
**leaky な oracle 線形ブレンド**(真値に NNLS で適合=楽観上限)ですら honest メンバ凸結合で 10.6249(**+0.016**)止まり。
oracle が 10.185 まで下がるのは **dampden30(de-damp 過学習レバー)に重み1.0** を載せた時だけで、honest な ensemble ではない。
**= 楽観上限ですら prod をほぼ超えられない**。

> **検証(2026-06-07, ultracode 3エージェント / 全員 high で支持)**: ①コード監査=乱数は variogram fit のみ・
> 予測経路は完全決定的・production は JSON 凍結で seed 影響0・`predict_well_cfg` は `predict_well` を定数まで忠実再現。
> ②悲観探索=honest な到達可能 ensemble は prod を +0.02ft も超えない(上記)。③数理検算=分散分解恒等式(residual≈0)・
> exp029一致(K3=10.864/K4=10.641/K5=10.702)・全5群で Δ(ens−best)≥0、すべて独立再現。

---

## Part0 — seed が効く工程の特定

予測パイプラインで**乱数を使う工程は `fit_global_variograms()` の経験バリオグラム推定だけ**:
`np.random.default_rng(seed)` で (a) 250/773 井を無作為抽出、(b) 各近傍点群を 250 点に間引き、
(c) バリオグラムのペアを 40万に間引き → 経験バリオグラムを作り `{c0,c,a}×6地層` を global fit
([exp029_offset_uk_k4.py:192-243](../exp029/exp029_offset_uk_k4.py#L192))。
`predict_well`(近傍選択・UKソルブ・anchor・damp・drift cap)は**完全に決定的**で乱数を使わない。
→ **seed は variogram の `{c0,c,a}` を通じてしか予測に影響しない。**

★ **現状の production は seed 影響が厳密に 0。** `fit_global_variograms` は `partA_variogram.json` が
あればそれを凍結読込し、RNG 工程を**一切実行しない**。seed self-ensemble するには variogram の
**再推定(seed可変)を有効化**する必要がある(本実験は seed0..7 で再推定して検証)。

### ★ UK 重みはバリオグラムの絶対スケールに不変(数値実証)
| 変更 | 予測差 max\|Δ\| |
|---|---|
| `γ → 10×γ`(絶対スケール) | **1.2e-07 ft → 不変** |
| nugget `c0` 60→120(比↑) | 6.15 ft → 変化 |
| range `a` 2500→1500 | 3.72 ft → 変化 |

UK の重み λ は `γ` を定数倍しても不変(ラグランジュ系の数式から; 検証で確認)。**seed が大きく動かす
`c0,c` の絶対値は予測に無関係**で、効くのは **nugget比 `c0/(c0+c)` と range `a` の形状だけ**。

### variogram パラメータの seed ばらつき(seed0..7, 全773 で再fit)
nugget比 **0.23〜0.31(seed std ≈ 9〜12%)**、range a **1972〜2550 ft(seed std ≈ 14〜22%)**、
model は常に `exp`。パラメータ自体は十数%揺れるが(下記のとおり)予測へはほぼ伝播しない。

---

## Part1 — seed のばらつき → 予測のばらつき(と seed ensemble)

| 指標 | 値 |
|---|---|
| seed別 pooled RMSE(8本) | 10.6317〜10.6628（**幅 0.031**, std 0.009） |
| seed が動かす予測の点毎 std | mean **0.121 ft**（p50=0.08 / p99=0.64 / max=2.32）= 予測誤差 RMSE の **約1.1%** |
| seed の diversity(点毎分散の平均) | **0.034 ft²** |
| 8seed 平均 RMSE | 10.6408（**最良単体 10.6317 に +0.009 = 悪化**） |

pooled-MSE 恒等式 `MSE(平均) = mean_s MSE(各seed) − mean_point Var_s(pred)` を厳密に検算(residual 1e-14):
ensemble が消せる量は「メンバ間の点毎分散」= **0.034 ft²** しかなく、RMSE 換算で**消える誤差はほぼ無い**。
variogram が 250 井からの安定な global fit + UK 重みのスケール不変性 + damp/anchor の圧縮、の三重で
seed 揺れが予測に伝わらない。**seed self-ensemble は構造的に無益。**

---

## Part2 — 主要パラメータの最適点 + 周辺ばらつき

各 group の感度曲線(値 → pooled RMSE, `*`=production 最適点)と、**near-optimal 3点の平均が最良単体を超えるか**:

| param | 感度曲線 | 周辺RMSE幅 | 近傍平均 − 最良単体 |
|---|---|---|---|
| **K**(最適4) | 2:11.22 / 3:10.86 / **4:10.64\*** / 5:10.70 / 6:10.79 / 8:10.77 | 0.57 | **+0.044** |
| **N_CAP**(最適200) | 100:10.68 / 150:10.65 / **200:10.64\*** / 300:10.66 / 400:10.67 | 0.04（平坦） | +0.005 |
| **BLEND_L**(最適40k) | 20k:10.75 / 30k:10.67 / **40k:10.64\*** / 60k:10.62 / 80k:10.62 | 0.13 | +0.018 |
| **DRIFT_CAP**(最適100) | 60:10.79 / 80:10.67 / **100:10.64\*** / 150:10.63 / 200:10.63 | 0.16 | +0.014 |
| **DAMP_DEN**(最適20) | 15:11.01 / **20:10.64\*** / 25:10.38 / 30:10.21 | 0.79 | +0.259 |

- **どの主要パラメータでも「近傍平均」は「最良単体」に負ける**(Δ > 0)。K は diversity が大きい(1.08 ft²)が、
  K=4 が**鋭い谷**で K3/K5 は系統的にバイアスした予測 → 平均すると悪い方へ引っ張られるだけ。
- N_CAP は最適点近傍が**極めて平坦**(幅 0.04)で、揺らしてもほぼ動かない。
- ⚠️ **`DAMP_DEN` を上げると CV が大幅改善(20→30 で 10.64→10.21)するが、これは self-ensemble ではなく
  単一パラメータの「de-damp(面を信じて anchor へ縮めない)」レバー**で、MEMORY で **CV利得が LB に非転移・
  過学習と確定済み**(exp024 LB+0.13改悪 / exp027)。`BLEND_L` 拡大(80k で 10.62)も「遠方で面を信じる」同系の
  弱い de-damp。**CV だけ良くなる罠なので self-ensemble の利得と混同しないこと。**

---

## Part3 — なぜ self-ensemble が効かないか(機序)

self-ensemble(bagging)が効くのは、メンバ予測が **(a) 十分な diversity を持ち、かつ (b) 真値の周りに
ほぼ無バイアスでばらつく**(=平均が誤差を相殺する)場合だけ。本手法はそのどちらも満たさない:

1. **seed: diversity が無い。** variogram は安定な global fit、UK 重みはスケール不変、damp/anchor が
   差を圧縮 → 点毎 std 0.12ft(誤差の1%)。**消す分散がそもそも無い**(低分散推定器)。
2. **param: diversity はあるがバイアス。** パラメータを動かすと予測は**ランダムにではなく系統的に一方向へ**
   ずれる(bias 曲面上の移動)。バイアスした予測器を平均しても分散低減にならず、悪い方へ blend されるだけ。
   最適は曲面上の**1点**なので、**最良単体を選ぶのが常に勝つ**。

= 教科書的な「bagging は高分散・低バイアス推定器にしか効かない」という区別。決定的 UK + global variogram は
**低分散**で、パラメータ摂動は**分散ではなくバイアスの移動**。よって self-ensemble は原理的に無益。

---

## 推奨 / 含意

- **self-ensemble は実装しない。** seed 平均・パラメータ近傍平均ともに最良単体を超えず、複合探索でも prod 同値。
  この手法の改善は「平均」でなく**新しい入力情報を持ち込む別系統**([[rogii-mlify-offset-internal-nullresult]])でしか出ない。
- **seed は production では既に無関係**(JSON 凍結)。再現性の観点でも凍結のままで良い。
- パラメータは **K=4 を含む各最適点が単体で正解**。N_CAP は平坦なので触る価値が低い。
- ⚠️ DAMP_DEN/BLEND_L の「CV改善」は **de-damp 過学習レバー**で LB 非転移(MEMORY 確定)。self-ensemble の
  名目で混ぜないこと。
- もし将来 self-ensemble の余地を疑うなら、判定基準は常に **「平均が最良単体を超えるか(Δ<0)」**。本実験では全 axis で Δ>0。

## 生成物
| file | 役割 |
|---|---|
| `exp030_compute.py` | 29 config(prod / seed0-7 / K・N_CAP・BLEND_L・DRIFT_CAP・DAMP_DEN sweep)× 全773 × 全eval点 予測 |
| `exp030_analyze.py` | seed工程特定・スケール不変性実証・分散分解・感度曲線・ensemble利得 |
| `exp030_preds.npz` | 予測行列 (29, 3,783,989) float32 + truth + メタ |
| `exp030_vgm_params.csv` | JSON + seed0-7 の variogram `{c0,c,a}` |
| `exp030_report.txt` | 全数値ログ |

## 一行サマリ
seed が効くのは variogram 推定のみ(しかも production は JSON 凍結で影響0・UK重みはスケール不変)で
予測への伝播は誤差の1%・diversity 0.034ft²。主要パラメータの近傍平均は全 axis で最良単体に負け、複合でも
prod 同値 → **この決定的・低分散な offset-UK に self-ensemble の余地は無い**(最適単体を当てるのが最善)。
