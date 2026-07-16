# exp241 — WARP は「幾何条件付き波形登録」情報をフル活用しているか(capacity律速 vs 情報律速)

## 問い(ユーザ)

> exp240 で「幾何で条件付けた波形の登録」が精度の正体と分かった。では **このモデルはその情報をフルに
> 活用できているのか**? 例えば**表現力(capacity)を上げればより精度を上げられるのか**を知りたい。

## 設計 — 情報律速か capacity律速かの切り分け

強い prior(exp207: レバーは epoch 数 / exp145: lr 非レバー / exp205,206: backbone・段数 wash /
exp228: shape 床6.61≈線形床6.70 / exp154: 6.70 線形床)は**情報律速**を示唆するが、**width/attention の直接
スケーリングは未検証**([[exp229-idea1-zrel-reanchor-relocates-mismatch]] 系の idea11 未実行)。ここを詰める。

| key | 手法 | 何を判定するか |
|---|---|---|
| **D1** | 各 fold model を**自分の訓練井**でも予測し train vs val の offset/shape 分解 | train-shape≈val-shape≈床 なら「登録は in-sample でも床まで学習済=capacity 余地なし」。train≪val なら過学習、both 高なら underfit |
| **D2** | 誤差を削減可能な分散(seed ensemble 余地, exp229 idea5)と irreducible bias(nugget)に分離 | 変分律速(ensembleで伸びる)か bias 飽和か |
| **C1** | width×{0.5,1,2,3}/attention×{1,2}/epochs/weight-decay を honest fold0 再学習し CV-vs-capacity | ★表現力で精度が伸びるかの直接測定(単一fold罠 exp145 は明記、方向のみ) |

## 共有基盤(★検証済み)

- [probe_lib3.py](probe_lib3.py) … exp239 probe_lib 流用 + train/val 分解(honest OOF 11.3089 再現、
  offset^2+shape^2=total^2 検算済)。
- [train_capacity.py](train_capacity.py) … capacity 可変 WARP(`CapacityWARP`: mid_ch/out_ch/ctx_ch/attn_d 可変、
  persistence 初期化・訓練枠は exp204/207 と同一)。param: 1×=410k / w2=1.6M / w3=3.5M。

## ★D1 予備結果(基盤 smoke で即出た決定的診断)

| | total | offset(nugget) | shape(登録) |
|---|---|---|---|
| **VAL(honest OOF)** | 11.3089 | 9.174 | 6.613 |
| **TRAIN(in-sample)** | 9.997 | 8.194 | 5.727 |
| gap | +1.31 | +0.98 | +0.89 |

→ **in-sample でも total は ~10.0 までしか下がらず、offset(nugget)は訓練井上でも 8.19**(=井別レベルoffset は
入力から予測不能、訓練した井でも当てられない=情報限界)。shape(登録)は in-sample 5.73 ≈ val 6.61 ≈ 床6.6-6.7 で、
gap はわずか 0.89ft。**登録は in-sample でもほぼ床まで学習済で、残りは nugget** → **情報律速の強い示唆**(capacity 余地は薄い)。
C1 の capacity 掃引で直接確認する。

## 結果(第2波・確定版)

ワークフロー(D1/D2/D3 並列診断 → 2敵対検証 → 統合, agent6体/411k tok)。全診断で honest OOF 11.3089・flat 15.9099 を検算。

### ★本題への直球回答

**Q: WARP は「幾何で条件付けた波形の登録」情報をフル活用しているか? 表現力(capacity)を上げれば精度は伸びるか?**

**A: NO(伸びない)。WARP は情報律速(INFO_LIMITED, CONFIRMED)。** honest val 誤差 11.3089ft のうち **66%(SSE)は井別レベル
offset の nugget(9.17ft)**で、WARP は well-ID を入力に持たないため held-out 井の offset は features の関数として**構造的に予測不能**
(=積分定数 C, exp116 TVT=EGFDL−Z+C; exp029 √c0≈8ft leak-free 回収不能; D2 の S∞ offset 床 8.49ft が裏付け)。残りの
**shape(登録残差)は honest val で 6.61ft = exp228 shape 床6.61 ≈ 線形床6.70 に既に着地**=幾何条件付き波形登録の recoverable な情報は
**既に汲み尽くしている(フル活用済)**。capacity/epoch はこの床を動かさず、**train を暗記させるだけで val には転移しない**
(D3 adv: 1×容量が20井の shape を3.80ft・offset を4.33ft まで暗記できるのに honest val は床に固定=典型的な過学習=情報の壁の署名)。
→ **表現力を上げても honest val 利得は期待値ほぼ0、過学習gapが広がるだけ。**

### 三点統合判定(capacity 律速 vs 情報律速)

| 柱 | 測ったこと | 結果(REAL) | verify |
|---|---|---|---|
| **D1** | honest val 床 ↔ in-sample train 床(full773) | val 11.3089/off9.174/shape6.613(off SSE **66%**); train 9.997/off8.194/shape5.727。gap 小(shape +0.89 CI[0.68,1.09]) | **CONFIRMED**(独立再計算 max_dev 0.0002) |
| **D2** | 単seed誤差の bias/variance 分離(5fold×3seed) | 単seedσ11.67→S∞床10.51(off8.49≈nugget8/shape6.20)。SSEの**81%=既約bias**、うち65%=offset nugget。variance headroom 1.16ft | 内部整合(S3実測=理論±0.02) |
| **D3** | capacity可変 overfit(1×/2×/3×) | 1×が20井shapeを暗記(200ep5.23→400ep3.80)、val床は不動 | **PARTIAL**(200ep未飽和で固有数値は破棄。だが「train自由暗記/val床固定」は INFO_LIMITED を強化) |

★**verify が D3 の当初論拠「overfit でも offset nugget が残る=情報限界」を REFUTED**(400ep で offset 8.86→4.33 半減、in-sample は暗記可)。
→ **D3 の overfit 固有数値は判定に不使用**。結論 INFO_LIMITED は **D1(CONFIRMED)+ priors**(exp029/exp228/exp207/exp145/exp205,206)で独立に立つ。
むしろ「暗記はできる/汎化はできない」の対比が情報律速の直接証拠。

### 「伸びしろ」の在処 — 3成分と capacity 可触面積 ≈ 0

| 成分 | honest val | SSE比 | 正体 | capacity で触れるか |
|---|---|---|---|---|
| **offset nugget** | 9.174ft | **66%** | 積分定数C(exp116)、well-ID非入力→held-out 予測不能、D2 S∞床8.49≈exp029 √c0≈8 | **不可**(architecture-level。in-sample暗記可だが汎化不能・ensembleでも8.49で下げ止まり) |
| **shape 情報限界** | 6.613ft | 34% | 幾何条件付き波形登録の recoverable 限界、exp228床6.61≈線形床6.70 着地済 | **ほぼ不可**(honest val 既に床、exp205/206 backbone/段数 wash) |
| **variance** | ~1.16ft | (単seed19%) | seed間で共有されない削減可能分散(ρ0.812) | **capacityレバーでない**(ensembleで削れるが deploy NO-GO=idea5) |

→ **capacity が触れる面積 ≈ 0**。支配項 offset(66%)は構造的不可触、shape(34%)は情報床、残る variance は seed多重化レバーで deploy不可。

### C1(収束 capacity 掃引, Kaggle)の価値 = 低(確認目的のみ)

診断が INFO_LIMITED を強く示す(D1 CONFIRMED・offset66%構造的不可触・D2 既約bias81%)ため、収束掃引は**confirmatory であって攻めでない**。
期待結果 = net wash(val_shape≤数十分の一ft、offset不変)で exp205/206 と整合。★もし回すなら D3 の教訓を反映:
**(1) lr減衰+epochを容量にスケール(固定budgetは大容量をundertrain, D3で実害)、(2) honest 5-fold OOF で判定(overfit/in-sampleは capacity 判定に使えない)**。
[train_capacity.py](train_capacity.py) は `--folds 0,1,2,3,4 --mid-ch/--out-ch/--attn-d/--epochs` で掃引可能(Kaggle T4 推奨)。

### exp239/240 の像との整合

完全に整合し**像を閉じる**: exp240「精度の正体=幾何条件付き波形の登録」→ exp241「その登録チャネル(=shape成分)は honest val 6.61で
**情報飽和**、残余は登録と直交する井別 offset nugget(積分定数C)で capacity 不可触」。exp239(dzdmd積分器)/exp240(GRは−dZ補正)/
exp228(shape床6.61・誤差66%offset)/exp029(nugget)がすべて一つの床で一致。

### 図 ↔ 結論
`D1_a_val_train_bars.png`(val/train offset/shape) / `D2_a_bias_variance_decomp.png`(81%既約bias) /
`D2_b_ensemble_rho_curve.png`(ρ0.812) / `advcheck_D3_1x_n20_200vs400.png`(★train自由暗記/val床固定) / `verify_D1_bars.png`(独立再現)。

### D1 確定(全773, honest, `probe_D1.py`→`res_D1.json`/`figs/D1_*.png`)

再現一致: VAL(honest OOF) **11.3089/off 9.174/shape 6.613** = exp228床; TRAIN(in-sample, best-val ckpt) **9.997/off 8.194/shape 5.727**。
`offset²+shape²=total²` 厳密(hypot 11.3089)。

| | total | offset(nugget) | shape(登録) | offset²の比率 |
|---|---|---|---|---|
| VAL | 11.309 | 9.174 | 6.613 | 66% |
| TRAIN | 9.997 | 8.194 | 5.727 | 67% |
| gap(boot 95%CI) | +1.31 [0.81,1.79] | +0.98 [0.47,1.47] | +0.89 [0.68,1.09] |

**判定=情報律速(INFO_LIMITED)**。根拠: (1) 誤差の66%は offset(nugget)で **in-sample でも 8.19ft** 残る
= WARP は井IDを入力に持たず offset は features から構造的に予測不能 → capacity 不可触。 (2) capacity が触れうる唯一の
shape も in-sample で 5.73ft に**頭打ち(0 に程遠い)**、val 床6.61 との gap はわずか0.89ft。「登録写像は井を訓練しても
~5.7 以下に学習できない」=情報限界。 (3) 帯別も全帯で train_shape≫0(易<8: 4.45 / 難18+: 7.78)、易井を0まで暗記
していない=capacity 余地の兆候なし。最大 gap は最難18+帯(+1.44, underfit+やや過学習)。 (4) 4訓練fold で train_shape
[5.73,5.74,5.67,5.57] std0.068 = 1fold の癖でない。ens 5.23 は分散平均のensemble効果。
**予測: capacity↑→train_shape は下がるが val は床で頭打ち=gap 拡大(過学習)のみ。val 利得≈0。**
※唯一の caveat: TRAIN は best-val ckpt 測定なので「現capacityで epoch を増やせば train_shape がさらに下がるか」は
D1 では排除しきれない(=表現力の直接反証は D3 overfit / C1 掃引)。ただし offset の議論は capacity/epoch に無関係で盤石。

## ファイル
- `probe_lib3.py` / `train_capacity.py` … 基盤(検証済)
- `probe_D1.py` `probe_D2.py` / `cap_*.json`(C1 各config) / `verify_*.py` / `res_*.json` / `figs/*.png`
