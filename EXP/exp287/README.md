# exp287 — exp276 geo_v5na を1アームとして HMM / WARP / CNN-SDF と線形ブレンドする

> ユーザ依頼(2026-07-29): ModelB は **exp276 geo_v5na** を使う。その上で
> **最終層で HMM / WARP / CNN-SDF と線形ブレンド**する施策を試す。**M2 は今回使わない**。
>
> 発端は [exp286](../exp286/README.md) の副産物 — ModelB(v6arm)を1アームとして SDF と凸結合すると
> **2本だけで −0.155**、5アーム完全版で −0.335 だった。ModelB を「完成品」でなく
> **1アームとして線形層に置く配置**は記録上どこにも無い。

```bash
VENV=EXP/exp008/.venv/bin/python
$VENV EXP/exp287/blend.py          # 全格子(数分)
$VENV EXP/exp287/plot_results.py
```

---

## 0. 結論

1. ★★**効く。ModelB geo_v5na 6.7735 → 4アーム線形ブレンド 6.4788(−0.295)**。
   LB 安全側の `e284_argmin_sg` でも **6.4932(−0.280)**。
   **M2 を一切使わずに** [exp279](../exp279/README.md) 6.5775 / [exp283](../exp283/README.md) v6arm 6.5766 を
   **0.10 上回る**(いずれも M2 込みの構成)。
2. ★**有意**。井単位 paired bootstrap 2000回で Δ の 95%区間 **[−0.462, −0.132]**(0 を含まない)、
   **P(改善) = 0.996**。seed sd は **0.0008〜0.0019** で、[[exp282]] の σ_run 0.0188 より一桁小さい
   (ブレンドが重みを再fitして seed 揺らぎを吸収するため)。主効果はその 150倍。
3. ★**SDF 変種の選択が最大の単一レバー**。P3 で `e264_argmin` 6.6234 → `e284_fused` 6.4788 = **0.145**。
   後処理ラダー全体(P0→P3 = −0.130)より大きい。**ModelB を再学習せずに得られる**。
4. ★**WARP は寄与ゼロ、効くのは HMM**。2アーム(ModelB+SDF)6.5223 に対し
   +WARP は **6.5242(+0.002 = 悪化)**、+HMM は **6.4862(−0.036)**、両方で 6.4788。
   ただし HMM の隣なら WARP も −0.007 は出す(単独では出さない)。
   → [[exp277-four-arm-regime-map-and-routing-closed]] の「WARP=小変位専門 / HMM=大変位専門」と整合。
5. ⚠️ **public LB は CV ほど改善しない可能性が高い(事前登録 P5)**。`e284_fused` の
   Viterbi 成分は [[exp284-sdf-two-version-ensemble-is-a-second-draw]] で **LB 6倍罰**が実測されており、
   さらに geo_v5na は既に LB 5.939 と public-favorable 側に寄っている。
   **提出するなら `e284_argmin_sg`(6.4932)を本命、`e264_argmin`(6.6234)を保守**とすべき。

### ★★public LB 実測(2026-07-30、`e284_argmin_sg` P3 を提出)

```
public LB = 5.822   ← team 最良を更新(exp276 geo_v5na 5.939 から −0.117)
ΔCV −0.2803  →  ΔLB −0.117   =  転移率 42%
gap(LB − CV): geo_v5na −0.834  →  exp287 −0.671   (0.163 縮小)
```

★**初めてまとまった正の転移が出た**。[[exp283-m2-is-strongest-untapped-arm]] の **−100%(符号反転)**、
[[exp280-automl-ceiling-cv-gain-no-lb-transfer]] / [[exp285-arm-gain-transfer-decays-by-exposure-layer]] の **0%** と違い、
**「ModelB を1アーム化して線形層に置く」軸は public にも効く**。
アーム磨き・最終段強化(=非転移)とは**別種のレバー**だと確認できた。
gap が縮んだのも事前登録 P5 の予想どおり(CV を取りに行く改変は public-favorable 寄りを削る)。

⚠️ **提出後に判明した未回収分**: §6-6 のとおり **savgol を外した `avg_argmin` の方が CV 6.4808(−0.012)と良い**。
転移率 42% なら LB ≈ −0.005 相当で単独の提出枠には値しないが、**次に出すときは savgol を外す**。

**要点**: [exp269](../exp269/README.md) が閉じたのは「SDF を GBDT の**特徴**にする」軸であって、
本 exp の「SDF を**線形アーム**として ModelB の隣に置く」軸ではなかった。
[[exp286-sdf-in-gbdt-vs-linear-is-a-wash]] は「特徴にするか線形アームにするかは終点が同じ」を示したが、
**両方使うことは否定していない** — geo_v5na は SDF を特徴として持ちながら、線形層で SDF に重み 0.37 を割く。

![exp287 結果](exp287_modelb_arm_blend.png)

---

**以下 §1-§5 は実行前に書いた設計と事前登録した予測。書き換えていない。**

---

## 1. なぜこれが未測定なのか

| 既存 exp | 何をブレンドしたか | ModelB の扱い |
|---|---|---|
| [exp265](../exp265/README.md) 6.7947(LB 6.004) | full249 / WARP / HMM / SDF | **GBDT アームは full249(7.95)**。ModelB 不使用 |
| [exp269](../exp269/README.md) CV-null | — | SDF を **GBDT 特徴として再注入** → 効果ゼロ |
| [exp276](../exp276/README.md) geo_v5na 6.7735(LB 5.939) | — | **standalone 提出** |
| [exp279](../exp279/README.md) 6.5775 | exp265 の4アーム + winsor + 奇3次 | GBDT アームは full249 |
| [exp283](../exp283/README.md) v6arm 6.5766 | — | **standalone 提出** |

→ **「ModelB を1アームとして線形層に置く」配置はどこにも無い**。
exp269 が閉じたのは「SDF を GBDT の**特徴**にする」軸であって、本 exp の「SDF を**線形アーム**として
ModelB の隣に置く」軸ではない([[exp286-sdf-in-gbdt-vs-linear-is-a-wash]] は
「GBDT 特徴にするか線形アームにするかは終点が同じ」を示したが、**両方使う**ことは否定していない)。

## 2. アーム(すべて canonical 行順 3,783,989 / geo_kmeans 5fold / drift 空間)

| アーム | 実体 | 単体 CV |
|---|---|---:|
| **ModelB** | [exp276 geo_v5na](../exp276/artifacts/modelb/geo_v5na/oof.npy)(411列 LGBM) | **6.7735** |
| **WARP** | [exp271 geo 再学習 raw](../exp271/oof_raw_geo.npz) | 11.0542 |
| **HMM** | [exp223 exp224相当](../exp223/cv773_hmm.npz)(非学習=fold非依存) | 11.0444 |
| **CNN-SDF** | 下記3変種を軸として比較 | 7.45〜8.08 |

### SDF 変種(★これが第2軸。exp286 で 0.12ft 動いた)

| tag | 実体 | 単体 CV | public LB 上の位置づけ |
|---|---|---:|---|
| `e264_argmin` | [exp264](../exp264/arm264_canonical.npz) argmin | 8.0830 | **exp265 で LB 6.004 を出した実績のある版** |
| `e284_argmin_sg` | [exp284](../exp284/artifacts/arm284_canonical.npz) `avg_argmin_sg` | 7.4904 | [[exp284]] の**推奨提出版**(Viterbi 不使用) |
| `e284_fused` | 同 `avg_fused` | 7.4508 | CV 最良だが **Viterbi 成分は LB で約6倍罰**([[exp284]]) |

## 3. 後処理ラダー(第3軸)

| tag | 内容 |
|---|---|
| `P0` | held-fold crossfit の非負・和1 凸重みのみ |
| `P1` | P0 + row-wise Winsor(median ± 1.25·std) |
| `P2` | P0 + 奇3次 `c1·v + c2·v|v| + c3·v³`(held-fold) |
| `P3` | P0 + Winsor + 奇3次(= [exp279](../exp279/README.md) / yiyu 完全版) |

すべて **held-fold crossfit**(held fold `k` の重み・3次係数は他の4 fold だけで fit)= strict meta-OOF。
別途 **full-fit(全 OOF 行)重み**も出力するが、これは**提出用パラメータであって CV ではない**。

## 4. 検証ゲート(実行前に置いたもの)

1. 行順ゲート: 全アームの単体 RMSE が既存記録と一致(geo_v5na 6.7735 / WARP 11.0542 / HMM 11.0444)。
2. flat persistence = **15.9099**([[exp001-baseline-cv-lb]] と一致 = 集計が公式773CVと同一)。
3. **グリッド(step 0.005 全列挙)と SLSQP を突合**([[simplex-grid-must-be-cross-checked-with-slsqp]] の
   「重み和 0.99 バグ」再発防止)。|Δ| > 0.001 なら異常終了。
4. **seed σ**: [exp283](../exp283/) の `v5na_s42/43/44`(s42 は geo_v5na と **max|Δ|=0** で bit 一致確認済)で
   ModelB アームを差し替え、ブレンド CV の run 間 sd を出す。[[exp282]] の σ_run=0.0188 / MDE 0.0132 と比較する。
5. **井単位 paired bootstrap**(2000回)で「ModelB 単体 → ブレンド」の Δ に信頼区間を付ける。

## 5. 事前登録した予測(★実行前に書いた。書き換えない)

- **P1**: 4アーム P0 は **6.45〜6.60**。exp286 で v6arm(6.5697)+ SDF 2本が 6.4149 だったので、
  ModelB がやや弱い(6.7735)ぶん少し高いところに出るはず。
- **P2**: 後処理の寄与は **P0 → P3 で −0.10〜−0.15**([exp279](../exp279/) の −0.231 は
  出発点が違うのでそのままは効かない)。
- **P3**: SDF 変種の差は **0.10〜0.15**(exp286 実測 0.122)。順位は fused < argmin_sg < e264_argmin。
- **P4**: WARP/HMM の寄与は小さい(合計 −0.05 未満)。exp286 では −0.019 だった。
- **P5**: ★**public LB は CV ほど改善しない**。理由: (a) fused の Viterbi 罰([[exp284]])、
  (b) geo_v5na 単体は既に LB 5.939 で public-favorable 側に寄っており、
  CV を取りに行く改変は gap を縮める方向に働く([[exp175]] / [[exp283]] の転移率 −100% 実績)。
  **判定軸は 773 honest CV(=private 期待)**とする。
- **P6**: seed σ は 0.02 前後。主効果(−0.2 以上)はその 10倍なのでノイズではない。

## 6. 結果

### 6-1. 本表(773井 honest CV / held-fold crossfit = strict meta-OOF)

ModelB(geo_v5na)単体 = **6.7735**

| SDF 変種(単体CV) | P0 重みのみ | P1 +winsor | P2 +奇3次 | **P3 両方** | P0→P3 |
|---|---:|---:|---:|---:|---:|
| `e264_argmin`(8.083) | 6.7314 | 6.6974 | 6.6638 | **6.6234** | −0.108 |
| `e284_argmin_sg`(7.490) | 6.6114 | 6.5720 | 6.5300 | **6.4932** | −0.118 |
| `e284_fused`(7.451) | 6.6089 | 6.5708 | 6.5157 | **6.4788** | −0.130 |

P3 の held-fold 平均重み(fused): **ModelB 0.437 / WARP 0.092 / HMM 0.089 / SDF 0.382**
(e264 版は ModelB 0.528 / SDF 0.267 — SDF が弱いぶん ModelB に寄る)

### 6-2. アームアブレーション(P3)

| 構成 | `e284_argmin_sg` | `e284_fused` |
|---|---:|---:|
| ModelB + SDF(2アーム) | 6.5362 | 6.5223 |
| + WARP | 6.5353(−0.001) | **6.5242(+0.002)** |
| + HMM | 6.4969(**−0.039**) | 6.4862(**−0.036**) |
| + WARP + HMM | **6.4932** | **6.4788** |

### 6-3. 有意性

| SDF | P3 CV | seed sd(s42/43/44) | boot Δ p05 / p50 / p95 | P(改善) |
|---|---:|---:|---|---:|
| `e264_argmin` | 6.6234 | 0.0008 | −0.289 / −0.147 / −0.017 | 0.970 |
| `e284_argmin_sg` | 6.4932 | 0.0017 | −0.444 / −0.279 / −0.123 | 0.996 |
| `e284_fused` | 6.4788 | 0.0019 | −0.462 / −0.292 / −0.132 | 0.996 |

### 6-4. ゲート結果

- flat persistence = **15.9099**([[exp001-baseline-cv-lb]] と一致 = 集計は公式773CVと同一)
- 単体 RMSE: geo_v5na 6.7735 / WARP 11.0542 / HMM 11.0444 = 既存記録と一致
- **グリッド(step 0.005・全列挙)× SLSQP**: |Δ| = 0.00148、MSE 42.93859(SLSQP)≤ 42.93889(grid)
  → **量子化誤差 step/2 = 0.0025 以内で一致**。
  ★初回実行では閾値を 0.001 に置いていたため**誤検知で異常終了した**。
  グリッドは step 刻みに量子化されているので、一致基準は「各成分が **step/2 以内**」かつ
  「SLSQP の MSE が grid 最良値以下」でなければならない([blend.py](blend.py) にコメントで固定)。

### 6-5. 事前登録した予測の判定

| 予測 | 判定 | 実測 |
|---|---|---|
| **P1** 4アーム P0 = 6.45〜6.60 | ❌ **外れ**(やや楽観) | 6.6089〜6.7314 |
| **P2** P0→P3 = −0.10〜−0.15 | ✅ **的中** | −0.108 / −0.118 / −0.130 |
| **P3** SDF 変種差 0.10〜0.15、順序 fused < argmin_sg < e264 | ✅ **的中** | 0.145、順序も一致 |
| **P4** WARP/HMM 寄与 < 0.05 | ✅ **的中** | −0.044(WARP 単独は **+0.002 = 寄与ゼロ**) |
| **P5** LB は CV ほど改善しない | ✅ **的中**(ただし転移は正) | **LB 5.822**。ΔCV −0.280 → ΔLB −0.117 = **転移率 42%**。gap も −0.834→−0.671 と縮小 |
| **P6** seed σ ≈ 0.02 | ❌ **外れ**(一桁小さい) | 0.0008〜0.0019 |

### 6-6. ★提出後の追試 — SDF 版軸 × savgol の分離(`ablation_sdf_version.py`)

「v3.51 は本当に要るのか / argmin だけでよいのか」(ユーザ質問 2026-07-29)に答えるため、
**ModelB / WARP / HMM を固定し SDF アームだけ差し替え**て測った。

| SDF アーム | v3.51 | savgol | 単体 CV | **4アーム P3** |
|---|:---:|:---:|---:|---:|
| v3.1 argmin(現行 exp264) | 不要 | なし | 8.0830 | 6.6234 |
| v3.1 argmin + sg | 不要 | あり | 8.0679 | 6.6220 |
| **2版平均 argmin** | **必要** | **なし** | 7.5081 | **6.4808** ★最良 |
| 2版平均 argmin + sg(**本提出**) | 必要 | あり | 7.4904 | 6.4932 |

1. ★**v3.51 は必須**。2版平均を外すと 6.622 に戻る = ブレンドで **−0.141**。savgol の10倍効く。
   `avg_argmin_sg` という名前は「**版の軸(avg)× 復号の軸(argmin_sg)**」の組で、`avg` の側に v3.51 が入っている。
2. ★★**savgol は入れない方が良い**。**単体では sg が良い(7.4904 < 7.5081)のにブレンド後は逆転**する
   (6.4932 vs **6.4808** = +0.0124 悪化、seed sd 0.0017 の約7σ)。SDF の重みも 0.368 → 0.378 に上がる。
   → **平滑化が単体誤差を下げる代わりに、ブレンドが使えたはずの脱相関成分を削っている**
   ([[blend-gains-come-from-decorrelation-not-arm-polish]] の典型)。
   加えて savgol(101,3) は [exp285](../exp285/README.md) が指摘したとおり **773井 OOF 上で選ばれたハイパラ**で、
   argmin は「|sdf| の argmin」以外の自由度を持たない。**CV でも選択バイアスの面でも argmin が上**。
3. ⚠️ **本提出(LB 5.822)は sg 版**。次に出すときは `avg_argmin`(CV 6.4808)にする。

## 7. 考察

### 7-1. なぜ「SDF を特徴に持つ ModelB」に SDF を線形で足すと効くのか

geo_v5na は `sdf_sg_*` を含む 411列で学習済みなのに、線形層で SDF に **重み 0.37〜0.38** を割く。
[[exp286-sdf-in-gbdt-vs-linear-is-a-wash]] で示したのは「**露出場所**を GBDT から線形層へ移しても終点は同じ」で、
「**両方に置く**な」ではなかった。木は SDF を分割点として使うが、**SDF 予測値との連続的な線形補間は作れない**
(木は区分定数)。線形層はそれを供給しており、これは
[[exp283-m2-is-strongest-untapped-arm]]「木は加重平均を自力で作れない」と同じ機序。

### 7-2. いちばん安いレバーは SDF 変種の差し替え

`e264_argmin`(8.083)→ `e284_argmin_sg`(7.490)に替えるだけで **P3 で −0.130**。
これは後処理ラダー全体(−0.118)と同等で、**ModelB の再学習を一切必要としない**。
[exp284](../exp284/README.md) の 2版アンサンブルはこの経路で初めてブレンドに効いた形になる。

### 7-3. WARP が寄与ゼロだったこと

2アームに WARP を足すと **+0.002 と悪化**する(重みは付くのに CV は改善しない)。
一方 HMM は −0.036。[[exp277-four-arm-regime-map-and-routing-closed]] の
「WARP=小変位専門 / HMM=大変位専門 / 難井のテールは HMM が持つ」と整合し、
**pooled RMSE は大変位井のテールで決まる**ため HMM だけが効く。
ただし HMM を入れた後なら WARP も −0.007 出すので、**抜く理由はない**(重み 0.09)。

### 7-4. 次にやること

1. ★**提出** → **[deploy/](deploy/) に `e284_argmin_sg` P3 の NB を作成済み**
   ([submission_exp287_argmin_sg_p3.ipynb](deploy/submission_exp287_argmin_sg_p3.ipynb))。
   [exp276](../exp276/README.md) の LB5.939 エンジンからの差分は **3点だけ**:
   (a) CNN-SDF を2バンドル読み **1回の forward から2種**の drift を作る
   (`sdf_base_d` = v3.1 argmin = **特徴は従来と同一値** / `sdf_arm_d` = 10モデル平均 + savgol)、
   (b) 最終段を direct → **4アーム凸ブレンド + Winsor + 奇3次**、(c) CONFIG に `SDF_ASSET2`。
   → **ModelB の411特徴は1列も変わらない**ので exp276 の学習済みモデルをそのまま使える。
   [verify_blend.py](deploy/verify_blend.py) で埋め込み係数が results.json と **max|Δ|=0** を確認済
   (fullfit in-sample 6.4091 < held-fold 6.4932 = 期待どおり)。
   保守枠が要るなら `e264_argmin` P3(6.6234)を同じ手順で生成できる。
   これで **P5(LB 転移率)が検証できる** — CV −0.28 のうち何%が LB に出るか。
   ⚠️ データセット #4 `rogii-cnn-sdf-v351` は exp276 提出時に無かった枠。未アップロードなら要作成。
2. M2 を戻すと [exp286](../exp286/README.md) の実測から更に −0.08〜−0.15 見込めるが、
   [[exp283-m2-is-strongest-untapped-arm]] のとおり **M2 は public LB を +1.1 悪化させる**ので、
   private 狙い(773CV基準)なら入れる・public 狙いなら外す、の判断が要る。
3. [exp286](../exp286/README.md) が指した **A2 `cons_*` 族の移植**は独立に有効(ModelB 自体を強くする軸)。
