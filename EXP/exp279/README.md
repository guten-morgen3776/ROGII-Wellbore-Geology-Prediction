# exp279 — ブレンド方法の包括仮説スイート → 当たりは「winsor 集約 × 非線形 de-shrink」

> 📘 **経緯を知らない人向けの通し解説 → [BLEND_GUIDE.md](BLEND_GUIDE.md)** / **English: [BLEND_GUIDE_EN.md](BLEND_GUIDE_EN.md)**
> (「4アームをブレンドしよう」という出発点から、exp265→276→277→278→279 の流れ・各仮説の意図・採否判断まで)

> ユーザ依頼(2026-07-24): 4手法(full249/HMM/WARP/CNN-SDF)のブレンド方法について、様々な観点から
> 包括的に予想を立て、検証する形で色々なアイデアを試す。

## 0. 結論

**全て 773井 honest OOF・geo_kmeans 5-fold・drift 空間**(fit は全部 train fold 内 / persistence 15.9099・
exp265 blend 6.8087・大域c 6.7049 を再現ゲートで確認)。土台 = [exp276 anchors](../exp276/artifacts/anchors/) の OOF、
基準 = exp265 凍結重み .40/.05/.15/.40(= LB6.004 の deploy 構成)と [exp277](../exp277/README.md) A13 の大域スケール c。

### ★最終結果: honest 6.8087 → **6.5775**(−0.231, P=1.000)

| 構成(すべて leak-free・閉形式) | honest CV | vs exp265 | Q1(易) | Q5(難) | 位置づけ |
|---|---:|---:|---:|---:|---|
| exp265 凸ブレンド(現行 deploy) | 6.8087 | — | — | — | 基準 |
| 大域スケール c(exp277 A13) | 6.7049 | −0.104 | +0.404 | −0.652 | 前回の最良 |
| **winsor±12ft のみ(c 無し)** | 6.7446 | −0.064 | **−0.175** | +0.150 | ★**public 保守案**(易井を改善) |
| **winsor±12ft → 2次再較正** | 6.6084 | −0.200 | +0.072 | −0.471 | バランス案(Q1 損傷ほぼ無し) |
| ★**winsor κ=1.25·spread → 奇3次多項式** | **6.5775** | **−0.231** | +0.174 | −0.604 | **773 最良(チャンピオン)** |

- チャンピオンの有意性: vs exp265 **95%CI[−0.376,−0.102] P(改善)=1.000** / vs 大域c **CI[−0.234,−0.018] P=0.990**。
- 構成は3パラメタ+クリップ幅のみ: `median±κ·spread にアームをクリップ → w265 ブレンド → f(v)=c1·v+c2·v|v|+c3·v³`。
  fold 間で係数安定(c1 1.13-1.17 / c2 −0.65〜−1.06 / c3 1.48-2.02 ※正規化基底)。
- ★これは [exp276](../exp276/README.md) LGBM スタック(−0.03=ノイズ域)の **8倍**の利得を、411列でなく **3パラメタ**で出す。

### 仮説→予想→実測(STEP1 の総括。予想は実行前に [blend_hypotheses.py](blend_hypotheses.py) 冒頭へ記載)

| # | 観点 | 仮説 | CV | ①事前予想 | ②実際に使えるか | 予想は? |
|---|---|---|---:|---|---|---|
| A1 | ファミリー拡張 | level/swing 分離 c(2p) | 6.7054 | 効く(★本命) | **✗**(c_lv 1.10≈c_sw 1.08 で縮みは level 特異でなかった) | ✗外した |
| A2 | 〃 | アーム別 level/swing(8p) | 6.7148 | 効かない | ✗ | ○ |
| B | 目的関数 | 相関最大方向 + c | 6.7198 | 少し効く | **✗**(方向を再fitした時点で不安定) | ✗外した |
| C | 前処理 | アーム個別較正→凸再重み | 6.8115 / 6.9928 | 効かない | ✗(大負け。較正で縮んだ HMM に大重みが付き fold 不安定) | ○ |
| D | 条件付け | 距離依存 c | 6.7144 | 効かない | ✗(c=1.04→1.10 の単調増も的中、利得なし) | ○ |
| E | 〃 | 符号依存 c(updip/downdip) | 6.7034 | 効かない | ✗(誤差域) | ○ |
| F1 | 〃 | c(\|b\|×不一致 3×3) | 6.6944 | 効かない | △(−0.010 だけ超えたが小さい) | △ |
| F2 | 〃 | c(符号一致数) | 6.7033 | 効かない | ✗ | ○ |
| G1-2 | ロバスト化 | median / trimmed mean | 6.7664 | 効かない | ✗(重み情報を捨てると負け) | ○ |
| **G3** | 〃 | **winsor(median±τ にクリップ)→w265** | **6.6625**(τ=6) | 効かない | ★**○ −0.042**(重みを保ったまま暴れだけ刈る) | ✗外した |
| H1-4 | 推定器 | OLS/NNLS/切片/wall再fit×c | 6.72-6.76 | 効かない | ✗(fold係数 std: OLS .025-.033 vs c .012) | ○ |
| **I** | 条件付けの連続版 | **2次再較正 c1·b+c2·b\|b\|** | **6.6687** | 効かない(B7の前例) | ★**○ −0.036**(ビンは駄目でも滑らかな関数は効く) | ✗外した |
| J | ファミリー拡張 | persistence 第5アーム | 6.8955 | 効かない | ✗(w5 第5成分=0.000) | ○ |

★**列の意味**: **②** = その手法が使えるか(判定基準は「**その時点の最良 = 大域c 6.7049 を下回るか**」。
exp265 6.8087 より良くても大域c に届かなければ採用価値は無い)。**予想は?** = ①と②が一致したか
= **私の読みが当たったかどうかだけ**で、手法の良し悪しとは無関係。

| | **効くと予想** | **効かないと予想** |
|---|---|---|
| **実際に効いた** | **0件** | ★**2件: G3 / I** |
| **実際は効かず** | 2件: A1(本命)/ B | 9件 |

**予想が外れた2軸(G3 winsor / I 滑らか再較正)だけが本物のレバーだった。**

### STEP2/3 深掘り(当たり2軸の確定)

1. **τ sweep**: 2→12ft で単調改善、**τ*=12ft が内点最適**(6.6342)、以降 τ→∞ で大域c 6.7049 に回帰(検算どおり)。
   適応版 **κ·spread(κ=1.25)が固定 τ よりさらに良い**(6.6282)= クリップ幅は行の不確実性に比例させるのが正しい。
2. **多項式は3次で底**(6.5860)。4次 6.5875 / 5次 6.5878 と**改善が止まり**、5次は係数爆発(±20)
   → **テール追い過学習ではない**ことを次数 probe で確認(上がり続けたら疑いだった)。
3. **組み合わせが乗る**: winsor×c(−0.071)+ 多項式(−0.097 単体)→ **合成 −0.127**(vs 大域c)。
   2軸は別の欠陥を直している(下記機序)ため利得が概ね加算的。
4. 再fit系はここでも全滅: winsor 後の凸重み再fit ×c = 6.6738(凍結 w265 に負け)。
   [exp277](../exp277/README.md) A8 / H4 と同じ「**方向は凍結・スカラーだけ学習**」の原則が三たび確認された。

![exp279 図1](exp279_fig1_blend_hypotheses.png)

## 5. 提出NB(4手法・手法ごとに1ファイル)

ユーザ依頼で本 exp の4手法を提出用 .ipynb 化(手法ごとに1ファイル)。★**4本すべて同一重み基盤 .40/.05/.15/.40**(exp279 実験と同一)= M1 は素の線形基準、M2-M4 はその上の後処理 delta。exp275 が「fold揃えでも .40/.05/.15/.40 が最適」を追認済みなので M1 = 真の fold揃え線形 = exp265(実測 LB 6.004)。生成元 = [build_submission_nbs.py](build_submission_nbs.py)、
係数 = [deploy_coefs.json](deploy_coefs.json)(全773 honest OOF で fit、champion.json と一致検算)。

| NB | 手法 | 重み f249/warp/hmm/sdf | 773 CV | 位置づけ |
|---|---|---|---:|---|
| [submission_m1_linear.ipynb](submission_m1_linear.ipynb) | 素の線形(後処理なし) | .40/.05/.15/.40(= exp265) | 6.8087 | ★基準(実測 LB 6.004 に再アンカー) |
| [submission_m2_winsor12.ipynb](submission_m2_winsor12.ipynb) | winsor±12ft のみ | .40/.05/.15/.40 | **6.7446** | ★public 保守(Q1 −0.175 改善) |
| [submission_m3_winsor12_quad.ipynb](submission_m3_winsor12_quad.ipynb) | winsor±12ft → 2次 | .40/.05/.15/.40 | **6.6084** | バランス(Q1 ほぼ中立) |
| [submission_m4_kappa_cubic.ipynb](submission_m4_kappa_cubic.ipynb) | κ=1.25·spread → 3次 | .40/.05/.15/.40 | **6.5775** | 773最良(Q1 +0.174 = public 不確実) |

### ★実測 public LB(2026-07-25 提出)

| NB | 773 CV | **public LB** | vs exp265 線形(6.004) |
|---|---:|---:|---:|
| M2 winsor±12のみ | 6.7446 | **6.070** | +0.066 |
| M3 winsor±12→2次 | 6.6084 | **6.041** | +0.037 |
| (M1 linear / M4 cubic 未提出) | — | — | — |

★**773 CV の大改善は public に転移せず**(M3 は CV −0.200 なのに LB +0.037 悪化)。§4 の警告どおり
winsor/de-shrink の利得は**難井支配の CV** に効き、public は **favorable(易井)偏り**([[exp175-public-test-two-axis-reconstruction]])なので乗らない。
[exp262](../exp262/README.md) e229 と同じ「CV 改善が LB で逆転」の家族。
- ★**M3 < M2(6.041 < 6.070)= de-shrink 方向は LB でも M2 に勝つ**(CV 順と一致)。ただし「M2 が public 保守で安全」の予測は外れ
  (M2 は Q1 を改善する設計だったが public では M3 に負けた)= **public は Q1 偏りモデルより 773 CV に近い順序**。
- ⚠**差は LB ノイズ域**([exp236](../exp236/README.md) ±0.09)に近く「明確な回帰」でなく「改善せず」。
- ⚠**geo アーム交絡**: M1(geo 線形基準)未提出のため「geo 差替」と「winsor」を分離できない。[exp275](../exp275/README.md) で geo≈旧fold なので +0.04-0.07 の主因は winsor と推定。
  切り分けには **M1(geo 線形)提出**が要る(≈6.004 なら geo 中立=winsor が純 +0.04-0.07)。

★**設計 = アーム計算コードは verbatim・モデルは geo 再学習版に差替・後処理だけ追加**:
winsor/de-shrink は4アーム test drift への閉形式後処理(median/clip/多項式・追加学習なし)。
[exp265](../exp265/submission_exp265_4arm_sdf.ipynb)(実測 LB 6.004)提出NBの **cell 2-5(full249/WARP/CNN-SDF/HMM 計算コード)を byte 完全一致で流用**(md5 assert)。
★**モデルのみ geo_kmeans 再学習版に差替**: full249=[exp270](../exp270/README.md) geo(exp270 は OOF しか保存していなかったので同一設定で再学習し booster 保存、**OOF standalone 7.9543 = anchor 完全一致**)/ WARP=[exp271](../exp271/README.md) geo raw(保存済み重みを deploy bundle 化、**per-well 絶対TVT で exp271 と完全一致**)。
HMM(inline・fold非依存)/ SDF(exp264 geo native)は元から geo。→ **4アーム全部が係数を fit した exp276 geo-OOF と厳密一致=真の fold揃え deploy**(前案の 0.07ft skew は解消)。
`Wv=[W_F249,W_HMM,W_WARP,W_SDF]` は `P` の行順に一致。median/std は4アーム per-row 集約なので **test だけで計算=リーク無し**。

- ★アタッチ: コンペ + **rogii-geo-arms(新規=geo full249+WARP)** + CNN-SDF(rogii-cnn-sdf-v31)、**GPU T4**。出力 `submission.csv`。
  geo-arms データセットは [deploy_geo/datasets/rogii-geo-arms/](deploy_geo/datasets/rogii-geo-arms/) を Kaggle に upload(`taka3776toshi/rogii-geo-arms`)。
- ★**提出順推奨 = M2(public保守)→ M3(バランス)**(§4: public=favorable偏りで M4 は Q1+0.174=転移不確実)。
- 4手法は別ファイルなので**4回走る**(アーム計算数時間・後処理は各10行秒オーダー)。
- ★**検算**: 各 NB のブレンドセルの後処理コードを **literal に OOF 実行 → 期待 in-sample CV を厳密再現**
  (M1 6.8073 / M2 6.7446 / M3 6.5927 / M4 6.5600。deploy は全773fit凍結係数なので in-sample、unseen 期待は honest)。
- 係数: M3 `C1=1.0192887, C2=0.0028960`(f=C1·v+C2·v|v|)。M4 `κ=1.25, C1=1.1465219, C2=−0.0076711, C3=0.00016294`。


## 1. 機序 — 2つの当たりは exp278 の絵の欠けていた2枚

[exp278](../exp278/README.md) の分解 `p_i = k_i·y + u_i` で言うと:

- **大域 c**(exp277)は「縮み `k_b<1` を戻す」= **偏り項**への処方。
- ★**winsor** は「**雑音 `u_i` の重い尾を刈る**」= 分散項への処方。凸ブレンドは雑音を平均で 48% 消すが
  ([exp278](../exp278/README.md) §2)、**単独アームの大暴走(HMM/WARP の破綻井)は平均では消しきれない**。
  median±τ のクリップは重み情報(w265)を保ったまま逸脱だけをキャップする。
  実測: クリップされるのは **WARP 11.2% / HMM 9.6%** vs full249 2.5%(弱アームの暴れ)、難井ほど多い(Q5 で WARP 21.5%)。
  median/trimmed が負けて winsor が勝つ理由 = 前者は**重みを捨てる**、後者は**重みを保つ**。
- ★**奇3次多項式** は「最適 c が S/N で変わる」([exp278](../exp278/README.md) §6: Q1 0.44 → Q5 1.20)への処方。
  \|v\| が大きい行ほど強く伸ばす**滑らかな** c(v) を実装する(実効倍率 v=±5→1.11 / ±20→1.06 / ±50→1.17)。
  exp278 B7 の**ビン**条件付けが失敗したのに滑らか版が効くのは、ビンは端で飽和するが多項式は外挿するため
  (RMSE は \|v\| 大の行が支配するので端の挙動が効く)。

**トレードオフ(正直に)**: 悪化する井も 307/773(40%)ある(悪化総量/改善総量 = 47%)。最大の負け井は
[exp277](../exp277/README.md) 図4 の「単独正解アーム」井(5f4d2a52 = HMM だけ正しい井、91b301ce = SDF だけ正しい井)
— **winsor は単独の暴走と単独の正解を区別できない**。それでも pooled では暴走刈りが圧倒的に勝つ。

## 2. 実装 / 再現

```bash
V=EXP/exp008/.venv/bin/python
$V EXP/exp279/blend_hypotheses.py   # STEP1: 仮説 A-J(~4分)→ artifacts/hypotheses.json
$V EXP/exp279/sweep_winsor.py       # STEP2: τ/κ sweep・組合せ・機序(~3分)→ winsor_sweep.json
$V EXP/exp279/step3_champion.py     # STEP3: 次数probe・有意性・deploy係数 → champion.json
$V EXP/exp279/plots.py
```

### deploy 手順(提出NB への移植、全773 fit 済み係数)

```python
# P = (4, N) アーム予測(drift 空間, full249/HMM/WARP/SDF 順), W265 = [.40,.15,.05,.40]
med = np.median(P, 0); spread = P.std(0)
v = W265 @ np.clip(P, med - 1.25*spread, med + 1.25*spread)
pred = 1.14652*v - 0.76711e-2*(v*np.abs(v)) + 1.62944e-4*v**3    # in-sample 6.5600 / honest 6.5775
```

## 3. 検算・ゲート

| ゲート | 期待 | 実測 |
|---|---|---|
| persistence / exp265 / 大域c | 15.9099 / 6.8087 / 6.7049 | すべて assert 通過・再現 |
| τ→∞ の極限 | 大域c に回帰 | τ=50 で 6.6889(単調に回帰) |
| J の persistence 重み | 0 | w5 第5成分 = 0.000(全fold) |
| grid×SLSQP 突合 | [[simplex-grid-must-be-cross-checked-with-slsqp]] | 凸最適化は全て両方式 |
| 次数 probe | 過学習なら単調改善 | 3次で底 → 健全 |

## 4. 留保(★採否判断)

1. **LB リスク**: チャンピオンは Q1(易井)を +0.174 悪化させる。public52 は favorable 偏り
   ([[exp175-public-test-two-axis-reconstruction]])なので **773CV −0.231 がそのまま public に出る保証はない**
   (exp178 private_safe の轍)。ただし本 exp は**メニューを分離**した:
   - **public 保守 = winsor±12 のみ**(Q1 **−0.175 と易井をむしろ改善**、Q5 +0.150 のみ悪化)→ public で分の良い賭け
   - **バランス = winsor±12→2次**(Q1 +0.072 でほぼ中立、pooled −0.200)
   - **773/private 最良 = κ=1.25→3次**(−0.231)
   提出枠で「保守案 → バランス案」の順に測るのが情報効率最良。
2. 悪化井 40% は井単位では小さい(47% 相殺)が、**単独正解アーム井を系統的に痛める**(§1)。
3. 全結果は geo_kmeans fold の honest CV。fold を替えた再確認(標準 well-fold)はしていないが、
   土台の exp275/276 で両 fold の整合は確認済み。
4. winsor は **deploy 時に 4アームの test 予測**さえあれば追加コストゼロ(閉形式10行)。

| ファイル | 中身 |
|---|---|
| [blend_hypotheses.py](blend_hypotheses.py) | STEP1: 仮説 A-J(事前予想を冒頭に記載)→ `hypotheses.json` / `sse_per_well.npz` |
| [sweep_winsor.py](sweep_winsor.py) | STEP2: τ/κ/中心 sweep・組合せ・保守メニュー・機序・bootstrap → `winsor_sweep.json` |
| [step3_champion.py](step3_champion.py) | STEP3: 次数 probe・安定性・有意性・deploy 係数 → `champion.json` |
| [plots.py](plots.py) | 図1(6パネル) |
| [BLEND_GUIDE.md](BLEND_GUIDE.md) | ★出発点からの通し解説(背景・各仮説の意図・機序・提出メニュー) |
| [BLEND_GUIDE_EN.md](BLEND_GUIDE_EN.md) | 同 英語版(前提・関連文書の節は省略) |
| [build_submission_nbs.py](build_submission_nbs.py) | ★提出NB4本の生成(exp265アーム verbatim + 後処理差替)→ `submission_m{1..4}_*.ipynb` / `deploy_coefs.json` |
