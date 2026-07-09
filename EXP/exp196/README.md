# exp196 — なぜ exp195(K16-kNN)は exp117 UK を honest CV で −0.85ft 上回るのか（機序分解）

> 依頼(ユーザ): 地質的空間手法 exp117 UK と今回の exp195 はどう違うのか。exp195 が
> 地質手法の中で honest CV SOTA(9.78) になっている理由を詳しく知りたい。

## TL;DR（結論は直感と逆だった。3敵対エージェント検証で2 CONFIRMED / 1 PARTIAL=精緻化）

**exp195 が勝つのは地質が優れているからではない。UK の“出荷時の収縮”が下手で ~1ft 捨てているだけ。**
UK の生ドリフト信号に**単一の素直なゲインを掛けるだけで 9.59** となり exp195(9.78)を上回る。

- 両者の骨格は同一: **(a) PS で anchor / (b) ドリフトを前方予測 / (c) 距離で persistence へ収縮**。
  差は「ドリフト推定法」と「収縮の作り方」だけ（当初推測「UK は anchor せず劣る」は**誤り**、両者 anchor）。
- **UK の“生ドリフト信号”の方が真値と相関が高い**(較正非依存 corr: UK **0.800** vs exp195 **0.732**)。
  ただし分解すると: **井間(level, 分散の67%)は UK が明確に上(+0.081)、井内(shape)はほぼ互角**
  (pooled +0.035 だが per-well 中央 R² は exp195 0.791 ≥ UK 0.781)。**UK 優位はテール(遠ドナー/PS遠)に集中**。
- **同一の収縮を両信号に honest に施すと UK 信号が全4通りで勝つ**（下表）。
- **exp195 が deployment で勝つ主因 = UK の出荷時収縮の設計ミス**: UK は生ドリフトに
  「pre-PS 適合度 damp(井単位スカラー)×exp(−dist_from_PS/40000)」を掛けるが、
  **BLEND_L=40000 で距離テーパはほぼ no-op、実効ゲイン平均0.607 < 最適0.755=平均で過剰収縮**、
  かつ damp の割り当てが下手。**単一フラットゲイン(~0.75)に替えるだけで 10.62→9.59(gapの92%回収)**。
  ドナー距離適応は UK には+0.08しか効かない(=軸は主因でない)。
- **exp195 の距離適応 κ は“転移可能に優れた較正”ではなく、自分の弱点への co-design**:
  exp195 の率場は遠ドナーで崩れる(corr0.50)ので **κ→0.11 で捨てるしかない**。UK は崩れない(κ=0.36 で保持)。
- → **exp195 は地質 SOTA ではない。地質(level)は UK が上、shape は互角、exp195 の勝ちは UK の収縮バグの裏返し**。
  cleanly-deployable な族天井は「**UK ドリフト + 単一ゲイン**」で honest **~9.59**(exp195 の 9.78 未満、複雑さ増無し)。

## 手法の違い（両コードから確定）

| | exp117 UK ([group_uk.py](../exp117/group_uk.py) `predict_well_grp`) | exp195 K16-kNN ([exp195](../exp195/exp195_k16_spline_knn_cv.py)) |
|---|---|---|
| PS anchor | ✓ `p=anchor+base−base[aidx]` | ✓ `TVT_input(PS)+cumsum(...)` |
| ドリフトの作り方 | 近傍4井の**絶対 FORM 面**(ANCC..BUDA)を等方クリギング(+UK線形trend=局所平面)→ TVT=−Z+面 → 面の空間勾配がドリフト | 近傍井の**実測 TVT ドリフト**を heading で脱投影した**ディップ率場**を kNN(k15,h500)内挿 |
| 異方性(dip方位) | UK 線形 trend(4井の局所平面) | 大域 up-dip THETA0=118.4° で脱投影(全ドナーを1D dip場へ集約) |
| 収縮 | `damp(pre-PS適合)×exp(−dist_from_PS/40000)` blend | **ドナー距離5-bin 適応 κ**(buffered-LOO fit, per-step) |
| honest 773 CV | **10.6217** | **9.7766** |

★重要: 私の当初の推測「UK は anchor しないから劣る」は**誤り**。両者とも anchor する（[group_uk.py:257](../exp117/group_uk.py#L257)）。

## 実証(全て honest 773, `attribution.py`/`crux_transplant.py`/`headroom.py`/`perstep_uk.py`)

### 1) 部品 ablation（exp195 の各部品を外した時の悪化）
| 外した部品 | pooled | Δ |
|---|---|---|
| base(K16,k15,h500,脱投影,κ5bin) | 9.7766 | – |
| **脱投影 OFF**(生ドリフト率を等方内挿) | 15.3326 | **+5.56** |
| **κ=1**(収縮なし) | 12.9914 | **+3.21** |
| **κ 単一bin**(距離適応なし) | 11.0187 | **+1.24** |
| K=4 spline(粗) | 10.2891 | +0.51 |
| k=4 donors / gate OFF / h変更 | 10.1–10.3 | +0.3〜0.4 |

→ 脱投影と距離適応 κ が支配的。ただし**単一bin κ の 11.02 は UK の 10.62 より悪い**=exp195 の優位は 5-bin 距離適応 κ から。

### 2) exp195 vs UK OOF 分解（同一773井・同一評価点, 差=UK−exp195）
- PS距離別: 両者 <100ft で ~1ft(anchor)→距離で増大(経路積分)。exp195 全域で勝ち、**差は 500–2000ft で最大(+1.2)**。
- ドナー距離別: exp195 勝ちは 500–1000ft で最大(+1.9/+1.1)、遠いほど縮み、**>2500ft では UK が勝つ(−0.89)**。
- per-well: exp195 勝ち 436/773(56%)、corr(r195,ruk)=0.756(同じ irreducible nugget を共有)。

### 3) ★crux: “生ドリフト信号”の品質を同一収縮下で比較（この族の本質）
両手法の**収縮前の生ドリフト D**を取り出し、**全く同一の収縮**を honest に施して比較:

| 収縮(両信号に同一・honest) | exp195 ドリフト | UK ドリフト | 勝者 |
|---|---|---|---|
| 較正非依存 corr(D, 真R0) | 0.732 | **0.800** | UK |
| 単一大域ゲイン(2-fold) | 11.55 | **9.59** | UK |
| ドナー距離5-bin ゲイン(2-fold) | 10.67 | **9.50** | UK |
| **per-step per-bin κ**(exp195の本物の収縮形, 2-fold) | 9.93 | **9.61** | UK |

**4通り全てで UK 信号が勝つ**。UK 信号の corr 0.80・遠距離での優位は**較正に一切依存しない**=UK の地質推定が本質的に上。

**κ プロファイルが証拠**（per-step, fold0）:
- exp195 κ = [0.73, 0.77, 0.54, 0.29, **0.11**] … 遠ドナーで信号がゴミ(corr0.50)なので **κ→0.11 で捨てる**
- UK κ = [0.72, 0.80, 0.62, 0.63, **0.36**] … 遠ドナーでも信号が生きてる(corr0.70–0.79)ので **κ=0.36 で保持**

→ exp195 は遠距離の自分の信号を捨てて persistence に逃げるしかない。UK は保持できる=UK の遠field 地質が優秀。

## 機序の結論（敵対検証で精緻化済）
1. **地質は UK が上だが“カテゴリ的に上”は言い過ぎ**: pooled corr 0.80 vs 0.73 の内訳=
   **井間 level(分散67%)で UK +0.081 と明確に優位**、**井内 shape はほぼ互角**(pooled +0.035 だが
   per-well 中央 R² は exp195 が僅かに上、367/773井で exp195 勝ち)。UK の実効優位は**テール**
   (遠ドナー/PS遠)に集中し、pooled RMSE がそこを重く見るので「地質は UK が上」となる。
   絶対 FORM 面クリギング+UK trend は遠 field で崩れない。exp195 の脱投影率場は遠ドナーで崩壊。
2. **exp195 の deployment 優位(9.78 vs 10.62)の主因 = UK の出荷時収縮のバグ**（“軸違い/under-shrink”は誤り→訂正）:
   UK は `damp(pre-PS適合)×exp(−dist_from_PS/40000)` を掛けるが、BLEND_L=40000 で距離項はほぼ no-op、
   実効ゲイン平均 **0.607 < 最適0.755(=平均で過剰収縮)**、かつ井単位 damp の割り当てが下手。
   **単一フラットゲインに替えるだけで 10.62→9.59(gapの92%回収)**、ドナー距離適応は UK に +0.08 のみ。
3. **exp195 の距離適応 κ は自分の弱点への co-design(転移可能な優秀さではない)**: 率場が遠ドナーで崩れるので
   κ を [0.73,0.77,0.54,0.29,**0.11**] と遠で強く絞る＝信号を捨てて persistence に逃げる設計。
   UK の信号は遠でも生きる([0.72,0.80,0.62,0.63,**0.36**])。
4. **cleanly-deployable 族天井 ~9.59**（UK ドリフト + 単一ゲイン、複雑さ増無し）。ドナー距離 κ を足しても ~9.50 止まり(+0.08)。
   exp195 は“やや劣る信号に、その劣化に合わせた収縮を被せた”もの。

## ⚠ LB 注意
以上は全て **honest CV** の話。exp195 は提出で **LB 10.793(CV 9.78 → +1.02 非転移)** = UK 族 spatial は
public-unfavorable([[exp175]]軸2)。族 SOTA の「UK+κ ~9.5」も **LB では同様に転移しない公算大**
(CV 上の機序解明であって LB レバーではない)。

## 検証（3敵対エージェント, workflow verify-exp196-attribution）
- **leak-audit = CONFIRMED**: UK は近傍井のみの FORM を使用(target 自身の eval-zone FORM は `ref.drop(index=w)`+cloud mask の二重で除外)。
  故意 leak(自 FORM 注入)で RMSE 7.50→0.95 に崩壊=通常経路は leak 無し。9.59/9.50/10.62 は全て leak-free。
- **signal-quality-skeptic = CONFIRMED**: 整列 max|Δ|=0(3.78M点)、corr 0.732/0.800 完全再現、honest 2-fold は md5-2fold/5fold でも UK が毎回 ~1.0-1.1ft 勝ち、DRIFT_CAP は 0.095%で主因でない。
- **critic-alternatives = PARTIAL(核心は生存, 2箇所を訂正)**: deployed UK を bit 一致再構成(10.6217)。
  ①「UK は under-shrink/軸違い」→**誤り**: 平均実効ゲイン0.607<最適0.755=過剰収縮、損失は damp 割り当て不良、単一フラットゲインで92%回収、軸は+0.08のみ。
  ②「UK 地質がカテゴリ的に上」→**過大**: 差の67%は井間 level(UK+0.081)、井内 shape は互角(exp195 中央 R² 僅かに上)。confound(donor-dist vs PS-dist)は r=0.08 で無し。

## 図
![attribution](fig_attribution.png)

## 再現
```bash
python3 EXP/exp196/attribution.py       # 部品ablation + UK OOF分解 + 図 (~2分)
python3 EXP/exp196/crux_transplant.py   # 生ドリフト信号の同一収縮比較 (~2分)
python3 EXP/exp196/headroom.py          # honest 2-fold での族天井 (~2分)
python3 EXP/exp196/perstep_uk.py        # per-step κ を両信号へ (~2分)
```

## 関連
[[exp195-k16-spline-knn-honest-978]] [[base-is-exp117-not-dist-top4]] [[exp154-problem-is-path-integral-extrapolation]]
[[exp029-variogram-nugget-sill]] [[exp106-geology-surface-estimation-error]] [[exp175-public-test-two-axis-reconstruction]]
