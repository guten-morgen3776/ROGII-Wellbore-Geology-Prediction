# exp066 — 近傍井(オフセット井)で「WHICH(=絶対 TVT レベル)」をどれだけ説明できるか

🔬 **分析/可視化 exp**(スコア提出でなく、ユーザー仮説の定量検証)。[exp050](../exp050/README.md) の続き。

## 0. 動機(ユーザー仮説)

> [exp050](../exp050/README.md) で「GR は *値* よりも *変化* が大事で、平滑化微分で **WHEN(いつ動くか)**は
> 多少わかる」となった。だが **より本質的な WHICH(どの層序レベルにいるか)が判断しづらい**。
> これを **近傍井の傾向から推定できないか**。近傍井は地質的に似通い・坑道の形も似る。
> **近傍井の GR-TVT 関係はわかるはず**なので、それで **WHICH をどれだけ説明できるか**検証してほしい。

「WHICH」= 評価ゾーンで坑井がどの絶対 TVT レベルに居るか = persistence が外す **レベルオフセット**
([[rogii-exp002-gr-correlation-negative]] の std≈12.7)。本 exp はこれを **近傍井の幾何 と GR-TVT 関係の
どちらがどれだけ説明するか**に分解した。

## 1. 中心となる定式化(Part0, 恒等式で実証)

地層トップ(subsea, datum-free)から **合成構造面 Rsurf(X,Y)** を作り、ビット高度
**h = Z − Rsurf** を定義する。すると([exp048](../exp048/README.md) の `form_f=TVT+Z−b_f` と整合):

```
   WHICH = ΔTVT(q) = TVT(q) − last_ti  =  −( h(q) − h_ps )            … corr = 1.0000(実測)
         = ΔRsurf(構造面の相対起伏)  −  Δz(ビット深度ドリフト, 評価ゾーンで既知)
```

⇒ **WHICH を当てる = 構造面の相対起伏 ΔRsurf(X,Y) を当てる問題**(Δz は既知)。
情報源は2つだけ: **(空間)近傍井の幾何から Rsurf を内挿** / **(GR)GR から層序位置を読む**。

★この exp で判明した **3つの井固有オフセット**(分析を破綻させていた正体):
1. **TVT datum `b`**(井ごと数百ft)→ 絶対 `S=TVT+Z` の内挿は破綻(初期版で RMSE 86〜196ft)。
   **Rsurf(subsea)は datum-free で井間共有**=これだけが幾何に使える。
2. **目標深度**(井ごとに掘る層が違う)→ 近傍 `h` の絶対値は使えない(各近傍の中央値で de-mean が必要)。
3. いずれも **PS アンカー基準**(既知 TVT 点)で相殺。近傍井からは構造の *形* と GR-層序関係の *形* だけ借りる。

> 重要: ビットは中央値 **160ft**(p99 342ft)も Z ドリフトする(geosteer で地層に追従)。つまり
> persistence が効くのは ΔRsurf≈Δz だから。WHICH の信号は ΔRsurf−Δz の小さな残差(std≈15.8)。

## 2. 実装(自己完結・全 773 井・honest leave-one-well-out)

- `loader.py` … 773 井ロード(npz キャッシュ)+ subsea 合成構造面 `Rsurf`/ビット高度 `h` を付与。
  **persistence pooled RMSE = 15.9099(= 公式 flat persistence と完全一致 → 集計ハーネスは公式 773-CV)**。
- `part1_premise.py` … 仮説の前提検証(近傍類似の距離減衰)+ GR→位置の非単射(エイリアス)図。
- `part2_channels.py` … WHICH 各チャネルの honest CV(下記)。`viz_part2.py` … その図化(optimistic/conservative)。

**チャネル**(すべて自井除外, 構造面/GR は近傍井=train のみ使用 → test 運用と同じ):

| ch | 内容 | 情報源 |
|---|---|---|
| persistence | ΔTVT=0(公式 15.91) | — |
| **A: 幾何** | 近傍井 Rsurf を空間内挿し相対起伏 ΔRsurf, 近傍が遠いほど persistence へ減衰(exp004 damp/flat 型) | 近傍井『幾何』 |
| B: typewell GR | 割当 typewell GR↔TVT に観測 GR を相関整合し level を選ぶ | 近傍なし GR-only |
| **C: 近傍 GR-TVT** | **近傍井の (GR, 相対層序高 η) 合成曲線**で GR から層序ドリフトを読む(PS アンカー) | ★ユーザー仮説 |
| D | A の幾何 + C の GR を等重みブレンド | 幾何+GR |

**説明率の測り方**: 各チャネルの予測ドリフトと真 ΔTVT の **相関 r と R²=r²**(較正非依存=説明力の上限)、
および **最適縮小後 pooled RMSE = std·√(1−R²)**。WHICH の素直な「どれだけ説明できるか」指標。

## 3. 主要な定量結果(全 773 井プール, honest CV)

**WHICH の分解**: total std **15.83** = between-well レベルオフセット std **13.00(分散の 67%)**
＋ within-well ドリフト std **9.04(33%)**。

| チャネル | corr | **R²(説明率)** | 最適縮小 RMSE | between寄与 | within寄与 |
|---|---|---|---|---|---|
| **A: 幾何(近傍井 構造面)** | **0.559** | **31.3%** | **13.20** | 0.487 | 0.279 |
| B: typewell GR(近傍なし) | 0.007 | **0.0%** | 15.91 | 0.008 | 0.000 |
| **C: 近傍 GR-TVT 関係(仮説)** | −0.000 | **0.0%** | 15.91 | −0.005 | 0.007 |
| D: 幾何+近傍GR | 0.455 | 20.7% | 14.17 | 0.393 | 0.231 |

- **幾何 A + GR C の最適2変数線形 = R² 31.3%(幾何単独と同一, GR係数 0.01)**。
  **partial corr(GR C | 幾何 A) = 0.011** → **GR は幾何に何も足さない**。
- **直接反転テスト**: 既知の近傍 GR-TVT 関係(合成曲線)で各点の層序位置 η を予測 → **真 η と corr=−0.024(R²=0.1%)**。
  予測の動的レンジは真の **167%** もある(= 値は動くが真値と無相関 = **純粋なエイリアスノイズ**)。

**前提の検証(Part1, 仮説の前提は『正しい』)**:
- 近接井ほど **構造面が一致**: median \|ΔRsurf\| ≈ **5ft(<200ft)→ 14ft(遠方)**(距離減衰, 図 P1a)。
- **GR-TVT 関係(typewell)はフィールド全体で広く類似 r≈0.55**(datum 整合後)。**近接でやや高いが、
  同じ署名で『近いほど鋭く』はならない**(typewell は 57 個に共有・地理散在 = [[rogii-typewell-duplication]])。

**optimistic vs conservative(リーク/転移の正直な幅)**:
- 同 typewell-group(=同フィールド)近傍を **除外**すると 幾何 R² は **31.3% → 3.7%**(corr 0.56→0.19)。
  幾何の説明力は **近傍が近い(同フィールド)ほど急に効く**(corr: <300ft で 0.7 → >3000ft で 0.2, 図 C2c)。
  ⇒ 31% は同フィールド近傍が在る時の **上限**、4% は新フィールドだけの時の **下限**。隠し test の
  フィールド被覆は未知([[rogii-typewell-duplication]] §6) = [[rogii-exp010-edge-extrap]] の **spatial CV≫LB** の正体。
- **GR チャネル C は optimistic/conservative とも ≈0%** → GR の結論は近傍構成に依らず堅牢。

## 4. 図

| 図 | 内容 | メッセージ |
|---|---|---|
| **fig_p1_premise_decay** | (a)\|ΔRsurf\| vs 距離 (b)typewell GR-TVT 類似 vs 距離 (c)Rsurf 空間地図 | **前提は正しい**: 近傍井は構造も GR-TVT 関係も似ている |
| **fig_p2_aliasing** | (a)GR↔層序位置 hexbin=縦に潰れた雲 (b)近傍曲線で位置反転 corr=−0.012 | **既知でも GR→位置 は非単射(エイリアス)= WHICH を決められない** |
| **fig_c1_which_explained** | 各チャネルの R² 棒(opt/cons)+ 最適 RMSE 棒 | **WHICH は幾何のみ説明(31%/4%, RMSE 13.2)。GR は 0%, persistence を破れない** |
| **fig_c2_decomposition** | (a)between/within 寄与 (b)幾何ドリフト↔真WHICH r=0.56 (c)幾何 corr vs 近傍距離 | 幾何=両成分に効く・近いほど効く / GR=どちらも≈0 |

## 5. 結論(正直版)

**ユーザー仮説への答え**:
1. **前提「近傍井は地質的に似通い、GR-TVT 関係もわかる」は正しい**(fig P1: 構造面一致は距離減衰,
   GR-TVT 関係 r≈0.55 で広く既知)。
2. **だが『近傍井の GR-TVT 関係』で WHICH はほぼ説明できない(R²≈0%)**。GR→層序位置が **非単射
   (エイリアス)**だから。関係が既知でも・近傍と似ていても、反転で位置を決められない
   (反転テスト corr=−0.024)。これは [[rogii-exp031-pf-hardness]] / [exp050](../exp050/README.md) §8.3 の
   「向きは運用でコイン・位置推定は循環」を **近傍データを足しても破れない**ことの実証。
3. **WHICH を説明するのは近傍井の『幾何(構造面 Rsurf の空間内挿)』**で R²≈**31%**(同フィールド近傍時,
   RMSE 15.9→13.2)。これは本命レバー [[rogii-key-lever-offset-well]] / [exp004](../exp004/README.md)(CV12.29)
   /[exp006](../exp006/README.md)(11.25)を、**WHICH の説明率という角度で再確認**したもの。
   GR は幾何に **何も足さない**(partial corr 0.011)。

**一行**: 「近傍井の **GR-TVT 関係** は WHICH に効かない(エイリアス)。近傍井が WHICH を説明するのは
**幾何=構造面**であり、GR ではなく坑道(XYZ)の空間構造が WHICH の正体」。
→ exp050 で WHEN は GR、WHICH は別物だった件の **WHICH 側の答え = 空間(幾何)**。

**位置づけ・注意**:
- 本 exp は **情報量(R²/相関)の測定**であって stack 寄与ではない。結合器不変性
  ([[rogii-exp034-refined-stack]])により単体特徴が強くても stack 寄与は別途 honest OOF 直交性で測る前提は不変。
- 幾何チャネルは簡易 damp-KNN(exp004/exp006 が既に本実装で 12.29→11.25 を確立)。本 exp の新規性は
  **「近傍 GR-TVT 関係 vs 近傍幾何」を同じ WHICH 説明率の土俵で分解し、GR 側が 0 と決着させた**点。
- スコア改善の伸びしろは依然 **オフセット井の空間構造**([[rogii-key-lever-offset-well]])であり、
  GR(値・変化・近傍関係いずれも)は WHICH の主役にならない、という従来評価を **定量的に裏づけ**た。

## 6. 追補(Part3)— ユーザー反論への再分析: 近傍井の『教師あり GR↔真TVT 転移』

> ユーザー反論: 「単一坑道で WHEN は typewell GR 照合で多少読める(exp050)。近傍井でも同じで、
> しかも **近傍井は真の TVT が見える** から、近傍井で『GR ↔ *真* TVT 移動』の関係を **教師ありで追える**。
> それで WHICH を説明できるのでは?」

Part2 の C は *静的* な「GR→位置」曲線だった。この反論は **動的・教師あり**(GR変化→TVT移動を近傍の
真TVTラベルで学習し転移)で、より強い。`part3_supervised.py` で3点を測った(σ=7ft 平滑, W=16ft, 全773井)。

| 問 | 測ったもの | 結果 | 判定 |
|---|---|---|---|
| **Q1 WHEN(移動の*大きさ*)** | 大移動(\|ΔTVT\|上位10%)を近傍教師あり \|pred\| / 生\|ΔGR\| で検出 AUC | 近傍 **0.670** / 生\|ΔGR\| **0.691** | **読める(が近傍は生GRを超えない)** |
| **Q2 WHICH-WAY(移動の*向き*)** | 近傍局所 β(ΔTVT~ΔGR)で sign(ΔTVT) 正答率(大移動でも) | corr=**0.004**, 正答率 **0.487〜0.490** | **近傍ラベルでもコイン** |
| **Q3 WHICH(絶対レベル)** | 教師あり GBDT(GroupKFold 54群)で ΔTVT を予測, 特徴アブレーション OOF R² | GR-only **−0.4%** / GEOM-only **33.5%** / GR+GEOM **33.0%** | **GR は教師ありでも 0%・幾何が全て** |

**読み(決定的)**:
- **WHEN(大きさ)は読める(AUC≈0.67-0.69)が、近傍の真TVTラベルを足しても生 \|ΔGR\| を超えない**
  (近傍教師あり 0.670 ≤ 生 0.691)。= WHEN は「単体GR変化で読める」以上には近傍で増えない。
- **WHICH-WAY(向き)は近傍ラベルでもコイン(0.49)**。真TVT が見える近傍を使っても符号が転移しないのは、
  **連鎖律の符号 = `sign(GR'(現在位置))` が必要で、同 XY 近傍は *目標深度が違い別の層序位置* にいるため
  β の符号が打ち消す**から。「近傍の真TVTを見れば追える」は、*どの近傍が自井と同じ層序位置か* を
  知る必要があり、それは WHICH 自体 = **循環は神様ラベルでも閉じない**。
- **WHICH(レベル)は教師あり GBDT(GR値・多スケール変化・typewell異常・PS累積を全部投入)でも R²≈0%**。
  幾何特徴(XYZ・dZ・近傍構造面ドリフト)が **33.5%** を説明し、GR を足すと **33.0%(僅かに悪化=ノイズ)**。
  → **最大限の教師あり柔軟性でも GR は WHICH に効かない**ことが確定(Part2 の partial corr 0.011 と整合)。

**結論(反論への回答)**: 「近傍井で GR↔真TVT を教師あり学習する」は **WHEN(大きさ)を再現できるが、それは
生 GR 変化で既に読めるWHEN で頭打ち**。**WHICH-WAY(向き)も WHICH(レベル)も、真TVTラベル付き近傍を
使っても GR からは説明できない**(エイリアス=GR→位置 非単射 + 位置循環)。WHICH を運ぶのは依然 **幾何
(構造面)**のみ。→ exp050 の結論「WHEN は GR / WHICH は別物」は **近傍井の教師あり転移でも不変**。

| 図 | 内容 |
|---|---|
| **fig_p3_when_vs_whichway** | (a)WHEN 検出 AUC(近傍 vs 生\|ΔGR\|) (b)向き正答率(全/大移動=コイン) (c)GBDT WHICH R²(GR/幾何/両方) |

## 7. 出力ファイル

- `loader.py`(構造面 Rsurf/h 付与) / `part1_premise.py` / `part2_channels.py` / `viz_part2.py` / `part3_supervised.py`
- `fig_p1_premise_decay.png` / `fig_p2_aliasing.png` / `fig_c1_which_explained.png` / `fig_c2_decomposition.png`
  / `fig_p3_when_vs_whichway.png`
- `metrics_channels.csv` / `metrics_which_summary.csv` / `metrics_premise.csv` / `metrics_grcurve_decay.csv`
  / `metrics_part3.csv`(WHEN/向き/GBDT アブレーション)
- `cache_v1.npz`(773 井ロードキャッシュ) / `part2_out.npz`(全予測 pooled 配列)

実行: `python3 EXP/exp066/loader.py`(キャッシュ生成)→ `part1_premise.py` / `viz_part2.py` / `part3_supervised.py`
(全 773, 各 ~15-170s)。
