# 公開ノートブック分析 — DWTベース GBDT アンサンブル (public RMSE ~9.5)

> 対象: [`pub_nb/9-251-rogii-wellbore-geology-prediction-dwt-based.ipynb`](../pub_nb/9-251-rogii-wellbore-geology-prediction-dwt-based.ipynb)
> 目的: public RMSE ~9.5 を出すこの解法の構造を分解し、**我々の自前ML(flat と僅差で失敗)と何が違うか**を特定。
> 主張は全773坑井のローカルCV(pooled RMSE)で**実装・リーク監査の上で実証**した(本書 §4)。
> 関連: [understanding_qa.md](understanding_qa.md), EXP/exp001(flat 15.91), exp002(GR相関), exp003(GRマッチ 16.42)。

---

## 0. 結論(先に要約)

- **このNBの GBDT は「生特徴の回帰」ではなく、多数の強い地質モデル＋オフセット井の空間構造を束ねる“スタッキングの糊”**。
- **主役レバー = オフセット井(近傍他坑井)の空間構造**。物理式 `TVT = -Z + 地層トップ(X,Y) + b` で、
  ML無しでも **pooled 12.33 (flat 15.91 から −22.5%)**。これが我々のMLに完全に欠けていた軸。
- **我々が磨いていた GR マッチング/外挿は脇役**。GRマッチは後処理しても −0.37%(勝率コイントス)、外挿は発散。
- 我々の自前ML(生GR/座標1本)が失敗したのは、**束ねるべき強い base 信号を持っていなかった**から。

---

## 1. ノートブックの全体構造

| セクション | 内容 |
|---|---|
| 1. Imports | lightgbm, catboost, optuna, numba, scipy(cKDTree, savgol), hill_climbing |
| 2. Config | GroupKFold(5), seed=42, RMSE |
| 3. build_well / build_dataset | **特徴量生成の本体**(下記§2)。各坑井で多数の base 予測子を計算し特徴化 |
| 4. Training | LightGBM×3(seed/lr違い) + CatBoost×3、各5-fold GroupKFold(坑井単位) |
| 5. Hill climbing | 6モデルのOOFを重み付きアンサンブル(Climber) |
| 6. Postprocessing | ランプ×縮小×PFブレンド(Optuna最適化) + Savitzky-Golay平滑 |
| 7. Inference / Results | submission生成、fold/overall RMSE可視化 |

ターゲットは **ΔTVT = TVT − last_known_tvt**(アンカー=PS点直前の既知 TVT_input)。これは我々のMLと同じ。
違いは「何を特徴量にするか」。

---

## 2. 特徴量の正体 = base 予測子の出力(スタッキング)

`build_well` が各坑井で計算する **base 予測子(=それぞれが独立にTVTを当てる手法)**:

| base予測子 | 関数 | 中身 |
|---|---|---|
| **パーティクルフィルタ(Z版)** | `_pf_z` | 逐次ベイズ追跡。運動モデル(速度+慣性)×GR尤度。`dvt/dmd≈β·dz/dmd+icpt` を既知ゾーンで学習し **dip をモデル化** |
| **パーティクルフィルタ(ANCC版)** | `_pf_ancc` | ANCC基準で同様に追跡 |
| **ビームサーチ × 7** | `_beam_jit` / `BEAMS` | GRをtypewellに整合。7種の剛性/平滑(cons/loose/vcons/sm5/...) |
| **DTW マルチスケール** | `run_dtw_multiscale` | Sakoe-Chiba半径(20,50,100,200)でDTW、コスト重みでアンサンブル |
| **DTW 確率版** | `run_dtw_stochastic` | Gumbelノイズで K=12 経路をサンプル → 不確実性(std/cv)を特徴化 |
| **マルチスケール NCC** | `multi_scale_ncc` | 窓(8,15,25)の正規化相互相関(我々のexp003と同系) |
| **★オフセット井 平面KNN** | `FormationPlaneKNN` | **近傍他坑井の地層トップに平面フィット → 構造を空間補間(最重要, §3)** |
| **★密ANCC補間** | `DenseANCCImputer` | 近傍他坑井のANCC点群をKD-tree/IDW補間 |

さらに **テンプレ差分特徴** を大量生成:
`tda{o}`,`tdbc{o}`,`tdsc{o}`,`tdpf{o}`,`tddtw{o}` = `水平GR − typewell_GR(基準 + offset)` を多数のoffset・基準で。
→ **マッチング地形そのものを特徴としてGBDTに渡し**、GBDTは探索結果を選別・補正する。

つまり GBDT は「弱い生特徴から答えを探す」のではなく、**強い base 予測子の出力を結合・補正する meta-model**。

---

## 3. 最重要差分 — オフセット井の空間構造

評価ゾーンでも **X, Y, Z は既知**(隠れているのは TVT だけ)。物理関係:

```
TVT = -Z + 地層トップ深度(X,Y) + b      (b は坑井内でほぼ定数, std~0.01ft → 厳密成立)
       └既知┘   └近傍他坑井から平面補間┘  └既知ゾーンで校正┘
```

- `FormationPlaneKNN.impute`: 近傍 K 坑井の (X,Y,地層median深度) に重み付き最小二乗の1次平面を当て、
  対象坑井の各点(X,Y)で地層面を復元。`seg_b_well` でバイアス b を既知ゾーンから校正。
- `DenseANCCImputer`: 近傍他坑井のANCC点群をKD-tree/IDWで密に補間。
- **self(対象坑井自身)は必ず除外** → リークなし。test坑井は train坑井群を参照。

これは「**坑井自身の過去から外挿**」(我々が試して全滅した方向)ではなく、
「**横の他坑井から構造を持ってくる**」アプローチ。評価ゾーンの構造ドリフトを直接復元できる。

---

## 4. 実証検証(全773坑井, pooled RMSE, リーク監査済み)

主要差分が本当に効くかをローカルCVで実装・測定(実装: [`../EXP/_nb_analysis/`](../EXP/_nb_analysis/))。
**3要素とも監査でリークなし・confidence high・数値再現確認済み**。

| 差分要素 | pooled RMSE | per-well中央 | flat比 | flat超え率 |
|---|---|---|---|---|
| **① オフセット井 空間構造** | **12.33** | 8.25 | **−22.5%** | 78% |
| ③ スタッキング(GBDT結合) | 13.70 | 8.81 | −13.9% | — |
| ④ exp003 GRマッチ + 後処理 | 15.85 | 10.66 | −0.37%(微) | 50.5% |
| flat persistence(exp001) | 15.91 | 10.67 | 基準 | — |

### ① オフセット井 空間構造 — 単体で主役
- 物理式 `TVT = -Z + ANCC(X,Y) + b` が厳密(b の坑井内 std ~0.01ft)。
- 最適: K=4近傍, 距離重み付き1次平面, drift cap=100ft, 既知フィット悪い坑井はflat寄りにdamp。
- **ML無し・GRマッチ無しで pooled 12.33**(flat から −3.58ft / −22.5%, 603/773坑井で改善)。
- 落とし穴: 局所平面/2次曲面は長距離外挿で発散 → **距離重み付き全域1次平面**が安定。校正は
  既知ゾーンmedianだとPS境界で不連続 → **PS点アンカー+ドリフト予測**が必須。

### ③ スタッキング — 「弱い信号を束ねると強くなる」を実証
```
各base信号「単体」(anchor+delta)の pooled:
  flat=15.91 / GR_delta=16.42 / 空間delta=17.73 / slope_delta=26.65  ← どれも単体ではflatに負ける
        ↓ GBDT(坑井単位GroupKFold OOF, lightgbm 強正則化)で結合
  スタッキング = 13.70 (−13.9%)
特徴gain: 空間delta(圧倒的) >> known_len > slope > GR_delta
```
**どのbase信号も単体ではflatに負けるのに、束ねるとflatを大きく超える** = スタッキングの本質。
これが「生特徴1本のGBDT(我々の自前ML)」が失敗した理由の証明。
(注: ここの空間deltaは粗い単一地層版。①のよく作った空間 12.33 < 粗いスタック 13.70。)

### ④ GRマッチ + 後処理 — 脇役と確定
- 後処理 `delta_pp = alpha·delta·(1−exp(−md_since/tau))` で exp003生(16.42)を 15.85 に。
- だが **flat 比 −0.37%、勝率 50.5%(コイントス)**。最適化は alpha→0(flat方向)を望む。
- = GRマッチは「縮小して遅らせて」やっと flat を微かに超える程度。**ここが主戦場ではない**。

---

## 5. 我々のML が失敗した理由(問いへの最終回答)

| | 我々の自前ML(flatと僅差) | 公開NB(~9.5) |
|---|---|---|
| GBDTの役割 | 生特徴→TVTを直接回帰 | **強いbase予測子を結合(スタッキング)** |
| 特徴の正体 | 生GR統計・座標・簡易マッチ(最強corr −0.24) | **6+種の地質モデル出力＋テンプレ差分** |
| オフセット井 | **未使用** | **空間構造で構造ドリフト復元(主役)** |
| 逐次追跡 | greedy xcorr | パーティクルフィルタ(dipモデル化) |
| 後処理 | なし | ランプ×縮小×PFブレンド×SG平滑 |
| モデル | 単一 | LGB×3+CatBoost×3+hill climbing |

> **我々のGBDTは「弱い生信号から答えを探せ」と命じた → 探せる信号が無かった。**
> **NBのGBDTは「強い地質モデル群＋横井戸の構造が出した答えを束ねろ」と命じた → 糊として機能した。**

効きの正体: **空間構造が支配的(単体 −22.5%)、スタッキングが結合役(−13.9%)、GRマッチは脇役(−0.4%)**。
我々はこの数日、脇役(GRマッチ・外挿)を磨いていた。

---

## 6. 我々のこれまでの発見との整合

公開NBは、我々が断片的に発見した事実を**全部正しく組み上げた**ものだった:

| 我々の発見 | 公開NBの対応 |
|---|---|
| 「PS前傾きの外挿は発散」(exp003前検証) | 外挿せず、オフセット井(空間)＋in-zone GRで取る |
| 「評価ゾーンTVTは wander、自井からは不能」 | 横の他坑井から空間補間で復元 |
| 「GRマッチは易坑井で暴走・難坑井のみ改善」(exp003) | ランプ/縮小/平滑で保守化(暴走抑制) |
| 「生ML は signal が小さく flat と僅差」 | 生ML をやめ base 予測子のスタッキング |

---

## 7. 次の方針(strategy 転換)

1. **exp004 = オフセット井 空間構造ベースライン**:
   [`../EXP/_nb_analysis/comp_spatial.py`](../EXP/_nb_analysis/comp_spatial.py) を exp001 形式(cv/submit)に整え、**単体 12.33 を正式CV値として確立**。最大の即効性。
2. **exp005 = 空間 + GRマッチ + slope の GBDT スタッキング**:
   粗いスタック 13.70 をベースに、よく作った空間(①)を入れてさらに下げる。坑井単位GroupKFold厳守。
3. その先(~9.5へのハシゴ): パーティクルフィルタ(dipモデル化)、マルチスケールDTW/NCC/beamの追加、
   アンサンブル(LGB+CatBoost)+hill climbing、ランプ/縮小/SG平滑の後処理。

理論上限の目安: oracle 直線当てはめ pooled 6.70。空間+スタッキングで 12〜13 まで来ているので、
base予測子の多様化と後処理で公開NBの ~9.5 を狙える位置にある。
