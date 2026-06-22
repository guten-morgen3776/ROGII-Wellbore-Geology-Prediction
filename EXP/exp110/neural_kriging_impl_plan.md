# Neural Kriging 実装計画書 — exp110

[neural_kriging_design.md](neural_kriging_design.md)（設計方針）を**実行可能な実装計画**に落とし込んだもの。
設計の「何を作るか」を、**どのファイル・どの関数・どのデータ形状・どの順序・どの基準で作り検証するか**まで具体化する。

対象差し替え: [exp029](../exp029/exp029_offset_uk_k4.py) の `form_f(X,Y)` 推定（`krige_uk`）→ **Neural Kriging（NK）**。
物理機構（anchor / knerr加重 / drift cap / flat blend）は**一切変更しない**。

> 本計画は **フル Neural Kriging（L1 再現損失 + λ·L2 γ(h)制約損失を最初から同時最適化）を直接実装し、設計 §7 の4測定で検証する**。
> 段階的 go/no-go ゲートは置かない（設計 §0「実験して測れる形にすることを優先」に忠実）。

---

## 0. 結論先出し（このまま実装に入る人向け）

- **差し替え点はただ1行**: `predict_well` 内の `form_all = krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])`
  （[exp029_offset_uk_k4.py:313](../exp029/exp029_offset_uk_k4.py#L313)）。これを `nk_form_all(...)` に置換するだけ。
  `krige_uk` は `Xe=df.X.values`（全行）に対して長さ `len(df)` を返すので、**NK も長さ `len(df)` の `form_all`（既知行＋評価行）を返す**。`base = -Ze + form_all` 以降は1文字も変えない。
- **実装対象 = フル NK**:
  - 出力 = **固定グローバルトレンド + nn_residual**（正規化残差空間, UK のトレンド+残差クリギングと地続き）。
  - 入力 = **流儀2**（最近傍点の `(Δx̃, Δỹ, r̃)` を距離昇順連結, 次元 `K_feat×3`）。相対座標が方向情報の源泉。
  - 損失 = **L1（再現）+ λ·L2（γ制約, 微分可能ペア損失）を最初から同時**に学習。
  - CV = **坑井単位 5-fold honest CV**（全773井, flat persistence pooled = **15.9099** を毎回検算）。
- **検証 = 設計 §7 の4測定**（V1 headline / V2 γ on-off / V3 K_feat スイープ・per-form vs shared / V4 方向 ablation）。**結論は4測定を出し切ってから**述べる。
- **実行**: ローカル(M5/MPS)は**形状検証・smoke・集計チェックサム**のみ。**本学習・確定値・提出は Kaggle GPU**。DL は MPS 優先・CPU フォールバック（CLAUDE.md）。

---

## 1. 既存資産と差し替え境界（実装の土台）

### 1.1 再利用する関数・定数（一切書き換えない）

[exp029_offset_uk_k4.py](../exp029/exp029_offset_uk_k4.py) からそのまま流用:

- `build_reference(files) -> (ref, cloud, clouds)`:
  `ref`=井ごと median(X,Y,form), `cloud`=全井 **STEP=25 間引き**点群 dict `{X[N], Y[N], W[N], <form>[N]×6}`, `clouds`=井ごと点群。
- `predict_well` の**近傍井選択**: `d = hypot(oth.mx-tx, oth.my-ty)`; `nbw = oth.index[argsort(d)[:K]]`（**最近傍“井” K=4**）→ `_cap_idx(...)` で `N_CAP=200`。
- **後段の物理機構（差し替え点より下、1文字も変えない）**:
  anchor = 最後の既知 `TVT_input`（`aidx`）/ `knerr = rmse(p[kn], TVTin[kn])` / `1/(knerr+1)` 加重で6地層合成 / `drift cap ±100ft` / `damp = clip(1-(best_kn-3)/20, 0.2, 1)` / `flat blend wgt = damp·exp(-dist/BLEND_L)`。
- 定数: `FORMS=["ANCC","ASTNU","ASTNL","EGFDU","EGFDL","BUDA"]`, `STEP=25`, `N_CAP=200`, `K=4`, `BLEND_L=40000`, `DRIFT_CAP=100`, `MIN_NB_PTS=10`, `RIDGE=1e-6`。
- `run_cv` の pooled RMSE 集計 / `run_submit` の id 対応。

### 1.2 差し替えはただ1箇所（契約）

```python
# 差し替え点 (exp029:313)
form_all = krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])   # ← この1行だけ

# NK 版アダプタ（戻り shape = (len(df),)）
def nk_form_all(c, Xe, Ye, ctx):
    feats   = ctx.features_for(Xe, Ye)            # (len(df), K_feat*3)  self井除外
    r_tilde = ctx.forward(c, feats)               # (len(df),)  正規化残差
    return ctx.trend_f[c](Xe, Ye) + r_tilde * ctx.SR_f[c]   # ft へ復元

# 差し替え後の predict_well 末尾は完全温存
form_all = nk_form_all(c, Xe, Ye, ctx)
base = -Ze + form_all
p    = anchor + base - base[aidx]
preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
# 以降: wts=1/(knerr+1); drift cap ±100; damp; flat blend exp(-dist/40000)  ← 全部そのまま
```

### 1.3 データ事実（実装に効く性質・実測で検証済）

- 773 train 井 × 各 ~5000 行。**6 form 列は train 全行で既知（NaN 0件）= `form_f(X,Y)` の教師**。test には form 列が無い → reference は train のみ（リーク制御は exp004 と同一）。
- **井間 最近傍距離 median ≈ 468ft**（p10 237 / p90 1440）。self井除外後、小 K_feat の近傍点は自然に最寄り 1–2 井から来る → UK の K=4 井と同等の locality が保たれる。
- **井内軌跡は実効的にほぼ1次元**（PCA 短軸/長軸 spread比 median ≈ **0.006**, 全井 < 0.1）。
  **ただしこの1D軸は各井の掘削方位で、井ごとに向きが異なり X 軸とは一致しない**（井内 X std median ≈ **954ft**(min 8.6/max 2190, <100ft は ~10.8%のみ), Y std median ≈ **1558ft**）。
  → 単一井の点群だけでは 2D の `(Δx,Δy)` 勾配が定まらない。**γ* のペアと方向特徴は複数の隣接井を混ぜて 2D を張る**（§6.4）。
- anchor 校正 `p = anchor + base - base[aidx]` で **form_all の絶対レベルは相殺**される。NK が貢献し得るのは form_f の**差分形状**（anchor点と評価点の差）のみ。L2 もペア差分のみで構成されレベル不変なので、損失設計は評価指標と整合する。

---

## 2. 関連既存知見（測定の文脈）

NK の結果（V1–V4）を解釈するための**中立な参照値・既存知見**。判定や打切りの前提ではなく、出た数値を位置づけるための文脈として持っておく。

- **面推定側の到達水準**: UK honest CV = **10.6414**（[exp029](../exp029/README.md)）。スプライン/RBF/最小曲率は外挿発散で全敗（[[exp109-spline-mincurv-nogo]]）、局所バリオグラム・近傍集合アンサンブルも floor ~10.64〜10.69（[[exp107-local-variogram-nogo]] / [[exp108-neighbor-set-ensemble-nogo]]）。NK が UK を上回るか同等かはここを基準に読む。
- **誤差の主成分**: 残差は井固有のレベルオフセット（ナゲット √c0≈8ft, [[exp029-variogram-nugget-sill]]）＝滑らかなクロスウェル面レジストレーション誤差（irreducible 6–8ft, [[exp106-geology-surface-estimation-error]]）が支配。anchor がレベルを吸収するので、NK の余地は差分形状にある。
- **方向性**: exp029 は異方性UKを試したが坑井方位アーティファクトで悪化し**等方を採用**。NK の相対座標入力がこの方向情報を（アーティファクトを避けつつ）拾えるかは **V4（方向 ablation）**で測る。
- **誤差の分布**: 損失は少数のテール井に集中（外挿距離・難度の大きい井, [[exp104-uk-failure-master-axis]] / [[exp105-good-vs-bad-well-discriminator]]）。**V2（γ on/off）の per-well テール監査**で γ がテールを締めるか見る。
- **CV 信頼性**: flat persistence CV = 15.91 ≒ LB（[[exp001-baseline-cv-lb]]）。ローカル honest CV は信頼でき、**全773フルでのみ採否判断**（部分集合の楽観化 -1.6ft の実害, [[exp012]]）。

---

## 3. モジュール分割とファイル配置

すべて `EXP/exp110/` に出力（CLAUDE.md: 1施策=1フォルダ）。

```
EXP/exp110/
├── neural_kriging_design.md        … 設計方針（既存）
├── neural_kriging_summary.md       … 論文まとめ（既存）
├── neural_kriging_impl_plan.md     … 本書
├── README.md                       … 着手時に作成（施策・結果・結論）→ docs/all_exps.md に1行追記
│
├── nk_common.py        … exp029 流用の定数/関数 re-export + パス解決(local/Kaggle) + device 選択
├── nk_data.py          … NKContext: reference/cloud, 固定トレンド, KDTree, features_for(self除外), training_batches(空間タイル)（§4）
├── nk_variogram.py     … refit_gamma_on_global_resid（§6.1）+ γ̃_target(h) 微分可能関数（exp/sph dispatch）
├── nk_model.py         … 流儀2 MLP（既定）/ 流儀3 DeepSets（fallback）。per-form & shared 両対応（§5）
├── nk_loss.py          … L1（正規化再現）+ L2（ペアγ, §6.2）+ λ
├── nk_train.py         … 5-fold 井単位 学習ループ + honest CV ハーネス + UK-on-5fold 併走（§7）
├── nk_predict.py       … 学習済 net を predict_well の form_all に差し込むアダプタ（§1.2 契約）+ run_submit
├── artifacts/          … fold別 state_dict, OOF 予測, {coef_f,(cx,cy),c0,c,a,SR_f}/fold, scalers
└── *.png               … 学習曲線/per-well誤差分布/ablation棒/NK-vs-UK散布（japanize-matplotlib, CLAUDE.md）
```

依存: `torch`（MPS/CUDA）, `scipy.spatial.cKDTree`, `numpy`, `pandas`, `japanize-matplotlib`。Kaggle はネット無効 → torch は環境同梱。

---

## 4. データ・特徴量パイプライン（`nk_data.py`）

### 4.1 学習/推論サンプルの定義 と K の二義性解消

- **教師（target）**: train 井のダウンサンプル点群の各点 `(X,Y)` における既知 `form_f` 値（6地層）。
- **入力（features）**: その点から見た **K_feat 近傍点**（self井除外）の `(Δx̃, Δỹ, r̃)` を距離昇順連結 = 流儀2, 次元 `K_feat×3`。

> **K の二義性を明示解消**:
> - UK の `K=4` = **最近傍“井”数**（per-well median 距離でソート）。
> - 流儀2 の `K_feat` = **最近傍“点”数**（cloud 点を距離でソート, self井除外後）。
>
> 別物。本実装は `K_feat ∈ {4,8,16,32}` をスイープ（設計の 4–10 を含む下限）。locality は「self井除外後の最近点から取る」＋井間 468ft で担保。

- **self除外の非対称性（重要・正しく区別）**:

| 局面 | 対象井は cloud に居るか | self除外 |
|---|---|---|
| **学習サンプル生成** | **居る**（query は train-fold 井） | **KDTree 近傍から同一井点を明示除外が必須** |
| **val/test 推論** | **居ない**（cloud = train-fold のみ） | **自動**（同一井点が cloud に存在しない） |

  学習時の self 除外は **robust に K_feat 本確保**する必要がある（1井最大点数ぶん多めに引く）:
  ```python
  k_query = k_feat + MAX_PTS_PER_WELL        # N_CAP 起因の取りこぼし回避
  dist, idx = tree.query(pts, k=k_query)
  idx = drop_same_well(idx, well_id)          # cloud['W'] で同一井点を落とす
  # 落とした後 k_feat 本未満なら k_query を倍に広げて再query（最後の手段でマスク pad）
  take = idx[:, :k_feat]                       # 距離昇順 先頭 k_feat
  ```

### 4.2 固定グローバルトレンド（案α）と正規化

```
trend_f(X,Y) = b0_f + b1_f·(X-cx) + b2_f·(Y-cy)     # fold全train点で1次平面fit→係数固定
cx,cy = fold全点平均; 係数 coef_f を fold ごとに保存（推論で同一平面を使う）
r_f(point)  = cloud[form_f] - trend_f(X,Y)           # ネットが出すのはこの残差
form_all    = trend_f(Xe,Ye) + nn_residual           # UK のトレンド+残差と地続き
```

- トレンドを毎ステップ動かすと γ* の基準も残差正規化も動いて不安定化するため**固定**（設計 §3 山場1）。
- **正規化**（ネットは全て正規化空間で入出力）:
  - `Δx̃ = Δx / SX`, `Δỹ = Δy / SY`。**SX, SY = fold の実近傍オフセットの std（数百〜~1000ft）**。
    ★レンジ `a≈2859ft` で割ると、近傍オフセット（self除外後 ~468ft〜）が `|Δx̃|≪1` に潰れ**方向信号が痩せる**ので、レンジではなく**実オフセット std で正規化**する（smoke で入力分布を目視確認, §8）。
  - `r̃ = r_f / SR_f`。**SR_f は §6.1 の再fit sill から算出**（`SR_f = sqrt(c0_global+c_global)`）。partA の 15ft とは限らず大きくなり得る。L1 正規化と γ̃_target=γ/SR_f² の両方で同じ SR_f を使い L1・L2 を同スケールに保つ。
  - 復元: `form_all = trend_f(Xe,Ye) + r̃_pred · SR_f`。

### 4.3 テンソル化 API

```python
class NKContext:                       # fold固有（train-fold 井のみで構築）
    def __init__(self, fold_train_files, k_feat, step=STEP, n_cap=N_CAP):
        self.ref, self.cloud, self.clouds = build_reference(fold_train_files)  # exp029流用
        self.trend_coef, self.cxcy = fit_global_trend(self.cloud)              # form別 1次平面(固定)
        self.r    = {c: self.cloud[c] - trend(c) for c in FORMS}               # 残差
        self.gamma, self.SR_f = refit_gamma_on_global_resid(self)              # §6.1（同一残差で再fit）
        self.tree = cKDTree(np.c_[self.cloud["X"], self.cloud["Y"]])
        self.W    = self.cloud["W"]                                            # self井除外用
        self.SX, self.SY = neighbor_offset_std(self)                          # §4.2 実オフセット std

    def features_for(self, qx, qy, self_well=None):
        # qx,qy:(M,)。self_well 指定時(学習)は同一井点を除外し robust に k_feat 本確保(§4.1)
        # return feats:(M, k_feat*3)=[Δx̃,Δỹ,r̃ 距離昇順連結], h_nb:(M,k_feat)
        ...

    def training_batches(self, tile):
        # tile = 空間タイル(隣接 4-8 井) の全ダウンサンプル点（§6.4 γ用）
        # 各点の features は FULL fold cloud から近傍取得(self除外)、γ* ペアはタイル内点で作る
        # yield feats:(B,k_feat*3), XY:(B,2), r_true:(B, 6 or 1 正規化残差), form_idx
```

---

## 5. モデル（`nk_model.py`）— フル NK を直接実装

### 5.1 流儀2 MLP（既定, 設計 §4 準拠）

```
入力   : (K_feat*3)              # 相対座標つき近傍特徴, 距離昇順
隠れ   : Linear(K_feat*3, 50) → ReLU → Linear(50, 50) → ReLU
出力   : Linear(50, 1)           # 正規化残差 r̃
活性   : ReLU,  最適化: Adam     # 低次元入力・局所少量データ → 小規模で過学習回避
```

### 5.2 per-form vs shared（既定 = shared）

- partA で 6 form の c0/c/a がほぼ同一（c0 62–66, c 172–184, a 2859–3037）、[[exp106-geology-surface-estimation-error]] で 6 地層ほぼ平行 → 正規化残差 r̃_f の空間構造は実質共通。
- **既定 shared**: 1 net に 6 地層を pool（**6× データ**）。**地層識別は入力に入れず SR_f 正規化のみで共通化**（最大データ共有, 平行性が根拠）を既定とし、V3 で per-form と比較。
  - 代替: 地層 one-hot を入力 concat / 6 出力ヘッド。shared モードの γ̃_target は地層別（c0,c,a 別）に切り替える。
- per-form（6本独立）は保守的フォールバック。**V3 で shared が同等以上なら shared 確定（学習回数 1/6）**。

### 5.3 流儀3 DeepSets/Attention（フォールバック）

K_feat を増やしたとき**距離順ソートの不安定**（拮抗ペアで入力が不連続 → CV が非単調にブレ）が**観測された場合のみ**移行:
```
各近傍点 (Δx̃,Δỹ,r̃) → φ(共有MLP) → Σ/attention加重 → ρ → r̃    # 順不同・可変個に頑健
```
最初からは作らない（設計 §2.4）。V3 の K スイープが素直なら不要。

---

## 6. 損失（`nk_loss.py` + `nk_variogram.py`）— NK の核心

**フル NK = L1 + λ·L2 を最初から同時に学習**する。

### 6.1 γ_target の整合（**partA 直流用は不可・必ず再fit**）

partA_variogram.json の `resid_fit` は exp029 の **per-neighborhood（K=4井 pooled cloud）lstsq 平面除去後**の残差で算出（[exp029 fit_global_variograms:216-218](../exp029/exp029_offset_uk_k4.py#L216): サンプル query ごとに K=4井 pooled cloud に1枚の `A=[Xc,Yc,1]; coef=lstsq; r=vc−A@coef`）。これは純粋な per-well 局所でも真のグローバルでもなく**近傍ごと**。

本実装の残差は **単一の fold全域 固定グローバル平面**除去後。近傍平面は中〜低周波のうねりを各クラウドで吸収するが、グローバル1枚はそれを残す → **グローバル残差のバリオグラムは sill が大きく range が長く出る**。partA をそのまま L2 に入れると γ̃_target が小さすぎ、nn_residual を過剰平滑化する。

→ **L2 に使う γ_target は、ネットと同一の残差定義（固定グローバルトレンド除去後）で再fitする。partA は sanity 参照のみ。**

```python
def refit_gamma_on_global_resid(ctx, forms=FORMS, bins=VGM_BINS):
    # r_f = cloud[form] − global_trend_f(X,Y)   # ネットと同一の固定係数
    # 空間ペア(triu, 上限400k=exp029同様)で 0.5(r_i−r_j)^2 vs h を集計
    # exp/sph 両方 fit し rmse 最小を採用（exp029 _fit_one と同型）
    # return gamma={form:{model,c0,c,a}},  SR_f={form: sqrt(c0+c)}   # この残差の sill から
```

- **必ず train-fold 井のみ**で再fit。`{coef_f,(cx,cy),c0,c,a,SR_f}` を fold ごとに `artifacts/` へ保存し、val/test 推論で同一定数を再利用。**SR_f が L1 正規化にも入るため、global-773 一括fitは val 井が学習損失スケールを決めてしまう**→ 必ず per-fold。fold間の γ ぶれは ~618井の3パラメータfitで十分安定（リーク防止のための正当なコスト）。

### 6.2 損失式（正規化残差空間, 微分可能ペア損失=解法B）

```
L1 = mean_over_batch( (r̃_pred − r̃_true)^2 )                       # 地層ごと SR_f 正規化 → 等価重み
L2 = mean_over_pairs( ( 0.5·(r̃_pred_i − r̃_pred_j)^2 − γ̃_target(h_ij) )^2 )
        γ̃_target(h) = vgm_model(h; c0,c,a) / SR_f^2                  # §6.1 再fit, model は exp/sph 選択結果
            exp: (c0 + c(1−exp(−h/a))) / SR_f^2
            sph: (c0 + c(1.5(h/a) − 0.5(h/a)^3)) / SR_f^2 , h≥a で (c0+c)/SR_f^2
        pairs: バッチ内点対で  exp なら h_ij ≤ ~2a / sph なら h_ij ≤ a  に限定, 上限 400k で subsample
L  = L1 + λ · L2
```

- **微分可能性（監査確認済）**: digitize/ビン不使用。`h_ij` は固定座標から定数（勾配ゼロ）、`r̃_pred` のみが勾配を運ぶ。損失は `r̃` について C∞ で完全に勾配が流れる。
- **不偏性（監査確認済）**: 内在定常場で `E[0.5·(r_i−r_j)^2] = γ(h)`（要・定数平均, ゼロ平均は不要）。正規化で `E[0.5·(r̃_i−r̃_j)^2] = γ(h)/SR_f² = γ̃_target(h)`。個々のペアは高分散だがバッチ平均で目標へ寄る。
- **レベル不変性（anchor 整合）**: L2 はペア差分のみで構成され絶対レベルに不変。anchor 校正が form_all の加法定数を消すので、評価指標が報いるのは形状差。L2 が縛るのもまさに形状で、損失設計は評価指標と整合（固定トレンドの定数 b0 も anchor で相殺、傾き b1,b2 は形状に残り意味を持つ）。
- **h-cutoff の値**: `a` は §6.1 再fit由来（グローバル残差で partA より大きい）。`a_global` が data extent 内で plateau に達しない場合は cutoff 定義を見直す（smoke で γ̃_target レンジを目視, §8）。cutoff を広げるとペア数が増えるので 400k cap に収まるか確認。

### 6.3 λ の運用（**λ=0 は検証アブレーション専用**）

- 完全形 `L = L1 + λ·L2` を**最初から**学習する（L1のみの開発段階は設けない）。
- L1 と L2 を同オーダーに正規化した上で **λ ∈ {0.1, 0.3, 1.0} を本番学習で探索**。
- **V1 headline は暫定 λ=0.3** で走らせ、V2 のスイープ結果で確定。
- **λ=0（γ off）は §9 V2 の「γ あり/なし」アブレーションの対照アームとしてのみ**走らせる（学習の開発マイルストーンではない）。

### 6.4 γ* を成立させるミニバッチ（空間タイル）

- **一様ランダム batch は不可**（点が数km離れ近距離ペアが空 → γ* がノイズ）。
- **batch = 空間タイル**: fold の train井を median(X,Y) で**最近傍クラスタ（or 格子分割）**し、1 batch = 隣接 **4–8 井**の全ダウンサンプル点。井内ペア=小h（軌跡が1Dで方位偏り）, 井間ペア≈468ft〜数千ft で **2D 方向に分散** → 近〜中距離が素直に埋まる。
- **各点の features は FULL fold cloud から近傍取得**（self除外）し、**γ* ペアはタイル内点で作る**（近傍枯渇を避けつつ γ* の近距離充足を確保）。1タイルあたり点数が `h≤cutoff` 内に十分なペアを供給するかを **smoke で実測**（§8）。
- γ_target は**等方**なので、各バッチに井間ペアを十分含めて h カバレッジを 2D 化すること（井内のみだと along-well 方向に偏り、等方 γ̃_target を異方サブセットに当てる）。

### 6.5 ③④（min/max 制約）は省略

drift cap ±100ft と役割重複（論文でも寄与小, 設計 §3）。実装しない。

---

## 7. 学習ループ & CV ハーネス（`nk_train.py`）

### 7.1 坑井単位 5-fold（設計 §5）

```python
files = sorted(glob(train/*__horizontal_well.csv))          # 773
kf = KFold(n_splits=5, shuffle=True, random_state=0)         # ★random_state 固定
folds = list(kf.split(files))                                # NK と UK-on-5fold で同一 fold を共有
assert set().union(*[set(v) for _,v in folds]) == set(range(773))  # 全井がちょうど一度 val
assert sum(len(v) for _,v in folds) == 773                         # 重複なし
```
- 行（観測点）単位分割は**激しくリーク**（同一井の点が train/val に散る）→ 禁止。1井=1CSV なのでファイル分割で自然に坑井単位。
- 各 fold: train ~618 井 / val ~155 井。5回で全773井がちょうど一度ずつ OOF 評価。

```python
for tr_idx, va_idx in folds:
    ctx = NKContext([files[i] for i in tr_idx], k_feat)       # cloud/trend/γ/SR_f は train-fold のみ
    model = train_full_nk(ctx, lam, seeds, device)            # L1+λ·L2 同時, seed平均(§7.5)
    for w in [files[i] for i in va_idx]:                      # honest 予測
        df = read(w).dropna(subset=["TVT","Z","X","Y"])
        pred, anchor, kn = predict_well_nk(df, w, ctx, model) # nk_form_all 差し込み + exp029 後段
        OOF[w] = (pred, anchor, kn)
# 全773井の OOF を pool → pooled RMSE
```

### 7.2 リーク制御（exp004/exp029 と同型）

1. **cloud / 固定トレンド / γ_target / SR_f はすべて train-fold 井のみから構築**（per-fold 保存）。val/test 井の点は cloud にも trend fit にも γ fit にも一切入らない。
2. **self除外の非対称**（§4.1）: 学習時のみ KDTree 近傍から同一井点を明示除外、推論時は自動。
3. **typewell GroupKFold は不要**: NK 入力 = `(X,Y)+近傍 form` のみで typewell を一切参照しない。グループ越しリークは「モデルが typewell を学習入力に使う」時のみ成立 → 原理的に発生しない。残るは同一井 train/val 同居の空間リークのみで坑井単位 KFold が遮断。
4. **γ_target は train-fold global fit**（対象井ごとには fit しない）= UK が partA を「対象坑井ごとの leakage ではない」と整理したのと同一の割り切り（追加対策不要）。

### 7.3 集計の正しさ（CLAUDE.md honest CV 鉄則）

- **必ず全773井**で pooled RMSE。部分集合のスコアは採否判断に使わない（[[exp012]] の 160井9.45↔773フル11.08, -1.6ft 楽観化）。
- **flat persistence pooled = 15.9099 を毎回検算**（公式773 CV と同型集計の確証）。**NK が使う連結OOF配列そのもの**で検算する（別パスで再計算しない）:
  ```python
  pp = concat([OOF[w].pred[eval]      for w in all_773])   # NK eval-zone 予測
  pt = concat([OOF[w].true[eval]      for w in all_773])   # 真 TVT
  fp = concat([full(neval, OOF[w].anchor) for w in all_773])  # flat persistence
  assert abs(rmse(fp, pt) - 15.9099) < 1e-3, "集計バグ: flat pooled が 15.9099 と不一致"
  pooled_nk = rmse(pp, pt)                                  # 採否はこの値
  ```
- exp029 `run_cv` の pooled / per_well_median / wins_vs_flat 出力をそのまま踏襲。

### 7.4 UK-on-5fold 併走（比較ベースライン）

- exp029 honest CV 10.6414 は **LOO 相当**（各井が他772井を reference）。NK は **5-fold（各井が他 ~618井）**でやや悲観側。
- **UK-on-5fold を併走**: exp029 の `build_reference` を**同一 fold オブジェクト（same random_state=0, same train_files/val_files）**の train_files に制限して回す。これで NK と UK が同じ773井を同じ reference 規模でプール = **apples-to-apples**。
- **NK vs UK-on-5fold が正規比較**。**LOO-UK = 10.6414 は参考併記**。比較は基準であってゲートではない。

### 7.5 seed 平均（安定化, 論文準拠）

- 論文は 20 試行平均で不安定性を抑制 → 本実装は予算内で **seed 3–5 本の予測平均**を OOF とする。
- **各 seed は同一 fold 分割を使う**（OOF の井ごと評価回数が1のまま保たれ 15.9099 検算が壊れない）。
- **early stop / モデル選択はリークフリーな信号で**: スコアに使う OOF eval 点を覗かない。train-fold 内の hold-out 井スライス（or val-fold を exp029 後段まで通した pooled RMSE）を監視し、773-pooled OOF を汚染しない。

### 7.6 計算予算（Kaggle 9h / ネット無効）

- **点数**: 773井 × ~5000行 / STEP=25 ≈ **15.5万点**。1 fold の train-pool ≈ **12.4万点**（4/5）。
- **バッチ**: 1 batch = 空間タイル（隣接 4–8 井）の全点 ≈ 数千点。井間ペアで 2D 化。
- **ペア**: L2 のペアは batch 内 triu を `h≤cutoff` でフィルタし **上限 400k cap**（exp029 同方針, 微分可能）。
- **学習回数**: per-form = `5 fold × 6 form × seed3 = 90` 学習。shared = `5 fold × 1 × seed3 = 15` 学習。
- **実時間スケッチ**: 2×50 の小net・低次元入力ゆえ 1 学習は GPU で**数分**目安。shared×seed3=15 学習なら **1h 未満**、per-form×seed3=90 でも **数h**で 9h 内。
- **段取り**: まず **shared × seed1** の smoke を Kaggle で 1 fold 実測 → 1 学習の実分を確定 → seed と per-form を予算に合わせて増やす（**最初から 90 学習を投げない**）。超過兆候が出たら STEP↑ / ペアcap↓ / shared採用 / seed↓ で調整。torch は Kaggle 環境同梱。

---

## 8. 実行計画（local / Kaggle 役割分担, CLAUDE.md）

フル NK（L1+γ）を直接実装する。**Step0（異方性UK）も L1-only ウォームアップも置かない**。λ=0 は V2 の対照アームのみ。

| フェーズ | 場所 | 内容 | 合格基準 |
|---|---|---|---|
| 形状・正当性検証 | **local (M5/MPS)** | (1) テンソル形状 `feats=(B,K_feat*3)`, `r_true=(B,6)`, `XY=(B,2)` / (2) **KDTree self井除外**（query=train井で同一井点が近傍に出ない） / (3) 固定トレンド fit と正規化 `SX,SY`(実オフセット std)・`SR_f` の確定 / (4) **γ再fit値の sanity**（partA c0≈63/a≈2859 と桁が合うか・γ̃_target レンジ目視） | 各 assert 通過 |
| smoke run | **local (MPS)** | 1 fold を数 epoch だけ回し **L1 と L2 がともに減少** / 空間タイルが `h≤cutoff` ペアを充足するか実測 | loss 単調減少・ペア充足 |
| **CVハーネス集計チェックサム** | **local** | flat persistence pooled = **15.9099 一致**（連結OOF配列で）+ **UK-on-5fold ≈ 10.7** 再現（集計バグ検出） | 15.9099 完全一致 |
| 本学習 + honest CV | **Kaggle GPU** | 5-fold × {shared 1 or per-form 6} × seed平均 のフル学習。**実行ログ(.log)を共有 → CV/LB を読み解く** | ログ取得 |
| 提出 | **Kaggle** | `nk_predict` を exp029 `run_submit` に差し込み `submission.csv` | submission.csv 生成 |

- device（MPS優先・CPUフォールバック必須, CLAUDE.md）:
  ```python
  device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
  ```
- ローカルで full 773 学習はやらない。確定値・提出は Kaggle GPU。
- **提出時の推論**: test 井は train に無い → reference = train 全773。**提出用は全773 train で1モデル学習**（fold 不要）し、各 test 井で1回の batched KDTree query + forward（~5000行×6 form）。test 推論は学習に比べ軽量で 9h 内。

---

## 9. 検証実験（設計 §7 Steps 2/3/4 — 測って報告する。ブロッキングなし）

**フル NK（L1+γ, 流儀2 相対座標, 固定グローバルトレンド+nn_residual, 井単位5-fold）を1本まず確立**し、そこからの ablation で各要素の寄与を測る。各実験は全773井 honest CV・flat=15.9099 検算・UK-on-5fold 併走を共通土台とする。**打切り判断は入れない**（忠実に作って測る）。結論は4測定を出し切ってから README に記す。

### 共通土台（全実験）

- 全773井 honest CV。flat persistence pooled = **15.9099** を毎回検算。
- **UK-on-5fold** を必ず併走（同分割・apples-to-apples）。**LOO-UK = 10.6414** は参考併記。
- pooled RMSE に加え per-well 誤差（median, wins_vs_flat, テール井分布）を記録。

### V1 — Headline（フル NK の素の実力）

- **内容**: フル NK（L1+λ·L2, **暫定 λ=0.3**, K_feat=8, shared）の全773 honest CV。
- **比較**: UK-on-5fold（公平）/ flat = 15.9099 / 参考 LOO-UK 10.6414。
- **何を示すか**: フル NK の絶対水準。数値を中立に提示（採否は数値で語らせる）。

### V2 — γ ablation（②の寄与の定量化）

- **内容**: 同一設定で **λ=0（L1のみ）** vs **λ∈{0.1,0.3,1.0}** を honest CV。
- **何を示すか**: γ(h) 制約の純寄与（構造割合74%が実際に効くか）。pooled が動かなくても **per-well テールで締まれば価値**。
- **テール監査**: 外挿距離が大きい井 / `rmse_flat`（難度）が大きい井（[[exp104-uk-failure-master-axis]]/[[exp105-good-vs-bad-well-discriminator]]）を抽出し λ=0 vs λ>0 を per-well 比較。L1のみが外挿で発散傾向（[[exp109-spline-mincurv-nogo]] 類似）なら γ が sill 有界化で抑えるかを見る（drift cap±100 は既存温存）。

### V3 — K_feat スイープ + per-form/shared

- **内容**: `K_feat ∈ {4,8,16,32}`（**最近傍“点”数**。UK の K=4 は最近傍“井”数で別物, §4.1）。各 K で per-form（6本）と shared（1本）を honest CV。
- **何を示すか**: NN の取捨選択で広めに渡しても劣化しないか（K増で素直に動くか）。shared が per-form と同等以上なら **shared 採用（学習回数 1/6）**。K増で非単調にブレるなら流儀3 DeepSets へ移行の判断材料（移行は逃げ道）。

### V4 — 方向（相対座標）ablation

- **内容**: 入力から `(Δx,Δy)` を抜き **`r̃` のみ**（方向情報を殺す）で再 CV。フル（相対座標あり）と比較。
- **何を示すか**: 設計の核「相対座標が UK の等方化で捨てた方向を拾う」（設計 §2.3/§7 Step4）の検証。相対座標ありが有意に良ければ方向起因の上積みを実証。差が無ければ上積みは方向でなく γ 由来と切り分け。

### プロット（.png, japanize-matplotlib 必須, CLAUDE.md）

- `learning_curves.png`: L1/L2/total の epoch 推移（V2 の λ 別重ね描き）。
- `per_well_error_dist.png`: フルNK vs UK-on-5fold vs flat の per-well RMSE 分布（テール強調）。
- `ablation_bars.png`: V1/V2/V3/V4 の pooled RMSE 棒（横線で UK-on-5fold と flat）。
- `nk_vs_uk_scatter.png`: 井ごと NK vs UK 誤差散布（対角線・テール井ラベル）。

### 提出時

`nk_predict` を exp029 `run_submit` に差し込み `submission.csv` 生成 → **docs/cv_lb_scores.md に CV↔LB を1行追記**。

---

## 10. リスク・落とし穴・対策（技術的 mitigation のみ）

| リスク | 兆候 | 対策 |
|---|---|---|
| **γ 土俵不整合**（partA 直流用の罠） | γ制約が学習を阻害/効かない | §6.1: 残差定義に整合した γ を**再fit**（partA 直流用しない）, SR_f も再fitから |
| **方向信号が痩せる**（正規化スケール誤り） | `Δx̃,Δỹ` が ≪1 に潰れる | §4.2: レンジでなく**実近傍オフセット std で正規化**, smoke で入力分布確認 |
| **距離順ソート不安定**（流儀2弱点） | K増で CV が非単調にブレ | 流儀3 DeepSets へ（§5.3）。最初は流儀2で観察 |
| **γ\* がノイズ**（一様batchで近距離ビン空） | L2 が下がらない/暴れる | §6.4 空間タイルbatch + 井間ペアで 2D 化, h≤cutoff |
| **L1のみ MLP の外挿発散**（spline 類似） | テール井 form_all が ±数百ft | γ制約 + drift cap±100（既存）。V2 で発散の有無を観察 |
| **井内1D軌跡で方向情報が偏る** | 方向学習が方位偏重 | γ・特徴は**複数隣接井を混ぜて 2D 化**（§1.3, §6.4） |
| **過学習**（局所少量・低次元） | val pooled が train から乖離 | 2×50 小規模維持, early stop（リークフリー信号, §7.5）, seed平均 |
| **honest CV 楽観化**（部分集合の罠） | 小標本で良く見える | **必ず773フル**, flat=15.9099 を連結OOF配列で検算（§7.3） |
| **self除外で近傍枯渇**（学習時） | K_feat 本に満たない | §4.1: `k=k_feat+MAX_PTS_PER_WELL`, widen-until-k_feat |
| **fold 被覆バグ** | 15.9099 が崩れる/誤プール | random_state=0 固定 + 全井ちょうど1回 val の assert（§7.1） |
| **UK 比較が不公平**（LOO vs 5fold） | NK が不当に不利/有利 | UK-on-5fold を同一 fold で併走（§7.4） |
| **Kaggle 9h/ネット無効** | 学習が時間超過 | STEP間引き・ペアcap・shared・seed調整。shared×seed1 smoke で実測してから増やす |

---

## 11. 成果物と検証チェックリスト

- [ ] **EXP/exp110/README.md を着手時に先に作成**（施策・結果・結論）→ **docs/all_exps.md に1行追記**（theme/結果(CV・LB)/結論, CLAUDE.md）
- [ ] モジュール一式（`nk_common / nk_data / nk_variogram / nk_model / nk_loss / nk_train / nk_predict`）。**`run_step0_aniso_uk.py` は作らない**
- [ ] CVハーネス集計チェックサム: **flat = 15.9099 一致**（連結OOF配列）/ **UK-on-5fold ≈ 10.7**
- [ ] **V1–V4 の全773 honest CV 値** と 4 png（学習曲線 / per-well誤差分布 / ablation棒 / NK-vs-UK散布）
- [ ] 結論（数値ベース）を README に明記。提出した場合は docs/cv_lb_scores.md に CV↔LB を1行追記

---

## 12. 決定事項サマリ（設計 §8 を実装値に確定）

| 論点 | 本計画の決定 | 根拠 / 補足 |
|---|---|---|
| 差し替え範囲 | `predict_well` の `krige_uk` 1行のみ（exp029:313）。後段機構は温存 | nk_form_all は長さ len(df) を返す |
| アーキ | 近傍入力 全域1ネット（流儀2 MLP 2×50）, 不安定なら流儀3 DeepSets | 設計 §2/§4 |
| 近傍 K | **K_feat=最近傍“点”数**（UK の K=4“井”とは別物）を {4,8,16,32} スイープ | §4.1 |
| トレンド | 固定グローバル1次平面（案α）。係数 per-fold 保存 | γ* 基準安定（設計 §3） |
| 出力 | 正規化残差 r̃ → `form_all=trend+r̃·SR_f` | UK と地続き, ②土俵一致 |
| 正規化 | `Δx,Δy` は**実近傍オフセット std**, `r̃` は **SR_f=√(global-residual sill)**（partA でなく再fit由来） | §4.2/§6.1, 方向信号を潰さない |
| 損失① | 正規化再現 MSE（地層ごと SR_f 正規化） | 設計 §3 |
| 損失② | ペアγ（解法B, h≤cutoff, 空間タイルbatch）, **γは残差定義に再fit** | partA 直流用の不整合を修正（§6.1） |
| 損失③④ | 省略 | drift cap と重複 |
| λ | L1/L2 同オーダー正規化後 {0.1,0.3,1.0}。**λ=0 は V2 アブレーション専用**, V1 は暫定 0.3 | 設計 §3 |
| per-form/shared | **既定 shared**（地層平行→6×データ, SR_f 正規化のみで共通化）, V3 で per-form と比較 | [[exp106-geology-surface-estimation-error]], partA 同一c0/c/a |
| CV | 坑井単位 5-fold honest CV, 全773, **flat=15.9099 を連結OOFで検算**, **UK-on-5fold 併走**（同分割） | CLAUDE.md鉄則 + §7 |
| グループ化 | 不要（typewell 非参照） | 設計 §5 |
| 実行 | local=形状/smoke/集計checksum, Kaggle GPU=本学習・提出, MPS優先・CPUフォールバック | CLAUDE.md |
| **進め方** | **フル NK（L1+γ）を直接学習 → V1–V4 で測定**（go/no-go ゲート無し）。Step0/Step1 は置かない | ユーザ指示 / 設計 §7 |

---

### 付録: 既存知見への参照（recall slugs）

[[exp029-variogram-nugget-sill]] / [[exp106-geology-surface-estimation-error]] /
[[exp107-local-variogram-nogo]] / [[exp108-neighbor-set-ensemble-nogo]] / [[exp109-spline-mincurv-nogo]] /
[[exp104-uk-failure-master-axis]] / [[exp105-good-vs-bad-well-discriminator]] / [[exp001-baseline-cv-lb]]。
