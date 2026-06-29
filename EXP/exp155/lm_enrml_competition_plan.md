# LM-EnRML を ROGII コンペに適用する設計まとめ

## 1. 問題の対応関係

| 論文（LM-EnRML） | コンペ（ROGII） |
|---|---|
| 推定したいもの: 比抵抗・層境界 | 推定したいもの: TVT |
| 既知データ: LWD測定値 | 既知データ: 実測GR |
| フォワードモデル g(x): 電磁気シミュレータ | フォワードモデル g(x): Typewell補間（後述） |
| 出力: 事後TVT分布 | 出力: TVT列の平均（提出値） |

---

## 2. フォワードモデル g(x) の設計

### 基本的な考え方

Typewellは「TVT軸でのGRパターン」を持つ。  
TVT候補が与えられれば、Typewellを補間してその地点の理論GRを返せる。

```
g(tvt_candidate) → 理論GR列
```

ただし、水平坑井の実測GRとTypewellのGRは**系統的にズレる**（スケール・オフセットのズレ）。  
そのため、既知ゾーン（PS点より前）で補正係数を推定して使う。

### 補正係数の推定

```python
# 既知ゾーンで補正係数を推定
alpha = np.cov(horizontal_gr_known, typewell_gr_at_known_tvt)[0,1] \
      / np.var(typewell_gr_at_known_tvt)   # スケール
beta  = np.mean(horizontal_gr_known) \
      - alpha * np.mean(typewell_gr_at_known_tvt)  # オフセット

# 補正済みフォワードモデル
def g(tvt_candidate):
    raw_gr = interp1d(typewell_tvt, typewell_gr)(tvt_candidate)
    return alpha * raw_gr + beta
```

### 測定ノイズ分散 Cd の推定

補正後の残差から Cd を推定する。Cd はLM-EnRMLの更新式で「実測GRをどこまで信頼するか」を制御する。

```python
residuals = horizontal_gr_known - g(known_tvt)
Cd = np.var(residuals)  # スカラーで近似（対角Cd行列）
```

---

## 3. 事前アンサンブルの生成

### 考え方

- PS点直前のTVT値を起点にする
- Typewellのトレンド（変化量）を骨格として使う
- ガウスノイズを加えて40〜100通りの候補を生成する

候補の尤もらしさは**粗くて良い**。重要なのは：
1. 真値が候補群の範囲内に含まれること
2. 候補間に適度なばらつきがあること（感度行列の推定に必要）

sigmaは既知ゾーンのズレより大きめに設定し、更新式に絞り込んでもらう。

```python
tvt_start = tvt_input[ps_index - 1]  # PS点直前のTVT

tw_start_idx = np.argmin(np.abs(typewell_tvt - tvt_start))
delta_tvt_template = np.diff(typewell_tvt[tw_start_idx :
                              tw_start_idx + eval_len + 1])

sigma = np.sqrt(Cd) * 2.0  # 既知ゾーンのズレより少し大きめ
ensemble = np.zeros((N_ensemble, eval_len))
for j in range(N_ensemble):
    noise = np.random.normal(0, sigma, eval_len)
    delta = delta_tvt_template + noise
    ensemble[j] = tvt_start + np.cumsum(delta)
```

---

## 4. LM-EnRML 更新ループ

### 手法の核心

MCMCが100,000回のフォワード計算を要するのに対し、LM-EnRMLは：
- アンサンブル全体の共分散（ΔX, ΔD）から感度行列を近似
- 偏微分の計算が不要
- 40〜1000回のフォワード計算で収束

### 更新式（論文 式13）

```
x_{n+1,j} = x_{n,j} - ΔX・V_p・S_p・[(1+λ_n)I + S_p²]⁻¹・U_p^T・C_d^{-1/2}・(g(x_{n,j}) - d_j)
```

- ΔX: TVTアンサンブルの偏差行列
- ΔD: GRアンサンブルの偏差行列（SVDで安定化）
- λ_n: ダンピング係数（収束時に1/10、発散時に増加）
- d_j: 実測GRにノイズを加えた実現値

### 実装コード

```python
lambda_n = None

for iteration in range(10):
    # フォワード計算（全アンサンブル）
    D = np.array([g(ensemble[j]) for j in range(N_ensemble)])

    # 偏差行列
    dX = (ensemble - ensemble.mean(0)) / np.sqrt(N_ensemble - 1)
    dD = (D - D.mean(0))              / np.sqrt(N_ensemble - 1)

    # SVD（上位99%保持）
    U, S, Vt = np.linalg.svd(dD, full_matrices=False)
    cumvar = np.cumsum(S**2) / np.sum(S**2)
    p = np.searchsorted(cumvar, 0.99) + 1
    Up, Sp, Vtp = U[:,:p], S[:p], Vt[:p,:]

    # λの初期値設定
    if lambda_n is None:
        residuals_mean = D.mean(0) - horizontal_gr_eval
        lambda_n = float(np.mean(residuals_mean**2) / Cd)

    # 目的関数
    obj = sum(np.sum((D[j] - horizontal_gr_eval)**2) / Cd
              for j in range(N_ensemble)) / N_ensemble

    # 更新
    inner = (1 + lambda_n) * np.eye(p) + np.diag(Sp**2)
    ensemble_new = np.zeros_like(ensemble)
    for j in range(N_ensemble):
        res_j = D[j] - horizontal_gr_eval
        update = dX.T @ Vtp.T @ np.diag(Sp) \
               @ np.linalg.solve(inner, Up.T @ (res_j / Cd))
        ensemble_new[j] = ensemble[j] - update

    # 収束判定
    D_new = np.array([g(ensemble_new[j]) for j in range(N_ensemble)])
    obj_new = sum(np.sum((D_new[j] - horizontal_gr_eval)**2) / Cd
                  for j in range(N_ensemble)) / N_ensemble

    if obj_new < obj:
        ensemble = ensemble_new
        lambda_n /= 10
        if (obj - obj_new) / obj < 1e-3:
            break
    else:
        lambda_n *= 10  # 更新を棄却

# 提出値
tvt_pred = ensemble.mean(axis=0)
```

---

## 5. 注意点・落とし穴

### GR の NaN 処理
- g(x) への入力と残差計算の両方でNaN行をマスクする必要がある
- 事前に線形補間するか、残差計算時にNaN行を除外する

### 次元の扱い
- 1坑井あたり数千点のTVT列を一括で扱う
- SVDの打ち切りランクを小さめに設定して計算コストを抑える

### 9時間の実行制限
- 200本 × 反復10回 × アンサンブル40個のフォワード計算が必要
- g(x) の推論速度がボトルネック
- Typewell補間（scipy.interpolate）は軽量なので問題になりにくい

### Cd の設定
- 小さすぎる → Typewellとのズレを許さず発散しやすい
- 大きすぎる → 更新が弱くTVTが収束しない
- 既知ゾーンの残差分散から推定するのが最も現実的

---

## 6. 実装の優先順位

```
Step1: 既知ゾーンで α, β, Cd を推定する関数
Step2: アンサンブル生成
Step3: g(x) = 補正済みTypewell補間
Step4: 更新ループ
Step5: 1坑井で動作確認
       → 既知ゾーンの後半をPS点とみなして手元でRMSEを測る
Step6: 全訓練データで検証 → テスト提出
```

Step5の「既知ゾーンの後半を擬似評価ゾーンにする」方法で、  
提出前にRMSEを手元で測定できる。
