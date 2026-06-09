## チートメソッドの設計書

### 問題の再定義

```
旧：水平井の軌跡を逐次追跡する
新：垂直井GRを線形変換して水平井GRに最適フィットさせる
```

---

### アルゴリズムの全体像

```
Step 1: 水平井GRの特徴的な区間を検出
Step 2: 垂直井GRをスケール変換してフィット
Step 3: max/minからTVTを推定
Step 4: 残差の大きい区間をアンカーで補正
```

---

### Step 1: GRランドマークの検出

水平井のGRから**極値（ピーク・バレー）**を抽出します。

```python
from scipy.signal import find_peaks

# 高GR（泥岩層）のピーク
peaks_high, _ = find_peaks(h_gr_smooth, prominence=20)

# 低GR（砂岩層）のバレー
peaks_low, _ = find_peaks(-h_gr_smooth, prominence=20)
```

これらは**位置が特定しやすいランドマーク**になります。

```
GR
↑
│  ▲         ▲       ← ランドマーク（高GR）
│ ╱ ╲   ╱╲  ╱ ╲
│╱   ╲ ╱  ╲╱   ╲
│     ▼          ▼   ← ランドマーク（低GR）
└──────────────────→ MD
```

---

### Step 2: スケール変換フィット

垂直井GRを線形変換して水平井GRに合わせます。

```python
from scipy.optimize import minimize

def objective(params):
    a, offset = params
    # 垂直井GRをスケール変換
    tvt_transformed = a * h_tvt_init + offset
    # 変換後のTVTで垂直井GRを参照
    gr_predicted = np.interp(tvt_transformed, 
                             t["TVT"].values, 
                             t["GR"].values)
    return np.sqrt(np.mean((gr_predicted - h_gr_smooth)**2))

# 初期値と探索範囲
result = minimize(objective, 
                  x0=[1.0, 0.0],
                  bounds=[(0.5, 2.0),   # a: スケール
                          (-0.8, 0.8)]) # offset: 平行移動
a_opt, offset_opt = result.x
```

---

### Step 3: max/minからTVT推定

```python
# フィットしたパラメータからTVT範囲を推定
tvt_min = t["TVT"].min() * a_opt + offset_opt
tvt_max = t["TVT"].max() * a_opt + offset_opt

# ゼロ次近似
tvt_predicted = (tvt_max + tvt_min) / 2

# より精密な推定（スケール変換後の軌跡）
tvt_refined = a_opt * h_tvt_estimated + offset_opt
```

---

### Step 4: アンカーベースの補正

ランドマークが見つかった区間は**高精度で位置が特定できる**ので、そこでリセットします。

```python
anchors = []
for peak_idx in peaks_high:
    # 水平井のGRピークに対応する垂直井の位置を探す
    gr_value = h_gr_smooth[peak_idx]
    # 垂直井で同じGR値を持つ候補を探す
    candidates = np.where(
        np.abs(t["GR"].values - gr_value) < threshold
    )[0]
    if len(candidates) > 0:
        anchors.append({
            "md_idx": peak_idx,
            "tvt": t["TVT"].values[candidates[0]]
        })

# アンカー間を補間
for i in range(len(anchors)-1):
    a0, a1 = anchors[i], anchors[i+1]
    # この区間のTVTをアンカー値で補間
    tvt_segment = np.linspace(a0["tvt"], a1["tvt"],
                               a1["md_idx"] - a0["md_idx"])
```

---

### 全体の構造

```
水平井GR（実測）
　↓
ランドマーク検出（極値）
　↓
垂直井GRをスケール変換してフィット（a, offset最適化）
　↓
┌─────────────────────────────┐
│ アンカーあり区間             │
│ → アンカーで直接TVT確定      │
├─────────────────────────────┤
│ アンカーなし区間             │
│ → (max+min)/2 で近似        │
└─────────────────────────────┘
　↓
TVT推定完成
```

---


### 実装の優先順位

```
1. スケール変換フィット（Step2）← 最も効果大
   → まずここだけ実装してRMSEを確認

2. ランドマーク検出（Step1）
   → アンカーの質を上げる

3. アンカーベース補正（Step4）
   → 局所的な精度向上

4. アンカー間のDP（sleep3rの発想）
   → さらなる精度向上
```

---

### 注意点

**スケール変換の仮定が崩れるケース**

```
・地層が大きく傾いている区間
・GRパターンが繰り返す区間（似た地層が複数）
・データ欠損が多い区間
```

これらはアンカーが少なく誤マッチしやすいので、現状コードのバックトラック的な保守戦略を**フォールバック**として残しておく設計が安全です。