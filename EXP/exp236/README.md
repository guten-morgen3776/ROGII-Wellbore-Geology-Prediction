# exp236: public LB 特化の1本 — 「重みを LB 側へ振って exp226 balanced(6.897)を割る」

## 施策（ユーザ依頼）

exp234a はアームだけ改善して**重みは exp226 のまま**だった。提出枠が1つ余っているので、
**重みを public 側に振り、exp226 balanced の実測 6.897 を割る**候補を1本だけ作る。

## 鍵になった気づき: **public LB は「固定52井」の値**

public LB は毎回同じ52井で計算される。したがって **各アームの standalone 実測 LB は"運"ではなく、
その固定集合上の事実**である。

| arm | 実測 public LB | honest CV | **LB − CV（public 有利度）** |
|---|---|---|---|
| **hmm**(exp224) | 8.604 | 11.044 | **−2.44** ← 圧倒的に public 有利 |
| **warp**(exp207) | 9.422 | 11.309 | **−1.89** |
| **pf**(exp219) | 8.098 | 9.358 | −1.26 |
| cnn(exp176) | 9.107 | 9.259 | −0.15 |
| CB(m23add) | ~8.02 | 8.113 | −0.10 |
| geo(exp233 M3) | 10.359 | 9.358 | **+1.00** ← public 不利 |

→ **public を狙うなら hmm/warp/pf を厚く、cnn を落とし、geo は入れない**。

## 2つの LB 予測モデルの検定（[armcheck236.py](armcheck236.py)）

判断を誤らないため、まず「どちらのモデルを信じるか」を決めた。

| arm | 実測 LB | `est_recon`（exp175 public井復元）の予測 | 誤差 |
|---|---|---|---|
| warp | 9.422 | 11.456 | ❌ **+2.03** |
| hmm | 8.604 | 10.194 | ❌ **+1.59** |
| pf | 8.098 | 7.806 | ✅ −0.29 |

🔴 **`est_recon` は最も public 有利な2アームを大外し** → **public 判断には使えない**
（public井の復元が hmm/warp の優位を再現できていない）。
→ 採用: **`model_rmse(w, 観測アームLB, ρ)`**（= exp222/exp226 の balanced を導いた式。アームの実測 LB をアンカーにする）。

## 予測モデルの校正（[biascheck236.py](biascheck236.py)）★LOO 検証済

`model_rmse` は楽観バイアス（平均 −0.42）を持つ。**そのバイアスは「分散化利得 div」に線形**だと分かった
（div = Σw·LB_arm − model_rmse = モデルが当て込む打ち消し量。**corr(div, err) = +0.77**）。

- 定数バイアス補正: 残差 sd 0.100
- **div 依存補正: 残差 sd 0.070**
- **leave-one-out 検証: bias +0.002 / MAE 0.070 / sd 0.091** ← ホールドアウトでも ±0.09 で当たる

| 実測点 | LOO 予測 | 実測 LB | 誤差 |
|---|---|---|---|
| exp226 safe | 7.102 | 7.115 | −0.013 |
| exp226 balanced | 7.045 | 6.897 | +0.148 |
| exp226 private | 7.068 | 7.160 | −0.092 |
| exp234a safe | 7.099 | 7.006 | +0.093 |
| exp234a balanced | 6.945 | 7.037 | −0.092 |
| exp234 safe | 7.225 | 7.212 | +0.013 |
| exp234 balanced | 7.080 | 7.120 | −0.040 |

## 候補と結論（[search236.py](search236.py)）

convex grid（pf/CB/cnn/warp/hmm, step .05）× pers 7段 = 74,382 点を評価。

| 候補 | pf | CB | cnn | warp | hmm | pers | honest CV | **予測 LB** | **P(< 6.897)** |
|---|---|---|---|---|---|---|---|---|---|
| exp234a_balanced（提出済） | .277 | .378 | .101 | .252 | .160 | −.168 | 7.3582 | 6.980 | 18%（実測 **7.037**） |
| **★min_public（本NB）** | **.2875** | **.2875** | **0** | **.2875** | **.2875** | **−.15** | 7.5488 | **6.767** | **92.5%** |
| min_public\|CV悪化≤0.10 | .2875 | .345 | 0 | .2875 | .230 | −.15 | 7.4507 | 6.801 | 85.5% |

**→ [submission_exp236_pub_nb.ipynb](submission_exp236_pub_nb.ipynb) を提出（予測 6.767 ± 0.091）。**

## ⚠ これは public 専用の賭け

honest CV（= private 期待）は **7.5488** で、exp226 balanced（7.4179）より**悪い**
（cnn を捨て、CV の悪い hmm/warp を厚くしているため）。
**private 枠には絶対に選ばないこと**（private 本命は [exp234](../exp234/README.md) の `exp234_balanced`, honest CV **7.1774**）。

## ファイル

- [armcheck236.py](armcheck236.py) … est_recon vs 実測アーム LB（どちらのモデルを信じるかの検定）
- [biascheck236.py](biascheck236.py) … model_rmse のバイアス構造 + LOO 検証
- [search236.py](search236.py) / [exp236_candidates.csv](exp236_candidates.csv) / [exp236_search.png](exp236_search.png) … 重み探索
- [build_submission_nb.py](build_submission_nb.py) → [submission_exp236_pub_nb.ipynb](submission_exp236_pub_nb.ipynb)

## ★結果（LB 実測, 2026-07-14）— **予測 6.767 → 実測 6.775（誤差 +0.008 = 0.09σ）**

| | honest CV | 予測 LB | **実測 public LB** | 誤差 | vs exp226 balanced |
|---|---|---|---|---|---|
| **exp236_pub** | 7.5488 | **6.767 ± 0.091** | **★6.775** | **+0.008** | 🟢🟢 **−0.122（team 最良 public LB 更新）** |

（実行時間 約4h。exp226/exp234 と同じ PF 律速で、9h 制限に十分余裕）

### 🟢🟢 手法が完全に当たった

- **予測誤差 +0.008 ft = LOO sd（0.091）の 0.09σ**。8点目の校正データとしても最良の当たり。
- **public LB は「固定52井」の値であり、アームの実測 LB をアンカーにすれば ±0.09 で予測できる**ことが
  実証された。今後の public 特化は **設計して当てにいける**（総当たり提出は不要）。
- LB − CV = 6.775 − 7.5488 = **−0.774** = 全提出中で最大の favorable gap。
  これは偶然ではなく、**public 有利アーム（hmm −2.44 / warp −1.89 / pf −1.26）を意図的に厚くした結果**。

### 検証された3つの主張

1. **`est_recon` は public 判断に使えない**（warp +2.03 / hmm +1.59 を外す）→ 使わなくて正解だった。
   もし est_recon を信じていたら min_public は「7.02 = 悪化」と判定して**この 6.775 を逃していた**。
2. **model_rmse の楽観バイアスは分散化利得 div に線形**（corr +0.77）→ この補正が効いた。
3. **hmm/warp の public 優位は固定52井の性質**であり、厚く積めば再現する。

### 更新された LB 校正データ（8点）

| 提出 | 予測(div補正) | 実測 LB | 誤差 |
|---|---|---|---|
| exp226 safe / balanced / private | 7.102 / 7.045 / 7.068 | 7.115 / 6.897 / 7.160 | −0.013 / +0.148 / −0.092 |
| exp234a safe / balanced | 7.099 / 6.945 | 7.006 / 7.037 | +0.093 / −0.092 |
| exp234 safe / balanced | 7.225 / 7.080 | 7.212 / 7.120 | +0.013 / −0.040 |
| **exp236_pub** | **6.767** | **6.775** | **+0.008** |

## ⚠ private 枠には選ばないこと（再掲）

honest CV は **7.5488** で exp226 balanced（7.4179）より悪い。
**private 本命は [exp234](../exp234/README.md) の `exp234_balanced`（honest CV 7.1774）**。
exp236 の 6.775 は「public 52井に特化して private を犠牲にした」結果であり、
private 200井では平均回帰する（LB−CV −0.774 の大半は public 特化の設計利得）。
