# exp246: exp234 本線採用手法の誤差を level / swing に分解する

## 施策（ユーザ依頼）

チームメイト yiyu の [EXPERIMENT_SUMMARY_20260715_JA.md](../../yiyu_/EXPERIMENT_SUMMARY_20260715_JA.md) は、
全手法を **RMSE だけでなく level / swing に分解**して評価している。同じ分解を **我々の exp234 本線採用手法**
に対しても計測する。

```text
RMSE² = level² + swing²
level = 井ごとの隠れ平均残差（水準ズレ, water-level offset）
swing = 井内で平均を除いた後の形状誤差
```

各井内で Σswing = 0（level と swing は直交）なので、pooled で **RMSE² = level² + swing² が厳密に成立**する。
arm は drift 予測なので `resid = pred_drift − true_drift = pred_TVT − true_TVT`（last_tvt が相殺）
→ **TVT 残差の分解と一致**。

## 実装

| ファイル | 役割 |
|---|---|
| [decompose246.py](decompose246.py) | [exp234/blend234.py](../exp234/blend234.py) の `setup`/`evalfull` を import し、projection 後の最終ブレンド per-point 予測から level/swing を算出 |
| [exp246_level_swing.csv](exp246_level_swing.csv) | 全手法・全アームの RMSE/level/swing |
| [exp246_level_swing.png](exp246_level_swing.png) | (左) 主要手法の level²/swing² 積み上げ (右) 各アーム単体の level vs swing 散布 |

**集計の正しさの検算**: flat persistence の pooled RMSE = **15.9099**（exp001 の公式 773 CV と厳密一致）
→ ハーネスの集計が公式指標と同一であることを確認済み（[CLAUDE.md](../../CLAUDE.md) の鉄則）。

### ★「本線」の定義に関する重要な訂正

exp234 README は「private 本命 = exp234_balanced, CV **7.1774**」と記すが、この 7.1774 は
[finalize234](../exp234/exp234_final_candidates.csv) の **geo=M2** 行の値であり、**実際に提出された NB**
（[build_submission_nb.py:56,324](../exp234/build_submission_nb.py#L324)）は **geo=M3・固定 α=0.22** を使う別構成。
本 exp では **実提出構成（CB=m23add + geo(M3) arm, 固定 α, +proj）** に忠実な値で計測した。
実提出 balanced の真の honest CV は **7.2208**（finalize の m3_d α=0.20 最適 7.2184 に近い）。

---

## 結果 ①: ★本線 exp234 A+B（実提出 NB, +proj）

| 手法 | α_geo | RMSE | level | swing | level が占める MSE 比 |
|---|---|---:|---:|---:|---:|
| **exp234_balanced（★private本命）** | 0.22 | **7.2208** | **5.4571** | **4.7287** | **57.1%** |
| exp234_safe | 0.18 | 7.2900 | 5.4913 | 4.7948 | 56.7% |
| exp234_private | 0.16 | 7.2455 | 5.4665 | 4.7554 | 56.9% |
| exp226_balanced（baseline） | — | 7.4179 | 5.6272 | 4.8332 | 57.6% |
| exp226_safe（baseline） | — | 7.4325 | 5.6184 | 4.8658 | 57.1% |
| exp226_private（baseline） | — | 7.3798 | 5.5894 | 4.8187 | 57.4% |

**exp234 の geo(M3) アーム追加は level・swing の両方を下げた**（balanced: level −0.170 / swing −0.105）。
ただし配分は変わらず、**残差の約 57% は依然 level（水準ズレ）**が占める。

## 結果 ②: 各アーム単体（raw, projection なし）

| arm | RMSE | level | swing | level 比 | 性格 |
|---|---:|---:|---:|---:|---|
| hgb（CB m23add） | 8.1132 | 6.1206 | 5.3257 | 57% | バランス型（最良 standalone） |
| geo（M3） | 9.3580 | 7.4482 | 5.6655 | **63%** | **level 寄り**（swing は pf/cnn より小さい＝形状は良い） |
| cnn（U2Net） | 9.2589 | 6.8126 | 6.2702 | 54% | swing 寄り |
| pf（PF） | 9.3577 | 6.9843 | 6.2278 | 56% | バランス型 |
| hmm | 11.0444 | 8.6219 | 6.9023 | 61% | level 寄り |
| warp | 11.3089 | 9.1739 | 6.6129 | **66%** | 強く level 寄り（[[exp228]] の raw WARP=井別offset と整合） |
| persistence | 15.9099 | 13.0952 | 9.0354 | **68%** | 純粋 level（横引き）|

geo(M3) は **swing が 5.67 と pf/cnn（6.2-6.3）より明確に小さく形状が良い**が、level が 7.45 と大きい。
= blend で geo が効くのは「形状の良さ」を持ち込むから、という [[exp239]]（WARP は絶対レベル未使用）と同系の構図。

---

## 結果 ③: ★yiyu 最良手法との比較 — **gap は全て level 軸**

| 手法 | RMSE | level | swing | 配分 |
|---|---:|---:|---:|---|
| **exp234_balanced（我々の本線）** | **7.2208** | 5.4571 | **4.7287** | 57 / 43（level 寄り） |
| yiyu: full249 anchor + sg/member（最新デプロイ可能 CV 勝者） | 7.0168 | **4.9637** | 4.9595 | 50 / 50（均衡） |
| yiyu: online-common member path（実行時ブロック） | 6.6992 | 4.8606 | 4.6101 | — |
| yiyu: 6.903 系 strict OOF アンカー | 8.0364 | 6.2125 | 5.0979 | — |

★**我々の本線は swing（形状）では yiyu 最良を上回る（4.73 < 4.96, −0.23）が、level（水準）で負ける（5.46 vs 4.96, +0.49）。**
→ **yiyu への CV 差 0.20ft は 100% level 軸で生じている**（swing はむしろ我々が良い）。

これは我々の既存知見と完全に整合する:

- [[exp228]] raw WARP 誤差の 66% は井別 offset（level）/ shape 床 6.61ft
- [[exp241]] WARP 誤差の 66% は井別 offset nugget で構造的に不可触
- [[exp029]] バリオグラムのナゲット √c0 ≈ 8ft = 井固有 offset は回収不可
- [[exp153]] 井別 offset は近似式で回収不能、8 へはアンサンブルのみ

**yiyu の Full249 anchor / member posterior / Engine-E level consensus は「井ごとの datum（水準）を
別エビデンスで詰める」設計**であり、まさに我々が nugget として諦めてきた level 軸を攻めている。
一方 **我々のブレンド（PF/CNN/WARP/HMM の脱相関）は swing 軸で先行している**。

## 結論

1. **集計は公式指標と一致**（persistence 15.9099 検算 OK）。分解値は信頼できる。
2. **本線 exp234_balanced の真値 = RMSE 7.2208 = level 5.4571 ⊕ swing 4.7287**
   （exp234 README の 7.1774 は geo=M2 行の取り違え。実提出は geo=M3・7.2208）。
3. **残差の約 57% は level（水準ズレ）**。geo アーム追加で level/swing 双方が下がったが配分は不変。
4. ★**yiyu 最良との差 0.20ft は全て level 軸**。swing（形状）は我々が勝っている。
   → **次に伸ばすなら level（井別 offset）軸**。yiyu の anchor/member posterior 型の
   「井ごと datum を別エビデンスで詰める」機構が、我々のブレンドに欠けている軸。

## 次手（示唆）

- 本線は swing で先行、level で劣後。**level 専用のサイドカー**（yiyu の UPF-level 10特徴が
  full249 で level −0.35 を出した実績）を我々のブレンド/CB に足す方向が、床（nugget）に阻まれず
  残る余地の可能性。ただし [[exp208]]（typewell ref term は oracle −0.43 だが leak-free 推定不能）
  の壁があるため、level 軸は「情報が取れるか」次第。
