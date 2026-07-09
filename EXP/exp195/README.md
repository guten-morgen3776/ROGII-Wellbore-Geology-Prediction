# exp195: 公開NB「K16 spline + kernel kNN + adaptive kappa(d)」の移植と honest 773 CV

## 施策
公開 NB [`pub_nb/rogii-k16-spline-kernel-knn-adaptive-kappa.py`](../../pub_nb/rogii-k16-spline-kernel-knn-adaptive-kappa.py)
をローカル実行できる形へ移植し、**train 773 井フルで honest LOO CV** を測る。

### 手法（元NB）
純幾何の path-integral 型。恒等式 `dTVT = -dZ + drift`（[[exp116]]）に忠実。

```
TVT(row) = TVT_input(PS) + cumsum( kappa_seg * ( -dZ + c_hat_seg ) )
  c_hat = D_hat * cos(az - THETA0)            THETA0=118.4°(地域up-dip方位)
  D_hat = ガウスカーネル kNN(k=15, h=500ft) を「脱投影ドリフト場」上で内挿
          脱投影 D = c/cos(az-THETA0) で坑井の向き依存を除いた真ディップ強度
  c     = 各訓練井の (R0 - cumsum(-dZ)) を弧長の区分線形スプライン(K=16)へ分解した傾き
  kappa = ドナー距離5ビンごとの収縮係数(buffered-LOOで同時フィット, 遠いほど flat 寄せ)
  gate  = |cos(az-THETA0)|<0.35(ディップにほぼ直交)のセグメントは増分0(flat持続)
```
= UK/geom系（[[exp072]][[exp117]]）の親戚を、ディップ方位で明示パラメータ化＋距離適応収縮したもの。GRは一切不使用（[[exp066-which-is-geometry-not-gr]]と整合）。

## honest CV の作り方（2つのリークを両方潰す）
- **(1) ドナー場の内挿**: 対象井を `field` から除外（`kernel_knn` の `own_wi` 除外）= leak-free。
- **(2) kappa の同時フィット**: 正規方程式 `A=ΣG^TG, y=ΣG^Ty` は井ごとに加法的なので、
  対象井 w の寄与 `(A_w, y_w)` を全体から引いて `solve(A-A_w, y-y_w)` すれば
  **w を含まない nested-LOO kappa**（追加コストほぼ0で完全 leak-free）。
- headline = honest(nested kappa)。参考に global kappa（元NB式=僅かにリーク）も併記。

`python EXP/exp195/exp195_k16_spline_knn_cv.py`（**5.5秒**、numpy のみ・GBDT不要）

## 結果（773 honest pooled RMSE）

| 手法 | pooled RMSE | 備考 |
|---|---|---|
| persistence(flat) | **15.9099** | exp001 と**厳密一致**→集計は公式773 CVと同一（検算OK） |
| **K16 kNN honest** | **9.7766** | ★nested-LOO kappa（完全 leak-free） |
| K16 kNN global-kappa | 9.7087 | 元NB式（kappaに僅かリーク）。差 +0.068 → kappa は律速でない |
| （参考）UK exp117 base | 10.6217 | [[base-is-exp117-not-dist-top4]] |
| （参考）U2Net exp140 | 10.18 | [[exp140-u2net-v2-honest-cv-1018]] |
| （参考）likpf+HGB exp143 | 9.54 | [[exp143-likpf-is-the-strong-feature]] |

`kappa (global) = [0.812, 0.722, 0.618, 0.372, 0.109]`（ドナー距離ビン <750/750-1500/1500-2500/2500-4000/>4000ft、遠いほど強収縮）。

### ドナー距離ビン別 RMSE（honest）
| ドナー距離(ft) | n | RMSE |
|---|---|---|
| 0–500 | 202k | **7.27** |
| 500–750 | 963k | 7.29 |
| 750–1000 | 1098k | 8.49 |
| 1000–1500 | 967k | 10.99 |
| 1500–2500 | 436k | 13.69 |
| >2500 | 118k | 13.78 |

→ 近ドナー(<750ft=全体31%)で ~7.3、遠(>1500ft)で ~13.7。**強い距離依存**。
元NB主張「~500ft=9.67 / >=1500ft=11.53」に対し、honest フルでは近距離はもっと良く(7.3)遠距離はもっと悪い(13.7)が、**全体 9.78 は元NB headline 9.67 とほぼ一致**。

### per-well 分布（テール＝ブレンド安全性）
- median **6.18** / mean 7.74（テール重）/ p90 14.3 / p95 17.3 / p99 27.7。worst ~50–56ft。
- **148/773 (19.1%) の井で persistence より悪い**（motion が裏目=破滅井テール）。

![cv](exp195_cv_results.png)

## 提出結果（2026-07-07）
- **public LB = 10.793**（honest CV 9.7766 → **LB−CV = +1.02 の unfavorable gap**）。
- ★**元NB著者の favorable-draw 論拠「test井ドナー ~480–1130ft と近い→~9.67の良regime」を実LBが反証**した。
  近ドナーでも spatial interpolation（UK/kNN 内挿）は public を罰し、CV より +1.02 悪化した。
- 機序は完全に既知の系譜：**UK/geom 族の空間内挿は public-unfavorable**（[[exp175]]軸2 の spatial shift）。
  exp192(offset-UK, LB−CV +1.39) / exp185「UK=public-unfavorable」/ exp178 private_safe(hgb寄せ +0.355) と同一。
- → **standalone としては NO-GO**（LB 10.793 は本線 blend exp152 8.160 / exp094 8.545 に遠く、
  UK族 standalone は LB で closed）。純幾何ゆえ PF/CNN/HGB との直交性は残るので、
  **favorable度が balanced な混合内のブレンドアーム**としての価値は別途（未検）。

## 結論・採否
- **🟢→🔴 standalone は NO-GO**（honest 773 CV = 9.78ft は強いが **LB 10.793 で非転移**）。純幾何・5.5秒・leak-free で、
  UK(10.62)・U2Net(10.18)を上回り likpf+HGB(9.54)に迫る。集計は persistence=15.9099 一致で検証済。
- 機序は UK と同族（近傍井の既知ドリフトを内挿）だが、**ディップ方位で脱投影＋距離適応収縮**が効いて UK を約 -0.85ft 上回る。
- ⚠️ **強い距離依存＝favorable-draw 感度**（[[exp175]]軸1）。元NB論拠「test 井のドナーは ~480–1130ft と近い→良い regime」は公開 LB では有利に出やすいが private の距離分布次第。
- ⚠️ **19% の井で persistence 割れ・重テール**＝凸ブレンドの downside 保護は必要（[[exp152]][[exp178]]）。

## 次の一手（未実施・提案）
1. **ブレンドアーム化**: exp178 balanced（PF⊕HGB⊕CNN）や exp152 との ρ_between と凸ブレンド上積みを測る。純幾何なので既存アーム（PF/CNN/HGB）と直交性が期待でき、9.78 の質と相まって多様性源になりうる。
2. **LB プローブ**: test 井ドナー ~480–1130ft の favorable regime を実 LB で確認（favorable-draw の実測、[[exp175]]）。
3. **重テール対策**: gate 閾値 / kappa ビン / 遠ドナー井の flat フォールバックで 19% の persistence 割れを削れるか。
