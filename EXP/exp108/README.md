# exp108 — 近傍井「組み合わせ」を複数サンプリング → Kriging → 平均/重み付き結合

> ユーザ提案: 現状は単純距離で近傍4井を固定選択。代わりに **近傍井の組み合わせを複数サンプリング**して
> それぞれ Kriging 推定し、平均/重み付きで結合する。多様性要因として、単純距離以外に
> **距離つきベクトル和で方向性を意識した選択**(directional/coverage-aware)も入れる。

honest 全773井 CV(K_pred=4基準 exp029=10.6414)。掃引→敵対検証(再計算/効く結合探索/機序)→
**検証agentが見つけた「−0.09改善」を私が独立に分解し、damp緩和の罠だと判明**。

> ⚠️ 注: 検証agent作成の初版READMEは「rawuk結合で −0.09 の honest改善」と結論したが、**私の独立分解でこれは誤り**と判明。
> その rawuk結合は damp に `min-kmin`(減衰を弱める)を混入しており、利得の正体は ensembling でなく **damp緩和(LB非転移の罠)**。本READMEが訂正版。

## 結論(先に)
**NO-GO。近傍井組み合わせの ensemble は単一nearest4(10.6414)を超えない(公平な純利得 −0.007ft=ノイズ)。**
- **FINAL レベル結合**(各メンバーの最終予測を結合): 最善 near4+dir4 knerr加重=10.6420(**+0.0006=タイ**)、他は全悪化(bagging +0.61, K混合 +0.05)。
- **RAWUK(面)レベル結合**(各メンバーの kriging 面を結合してから1回 damp): damp を**公平に保てば**(=単一near4が10.6414を厳密再現)純 ensembling は **−0.007ft(near45+dir4)=ノイズ規模**。
- ★**検証agentの「rawuk結合 −0.09」は ensembling でなく `min-kmin`(減衰を弱める)の混入**。独立分解: −0.09 = **減衰緩和 −0.048(平均なしでも出る)** + 面平均 −0.043(減衰下でのみ顕在)。
  減衰緩和は exp024/[[exp027]] の damp-relaxation と**同一レバー=CV利得→LB非転移の確定罠**。→ 採らない。
- **directional 選択(距離つきベクトル和)**は単体で悪化(10.86, 遠い井を選ぶ)、trust加重の追加メンバーでも中立。多様性として価値を生まない。

## なぜ平均が効かないか(機序・検証で確定)
- メンバーは**ほぼクローン**: 最終予測の相互相関 0.99999、誤差相互相関 0.975(dir_4 だけ僅かに多様 0.955 だが最も不正確=「違う方向に外れているだけ」)。
- 非最近傍メンバーは**系統的に悪く共通の負バイアス**(全メンバー −0.82〜−1.04ft 過小): near_4=10.64(最良)<near_5=10.70<near_6=10.79<near_3/dir_4=10.86。メンバー平均=10.66 で**最良単体より悪い**=averaging は「より悪い井を混ぜる」。
- ★**メンバー間 disagreement の 98% は共有 cross-well nugget**([[exp106-geology-surface-estimation-error]]): 平均で消せる private 成分は **1.995%** のみ。
  理想的(独立)bagging でも床は **RMSE 10.6865 > 最良単体 10.6414** = **原理的に勝てない**。
- diversity は exp030 の ~63倍(2.16 vs 0.034 ft²)あるが、その diversity は「遠い=より悪い井」追加由来でバイアス注入。[[exp030]](self-ensemble無益)/[[exp029-extrap-vs-interp]](K=4最良)と整合。

## 再現
```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp108/exp108_compute.py --procs 8   # FINAL-level 結合 sweep → exp108_well.csv
$PY EXP/exp108/exp108_rawuk.py   --procs 8   # RAWUK-level 結合(公平damp=mean-kmin, 単一near4が10.6414厳密再現) → exp108_rawuk_well.csv
$PY EXP/exp108/exp108_damptest.py            # ★「−0.09」分解: min-kmin(減衰緩和) vs 面平均
$PY EXP/exp108/make_fig.py                   # fig_ensemble_vs_single.png(3panel: final/rawuk/分解)
# 敵対検証(agent生成): exp108_combo.py(min-kmin採用→過大評価の出所), exp108_combo.npz
```
検算(全): **flat=15.9099 / 単一near4=10.6414(exp029一致)**=ハーネス健全。

## 設計
- 各井 M=12 最近傍プールから複数メンバー neighbor-set: `near_K`(K∈{3,4,5,6,8}最近傍)、`dir_K`(距離つきベクトル和 `Σ(1/d)·û` を貪欲最小化=target を囲む方向均衡, K∈{4,6})、`bag_j`(8最近傍からランダム4部分集合)。
- メンバー = exp104 完全パイプライン。結合は **FINAL レベル**(平均/knerr加重)と **RAWUK レベル**(面を平均→1回 damp)。
- ★公平性: RAWUK の damp に **mean-kmin** を使うと単一メンバーが exp029 を厳密再現(利得を damp法と分離)。`min-kmin` は減衰を弱める別レバーで混同禁物。

## 結果(全773 honest CV)
### FINAL レベル(exp108_compute)
| config | RMSE | Δ |
|---|---|---|
| **単一 near4(exp029)** | **10.6414** | — |
| near4+dir4 knerr | 10.6420 | +0.0006(タイ) |
| near4+dir4 mean | 10.6487 | +0.007 |
| K混合{3,4,5,6} mean | 10.6908 | +0.049 |
| full ens / 単一K=8 | 10.77 | +0.13 |
| 単一 dir4 | 10.8634 | +0.222 |
| bagging(4-of-8) | 11.24–11.26 | +0.60 |

### RAWUK レベル(公平 damp=mean-kmin, exp108_rawuk)
| config | RMSE | Δ |
|---|---|---|
| **単一 near4** | **10.6414**(厳密再現) | — |
| near45+dir4 | 10.6346 | **−0.0068**(ノイズ) |
| near4+dir4 | 10.6426 | +0.0013 |
| 他(near混合/dir6追加) | ≥10.66 | 悪化 |

### 「−0.09」の正体分解(exp108_damptest, 全773)
| | RMSE | Δ vs near4 |
|---|---|---|
| 単一 near4(prod damp=min-formation) | 10.6414 | — |
| ens near45dir4 **min-kmin**(agent法) | 10.5509 | **−0.0904** |
| **near4単独 + min-kmin(平均なし, 減衰のみ)** | **10.5939** | **−0.0475** |
| ens near45dir4 mean-kmin(公平) | 10.6346 | −0.0068 |

→ agent の −0.09 = **減衰緩和 −0.048(平均しなくても出る=純粋に damp を弱めた効果)** + 面平均 −0.043(減衰下でのみ顕在)。
**減衰緩和は exp024/[[exp027]] で CV−1.0→LB非転移と確定済の罠**。純 ensembling は −0.007(ノイズ)。
(参考: 検証の oracle 上限は global線形 10.54=headroom小[exp030同様], per-well選択 9.20=不可約correspondence[exp106]で学習不能。honest学習重みNNLS OOF=10.645≈tie, inverse-variance全悪化。)

## スコアへの含意
- **本線は単一 nearest-4 据え置き**。近傍井組み合わせの ensemble は、公平に測れば noise(−0.007)、見かけの利得は damp緩和(LB非転移)。
- directional 選択は価値なし([[exp104-uk-failure-master-axis]]/[[exp106-geology-surface-estimation-error]]: 被覆幾何は誤差をほぼ説明しない、と整合)。
- damp緩和(min-kmin/距離ゲート)を試すなら ensembling と無関係の別施策として typewell-group holdout 必須(exp027 で LB罠確定なので低優先)。

## 一行サマリ
近傍井組み合わせを複数サンプリング→Kriging→結合は **NO-GO**: 単一nearest4(10.6414)を超えない(公平な純 ensembling 利得 −0.007=ノイズ)。
メンバーはほぼクローンで disagreement の **98% が共有 cross-well nugget**([[exp106-geology-surface-estimation-error]])=理想 bagging でも床10.69で原理的に勝てない([[exp030]]/[[exp029-extrap-vs-interp]] と整合)。
★検証agentの「−0.09改善」は私の独立分解で **damp緩和(LB非転移罠)の混入**と判明(減衰のみで−0.048)。directional 選択も無効。
