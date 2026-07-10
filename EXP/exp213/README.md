# exp213 — 5アーム多様性ブレンド: PF(exp211) ⊕ HGB(exp202) ⊕ CNN(exp176) ⊕ ★WARP(exp207) + projection

> ユーザ依頼: exp209(★LB 7.773, team 最良)をベースに多様性を増やす。
> (1) PF アームを exp169C → **exp211**(selector_decorr anchor + 崩壊井UK救済, honest 9.571)へ差替、
> (2) **exp207_raw**(純GR WARP)を新アームとして採用、
> (3) 単純結合に加え **相関考慮の per-well ゲート**と **多段階((A+B)+C)** ブレンドも試す、
> (4) 各手法の **CV/LB 関係**を比率決定に反映。実装 exp213。

## 構成(exp209 からの変更)

| arm | exp209 | **exp213** | honest CV | public LB | 備考 |
|---|---|---|---|---|---|
| pf | exp169C(9.778) | **exp211 winner** | **9.571** | 8.271(実測) | selector_decorr⊕UK救済([[exp211]]) |
| hgb | exp202 | exp202(据置) | 8.354 | **8.139** | exp195特徴, favorable([[exp202]]) |
| cnn | exp176 | exp176(据置) | 9.259 | 9.107 | refined31 U2Net |
| **warp** | — | **exp207_raw(新設)** | 11.309 | 9.422 | 純GR WARP, ρ0.46-0.51 で強脱相関([[exp207]]) |
| pers | 0 | 0(de-shrink) | 15.910 | 15.883 | |

## 方法(exp178 枠の 5アーム化)

- **per-point 残差 Gram**(exp034 canonical 3,783,989点)で任意 affine ブレンドの honest CV = wᵀGw を瞬時評価(leak-free)。
- **projection**(exp094 deg4/raw_w0.30)を最終ブレンドに1回適用(exp209 と同一)。
- **anchored-corr LB モデル**(exp178 calib): `LB²=Σ wₐw_b ρ_ab LBₐLB_b`。private marginal = 各アームの honest CV(=private 期待, 鉄則)。
- **exp211 winner の per-point OOF を再生成**([build_pf_oof.py](build_pf_oof.py)): exp211 は per-well Gram(per_well8.csv)しか
  保存しておらず、selector_decorr(routed-scale)の per-point が無い。build_gram8 のエンジンを忠実流用して
  base/combined/beam/selector/uk/stiff/selector_decorr/**winner211** を per-point 再生成(bit-parity 済)。

### 検証(harness)
- **集計検算**: flat persistence pooled = **15.9099**(公式773 CV と一致 → ハーネス集計正)。
- **exp209 再現**: dropin 重み(0.374/0.418/0.308/warp0/pers−0.10)→ CV+proj **8.0086** = exp209 実測 8.009 に一致。
- **LB モデル較正**: exp152(stack⊕cnn)model 8.188 vs 実測 8.160(+0.028)。

## 結果(★exp211 pf 確定, [finalize213.py](finalize213.py)/[riskcheck213.py](riskcheck213.py))

### ★提出 public LB(2026-07-10)= team 最良更新
| variant | honest CV+proj | **public LB** | LB−CV | vs exp209(7.773) |
|---|---|---|---|---|
| **safe(本命)** | 7.640 | **7.348** | −0.292 | **−0.425** |
| **private(積極)** | 7.5717 | **7.353** | −0.219 | −0.420 |

- **★★★team public LB 最良更新**(exp209 7.773 → **7.348**, −0.425)。予測 actual pubLB ~7.3-7.5 を的中(anchored-corr est ~7.07 + ~0.28楽観)。
- ★**safe(honest CV 7.640)が public LB で private(honest CV 7.572)に実質タイ〜僅か良(7.348 vs 7.353, 52井ノイズ内)**=warp集中の懸念は public では顕在化せず。
- **public では safe/private を分離不能**(差0.005)。honest CV(=private期待)は private 7.572<safe 7.640 だが warp依存(reshape-only p95+0.04)ゆえ model-risk で safe が上 → **2枠=safe(本命)+private(積極)で確定運用**。

### アーム(honest 773 CV / public LB)と残差相関
| arm | CV | LB | LB−CV | ρ(vs warp) |
|---|---|---|---|---|
| pf(exp211) | 9.579 | **8.271**(実測) | −1.31 favorable | 0.51 |
| hgb(exp202) | 8.354 | 8.139 | −0.22 mild | 0.51 |
| cnn(exp176) | 9.259 | 9.107 | −0.15 mild | 0.46 |
| warp(exp207) | 11.309 | 9.422 | **−1.89 大favorable** | 1.00 |

**warp は残差相関 0.46-0.51 で最も脱相関** → 多様性利得の主源。

### 主要操作点(projection deg4/raw_w0.30 込み, honest CV+proj = private 期待)
| op | 重み(pf/hgb/cnn/warp/pers) | CV+proj | 推定 pubLB+proj | Δ vs exp209 |
|---|---|---|---|---|
| exp209_dropin(pf=exp211) | 0.37/0.42/0.31/0/−0.10 | 7.948 | 7.39 | pf差替のみ −0.061 |
| **★safe(本命)** | 0.22/0.495/0.22/0.165/−0.10 | **7.640** | 7.07 | **−0.37** |
| **private(積極)** | 0.1725/0.5175/0.23/0.23/−0.15 | **7.572** | 6.97 | **−0.44** |
| （参考）exp209 実測 | exp169C 3アーム | 8.009 | LB 7.773 | — |

### 主要知見
1. **WARP 追加が最大レバー**: exp209_dropin(warp0, pf=exp211)7.948 → warp 追加+再最適で **7.57-7.64**。
   affine 最適で warp を抜くと 7.646→7.983(**+0.337 悪化**)= warp は正味 −0.34 の脱相関利得。
   bootstrap **P(改善)=1.00 / group p95 −0.28〜−0.29**(well・group)= thin-tail でない頑健利得。
2. **pf 差替(exp169C→exp211)単体**でも 3アームが 8.009→7.948(−0.061)。exp211(CV9.579<9.778)が効く。
3. **per-well 相関ゲートはほぼ無利得**(−0.007): 強い global blend の上では崩壊ゲート rescue が効かない
   ([[exp194]]/[[exp128]] と整合: per-well 学習重み=unlearnable nugget, selection=capped)。honest に試した結論。
4. **多段階(decorr(pf⊕warp)+batch(hgb⊕cnn)+outer)≈ unconstrained affine**(7.578≈7.562)。
   少DOF で頑健=良いパラメータ化だが flat affine 最適を超えはしない。
5. **易harm/warp集中トレードオフ**: pooled 最適は tail(>30 −5.0 / 18-30 −1.8)で大勝だが <8 易井で悪化
   (private +0.29 / safe +0.11)。利得の 72-77% が **warp 単一アーム**依存・top10井で 53-64%集中。

### 敵対検証WF([verify_workflow.js](verify_workflow.js), 4レンズ)= GO-WITH-CAVEAT
- **独立再現 CONFIRMED**: 別実装で全 CSV 行を 1e-3 内再現、flat=15.9099、整列 all True、warp 純利得 −0.337。
- **pf211 忠実性 CONFIRMED**: 全7成分アームが per_well8 を <1e-4ft 再現、winner211 pooled 9.5789(=文書化 fixed-μσ 版)、gate 発火 62 井一致。
- **fold 頑健性 CONFIRMED**: nested 5-group-fold で overfit gap +0.070 のみ、OOF blend が exp209 に −0.38(P0.987, CI 0除外)、warp OOS 寄与 −0.31(P0.994)。
- **easy-harm/thin-tail**: 利得は tail・warp 集中(★確定重みで精査: [riskcheck213.py](riskcheck213.py))。**両案とも総利得は p95<−0.28 で符号頑健(P=1.0)**だが、
  **safe は warp を抜いても頑健(reshape-only p95 −0.048)、private は warp 依存(reshape-only p95 +0.04 非頑健)**。

### 推奨(2枠)と CV/LB 比率方針
- **本命(private-safe 枠)= safe**(warp0.165): 全軸頑健・易harm 最小・warp 抜きでも exp209 に勝つ。honest CV 7.640。
- **積極枠 = private**(warp0.23): best honest CV 7.572 だが利得77%が warp 依存。★実測 public LB 7.353 = safe 7.348 と実質タイ(52井で分離不能, private 148井が決める)。
- **hgb を最大重み**(CV・LB 双方最良・genuine favorable, exp195空間特徴が転移)。**pf/warp は LB−CV 大 favorable**
  (public 52井は tail手法に易しい draw [[exp135]]/[[exp175]])で public では映えるが private は CV 回帰
  → **判断軸=honest 773 CV(=private 期待, [[exp185]]以降本線)**。public 最適(warp/pf厚)は追わない。
- warp は単一高分散NN(LB−CV−1.89)ゆえ private で平均回帰リスク中程度 → warp 露出を抑えた safe を本命に。

## 提出NB(2案)
- [build_submission_nb.py](build_submission_nb.py) → exp209 NB に **exp211 PF(Part2差替)+ exp207 WARP(新Part4)** を追加、4アーム blend cell(35セル)。
  - `submission_exp213_safe_nb.ipynb`(★本命, w=0.22/0.495/0.22/0.165, pers−0.10)
  - `submission_exp213_private_nb.ipynb`(積極, w=0.1725/0.5175/0.23/0.23, pers−0.15)
- ★アタッチ: コンペデータ + exp202_train_aug50.parquet(594MB)+ exp176 U2Net重み(sca-u2net-r31-pf160)+ **exp207 WARP bundle**(deploy_warp.py+warp_raw_bundle.pt)。
- 🗂️ **パスは冒頭「パス設定」セル1つに集約**(自動探索なし)。`COMP_DIR / HGB_PARQUET / CNN_WEIGHTS_DIR / WARP_DEPLOY_DIR` の
  4行を実アタッチ先へ書き換えるだけで全アーム(HGB/PF/CNN/WARP+blend)に反映。実行時に各パスの存在を ⚠ 表示。
  exp211 PF は自己完結。Accelerator=GPU 推奨、出力 submission.csv。★**実測 推論時間 ~5-6h**(上限9h内, PF exp211 が主因)。逼迫時は各 arm `N_SEEDS`→64。

## 再現
```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp213/build_pf_oof.py --workers 8   # exp211 winner per-point OOF 再生成(~85min)
$PY EXP/exp213/build_pf_oof.py --assemble    # → oof_pf_arms.npz(exp034順)
$PY EXP/exp213/blend213.py --pf exp211       # 5アーム assemble + Gram + 単純グリッド
$PY EXP/exp213/strategies213.py --pf exp211  # affine最適/階層/per-wellゲート/bootstrap
$PY EXP/exp213/finalize213.py --pf exp211    # Pareto/推奨操作点/層別/図
```

## ファイル
- `build_pf_oof.py` … exp211 winner + 全PFアームの per-point OOF 再生成(build_gram8 忠実流用)
- `blend213.py` … 5アーム harness(assemble/Gram/eval_w/eval_perwell, exp178枠 monkeypatch)
- `strategies213.py` … affine box最適 / 多段階hierarchical / per-well崩壊ゲート / bootstrap転移
- `finalize213.py` … 最終集約(Pareto/操作点/層別/bootstrap)+ 図
- `riskcheck213.py` … 確定重みで easy-harm/warp集中/reshape-only頑健性を精密再検証
- `verify_workflow.js` … 4レンズ敵対検証WF(独立再現/pf211忠実性/fold頑健性/easy-harm)
- `build_submission_nb.py` … 4アーム提出NB生成(safe/private 2案)
- `oof_pf_arms.npz` … 再生成 per-point OOF(全PFアーム+winner211)/ `exp213_finalize_exp211.png` … 図

## 関連
[[exp209-exp178-hgb-swap-exp202]] [[exp211-decorr-blend-into-blendc]] [[exp207-ema-nonlever-and-undertraining]]
[[exp202-exp195-feature-beats-uk-in-hgb]] [[exp176-pf-swap-to-exp160-canonical]] [[exp178-lb-optimal-3arm-blend]]
[[exp175-public-test-two-axis-reconstruction]] [[exp194-per-well-blend-nogo]]
