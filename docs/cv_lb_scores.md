# ローカルCV ↔ public LB 対応表

実際に Kaggle へ提出した施策の **ローカルCV(773坑井プールRMSE = 公式集計と同じ)** と
**public LB(200坑井の26% ≈ 52坑井プール)** の対応を記録する。**提出したら1行追記する。**

| exp | 手法 | local CV (pooled, 773坑井) | public LB (≈52坑井) | LB − CV | 備考 |
|---|---|---|---|---|---|
| exp001 | flat persistence | 15.9099 | **15.883** | −0.03 | CVがLBをほぼ的中 |
| exp004 | offset spatial (K=3) | 12.2919 | **14.419** | +2.13 | spatial単体。CV楽観(test周辺)でLB悪化 |
| 公開NB | 9-251 dwt-based(LGB×3+CB×3+hill+後処理) | 10.4046 | **9.8** | **−0.60** | 強NB。spatial単体と**逆にLB<CV**(下記) |
| exp007 | 公開NB + 点群平面(cloudplane) | 9.9754 | (未提出) | — | full pipelineで CV −0.43。LB提出待ち(目安 ~9.4) |

> private LB(残り74% ≈ 148坑井)は最終提出後に判明。

## 公開NB(9-251 dwt-based)の CV↔LB 関係 ★重要

提出実測(2026-06-01): **local CV(773坑井, hill-climbing 10.429 / 後処理 10.4046)に対し public LB = 9.8**。
**LB が CV より ~0.6 良い**(team が事前に見積もった「public ~9.5」の実値)。

- これは exp004 の **spatial単体(CV 12.29 → LB 14.419, CVが楽観)とは逆**。模型タイプで CV↔LB 関係が違う:
  - **spatial単体**: オフセット井の近傍密度に依存 → test坑井は周辺で疎 → CV楽観(LB悪化, [diag](../EXP/exp004/diag_cvlb.py))。
  - **公開NB(強NB)**: 効きの主体が **GR予測子(beam/dtw/pf)= 坑井内で完結**(オフセット密度に依存しない)+
    強い ensemble。spatial由来のCV楽観を受けにくく、むしろ public 52坑井サンプルが train中央値より易しめ
    (52坑井LBは std≈1.6 のノイズ)で **LB<CV** になり得る。
- **含意**: 強NB系では「CV改善はLBにそのまま(以上に)乗りやすい」。点群平面 cloudplane(CV 9.9754)が同じ
  ~−0.6 オフセットなら **LB ~9.2〜9.4** が期待値(要・提出確認)。**flat/spatial単体時代の「LB改善≒CV改善の半分」
  は弱い手法の話で、強NBには当てはまらない**(CV改善がLBにほぼ等倍で乗っている: baseline CV10.40→LB9.8 の関係を
  cloudplane に当てると CV9.98→LB~9.4)。
- 運用: 強NB系の主指標は **773坑井 local CV(低分散)**。LB は方向確認。提出は cloudplane で LB を取り、この
  CV↔LB オフセット(~−0.6)を更新する。

**公開NB(9-251 dwt-based)のベースライン CV(2026-05-31, Kaggle 実行ログより)**: 773坑井 5-fold OOF
(RMSE on ΔTVT=TVT)。単体 CatBoost 最良 10.474 → **hill climbing 結合 10.429** → 後処理 Optuna **10.4046**
(alpha=1.0/w_pf≈0.07=後処理ほぼ無効, 「後処理は脇役」を再確認)。**= 点群平面を足す前の基準 10.40**。
exp007 で点群多地層平面を組み込んだ `...-cloudplane.ipynb` を Kaggle で再ラン(artifacts無効化→再学習)した結果
(`EXP/exp007/rogii-exp007.log`, 2026-06-01): 単体 LGB 10.23-10.30 / CatBoost 10.09-10.12 →
**hill-climbing 10.003 → 後処理 9.9754**。**baseline 10.40 から −0.43ft(−4.1%)の確かな改善**。
exp008 のローカル full pipeline(--fast)とも delta 一致(local baseline 10.52→+cloud 10.15=−0.37、
Kaggle full=−0.43; local --fast は ×3+GPU でない分だけ絶対値 ~0.1 高いが delta は同方向同規模)。
→ 点群平面(exp004 主役レバー)の組込が full pipeline で実証。public LB は提出後判明
(CV↔LB 関係は上の「公開NBの CV↔LB 関係」節を参照。強NBでは LB<CV で、CV改善はLBにほぼ等倍で乗る見込み)。

## 読み方 / 知見

- **flat は CV≈LB(差 0.03)。** flat の per-well 誤差は坑井固有の TVT wander で train/test 間で
  安定 → **ローカルCV(773坑井)が LB の良い予測子**になる。
- **spatial は CV が約 2 楽観的(12.29 → 14.419)。** 近傍ベース手法は、CV だと同一集団(train)の
  密な近傍で利得が膨らむが、test 坑井は **train 限定近傍(エッジで疎)** で利得が目減りするため。
  実際 flat は自CVブートストラップの ~55%ile(典型)に着地したのに、spatial は **91%ile**(高め)に
  着地 = 一律に難しいのではなく spatial 特有の CV 楽観。診断: `EXP/exp004/diag_cvlb.py`。
- **しかし spatial(14.419) < flat(15.883) は LB で直接確認 = レバーは本物。**
  **目安: LB の改善幅 ≒ ローカルCV 改善幅の約半分**(CV −22.7% → LB −9.2%)。
- **運用ルール**:
  - 52坑井LBは **std ≈ 1.6 のノイズ**(提出ごと ±3 揺れる)。**±1.5 未満の差は誤差**として扱う。
  - **主指標はローカルCV(773坑井, 低分散)**。LB は「方向(flat に勝てているか)」の確認に使う。
  - **LB の 1 値を追ってハイパラを弄らない**(過学習)。LB を動かすのは材料の質×多様性(exp005 以降)。

### exp005 による spatial CV-LB ギャップの校正(2026-05-31, 敵対的検証2ラウンド済)

[`EXP/exp005/`](../EXP/exp005/) で、test 坑井の周辺性(diag: 見えてる3坑井の nbr_dist = 937/961/1261ft
= train の 52〜67%ile)を**近傍を削らずに**再現する物差し(自然 nbr 部分集合での full_ref 採点)を作った。

- **full_ref 12.29 は楽観**。自然に周辺な坑井だけ採点すると `nbr∈[937,1261]`(test実帯)=12.47、`nbr≥960`=13.33。
  → **honest spatial CV は単一値でなく不確実な帯 ≈ 12.4〜13.3**(裾の扱いで上下)。
- **「楽観 半分 + 標本分散 半分」のきれいな分解は成立しない**(検証で脆いと判明)。忠実帯12.47(std0.85)では
  LB14.419 は 99.5%ile = **見えてる3坑井は full test を代表せず、full test はより周辺/難**の可能性が高い。
- **不適な物差し**: バッファLOO(近傍を削る)は11%しか動かさず非対称、地理クラスタ holdout は nbr が
  実坑井最大8665すら超え過補正 → どちらも使わない。**自然 nbr 周辺帯の pooled を保守側指標として併記**する。
- 副産物(最重要): 公開NB の `FormationPlaneKNN`(1井1median点平面)は単体 RMSE 18+ で flat に負ける弱 feature。
  **点群ベース平面(exp004, 12.29)が圧倒**(効きの正体は重みでなくデータ=点群 vs 1点, 検証 confirmed)。
  → 改善の本丸は「PLANE_K を下げる」ではなく「**NB の空間特徴を点群ベース多地層平面に置換/拡張**」(exp006)。
