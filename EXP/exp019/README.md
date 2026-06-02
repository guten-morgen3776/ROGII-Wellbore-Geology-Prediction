# exp019 — persistence/PF/KNN の honest スタック(773 CV)

> 依頼: PF の per-point 予測をキャッシュし、persistence/PF/KNN の honest スタック
> (ゲート特徴 = seed_std_max / knn_known_rmse / nbr_dist)を 773 honest CV で構築。

## 設計

偏差空間 `pred = last_val + a·d_pf + b·d_knn`(d_pf=PF−last_val, d_knn=KNN−last_val; a=1,b=0=生PF, a=b=0=persistence)。
[cache_preds.py](cache_preds.py) が PF(128seed, exp011同一)/KNN(exp004, leak-free)を全773井で再計算し、
**per-well 十分統計** `Saa,Sbb,Sab,Sae,Sbe,See` を保存([cache_well_stats.csv](cache_well_stats.csv))。これで任意の
per-well 線形ブレンドの pooled SSE を per-point 配列なしで厳密化:`SSE_w=a²Saa+b²Sbb+2ab·Sab+2a·Sae+2b·Sbe+See`。
per-point 配列([cache_points.npz](cache_points.npz), 3.78M点)は GBDT メタスタッカ用。
検算: persistence 15.9099 / PF 11.0791 / KNN 12.2919 を十分統計から完全再現。

**honest CV**: 主指標 = well 5-fold、保守 = **typewell_group 5-fold**(同型井=54グループを同foldに、[[typewell dedup]] の
リーク遮断必須)。全モデル fold 内学習・全 leak-free(オラクル目標は train 井のみ、true_drift_max=ラベルは不使用)。
ハーネス [stacklib.py](stacklib.py)、正準評価 [stack_final.py](stack_final.py)、バイクオフ+敵対検証 [stack_bakeoff.workflow.js](stack_bakeoff.workflow.js)。

## 結果(773 honest OOF)

| モデル | well-fold | typewell-fold | 評 |
|---|---|---|---|
| persistence | 15.9099 | — | exp001 |
| PF 単体 | 11.0791 | — | exp011 |
| KNN 単体 | 12.2919 | — | exp004 |
| global PF縮小 (exp012) | 10.5518 | — | exp017 |
| cloud-plane スタック | 9.98 | — | 従来 target |
| **★ global PF+KNN ブレンド** (a=0.596, b=0.581) | **9.5119** | **9.4988** | **堅牢**(両fold一致, 係数 fold 間安定) |
| gated-GBDT 重み (4ゲート, lam=0.5) | 9.4030 | 9.4014 | 利得 ~0.10 だが脆い(下記) |
| per-well 線形オラクル | — | 5.5661 | 線形ブレンド天井(ラベル) |
| best-of-3 オラクル | — | 7.5735 | ハード選択天井 |

### 主結論
1. **最大の勝因は PF⊥KNN の直交性**(誤差 Spearman 0.16)。**たった2スカラの固定ブレンドで honest 9.50** に到達し、
   PF 11.08・global縮小 10.55・cloud-plane 9.98 を超える。well と typewell-group が一致=リークなし、係数も fold 間で安定
   (a≈0.58–0.61, b≈0.52–0.62)→ **堅牢**。これが本命。
2. **ゲート特徴は「正しい構造」でなら少し効く**: per-well オラクル重み(a*,b*)を gate 特徴で GBDT 回帰し OOF global へ
   lam=0.5 縮小すると honest **9.40**(global比 −0.10)。permutation test で gate 寄与は本物・leak-free と確認。ただし
   **conservative fold で global に勝つのは 3/5 のみ(脆い)**。利得は最難 fold(global が 11+ の井群)が牽引し、易しい
   fold では負ける。複雑さ(2 GBDT + オラクル + 縮小)に対し利得 ~0.10 で脆いので**本番既定にはしない**。
3. **ゲートを線形に入れると過学習**(gated-linear はどの ridge でも global に劣り、well≪tw のリーク兆候)。
   **per-point GBDT スタッカ(LightGBM/CatBoost)は大過学習+型井リーク**(in-sample 4–5, typewell-OOF 9.95–10.34≫global)
   = アーキテクチャが誤り。正解は「**per-well 重みを強正則化 GBDT で gate から作り global へ縮小**」。
4. ゲート個別寄与は実装感応(私の正準実装では4ゲート全部入りが最良、検証 agent は knn_known_rmse を dead と判定)。
   頑健に効くのは **seed_std_max(PF不確実→KNNへ寄せる)** が中心([[rogii-exp018-three-way]] の住み分けと一致)。

## ⚠ CV→LB の重大注意
honest 9.50 は **train/val リークフリー**だが、**KNN 成分は空間 CV 楽観**(memory [[rogii-key-lever-offset-well]]:
spatial CV 12.29 → LB 14.42。train 近傍が密で利得が膨らむ)。PF 成分は逆に CV 悲観(LB 9.15)。**9.50 を LB 値として
期待しない**こと。「LB 改善 ≒ CV 改善の約半分」目安([docs/cv_lb_scores.md](../../docs/cv_lb_scores.md))。**実提出でのみ確定**。

## 本番 / 次の一手
- [predict_stack.py](predict_stack.py) = 本番(global ブレンド)。隠れ井 = `last_val + 0.596·(PF−last_val) + 0.581·(KNN−last_val)`。
  PF=exp011同一・KNN=exp004。**cache を完全再現**(train 1井で eval RMSE 一致 |Δ|=6e-15 検証済)。Kaggle/ローカル両対応。
- **次は実提出**して CV→LB 転移を測る(CV が spatial 楽観で疑わしいからこそ提出が必要)。提出後 docs/cv_lb_scores.md に追記。
- gated(9.40)は脆く本番非推奨。伸ばすなら「seed_std_max 主体の頑健な per-well 舵」or cloud-plane スタックへ PF を材料混入。

## ファイル
| file | 役割 |
|---|---|
| cache_preds.py / cache_well_stats.csv / cache_points.npz | PF+KNN per-point + per-well 十分統計キャッシュ |
| stacklib.py | 共通ハーネス(fold/十分統計ブレンド/オラクル/gated-linear/GBDT OOF評価) |
| stack_final.py | **正準 honest 評価**(global + gated-GBDT, well/tw 併記)。oof_stack_final.csv |
| predict_stack.py | **本番**(global ブレンド submission, cache 再現検証済) |
| stack_global.py / stack_lgbm.py / stack_catboost.py / stack_gated_gbdt*.py | バイクオフ各モデル(workflow 生成) |
| stack_bakeoff.workflow.js | 4スタッカ honest バイクオフ + 敵対検証(リーク監査/アブレーション/fold頑健性) |
