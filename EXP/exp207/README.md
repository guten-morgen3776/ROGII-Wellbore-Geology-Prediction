# exp207 — 純GR WARP(6段)上乗せ探索 Step2: EMA … の途上で ★exp204 の undertraining を発見

[[exp204-pure-gr-warp-arm]](純GR WARP 6段)の上乗せ探索。EMA(重み指数移動平均)を試す過程で、
**exp204 の standalone 13.16 は 40epoch 打切りによる深刻な undertraining だった**ことが判明した。

## 手法

exp204 と完全同一枠組み(純GR15ch+typewell cross-attn+dTVT cumsum積分+同一recovered_fold+MPS、
6段 WARP_U2Net)。EMA のみ追加(各 step 後 shadow=decay·shadow+(1−decay)·param、val/best/OOF は
EMA 重み)。raw-best checkpoint も別途保持し **raw / EMA 両方の honest OOF** を出力。
`train_ema.py`(decay/epochs 可変)。

## ★結果(100epoch まで学習して収束、bootstrap B=3000)

| | standalone OOF | PF 誤差相関 | PF×arm ブレンド | 判定 |
|---|---|---|---|---|
| exp204 (**40ep, 未収束**) | 13.16 | 0.411 | −0.91 | undertraining |
| **raw (100ep 収束)** | **11.31** | 0.378 | **−1.60** (9.13) | — |
| **EMA (100ep 収束)** | **11.46** | 0.402 | −1.45 (9.27) | — |

集計 flat=15.9099✓。

1. **★undertraining 是正が最大レバー**: raw(100ep) 11.31 vs exp204(40ep) 13.16 = **Δ−1.84,
   95%CI[−2.48,−1.24], P=1.000**。fold0 は EMA val ep40≈11.8 → ep100≈**9.6** と ep70-80 まで
   単調降下(`convergence_and_ladder.png` 左)。**40ep は完全に打切り過ぎ**だった。
   → **純GR WARP standalone の真値は ~11.3(≈isolated-PF 10.72、full-U2Net 10.18 に約1.1ft)**。
   exp204 の「純GR は 13.16 で PF に届かない/特徴が約3ft運ぶ」は**訂正**: 収束させると約1.1ft差。
2. **★EMA は収束後は非レバー(むしろ僅かに悪)**: EMA−raw = Δ+0.15, 95%CI[−0.07,+0.37],
   P(EMA良)=0.097。50ep 時に EMA が良く見えたのは **未収束・ノイジー val を平滑化した蜃気楼**で、
   収束後は raw が僅かに上。**真のレバーは EMA でなく epoch 数**だった。
   (注: raw-OOF は激しく振動する val の min 選択で楽観バイアス、EMA-OOF は平滑 val で頑健選択。
    差 0.15 の一部はこの選択バイアス。EMA の実利は「誤差減」でなく **checkpoint 選択の再現性**。)
3. **PF×arm ブレンドが倍増**: raw で **−1.60(PF 10.72→9.13, 95%CI[−2.06,−1.12], P=1.000)**。
   exp204 の −0.91 から倍。強くなったアーム(11.31)が脱相関(corr0.378)を保つため。テール worst10井
   38%/worst77井94%=exp204(30%/92%)より僅かに広範。**PF-only 提出 8.604([[exp201]])を超える
   下地**(要 LB 実測)。

## 結論

- **EMA 単体は非レバー**(収束後 raw と wash〜僅か悪、実利は checkpoint 再現性のみ)。しかし探索の
  過程で **exp204 の undertraining を発見** = 純GR WARP は **~11.3 が真値**(13.16 は打切り過ぎ)。
- **最大レバーは epoch 数**(40→100 で −1.84)。上乗せ探索の残り軸(drift 減衰/multi-scale GR)も
  **100ep 収束土台**で測るべき(40ep 土台の Δ は undertraining ノイズに埋もれる)。
- deploy 価値: **PF×(純GR WARP) blend −1.60**(P=1.0, 広範)= [[exp204]] の −0.91 を大きく更新、
  異手法脱相関アームの実利が確定的に大きい。次手=本線ブレンド([[exp178-lb-optimal-3arm-blend]])
  組込 or PF×WARP を実 LB で測る(exp201 の 8.604 を超えるか)。
- 図: `convergence_and_ladder.png`(収束曲線+訂正ラダー)。OOF `oof_raw.npz`/`oof_ema.npz`、
  重み `warp_raw_fold*.pt`/`warp_ema_fold*.pt`、`res_ema.json`。

## 提出ノート(raw/EMA standalone の LB 確認, ブレンド前の単体性能)

ユーザ方針: EMA は汎化のための手法なので honest-CV の best が raw(ノイジー val の min 選択で楽観)
より高く出るのは自然 → **真の判定は LB**。raw/EMA を standalone 提出して汎化差を実測する。

- `deploy_warp.py` … 自己完結デプロイモジュール(SCA_U2Net_Reg+TypewellCrossAttn+cumsum ヘッド +
  純GR特徴ビルダー + 5-fold アンサンブル推論)。学習と**特徴ビルダー bit 一致・単一fold予測 oof 一致**
  を `verify_deploy.py` 相当で検証済(features maxdiff 0.0、predict は MPS↔CPU backend 差 1e-3 のみ)。
- `warp_raw_bundle.pt` / `warp_ema_bundle.pt` … 5-fold の重み+fold別 norm(1ファイル)。
- `build_sub_nb.py` → `submission_exp207_warp_raw.ipynb` / `submission_exp207_warp_ema.ipynb`
  … 可視井=物理(exp160/201 同一) / 隠し井=WARP 5-fold アンサンブル。raw/EMA はコード同一・bundle のみ差替。
  ローカル input で submission.csv 生成 + WARP アンサンブル経路を検証済。

**Kaggle 添付**: コンペデータ + データセット1つ(`deploy_warp.py` + `warp_raw_bundle.pt` +
`warp_ema_bundle.pt` を同梱)を両ノートに attach。Accelerator は GPU 推奨(CPU も可)。

### ★提出 LB(standalone, 2026-07-09)

| variant | honest CV | public LB | LB−CV |
|---|---|---|---|
| **raw** | 11.3089 | **9.422** | −1.89 |
| **EMA** | 11.4567 | **9.658** | −1.80 |

- ★**EMA は LB でも raw に負け(9.658 > 9.422)= honest CV(ema11.46 > raw11.31)と同順序**
  → **EMA は「汎化で LB 逆転するか」の期待も否定、非レバー確定**(真レバーは epoch 数=undertraining 是正)。
- ★**PF と別クラスの純GR NN でも LB−CV=−1.8〜−1.9 の favorable public draw**(PF 系 exp160 −1.80/
  exp181 −1.79 と同水準)=**public 52井は tail-sensitive 手法一般に易しい draw**(手法非依存、[[exp135]]/
  [[exp175]] 裏付け)。private 148井は honest ~11.3 回帰見込み。
- standalone LB は PF系(exp160 8.929/exp201 8.604)未満(CV 11.31≫PF 10.72)。**deploy 価値は standalone
  でなく PF×WARP blend(honest −1.60)** = 実 LB 要測(exp201 8.604 を割れるか)。

### ★推論が桁違いに速い(実測: ~200 test井で数分, 5-fold アンサンブルも時間コスト≈0)

- WARP は **410k params の小型 CNN**。全井 forward(whole-well cumsum)× 5-fold を回しても
  **~200 test井が数分(Kaggle GPU)**。PF(exp160 ~1h / exp201 blend ~2h)比で**桁違いに軽い**。
- **5-fold アンサンブルの追加コストが実質ゼロ**(tiny forward を 5 回するだけ)。
- **含意**: PF×WARP blend で WARP を足しても 9h 実行制限をほぼ消費しない = 分散削減 −1.60 を
  **runtime ほぼ無償**で得られる(writeup Lesson「runtime budget is part of the model」に直結)。
  重い PF に軽い異手法アームを足すのは runtime 効率が非常に良い。

## ファイル
- `train_ema.py` … 6段 WARP + EMA、raw/EMA 両 honest OOF + PF 相関/ブレンド(decay/epochs 可変)。
