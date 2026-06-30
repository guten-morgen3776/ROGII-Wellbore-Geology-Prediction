# exp165 — selector-PF 腕「それ自体」を proper-signal で改善できるか(arm standalone, 上位ブレンド非考慮)

## 動機(ユーザ)
selector-PF はスタックの PF 腕として使われている。その内部 routing(scale 使い分け / hold・beam の混合)を
ほぼ無信号の z_span/n_eval([[exp164]] 発散AUC≈0.5)で決めているのは良くない。
**scale 使い分けは効果薄なので廃止し、hold/beam の混合は「まともな信号(seed不一致系)」でルーティング**すれば
selector-PF 腕そのものを改善できるのでは。**計測は PF 腕単体の honest CV のみ**(上位ブレンドは考慮しない)。

## 方法
[exp164](../exp164/table.npz) の `table.npz`(per-well: 全処置グリッド32=scale{3,5,8,12}×hold{0,.05,.15,.2}×
beam{0,.2} の SSE, 14 leak-free 特徴, sse_pers, sse_sel=現selector実config) を使い **PF 再計算せず post-hoc 評価**。
ルーティングは全て **leak-free 5-fold CV**(train で HGB を fit→test 井へ argmin 予測 rel-MSE で処置割当)。
proper signal = seed不一致系(seed_std_mean/max, lik_std/range/ess/top, mean_loglik_step, pred_drift)。
`improve_selpf.py` → `fig_improve.png`。

## 結果(全773 honest CV, arm standalone, [fig_improve.png](fig_improve.png))

| 構成 | pooled | 説明 |
|---|---|---|
| persistence | 15.910 | 床 |
| best_single_global(32) | 10.402 | scale5+hold0.2 を全井(=routingなし) |
| best_fixed scale5 | 10.402 | scale5固定の最良global(=同上) |
| **selector(z_span/n_eval 現行)** | **10.288** | 現状 |
| scale5+hold routed (proper, beam0) | **10.421** | ★scale廃止+hold を seed不一致でroute=**global holdより悪い** |
| **scale5+hold/beam routed (proper)** | **10.328** | ★**ユーザ案そのもの=現selectorより 0.04 悪い** |
| free-scale routed (全32, proper) | **10.273** | scaleも含め全部routeして初めて selector を +0.0157 上回る |
| oracle_per_well | 9.111 | 上界 |

- router は意図通り **「高 seed不一致 → 高 hold」を学習**(割当 hold と seed_std_mean の spearman **+0.241**、
  hold=0.2 が31.7%/hold=0 が21.9%)。信号は効いている。だが**それでも現 selector を超えない**。

## 結論 ★ユーザ案は arm を改善しない(むしろ悪化)

1. **「scale 廃止」が逆効果**: scale5 に固定すると 10.328(hold/beam route)/10.421(hold route)で、
   **現 selector(10.288)より悪い**。selector が高縦振れ井(code2/5)に当てる**保守 scale12** が average で効いており、
   廃止するとその分(~0.04)を失う。exp164 で「scaleの発散AUC≈乱数」だったのは*per-well 予測*の話で、
   *coarse policy「長い/縦振れ大は保守scale」* は平均では小さく効く(予測力AUC≠政策の平均利得)。
2. **proper signal で hold/beam を route しても selector を超えない**: seed不一致は確かに z_span/n_eval より
   良い信号(発散AUC 0.76 vs 0.51, [[exp164]])で router も正しく学習するが、**scale固定の縛りで 10.328 止まり**。
   全32(scale込み)を route して初めて 10.273 と selector を **+0.0157ft** 上回るだけ=誤差。
3. **そもそも arm は既に leak-free 天井に張り付いている**: leak-free routing の上界は ~10.27([[exp164]] オラクル余地の
   ~10%しか回収不可)。現 selector 10.288 は既にその **99%**。**「近乱数の特徴で routing」でも問題が出ないのは、
   policy が mild/safe(coarse な保守+hold)だから**で、賢い router は noise に過適合してほぼ並ぶだけ。

→ **selector-PF 腕は proper signal への差し替えでは意味ある改善ができない**(ユーザ案は −0.04 悪化、最善でも +0.016ft 誤差・thin-tail)。
z_span/n_eval が「無信号」でも実害が出ないのは coarse policy ゆえ。**arm を触る価値は薄い**。
PF 系の実レバーは依然 routing でなく [[exp159]] robust kernel / [[exp143]] likpf 直交特徴の側。

(注: hold を seed不一致で route する自然形は [[exp012]]/exp015/016/017 の seed_std shrink-ramp と同型で、
そこでも global shrink 比 +0.04-0.07ft・非転移だった=本 exp の arm-level 実測と整合。)

## ファイル
- `improve_selpf.py` … table.npz から post-hoc で各 routing 変種の honest CV(leak-free 5-fold) → `fig_improve.png`
- `improve_summary.json` … 結果
