# exp216 — 純GR WARP 損失の masked RMSE → masked MSE 化(fable2 案(3)の honest 検証)

[[exp215]] fable2 案(3)の検証。実コード確認で判明した「損失 [`masked_rmse`](../exp204/warp_model.py#L69) は
**batch 全8井を1つの sqrt にプールした per-batch RMSE**」→ 高誤差 batch の勾配が 1/RMSE_batch で縮小し
**pooled SSE(=metric の中身)と勾配の向きがズレる**、という指摘を実測で確かめる。修正=各 deep-sup 項の
sqrt を外した **masked MSE(Σr²·mask / n)**。

## 仮説

- per-batch RMSE 損失は残差 r_i の勾配を r_i/(n·RMSE_batch) にする → **worst 井を含む高誤差 batch ほど
  勾配が過小**。pooled RMSE は worst 井支配([[exp135]]/[[exp171]])なので、MSE 化で **worst 井の勾配を
  metric と揃える**と standalone / PF×WARP blend が改善しうる。
- 反証仮説: `clip_grad_norm_(1.0)` が早期の大勾配を正規化するため差は消える / MSE 化はほぼ無効。

## 設計(clean A/B — 損失以外は完全同一)

- **土台 = exp207 の学習コードをそのまま import**([`train_ema.py`](../exp207/train_ema.py))。`train_ema.train_fold`
  を呼び、`train_ema.warp_ds_loss` を **MSE 版に monkeypatch するだけ**。→ 同一 fold 分割・同一 seed
  (`49+fold·1000`)・同一 init(outconv std1e-4)・同一 DataLoader 順・同一 cosine schedule・同一 EMA・
  同一 100ep/patience10。**RMSE 経路は exp207 と同一コード=パリティ保証**(別途 parity run 不要)。
- **RMSE ベースライン = exp207 `oof_raw.npz` を再利用**(CV **11.3089**, PF×arm blend **−1.60**, raw checkpoint)。
- **判定指標**: standalone OOF(raw, 773 フル honest)/ PF 誤差相関 / **PF×WARP blend sweep + Δ**(deploy 価値)/
  well-bootstrap B=3000 / 難易度帯別 / tail 集中。**評価軸は standalone だけでなく blend 利得**([[exp207]])。
- **LR の公平性**(fable の警告: MSE 化で損失スケール ~11→~130、実効 LR が変わる):
  - fold0 で LR ∈ {1e-3(drop-in), 3e-4, 1e-4} を scan → **MSE@1e-3 vs exp207 RMSE@1e-3(fold0=9.3834)=
    純粋な損失効果の同一LR対比**、MSE@bestLR=公平対比。
  - fold0 は LR 領域の絞り込みのみに使い(発散 LR 除外)、**採否は full 5-fold**で([[exp145]] 単一fold LR選択の罠を回避)。

## 実行

```
EXP/exp008/.venv/bin/python EXP/exp216/run216.py --mode scan          # fold0 LR scan(~2h)
EXP/exp008/.venv/bin/python EXP/exp216/run216.py --mode full --lr X   # full 5-fold MSE@X(~2.5h)
EXP/exp008/.venv/bin/python EXP/exp216/run216.py --mode analyze --lr X # 集計+図
```

## スモークテスト結果(2026-07-10, フル学習前の健全性確認) ✅

ユーザ指示によりフル学習前に **コード実装+スモークまで**。`--mode smoke` で3点を確認、全通過:

1. **損失スワップが効いている**: 同一 batch で **RMSE損失=102.5 vs MSE損失=1502.9(=14.7倍)**。
   fold0 ep1 で RMSE loss=147.7 → MSE loss=10372.9 = **MSE ≈ RMSE² スケール**を確認(patch は
   `warp_ds_loss.__name__` でも検証)。
2. **train_fold が RMSE/MSE 双方で完走**(fold0 2ep、OOF=169井=val 一致)。MSE 側 2巡目は再コンパイル
   無しで 12s/ep。
3. **★解析ハーネスが exp207 公表値を再現**(exp207 `oof_raw` を arm として `analyze` に投入):
   standalone **11.3089**(=exp207 raw)/ PF **10.7248** / corr **0.3778**(=exp207 0.378)/
   **PF×arm blend w_pf=0.55=9.1293, Δ=−1.5956**(=exp207 −1.60)/ bootstrap Δblend CI[−2.10,−1.11]
   P(改善)=1.000(=exp207 CI[−2.06,−1.12] P=1.000)/ arm==baseline で Δstandalone==0(bootstrap 健全性)。
   → **集計ロジックが exp207 と bit 一致水準で整合**(A/B の土台が正しいことを担保)。図 `fig_exp216_smoke_repro.png`。

補足: `analyze` の `tail_share` は **arm standalone SSE の worst-k 集中度**(worst10=17.2%/worst77=51.5%)で、
exp207 README が引く「blend 改善の worst 井集中(38%/94%)」とは別量(混同しないこと)。

**→ コードは実行可能・A/B はクリーン(損失以外完全同一)・集計は検証済。フル学習(scan→full→analyze)は
ユーザ指示により未実行。** 実行時は §実行の3コマンド(合計 ~4.5h, MPS)。

## 結果(本番)

### Step1: fold0 LR scan(2026-07-10, 各100ep, `scan_results.json`)

| LR | fold0 best_raw | fold0 best_ema | 対 RMSE@1e-3(fold0=9.3834) | 備考 |
|---|---|---|---|---|
| 1e-3(drop-in) | 9.5424 | 10.1178 | **+0.16 悪** | MSE損失は~10倍 → 1e-3 は実効LR過大(early stop ep77) |
| **3e-4** ★ | **9.3122** | 9.3328 | **−0.07 良** | ★best・きれいに収束(val_ema ep77 min, early stop ep87) |
| 1e-4 | 12.8040 | 14.2704(=flat) | +3.4 悪 | 遅すぎ・patience早期終了(ep11で学習前に停止) |

- **MSE の最適 LR = 3e-4**。fold0 で RMSE ベースラインを **−0.07** と僅かに上回るが、[[exp145]] の通り fold0 差は
  小さく run-noise 級 → **採否は full 5-fold**。1e-4 は patience×EMA-val の相互作用で学習前に早期終了(除外)。
- ★**同一LR(1e-3)の純損失対比**: MSE@1e-3(9.5424) > RMSE@1e-3(9.3834) = fold0 では **MSE化は同一LRだと悪化**
  (損失スケール10倍で実効LRが過大)。→ MSE の利は「損失そのもの」でなく「LR 再調整後に僅かに拮抗〜勝つか」。

### Step2: full 5-fold MSE@3e-4(2026-07-10 完了, `res_mse_lr3e-04.json`)

| | standalone OOF | PF 誤差相関 | PF×WARP blend(w_pf=0.55) | 判定 |
|---|---|---|---|---|
| **RMSE(exp207 raw, baseline)** | **11.3089** | 0.3778 | **9.1293 (Δ−1.60)** | — |
| **MSE@3e-4(exp216)** | **11.5402** | 0.4155 | 9.3450 (**Δ−1.38**) | 🔴 |

- **standalone: MSE は +0.2313 悪化**。well-bootstrap B=3000: mean **+0.224** CI**[−0.342,+0.835]** P(MSE良)**0.237**
  = **wash〜僅か悪(有意でない)**。★fold0 の −0.07 は full で **+0.23 に反転**([[exp145]] 単一fold非転移を再実証)。
- **blend(deploy 価値): MSE の Δ−1.38 < RMSE の Δ−1.60** = **blend 利得が縮小**。corr が **0.378→0.416 に上昇**
  = MSE アームは PF と**より相関=脱相関が減った**(blend 価値低下)。bootstrap Δblend vs PF は依然 P=1.00 だが
  RMSE より弱い。
- ★**帯別分解が機序を説明**([`fig_exp216_bands.png`](fig_exp216_bands.png)):
  | 帯(baseline well RMSE) | n | base | MSE | Δ |
  |---|---|---|---|---|
  | [0,8) 易 | 407 | 5.348 | 6.902 | **+1.554** |
  | [8,12) | 201 | 9.746 | 9.091 | −0.655 |
  | [12,18) | 98 | 14.459 | 13.364 | −1.095 |
  | [18,999) 最難 | 67 | 25.427 | 26.070 | +0.643 |

  **仮説どおり MSE は高誤差井へ勾配を再配分**して**中難度帯[8,18) を −0.65〜−1.09 改善**した。**しかし**:
  ① **易井[0,8)(407井=53%)を +1.55 も悪化**(二乗重みで小誤差井の勾配が消え under-fit)。
  ② **最難帯[18+] は改善せず +0.64 悪化**(nugget offset は irreducible [[exp153]]、押しても overfit)。
  → **易井の大量悪化が中難度の利得を相殺し、pooled で +0.23 悪化**。しかも**最難帯を追うことで PF と
  誤差が揃い(corr↑)、blend 価値が下がる**。

## 結論 🔴 NO-GO

- **fable2 案(3) MSE化は NO-GO**。**仮説(per-batch RMSE の 1/RMSE 再重み付けが worst 井を過小評価→MSE化で
  metric と整合)は機序として正しかった**が、その帰結は**net 負**: (a) pooled RMSE は easy 井の大集団にも支配
  されるが MSE はそれを under-fit、(b) 最難テールは irreducible で報われない、(c) テールを追うと PF と相関が
  上がり blend 価値が減る。**standalone +0.23(wash〜負, P0.24)/ blend −1.38<RMSE −1.60**。
- **LR は救えない**: MSE の easy-under-fit は二乗重みの構造的性質で LR 非依存。fold0 で **同一LR(1e-3)の MSE=9.54 >
  RMSE=9.38**、MSE の best LR(3e-4)でも full で負け → **どの LR でも RMSE を超えない**(MSE@1e-3 full は不要と判断、
  fold0 が既に劣位を示す)。
- **土台は exp207 の RMSE 損失(sqrt プール)のまま**が正。fable2 の他案(Precise BN 診断 / アンカー距離是正 /
  GR 拡張)へ。★教訓: 「metric 整合」だけを見た損失変更は、**易井集団と irreducible テールの二正面**で裏目に出うる。
- 検証の健全性: 解析ハーネスは exp207 既知値(11.3089 / blend−1.60)を bit 一致再現(スモーク)、集計 flat=15.9099✓、
  A/B は損失以外完全同一(RMSE 経路 = exp207)。判定は 773 フル honest + bootstrap。

## ファイル
- `run216.py` … smoke/scan/full/analyze。exp207 `train_ema.train_fold` を loss patch(+`te.HERE` 差替)で流用
- `make_band_fig.py` → `fig_exp216_bands.png` … 帯別分解(NO-GO の機序)
- `scan_results.json`(fold0 LR scan) / `res_mse_lr3e-04.json`(full 集計) / `info_mse_lr3e-04.json`
- `oof_mse_raw_lr3e-04.npz` / `oof_mse_ema_lr3e-04.npz` … MSE@3e-4 の honest OOF(結果保全)
- `fig_exp216_mse_lr3e-04.png`(blend sweep+bootstrap) / `res_smoke_repro.json`+`fig_exp216_smoke_repro.png`(ハーネス再現)
- 注: 5-fold 重み(.pt)は NO-GO のため削除(OOF で結果は保全)。`scan.log` は orphan の空ログ
