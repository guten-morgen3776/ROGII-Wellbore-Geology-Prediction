# exp268 — WARP を「共有 typewell fold」× 非崩壊 seed × 早期停止なし 100ep で確定させる

> ユーザ指示(2026-07-22): 「fold2 が崩壊してなかった seed で 100ep 学習を 5fold でやってください。
> フォルダも exp268 に実装してそこで学習させて」
>
> 前段: [exp266](../exp266/README.md)(full249 の refold) / [exp267](../exp267/README.md)(WARP の refold、fold2 事故で REFUTED)

## 0. 結論

| | pooled RMSE | PF誤差相関 | PF×WARP blend Δ |
|---|---:|---:|---:|
| **★exp268 raw(共有 fold・非崩壊 seed・100ep)** | **11.6469** | 0.3923 | **−1.4409** |
| exp268 ema | 12.0346 | 0.3749 | −1.3552 |
| exp267(同 fold・正準 seed・事故込み) | 12.5014 | 0.4441 | −0.9886 |
| exp207(旧 recovered_fold) | 11.3089 | 0.3778 | −1.5956 |

1. **WARP のクリーン 773 CV = 11.6469**。旧 fold の 11.3089 との差は **+0.34** で、
   exp267 が主張した +1.19 の**3分の1以下**。しかもこの +0.34 には**seed ペナルティが混ざっている**(§5)。
2. 🟢 **脱相関はほぼ無傷**: PF 誤差相関 0.3778 → **0.3923**(exp267 の 0.4441 は事故由来)。
   PF×WARP の blend Δ も **−1.596 → −1.441** で、価値の低下は 0.15ft に留まる。
   → 「WARP の脱相関性はリークの産物」という exp267 の主張は**完全に否定**された。
3. 🟢 監査ゲート全通過: flat persistence pooled = **15.9099**(完全一致)、型井リーク 0.0%。
4. fold2 は **14.9626(ep63)** で probe と 4桁一致 = 同一 seed なら MPS 上でも決定的。

![exp268 結果](exp268_warp_refold_s1049.png)

## 1. なぜやり直すのか — exp267 で起きた2つの事故

### ① 早期停止の設計欠陥(判定と採用の指標が違う)

exp207 から継承した実装は **early stopping の patience を EMA val で数えるのに、
canonical に採用するのは raw val の best checkpoint**。両者は別物である。

fold2 は**全 seed で ep50 付近まで persistence 床(20.075)を彷徨い、そこから初めてブレイクする**
という遅い収束を示す。EMA val の方が滑らかで先に頭打ちになるため、
**raw がブレイクする直前(ep52)で patience を使い切って停止**した。

→ **早期停止は「難しい fold」を優先的に殺す逆選択**になっていた。
ユーザ指示により以後は `--patience 999 --epochs 100` で完全に無効化する。

### ② 正準 seed が fold2 で悪い最適化 basin を引いた

| fold2 の条件 | bestRAW | ep100 の train loss |
|---|---:|---:|
| seed_root=49・ep52 早期停止(exp267 本走) | 19.3656 | — |
| seed_root=49・100ep 完走 | 18.7831 | **50.8** |
| **seed_root=1049・100ep 完走** | **14.9626** | **43.8** |
| seed_root=3049・100ep 完走 | 15.8445 | — |
| seed_root=4049・100ep 完走 | 14.3907 | — |

正準 seed は 100ep 回しても **train loss 自体が他 seed に届かず**、
終盤20ep平均は 20.16 = **persistence 床より悪い**。val ノイズではなく最適化の失敗。
= 既知の「30fold 中13%が +3〜+7ft 散発破綻」([[warp-ab-variance-floor]])を引いただけ。

エポック数の寄与は **−0.58 のみ**(19.37→18.78)で、残り 3〜4ft はすべて seed。

## 2. 設定

| 項目 | 値 | 理由 |
|---|---|---|
| `--seed-root` | **1049** | fold2 が崩壊しなかった 3 seed(14.39/14.96/15.84)の**中央値**。最良の 14.39 を選ぶと **fold2 の結果で seed を選ぶ選択バイアス**になるため中央値を採る |
| `--epochs` | 100 | exp207 の canonical と同一 |
| `--patience` | **999** | 早期停止を無効化(100ep 必ず使い切る) |
| fold | 共有 typewell fold | [docs/typewell_cv_share/typewell_group_5fold.csv](../../docs/typewell_cv_share/typewell_group_5fold.csv) |
| その他 | batch8 / lmax2560 / lr1e-3 / decay0.999 / typewell ON | exp207・exp267 と不変 |

モデル・損失・最適化・正規化・checkpoint 選択は exp207 と 1 文字も変えていない
([[warp-training-is-chaotic-1e-7-grows-to-percent]])。**違いは seed_root と早期停止の無効化だけ**。

```bash
VENV=EXP/exp008/.venv/bin/python
$VENV EXP/exp268/train_warp.py --fold-source csv --all-folds     # 既定で 1049 / 100ep / 早期停止なし
```

## 3. 監査ゲート

| ゲート | 期待値 | 実測 |
|---|---|---|
| fold が 773 井を分割 | 155/155/155/154/154 | **OK(未割当0)** |
| typewell_group が fold をまたぐ | 0群 | **0群 / リーク 0.0%** |
| flat persistence pooled | 15.9099 | **15.9099 完全一致** |

## 4. 結果

### 4.1 fold 別(全 fold 100ep 完走)

| fold | flat(床) | bestRAW | best ep | 終盤20ep平均 | sd | 参考: seed49 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 14.2156 | 10.3277 | 74 | 10.7853 | 0.320 | 9.4953 |
| 1 | 15.9699 | 10.7816 | 73 | 11.4180 | 0.417 | 10.5491 |
| 2 | 20.0752 | 14.9626 | 63 | 15.8936 | 0.315 | 18.7831 |
| 3 | 14.3216 | 10.5290 | 62 | 11.5697 | 0.423 | 9.9042 |
| 4 | 14.3630 | 11.1142 | 56 | 11.5714 | 0.324 | 10.7131 |

- **fold2 の破綻が解消**(18.78 → 14.96)。probe と 4桁一致で決定性も確認。
- ★**fold2 以外は seed1049 の方が悪い**(+0.23〜+0.83)。seed ごとに得意/不得意な fold が
  ランダムに割り振られているだけで、「seed1049 が良い seed」ではない。

### 4.2 pooled

flat persistence pooled = **15.9099**(期待値と完全一致)= 集計は公式 773 CV と同一。
raw **11.6469** / ema 12.0346。

### 4.3 ★ブレンド重みは動くか(採用可否の直接的な判定)

[blend_compare.py](blend_compare.py) で exp249 と同じ 3 アーム(full249 / WARP / HMM)の
最適凸結合を、旧 OOF と クリーン OOF の両方で解いた。
HMM は**学習を持たない**ので両者で同一、PF 同様に fold 非依存。

| | full249 | WARP | HMM | blend RMSE |
|---|---:|---:|---:|---:|
| 旧 fold 最適 | 0.6564 | 0.1588 | 0.1848 | 7.4697 |
| **クリーン fold 最適** | 0.6079 | 0.1515 | 0.2406 | 7.8228 |
| **移動** | **−0.0485** | **−0.0073** | **+0.0558** | |

- 🟢 **再現ゲート通過**: 旧 fold + exp249 固定重み(0.60/0.20/0.20) = **7.4831** が既知値と一致。
  SLSQP と全列挙 grid(step0.005)の突合も |Δ| < 3e-5。
- **最大移動 0.056**。★**WARP の重みはほぼ動かない(−0.007)**。
  動いたのは full249 ↓ / HMM ↑ で、これは full249 だけがクリーン fold で相対的に悪化した
  ([exp266](../exp266/README.md) の +0.47)ぶん、fold 非依存の HMM が相対的に得をしただけ。


## 5. 留保 — 単一 seed である以上、seed ガチャは残る

fold0 の実測が示すとおり、**どの seed も全 fold で最良にはならない**:

| fold | seed_root=49 | seed_root=1049 |
|---:|---:|---:|
| 0 | **9.4953** | 10.3277 |
| 2 | 18.7831 | **14.9626** |

exp268 の pooled は「fold2 の破綻回避」と「fold0 の悪化」の差引であり、
**「seed 1049 が良い seed だから」ではない**。

原理的な解は multi-seed 平均(破綻が 1/S に薄まり、fold ごとの当たり外れも均される。
[[multiseed-transfers-to-lb-architecture-noise-does-not]] で LB 転移も確認済み)だが、
本 exp はユーザ指示どおり単一 seed で確定させる。

その他、exp207 から引き継ぐ性質:
- **best-over-epochs の選択バイアス**([[best-over-epochs-is-selection-bias-on-noisy-curves]])。
  早期停止を外した分、探索範囲が広がり best は楽観側に寄る。
  → 対策として **best ep 番号 / 終盤20ep平均 / epoch間sd** を全 fold で記録し、
  `hist_fold{F}_{tag}.json` に全エポックの val 曲線を保存する。
- **raw checkpoint の探索が EMA の停止に従属**する問題は、早期停止を切ったので消滅した。
