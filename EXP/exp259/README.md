# exp259 — exp249 3-arm blend に cseg を足す前調査(ローカル)= 🔴 NO-GO

## 結論(先に)

**cseg(exp212/exp219 の C_segment_pf)を exp249 の 3-arm blend に足しても、上積みは実質ゼロ。**
**Kaggle GPU での本調整は不要**(走らせても符号は変わらない)。

| 候補 | 重み(full249/warp/hmm/cseg) | honest CV | vs 3arm 最適 |
|---|---|---:|---:|
| full249 単体 | 1 / 0 / 0 / 0 | 7.8770 | +0.3597 |
| exp249 提出値 | 0.60 / 0.20 / 0.20 / 0 | 7.5343 | +0.0170 |
| **3arm 最適(cseg 無し)** | **0.66 / 0.15 / 0.19 / 0** | **7.5173** | — |
| ★4arm 最適(cseg 有り) | 0.64 / 0.15 / 0.18 / **0.03** | 7.5145 | **−0.0028** |

- **利得 −0.0028 ft**、bootstrap **P(4arm が良い) = 0.603 ≒ コイン投げ**、95%CI [−0.028, +0.022] は 0 を跨ぐ。
- **leave-one-fold-out では逆に悪化**(OOS 4arm 7.5735 / 3arm 7.5715, **Δ +0.0019**)
  = full-fit の −0.0028 は重み1本増やしたぶんの当てはめであって、汎化利得ではない。
- 最適 cseg 重みは **0.025**(bootstrap 中央値 0.025, **P(w>0) = 0.628**)= ほぼ 0 と区別できない。

対比として **HMM を足したとき(exp249)は −0.223 / P=0.989** だった。**桁が2つ違う**。

## ★機序: cseg は full249 と冗長(RNG 実現の問題ではない)

blend 利得は脱相関から来る([[blend-gains-come-from-decorrelation-not-arm-polish]])。level 誤差相関:

| ρ_level | full249 | warp | hmm | cseg |
|---|---:|---:|---:|---:|
| **full249** | 1.000 | 0.550 | **0.472** | **0.690** |
| warp | 0.550 | 1.000 | 0.246 | 0.391 |
| hmm | 0.472 | 0.246 | 1.000 | 0.460 |
| **cseg** | **0.690** | 0.391 | 0.460 | 1.000 |

**cseg × full249 = 0.690 は行列中の最大値**。HMM(0.472)や WARP(0.550)より full249 に近い。
full249 は PF 特徴を内部に持つ GBDT なので、**PF 族の cseg は既に full249 に取り込まれている**
と読める。exp242 の「HMM が全アーム中もっとも full249 から独立」という所見の裏返し。

standalone は cseg(10.68)> warp(10.89)> hmm(11.04)で **cseg が3本中いちばん強いのに、
blend では最も要らない**。これは [[blend-gains-come-from-decorrelation-not-arm-polish]] の教科書例。

## ★GPU 実現でも結論は変わらない(感度チェック済)

ユーザの当初の想定は「deploy は速度上 GPU 必須ゆえ CV も GPU で測るべきでは」。deploy の前提は正しい
(CPU numba 3-4h vs GPU 20分, [exp219/gpu](../exp219/gpu/README.md#L51-L56))が、**判定は CPU 実現の OOF で足りる**。

GPU cseg は RNG stream 差(numba MT → xoroshiro128p)で standalone が **10.5511**(CPU 10.6819 より −0.13)。
そこで **誤差ベクトルを定数倍して standalone だけ GPU 水準に縮めた代理**(ρ は完全不変 = GPU の利点だけを
最大限に与える楽観的仮定)で測り直した:

| cseg 実現 | standalone | 4arm 最適 CV | 最適 w_cseg | 利得 |
|---|---:|---:|---:|---:|
| CPU(実 OOF) | 10.6819 | 7.5145 | 0.03 | −0.0028 |
| GPU 代理 | 10.5511 | 7.5114 | 0.04 | −0.0059 |

**GPU の standalone 優位を全部与えても利得は −0.006** で、依然 bootstrap ノイズ帯(±0.025)の中。
効かない原因は **ρ_level = 0.690 という構造**であって RNG 実現ではないので、GPU で測り直しても動かない。

## 検証(ハーネスの正しさ)

- **集計**: flat persistence pooled = **15.9099** = exp001 と一致 → 公式 773 CV と同一(CLAUDE.md 鉄則)。
- **整列**: 4ファイルすべて N=3,783,989 / `well` 配列が canonical(exp178)と完全同順。
- **cseg 健全性**: standalone = **10.68195** = exp219 が seg_pf カーネル verbatim で報告した EXACT 値と一致。
- **★exp249 の再現**: 3arm 最適 = **7.5173**(グリッド)/ 7.5171(SLSQP)= exp249 README の報告値と一致
  → 本ハーネスは exp249 と同一の土俵。
- 🔴 **初回実装の simplex グリッドにバグ**(stars-and-bars の範囲が1つ足りず重み和が 0.99 になっていた)。
  SLSQP と 0.023 乖離したことで発覚 → 修正し `assert np.allclose(g.sum(1), 1.0)` を常設。
  **グリッド探索は必ず SLSQP と突き合わせること**(単独では静かに間違う)。

## 成果物

| ファイル | 内容 |
|---|---|
| [probe_cseg.py](probe_cseg.py) | ★本体(ローカル、~3分、GPU 不要) |
| [exp259_probe.png](exp259_probe.png) | 図6枚(相関行列 / standalone / β 掃引 / bootstrap / 重み分布 / サマリ) |
| [probe_results.json](probe_results.json) | 全数値 |
| [beta_sweep.csv](beta_sweep.csv) | cseg 比率 β の掃引 |

```bash
EXP/exp008/.venv/bin/python EXP/exp259/probe_cseg.py
```

**入力**(すべて既存・再計算不要):

| arm | ファイル | standalone |
|---|---|---:|
| full249 | `EXP/exp242/artifacts/full/oof_full249.npz` | 7.8770 |
| warp (S=3 ens) | `EXP/exp229/idea5/results-5/oof_multiseed.npz` | 10.8941 |
| hmm | `EXP/exp223/cv773_hmm.npz` | 11.0444 |
| **cseg** | `EXP/exp222/oof_cseg.npz` | 10.6819 |

## 判断

🔴 **NO-GO**。exp249 の 3-arm(0.60/0.20/0.20)を据え置く。**Kaggle GPU 枠は使わない**
(cseg を deploy に足すと推論コストだけ増えてスコアは動かない)。

**次に脱相関アームを探すなら cseg 以外**。この Gram に足して意味があるのは
**ρ_level(·, full249) が 0.47(HMM 水準)以下**のアーム。PF 族(base/stiff/combined/cseg/selector_decorr)は
全体が full249 と冗長な可能性が高いので、**族ごと確認してから**手を出すのが早い
(exp213 の `oof_pf_arms.npz` に4本揃っているので、同じハーネスで数分)。

なお exp249 の提出重み 0.60/0.20/0.20 は 3arm 最適 0.66/0.15/0.19 に対し **+0.017** の損。
これは exp249 が意図的に(public LB 最適 warp 重み 0.20-0.23 を見込んで)CV 最適から寄せたもので、
**本 exp の対象外**。ただし private を狙う枠では 0.66/0.15/0.19 が honest 最適である点は変わらない。
