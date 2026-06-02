# exp016 — seed_std_mean vs seed_std_max の厳密比較(773井フル honest)

> 動機(ユーザ指摘): [docs/cv_lb_scores.md](../../docs/cv_lb_scores.md) を見る限り exp012 は exp011 を改善している。
> exp015 で「seed_std_mean は honest −0.055 で全滅」と述べたのは事実と整合しない。seed_std_mean と
> seed_std_max を 773井全数で厳密に比較し、有効性を確定する。

## 0. まず exp015 の記述を訂正(事実関係)

- **exp012 の改善 11.08→10.57 は seed_std ではなく「global 一律縮小 c=0.78」による。** exp012 自身が
  seed_std ゲートを「global に上乗せ≈0・勝ち井害増」で却下し、本番は `GATE_K=0`(seed_std ramp 無効)で配備。
  → 「exp012 が seed_std_mean を採用」は**誤り**。docs の exp012 改善はあくまで global 縮小の効果。
- **exp015 の「seed_std_max +0.18 / mean −0.055」は `route/raw`(raw PF への hard-routing)の数値**で、
  exp012 の shrinkage とは別機構・別基準。しかも +0.18 の到達点(10.87)は **global 縮小 10.55 に負ける**
  → 弱い基準(raw PF)に対する利得で、実機構では無意味だった。

## 1. 厳密な解析基盤(縮小ブレンドの SSE 閉形式)

`pred = pers + c·(PF − pers)`(c=1:PF, c=0:persistence)とすると、各井 i:

    SSE_i(c) = c²·Saa_i + 2c·Sae_i + See_i

`Saa/Sae/See` は [diagnostics_s128_full.csv](../exp012/diagnostics_s128_full.csv) に per-well で存在。
検算: `sse_pf = Saa+2Sae+See`(max|Δ|=7e-9)、raw(c=1)=11.0791、persistence(c=0)=15.9099、
**global 最適 c*=0.780 → pooled 10.5518**(exp012 の 10.57 を再現)。各井の理想縮小 `c*_i = clip(−Sae_i/Saa_i, 0, 1)`。

成果物: [compare_seedstd.py](compare_seedstd.py)。

## 2. 結論(厳密比較)

### 天井
| | pooled |
|---|---|
| raw PF (c=1) | 11.0791 |
| **global 縮小 c=0.78**(exp012 配備) | **10.5518** |
| per-well 理想縮小 c*_i(オラクル, ラベル使用) | 8.4729 |
| オラクル hard-route(min(PF,pers)) | 8.9808 |

→ seed_std 駆動の縮小が動ける余地は [8.47 .. 10.55]。

### 信号は「どこを縮小すべきか」を予測するか(Spearman)
| 信号 | ρ(s, 理想c*) ↓が良 | ρ(s, PF超過SSE) ↑が良 |
|---|---|---|
| seed_std_mean | **−0.203** | **+0.123** |
| seed_std_max | −0.156 | +0.056 |

予測子としては **mean の方が僅かに上**(が両者とも弱い)。

### 実機構での honest 比較(フェア基準 = ramp(A学習→B適用) vs plain global(A学習→B適用))
| 信号(ramp機構) | ramp_pool | plain global | **honest gain** | min fold | 勝ち |
|---|---|---|---|---|---|
| seed_std_mean | 10.518 | 10.560 | **+0.042** | −0.035 | 5/6 |
| **seed_std_max** | **10.492** | 10.560 | **+0.068** | −0.026 | 5/6 |
| paired (max−mean) | | | **+0.026**(max 5/6 勝) | | |

**判定: 縮小変調の信号としては seed_std_max が一貫して mean を上回る**(paired 5/6 fold)。
そして exp012 の厳密な「seed_std は無価値」とも私の exp015「mean は全滅」とも違い、**両信号とも plain global に
小さく honest 上乗せする(mean +0.042 / max +0.068 ft)**。ただし:
- 利得は微小(<0.7%)で **min fold は僅かに負**(=頑健に正とは言えない)。
- hard-route 機構(exp015形)は global に支配され無意味(route/raw の +0.18 到達点 10.87 > 10.55)。
- binned-q10(最柔軟単調写像)でも honest は mean +0.017 / max −0.07 = 過学習。**ramp が最良機構**。

## 3. まとめ / 含意

- **「mean か max か」の答え: shrink 変調なら seed_std_max が優位**(予測子としては mean が僅差で上だが、
  実機構の honest 利得は max が安定して上)。
- **exp012 を僅かに改善する余地はある**: 純 global 縮小(10.55)に **seed_std_max の ramp** を足すと honest
  ~10.49(+0.068ft, 5/6 fold)。ただし利得は小さく worst-fold で負になりうるので、勝ち井害(exp012 §3)も
  併せて見て採否を決めるべき(pooled だけで判断しない)。
- **大局**: 縮小レバーの天井(8.47)自体は遠いが、**本線の offset-well スタックは既に 9.98**
  ([[rogii-exp007-nb-cloudplane]])で、PF 縮小系(~10.5)はそこに及ばない。seed_std の mean/max 差(~0.03ft)は
  順位を変える規模ではない。**主戦場は依然 spatial 側**で、PF は多様性材料。
