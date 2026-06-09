# exp038 — dense50 に cloud_comb の taming を移植して単体CVを測る

## 施策

[[rogii-exp033-base-predictor-cv]] の知見＝予測子は **taming(cap/damp/距離ブレンド)の有無**で
2クラスに割れる(tamed cloud_comb 12.29 ⇔ untamed dense50 19.99)。exp006/007 は**平面**だけを
tamed 化し、**dense(IDW点群)変種は未 taming** = 唯一の未開拓 offset 変種だった。

そこで cloud_comb の taming を dense50 に**忠実移植**し、単体 leak-free 773 CV を測る。

cloud_comb の taming (nbcore.py `_predict_all` L756-761, delta空間に書き直し):
```
tamed_delta = wgt · clip(dd, -CAP, +CAP)            CAP=100
wgt  = damp · exp(-dxy / 40000)                      damp は per-well, 既知ゾーン適合誤差から
damp = clip(1 - (fit_err - 3)/20, 0.2, 1.0)
```
dd = 生 dense50 delta、dxy = アンカーからの水平距離 (cloud の dist_e と同一定義)。

## ★ 検証で発覚したバグと修正(重要)

3エージェント敵対検証(faithfulness/leak/skeptic)で **damp 駆動のバグ**が発覚:
- 当初 damp を既存メタ `dense_rmse` で駆動したが、これは `ktvt+z_kn-d_kn` の **~10000ft の
  バイアスを引く前の生残差**(中央値 **10932ft**)で、`clip(1-(x-3)/20,…)` に入れると
  **全点 damp=0.2 に潰れる**。つまり「damp」は実は**定数0.2の大域shrink**だった。
- 修正: dense50 が実際に使う late-bias `b_late=median((ktvt+z_kn-d_kn)[-50:])` を引いた
  **忠実な既知ゾーン適合誤差** `fit_err = RMSE(res_kn - b_late)`(中央値 **11.7**, cloud の
  best_kn 11.1 と同スケール)で per-well damp を駆動 (`recon_fiterr.py`, dense50 eval delta を
  parquet と突合し max|Δ|≈8e-4 で**再現検証済**)。

この修正で結論が**両端で変わった**(下記)。「壊れ damp」版の数値は罠なので注意。

## 結果1: 単体CV — 忠実な taming は機能する

| 手法 | 単体 pooled RMSE |
|---|---|
| flat persistence | 15.91 |
| raw dense50 (untamed) | 19.99 |
| dense50 大域shrink (1スカラ c*=0.37) | 13.27 |
| cap100+damp(**壊れ=定数0.2**) | 13.80 ← 罠 |
| **cap100+damp+blend (忠実 per-well damp)★** | **12.78** |
| (cap50 では **12.67**) | |
| cloud_comb (tamed plane) | 12.29 |

→ 忠実移植で **19.99 → 12.78**。**大域shrink(13.27)を超え cloud_comb(12.29)に肉薄**。
per-well damp と cap の両方が効く(壊れ damp 下では tail が潰れ cap 無効に見えたが、
忠実 damp 下では cap=∞ 12.88 vs cap50 12.67 で **cap が効く**)。
→ [[rogii-exp033-base-predictor-cv]] の「taming だけで底上げ(機構不問)」仮説は**単体では成立**。

![standalone](fig1_standalone.png)
![damp bug](fig2_damp_bug.png)

## 結果2: 生産stack への寄与 — 完全に冗長(NO-GO)

本命の問い=「tamed dense は **本線 stack lin2 (selector-PF + offset-UK-k4, CV 8.61)** の
blend 材料になるか?」。lin2 は既に **offset-UK-k4** を含む(=別の tamed offset 予測子)。
honest typewell-grouped CV + 2000回 group-bootstrap CI:

| lin2 に追加 | in-sample 利得 | 95% CI | P(無利得) |
|---|---|---|---|
| (base [selPF, UK] = 8.612) | — | — | — |
| + raw dense50 | +0.032 | [−0.037, +0.092] | **17%** |
| + **忠実 tamed dense★** | **+0.0002** | [−0.003, +0.004] | **43%** |
| + cloud_comb | +0.0004 | [−0.004, +0.005] | 44% |

→ **どの offset 変種も信頼できる利得なし**(CI が0を跨ぐ)。とりわけ**忠実 tamed dense の
寄与は≈0**(coef≈0、P(無利得)43%)=offset-UK-k4 と**完全に冗長**。cloud_comb も同様(冗長)。

![tradeoff](fig3_tradeoff.png)
![decisive](fig4_decisive.png)

## 核心インサイト: taming ↔ stack多様性 のトレードオフ

- 生 dense は**単体最悪(19.99)だが stack 寄与は最大**(in-sample +0.032)。その直交性は
  UK が持たない overshoot tail に宿る。**只し噪声内**(P(無利得)17%, CI が0跨ぎ, 既往の
  CV→LB gap ~+0.6ft を大きく下回る)。
- **忠実 taming(per-well 適合誤差 shrink)を施すと単体は良くなる(12.78)が、まさにその
  操作で dense が UK と同じ「適合品質で縮む offset 予測子」になり、stack 寄与が 0 に落ちる**。
- 当初の「壊れ damp(定数0.2)」版が示した stack −0.039 は、**生構造を一様縮小しただけで
  多様性を偶然温存した産物**。cloud_comb の本物の taming を当てると消える。

→ 「tamed dense = 多様な blend 材料」という [[rogii-exp033-base-predictor-cv]] の期待は**反証**。
offset の空間信号は **offset-UK-k4 が飽和**させており、dense/cloud いずれも上積みしない。
[[rogii-exp034-refined-stack]] の「周辺特徴/regime/per-point GBDT 全敗」と同じ天井。

## 結論

🔴 **NO-GO(stack レバーとして)** / 🔬 **taming は単体では機能する(機構知見)**。

1. cloud_comb の taming を dense50 に忠実移植 → 単体 19.99→**12.78**(大域shrink超え/cloud肉薄)。
   taming は機構不問で効く、を実証(exp033仮説を単体で確認)。
2. だが**本線 stack lin2 への寄与は≈0**(P(無利得)43%)=offset-UK-k4 と冗長。生 dense ですら
   +0.032/CI0跨ぎ/P17% の噪声内で、信頼できる上積みは無い。
3. 機序=**taming↔多様性トレードオフ**。忠実 taming は単体を上げる代償に UK との直交性を消す。
   → dense/cloud の offset 変種に未開拓レバーは無い(掘らなくてよい)。

## ファイル
- `tame_dense.py` … 初版(壊れ damp 含む全候補+stack)。`corrected_analysis.py` … **忠実 damp 修正版(本番)**
- `recon_fiterr.py` … dense50 を raw から再構成し eval delta を parquet と突合検証 + 忠実 fit_err 算出
- `plot.py` … fig1〜4(修正後)。`method_preds.parquet` / `dense_fit_err.csv` / `preds_faithful.npz`
- 検証: 3エージェント敵対検証で damp バグ捕捉(faithfulness=REFUTED→修正)、stack 利得の leak-free 性
  と噪声内であることを確認(leak/skeptic=CONFIRMED_WITH_CAVEAT)
