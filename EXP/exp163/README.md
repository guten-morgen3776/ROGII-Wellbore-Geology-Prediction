# exp163 — PF の粒子数(n_particles)・seed数(n_seeds)とスコアの関係

## 動機(ユーザ)
一般に PF は **粒子数を上げると精度が上がる**(モンテカルロ分解能↑)、**seed 数を上げても
安定する**(アンサンブル分散↓)。いずれも計算時間とのトレードオフ。現状 N=500 / S=128 で
「ある程度の数」はあるので大きくは変わらないかもしれないが、**exp160 で高速化(numba_grid 7.46x)
したので多少なら増やせる**。実際に honest CV(773 フル)で増やしてスコアが動くか確認する。

ベース = [exp160](../exp160/) numba_grid PF(= exp011 と同手法・スコア等価)。
deploy 既定: `n_particles=500`, `n_seeds=128`, `scale=5.0`。

## 既知の前提(exp160/exp023/exp097 より)
- **seed 数は exp160 で SPEED_NEUTRAL 判定**: 128↔64 で LB Δ0.004(ノイズ内)、seed draw 違いで
  773 CV が ±0.2-0.35 揺れる(seed realization variance)。→ seed を増やすと **この分散が縮む**
  はずで、収束先がどこか・どれだけ安定するかを見るのが主眼。
- **粒子数は一度も sweep されていない**(UNTUNED)。exp097 では粒子/分散を 6.7x にしても発散は
  直らなかった(21.49→20.42)= 粒子を増やしても **発散井(構造欠陥)は救えない** 可能性が高い。
  pooled は worst-5% 井が SSE の51%(exp135)を占める重テールなので、効くなら「易井の MC 分散減」。

## 鉄則(CLAUDE.md)
- **honest CV は必ず full 773**(部分集合は重テール PF で楽観化, exp012)。
- 集計健全性は **flat persistence pooled = 15.9099**(exp001 公式)一致で検算。
- 重テールゆえ採否は pooled だけでなく **per-well 分布(median/worst-5%)** と
  **seed-draw 分散を制御した paired 比較** で見る。

## 設計(効率と厳密さ)
粒子軸は別 run 必須だが、**seed 軸は1 run から事後評価できる**ので計算を最小化:

1. `run_store.py N S entropy` … numba_grid PF を 773 全井で走らせ、**全 seed の個別予測**
   `preds(rows×S)` と **個別 log-lik** `lik(wells×S)` を保存(`store_npN{N}_S{S}_e{entropy}.npz`)。
   seed は `np.random.SeedSequence(entropy).generate_state(S)`(deploy と同方式)で固定。
2. **粒子 sweep**(paired): 同一 entropy=12345 で `N ∈ {250,500,1000,2000}` を S=128 で走らせる。
   同じ seed 集合を使うので N 間の差は **paired**(seed draw 交絡なし)。
3. **seed 収束**: `N=500, S=512` を1回。事後に prefix `S' ∈ {16,32,64,128,256,512}` の lik-加重
   アンサンブルを再構成 → 収束曲線。seed を bootstrap 再抽出して **誤差棒**(seed-draw 分散)も出す。
4. `analyze.py` … npz を読み、(a) 粒子曲線 (b) seed 収束曲線+CI (c) worst-5% テールが
   N/S で減るか (d) persistence sanity を集計 → `fig_particles.png` / `fig_seeds.png`。

lik 加重再構成は deploy と同一: `w_s = softmax((lik_s − max)/scale)`, `scale=5.0`,
`pred = Σ_s w_s · pred_s`(seed 部分集合では部分集合内で max/sum を取り直す)。

---

# パートB: selector 分解 ablation（完了）★本題

selector-PF が素のPFに勝つ利得が「**scale 使い分け / hold(persistence混合) / beam 混合**」の
どれに由来するかを clean に分解する。`ablation.py`（PFのみ exp160 高速版 [pf_engine_sel.py](pf_engine_sel.py)
= spread3 に合わせた numba_grid、beam/selector/persistence は [exp023](../exp023/exp023_cv.py) を忠実再利用）。

- 8変種を全773 honest CV で **paired 比較**（全変種が同一 per-seed 予測を共有＝seed交絡なし）。
- 128 seed / 500粒子 / spread=3.0 / 33分。**集計健全性 persistence=15.9099 完全一致**。
- 移植 sanity: `full`=10.288 vs exp023 公開値 10.368（Δ0.08＝64↔128seed・PCG↔SeedSeq・draw 差の範囲）。

## 結果（全773 honest CV, [fig_ablation.png](fig_ablation.png)）

| 変種 | pooled | 内容 |
|---|---|---|
| pers | 15.9099 | flat persistence（床・集計検算✓） |
| beam_only | 15.6972 | beam 単体＝persistence 並（標準だと無価値） |
| **scale8_global** | **10.8468** | 素のPF基準（routing/hold/beam なし） |
| scale12_global | 10.8779 | 単一 scale=12（seed draw で scale8 とほぼ同） |
| scale_only | 10.7578 | 井別 scale 選択のみ |
| hold_only | 10.5283 | scale=8固定＋井別 hold のみ |
| no_beam | 10.4437 | 井別 scale＋hold（beam なし） |
| **full** | **10.2884** | selector 本体 |

### 分解（基準 scale8_global=10.8468、正=改善ft）
| 要素 | 単独寄与 | 全体に占める割合 |
|---|---|---|
| **hold（persistence 混合）** | **+0.319** | **57%** ★最大 |
| **beam（混合）** | **+0.155** | **28%** ★第2 |
| routing（scale 使い分け） | +0.089 | 16% 最小 |
| 合計（→full） | **+0.558** | |

routing と hold はほぼ加法的（routing+hold=+0.403 ≈ 0.089+0.319）。

### per-bin 内訳（beam がどこで効くか）
| code | variant | 井 | pts | scale8 | no_beam | full | beamΔ |
|---|---|---|---|---|---|---|---|
| 0 | s5 hold.20 | 198 | 714k | 10.742 | 10.173 | 10.173 | +0.000 |
| 1 | s3 hold.15 | 60 | 331k | 9.668 | 9.730 | 9.730 | +0.000 |
| **2** | **s12 beam.2 hold.15** | 138 | 571k | 10.462 | 9.596 | **9.211** | **+0.385** |
| 3 | s5 hold.15 | 119 | 662k | 10.457 | 10.036 | 10.036 | +0.000 |
| 4 | s5 beam.05 hold.05 | 51 | 223k | 10.756 | 10.474 | 10.489 | −0.015 |
| **5** | **s12 beam.2 hold.05** | 207 | 1.28M | 11.551 | 11.299 | **11.015** | **+0.284** |

→ **beam の +0.155 は全部 code2/code5（縦振れ中〜大で beam_w=0.2 のビン）に集中**。特に code5 は
評価点の34%（最大ビン）で beam が −0.284 効く。beam_w=0 のビン(0/1/3)では beamΔ=0.000(厳密)。
routing は code1（攻め scale_3）で逆効果(+0.07悪化)、他ビンで小プラス＝差引き +0.089 と小。

## 結論

1. **核心は「混ぜること」（hold + beam = 85%）であって「scale 使い分け」(16%)ではない。**
   - **hold（persistence 混合）が最大 +0.319（57%）**＝発散井をアンカーへ引き戻すテール削り。exp012 の
     global 縮小（11.08→10.55）と同族で、これが主役。
   - **beam 混合が +0.155（28%）= 第2の寄与で、無視できない。** ★**当初「beam は飾り」と述べたのは誤り**：
     beam は**単体では persistence 並(15.70)で無価値**だが、selector は **縦振れの大きい code2/code5 に
     限定して beam_w=0.2 で混ぜる**ため、そこで GR を辿る独立経路が +0.28〜0.39 効く。
     **standalone 無価値 ≠ 標的混合で無価値**（exp034 の global blend で beam 重み≈0 だったのは「全井一律」だから）。
   - **routing（scale 使い分け）は最小 +0.089（16%）**。妥当 scale 同士の差が小さい上、code1 の攻め選択が
     逆効果でさらに目減り。

2. **粒子数（パートA・中断）**: 完了分 N=125/250/500/1000（S=128, paired）の pooled は
   10.79/10.89/10.72/10.79 で **N で系統変化なし**（変動は seed-draw 帯 ±0.2-0.35 内・非単調）。
   → 予想通り「粒子増は重テール発散井を救えない」(exp097)。N=2000・seed収束(S=512)は未実行。

3. 含意: PF 系で削るべきは依然テール。selector の効きは scale チューニングでなく **(a) persistence への保険、
   (b) 標的を絞った独立予測(beam)の混合**。後者は「発散しやすい井で、PFと独立な GR追従経路を少量混ぜる」が
   汎用レバーになりうる（ただし重テール局在＝LB非転移リスクは selector 同様 [[exp023]] −1.59 に留意）。

## ファイル（パートB）
- `pf_engine_sel.py` … init_spread 付き高速 numba PF（exp160 コピー、exp160 は無改変）
- `ablation.py` … 8変種 paired ablation（PF高速版・beam/selector は exp023 再利用）
- `analyze_ablation.py` … 全体分解＋per-bin＋図 → `fig_ablation.png`
- `ablation_summary.json` / `ablation_per_well.npz` … 結果
