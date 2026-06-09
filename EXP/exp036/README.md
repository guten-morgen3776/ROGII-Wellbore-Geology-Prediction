# exp036 — 「Wellbore を時系列として扱う意味はあるか?」: 残差の自己相関診断

> 動機: LSTM/GRU/Mamba 系のシーケンスモデル([exp035](../exp035/) の bi-GRU kill-test)を本格投入する前に、
> **そもそも評価ゾーンの残差を MD 方向の系列として扱う価値があるのか**を、自己相関の観点で先に測る。
> 「生データを入れるだけでは効かない」ことは判明済([exp002](../exp002/)/[exp003](../exp003/))なので、
> **最強 baseline(lin2)を引いた *後* の残差にどれだけ系列構造が残るか**、そして
> **それがどの地質条件の井で強いか**を定量する。これが LSTM 投資の go/no-go ゲートになる。

## 何を測るか — 2つの問い

シーケンスモデルが pointwise baseline(lin2)を超えるには、次の **積** が要る:

1. **残差 `e_lin2(md) = target − lin2` に、低周波(=系列で追える)構造が残っている** こと。
   ただし残差が *単なるランダムウォーク*(level は自己相関 1 でも increment は white = 次の動きが過去から読めない)なら、
   モデル自身の潜在状態だけでは何も削れない。「ランダムウォーク以上の構造(トレンド/平均回帰)」があるかを切り分ける。
2. **その低周波構造が、評価ゾーンで *観測できる* 量から届く(reachable)** こと。
   評価ゾーンでは真 TVT は見えない。見えるのは GR・Z・MD のみ。**`gr_mismatch`(観測GR − typewell_GR(UK予測TVT))/gs**
   はリーク無しの「baseline が層位を外している量」の代理 = シーケンスモデルの信号源そのもの。
   これが残差と相関し、かつ **窓平均(MA)で相関が伸びる**(=系列で積分するとノイズが落ちる)なら、シーケンス化に価値がある。

→ **(1) 残差が滑らか(自己相関大)× (2) gr_mismatch が残差を当てる × (3) MA で相関が伸びる = LSTM 投資 GO**。
   いずれか欠ければ NO-GO(= exp035 bi-GRU が転移信号を出せない説明になり、Mamba も棄却できる)。

事前分布(memory より): 残差は坑井方向ランダムウォーク・corr≈0([exp022])、単点PSアンカー最適、
spatial autocorr の honest OOS 増分 0([exp031])、bad 井 = UK 外挿の dip overshoot で leak-free 検出不可([exp028])。
→ (1) は「level 自己相関は大だが increment は white(=RW)」を予想。勝負は (2)(3) の reachability。

## データ / 前提

- 入力 = [exp035/exp035_features.npz](../exp035/exp035_features.npz)(773井・3,783,989点・正準行順)。
  `target`(persistence残差), `sel_delta`/`uk_delta`(lin2成分), `gr_z`/`dgr`/`gr_mismatch`/`dz_dmd`/`gr_missing`,
  `well`/`group`(54型井群)。lin2 = 0.62727·sel + 0.70731·uk。
- **MD は厳密に 1ft 間隔・評価ゾーンは連続末尾**(検証済)→ 井内 行index = MD ラグ(ft)。
- 層別軸 = [exp019/cache_well_stats.csv](../exp019/cache_well_stats.csv):
  `seed_std_max`(PF困難度), `nbr_dist_meanK`(空間孤立/外挿), `gr_nan_frac`, `knn_known_rmse`,
  `true_drift_max`, `typewell_group`。

## メトリクス

**Part A — 残差の系列構造(RW か、それ以上か)**
- `e_lin2` の level 自己相関 ACF(lag 1,5,10,25,50,100ft)。非定常なので参考値。
- 増分 `d = diff(e_lin2)` の自己相関 ρ(lag 1,2,5)(**井内 demean 後** → RW なら ≈0、≠0 なら短距離で読める wiggle)。
- 分散比 VR(k) = Var(e[t+k]−e[t]) / (k·Var(d)):**=1 RW、>1 トレンド/momentum、<1 平均回帰**。k=5..200ft プロファイル。

**Part B — 地質条件で層別**
- seed_std / 外挿度(nbr_dist) / gr_nan_frac / typewell群 の分位で、上記指標がどう変わるか。
- 「どの井で系列構造(と reachability)が残るか」を表で出す。

**Part C — Reachability の天井(LSTM 判断の本丸)**
- 井内 corr(`e_lin2`, MA_W(`gr_mismatch`)) を窓 W ∈ {1(pointwise),5,15,25,50,100,200}ft でスイープ。
  - **corr が W で伸びてピーク → その上昇分が「系列で積分する」価値**、ピーク W* = 有効メモリ長(ft)。
  - GR 観測点のみ(`gr_missing==0`)に絞った clean 版も併記(補間由来の偽相関を排除)。
- per-well corr 分布 + 地質層別。peak |corr| × residual std = 単一スロープ leak-free の RMSE 削減天井(悲観側)。

## ファイル

| ファイル | 役割 |
|---|---|
| `exp036_autocorr.py` | 上記 A/B/C を一括計算。per-well CSV + pooled サマリ + 図 + テキストレポート |
| `exp036_wells.csv` | per-well 指標(出力) |
| `exp036_report.txt` | pooled / 層別サマリ(出力) |
| `fig_*.png` | ACF・VR・MA-corr スイープ・層別 図(出力) |

## 合否観点(LSTM 投資の判断材料)

- VR(k) が 1 から有意に外れる帯があれば feature-free でも系列で取れる構造あり。
- corr(e_lin2, MA_W(gr_mismatch)) が W>1 で **pointwise(W=1)より明確に上昇** → シーケンス化に固有の価値。
  上昇が無く corr も小 → NO-GO(残差は届かないランダムウォーク = exp035/Mamba 棄却の根拠)。

## 結果

> 実行: `python3 exp036_autocorr.py`(773井 full, ~30s)。checksum 一致(flat 15.9099 / sel 10.586 / uk 10.641 / **lin2 8.568**)。

### 結論(3行)

1. **残差 `e_lin2` は white でも random walk でもない** ── VR(k) 超拡散(1→13.8)・増分ACF **+0.23**。
   = *滑らかにドリフトする* 強い低周波構造。「系列として扱う」対象は確かに存在する。
2. **だがその構造の *向き* は読めず**(=坑井方向の wander、[exp022]再確認)、観測量から **届く分は小さい**。
   reachability = per-well \|corr(e, gr_mismatch)\| ≈ 0.19、窓平均で 0.25 まで伸び(系列化に固有の価値あり・82.5%の井で改善)。
3. **致命的な壁 = 符号スクランブル**。corr の符号は井ごとにコイントス(**+49.5% / −50.5%**, signed median≈0)。
   = 局所 typewell-GR 勾配の符号が井ごとに反転する **GR→TVT aliasing**([exp031])。線形モデルは解けず
   grouped-CV で系列特徴の上乗せ = **+0.003(=ゼロ)**。realizable は床 **−0.08**(8.49)〜天井 **−0.21**(8.36, 符号既知)。

→ **LSTM/bi-GRU は「やる価値はあるが marginal & high-risk」**。honest 帯(−0.08〜−0.21)に exp035 のゲート
   (**−0.20 / 8.42**)が *楽観端* に乗る。生 gr_mismatch を食わせる素の系列モデルは床(ゲート未達)に落ちる公算大。
   **勝ち筋は、系列モデルの *前* に符号を畳むこと**(下記「次の一手」)。

### Part A — 残差は強い低周波構造を持つ(RW ではない)

| 指標 | 値 | 読み |
|---|---|---|
| level ACF(lag 100ft) | +0.914 | level は緩やかに自己相関(滑らかな walk) |
| **増分ACF** lag1 / lag2 / lag5 | **+0.232 / +0.302 / +0.236** | ★ ≠0 = RW 超え。連続増分が同符号 = トレンド/momentum |
| **VR(k)** k=2/10/50/100/200 | **1.23 / 3.25 / 8.07 / 10.79 / 13.81** | ★ ≫1 = 超拡散。ドリフト支配(deterministic trend と RW の中間, H>0.5) |

→ 残差 = 「滑らかに baseline から外れていくドリフト」。白色ノイズなら系列化は無意味だが、そうではない([fig_A](fig_A_structure.png))。
   ただし VR≫1 の正体は *向きが予測できない* wander(net ドリフトの符号は井間でランダム)= **level/ドリフトの大半は unreachable**。

### Part C — reachability: gr_mismatch は届くが符号が乱れる

| W (ft) | median\|corr(e,MA)\| | \|corr\|>0.1 の井 | obs-GRのみ |
|---|---|---|---|
| 1 (pointwise) | 0.179 | 67.9% | 0.178 |
| 25 | 0.188 | 70.5% | 0.192 |
| 100 | 0.214 | 74.6% | 0.217 |
| 200 | **0.246** | 77.6% | 0.254 |

- **窓 W で単調上昇・頭打ちしない**([fig_C](fig_C_reachability.png))= 残差が非常に滑らかで、観測 gr_mismatch を長く平均するほどノイズが落ちる
  → **「系列で積分する」ことに固有の価値がある**(pointwise より +0.07)。obs-GRのみでも同一 = 補間由来の偽相関ではない。
- **しかし signed median≈0 / 符号 +49.5% : −50.5%** = 井ごとに符号反転。gr_mismatch ≈ (typewell-GR局所勾配)·(TVT誤差)/gs で、
  勾配の符号が層位次第。**使うには局所勾配の符号を点ごとに反転して戻す = GR→TVT 非識別性の壁**([exp031])。

### Part B — 自己相関 & reachability は地質条件でほぼ *ゲートされない*

VR100 ≈ 17–25、best\|corr\| ≈ 0.20–0.30 が seed_std / 外挿度(nbr_dist)/ gr_nan / drift の全分位で **ほぼ一様**。
強い「美味しい regime」は無い。微かな傾向のみ:

- **gr_nan_frac↑ で VR100↑**(Q1 17 → Q4 24): GR 補正が薄い井ほど残差が滑らか(残しやすい)。
- **typewell群サイズ↑ で reachability↓**(小群 0.23–0.28 → 大群 0.20): 大群は spatial baseline が既に拾っており残差が薄い。
- **knn_known_rmse↑ で reachability↑**(Q1 0.21 → Q4 0.30): 既知ゾーン適合が悪い井ほど届く残差が多い。

### Part D — 削れる量(lin2 残差 8.568 基準)

| 手法 | 残差RMSE | Δ | 意味 |
|---|---|---|---|
| **天井** per-well slope(符号既知, 揺らぎのみ) | **8.355** | −0.213 | per-well で符号を当てられた場合の上限 |
| 床 grouped-5fold 線形 pointwise | 8.491 | −0.076 | gr系4特徴の素の寄与 |
| 床 grouped-5fold 線形 **+sequence**(MA/累積) | 8.494 | −0.073 | **系列追加分 +0.003 = ゼロ**(符号反転を線形が吸収不能) |

→ honest 実現帯 = **−0.08(線形床)〜−0.21(符号既知天井)**。bi-GRU の真値はこの間(局所勾配を typewell から学べば天井に近づく)。
   exp035 ゲート(−0.20)は天井ぎりぎり = **素の入力では届かない可能性が高い**。

### 当初の「次の一手」仮説 ── ★ exp036b で実測検証し **1と2は棄却**(下記 exp036b 参照)

1. ~~符号スクランブルを系列モデルの前で畳む(implied-TVT 補正で床→天井)~~ → **棄却**: 符号修正は井の54.6%しか揃わず(コイントス)、パラメータ非依存で頑健に失敗。
2. ~~有効メモリ長100–200ft=長距離受容野に価値~~ → **棄却**: per-well \|corr\| の上昇は大半が平滑化アーティファクト(循環シフト対照も同様に上昇)、leak-free RMSE はフラット。
3. regime ゲート期待薄(一様)→ これは維持(全井一律が筋)。
4. well-fold vs typewell-fold gap<0.10 監視 → 維持(検証でも gap −0.018 と健全)。

### 図 / 出力

- [fig_A_structure.png](fig_A_structure.png) … VR プロファイル + 増分ACF(RW でない証拠)
- [fig_C_reachability.png](fig_C_reachability.png) … MA 窓スイープ(系列積分で corr が伸びる)
- [fig_B_strat.png](fig_B_strat.png) … reachability の井別分布 + seed_std 散布
- `exp036_wells.csv`(773井 per-well 指標) / `exp036_report.txt`(全 pooled・層別ログ)

---

## exp036b — 検証: 「符号修正」と「長距離メモリ」で残差を削れるか → **NO**(4エージェント敵対検証)

> exp036 の推奨(符号を畳む / 長受容野)と、ユーザの直感(長距離シーケンスなら効く)を **773井 full・leak-free** で実測し、
> さらに Workflow で4本の独立エージェント(リーク監査 / 長さスケール機構 / slope頑健性 / テンプレートマッチ)が敵対的に検証した。
> 実装: `exp036b_implied_tvt.py`(符号修正・MA・grouped-CV), `exp036b_fig_verify.py`(まとめ図), `_verify_*.py`(各エージェント)。

### 結論: GR系列で lin2 残差を削る筋は**原理的に無い**(realizable 上積み ≈ 0)

| 検証 | verdict | 決定的数値 |
|---|---|---|
| **符号修正(implied-TVT)** | 失敗 | `sign(slope)·mismatch` の正相関井=**54.6%**(コイントス+4%)、`mismatch/slope`=49.9%。grouped-CV 8.493(baseline gr系 8.490 と同じ) |
| **slope頑健性**(25設定) | 失敗は頑健 | 平滑窓{3..61}×anchor{lin2,uk}×符号源{slope,相互相関} 全てで正相関率 48–54%、線形利得 ±0.002ft。**パラメータ非依存** |
| **長距離メモリ** | 大半が偽 | per-well\|corr\| 0.11→0.245 だが**循環シフト負の対照も 0.10→0.225 と同様に上昇**(平滑化アーティファクト)。受容野幅 vs leak-free CV はフラット(8.488–8.491) |
| **テンプレートマッチ**(窓スライドで D* 探索) | 失敗 | D* の符号一致=コイントス(z 非有意)、leak-free 8.55(点単位 8.49 に**届かず**)。leaky 天井5.36 ≈ 純ノイズ天井5.42=**ほぼ全量が過学習錯覚** |
| **リーク監査** | クリーン | 生ファイルから真TVT非依存ルートで4特徴を再構築し**キャッシュと bit一致**(corr=1.000000)。床−0.08 は本物。さらに真TVTアンカーのリーク特徴を入れても 8.49(corr(e,leak)=+0.001) |

### なぜ削れないか ── 機構(`fig_F_why_nogo.png`)

GR→TVT は残差レンジで **多義写像(aliasing)**。一次近似(符号修正の前提)`typewell_GR(true) − typewell_GR(pred) ≈ slope·e` の**符号一致率が |e| で単調崩壊**:

| \|e_lin2\| | <1ft | 1-2ft | 2-4ft | 4-8ft | **>8ft** |
|---|---|---|---|---|---|
| 符号一致率 | 68% | 68% | 57% | 51% | **49%(コイントス)** |
| SSE シェア | 0% | 0% | 3% | 11% | **85%** |

→ 符号修正が効く |e|<2ft は **SSE の0.5%** に過ぎず、**誤差質量の85%は |e|>8ft でコイントス**。GR aliasing 率 = **95.3%**(80ft窓内で複数深度がGRを0.3σ内一致)。
**オラクル(答えを±40ft窓で教える最良ケース)でも GR の価値は −0.50ft(8.07)が上限**、realizable は ~0。さらに `e_lin2` は selector-PF(GRテンプレートマッチ)を引いた**後**の残差なので、GR で絞れる分は既に汲み尽くされている([exp033] GR系 realizable −0.06 と整合)。

### exp036 からの訂正

- exp036 が機構として挙げた「GR 鉛直相関長 ~7–14ft」という**数値は誤り**。GR の 1/e 自己相関長は実測 **~55ft**(残差の方が小さい)。正しい有効スケールは局所勾配が効く **~1–2ft**(ACF=0.9 ラグ)で、誤差質量の主体(>8ft)がこれを大きく超える、が正しい言い方。結論(aliasing で符号修正不可)は不変・強化。
- exp036 の「長距離メモリは本物(対照平坦)」も**訂正**: 循環シフト対照も同様に上昇 = 見かけのメモリ利得の大半は平滑化アーティファクト。

### LSTM/Mamba 判断 ── **投資非推奨(NO-GO)**

系列モデルの本丸武器(窓スライド照合)が点単位を**下回る**ことを実測。bi-GRU は床 8.49(Δ−0.08)に落ち、[exp035](../exp035/) ゲート(−0.20/8.42)を**満たせない公算が高い**。容量を増やしても aliasing(情報理論的壁)は破れず、selector-PF が既に GR を吸い尽くしている。
→ **GR 系列残差学習の筋は閉じた**。残るレバーは結合器 / dense 未taming([exp033]/[exp034])側。
