# exp064 — CNN(SDF)版 PF風ビームデコーダ（推論側改修）

ベース = [exp063](../exp063/README.md)（CNN+SDF, honest CV≈15.0, 勝ち負け混在）の **学習済み4 fold 重みを固定**し、
推論（デコード）だけを [inference_redesign.md](inference_redesign.md) の PF風ビームに差し替えて、**再学習ゼロ**で
「PF(11.08, 井別勝率76%)に近づく/超えるか」を honest 773 OOF で検証した。設計と軸補正は [implementation_plan.md](implementation_plan.md)。

## 結論（先出し）

**🔴 NO-GO ＝ emission律速（decoder律速ではない）。** PF風デコーダは Viterbi を実質改善せず（−0.16ft, 脆弱）、
PF の −3.6ft 差を全く埋めない。**PF のロバスト機構（慣性・多シード・分布保持）は本タスクで全て無効**で、
唯一効くのは弱い平滑(KAPPA)だけ。inference_redesign.md §8 の Go/No-go は **「emission の質を疑う」側に決着**。
4エージェント敵対検証 + temp_rel/spread 追試で確認済（[§5](#5-敵対的検証で塞いだ-2-つのギャップ)）。

---

## 1. ハーネス（学習なし・ローカル）と Gate A

- **SDF場キャッシュ**（[gen_sdf_cache.py](gen_sdf_cache.py)）: results-14 の4 foldを `GroupKFold(4)` で**hold-out fold モデル**で forward → 773井のSDF場 + デコード入力を `cache/` に保存（CPU fp32, 171秒）。以後デコーダだけを秒で反復。
- **採点**（[decode.py](decode.py)）: `dump_oof_predictions` と同一手順（`pred_H=t_seg_tvt[path]`→history上書き→`map_h_to_original`→eval slice→RMSE）。
- **★Gate A**: persistence pooled = **15.9099（公式と完全一致＝集計正しい, CLAUDE.md検算）**。
  現行Viterbi（同一fp32キャッシュSDF）= **14.8691**（Kaggle fp16の15.026との差はエイリアスnear-tie列のargmin flip; per-well corr0.970）。
  ⇒ **以降の比較は同一fp32 SDF上の viterbi 14.8691 を基準**（15.026でなく apples-to-apples）。

## 2. ビームデコーダ（[beam.py](beam.py)）

軸補正（implementation_plan.md §1.1）: 逐次=MD(h), 状態=`(t型井index, rate=dt/dh)`, emission=`|SDF[t,h]|`。
PF機構の移植: 慣性`center=t_prev+rate, rate'=MOM·rate+(1−MOM)(t−t_prev)` / 開始位置固定のため**多シード=初期rate分散** /
多様性枝刈り / 床(COST_CAP) / 出力=スコア加重平均(wmean)。

## 3. sweep（decoder 天井を尽くす, 50構成）

| 領域 | 結果 |
|---|---|
| MOM×KAPPA (12) + 拡張38 | **best = MOM0.9/KAPPA0.005 → pooled 14.7085**（−0.16 vs viterbi）。top-12は14.708–14.716のフラットplateau |
| KAPPA | **KAPPA=0(平滑なし)→14.877≈viterbi**。改善は弱い平滑のみが駆動 |
| MOM(慣性 0.8–0.95) | ほぼ無影響（慣性背骨は効かない） |
| K(16–96)/win/K_seed/div_bucket/rate_spread/temp/COST_CAP | **全て無影響** |
| agg(wmean/best/median) | **3者が小数5桁一致**（分布平均が機能していない兆候→§5で確定） |

**plateau 14.71 は PF 11.08 から 3.6ft 遠い。** decoder をいくら調整しても PF級に届かない。

## 4. 診断（[diagnose.py](diagnose.py) / [out/diagnose.png](out/diagnose.png)）

### 4.1 wander×PF不安定 2x2（pooled RMSE）
| 象限 | n | beam | viterbi | pers | PF | exp063CNN | 自壊% |
|---|---|---|---|---|---|---|---|
| wanderLO_stable | 219 | 8.73 | 8.70 | **7.41** | 7.70 | 8.72 | 45% |
| wanderLO_unstable | 168 | 8.78 | 8.78 | **7.46** | 10.40 | 9.05 | 45% |
| wanderHI_stable | 168 | 18.29 | 18.77 | 20.65 | **9.15** | 18.89 | 24% |
| wanderHI_unstable | 218 | 18.99 | 19.08 | 21.29 | **14.85** | 19.31 | 20% |

- **★wanderLO静止井の自壊が直っていない**（beam 8.73/8.78 ≈ viterbi ≈ exp063 CNN, pers 7.4 より悪, 自壊率45%不変）。
  PF風慣性背骨を載せた最大の動機＝「静止井で動かない」が**達成できていない**。
- wanderHI は viterbi より僅か改善だが **PF(9.15/14.85)に遠く及ばない**。

### 4.2 ノイズ床検証（[verify_noise.py](verify_noise.py)）
- beam vs viterbi（同一fp32 SDF）: mean Δ=−0.054, mean|Δ|=0.148, **>1ft動いた井=1%**, **pooled改善−2.15%SSEの91%がtop10井に集中**＝**脆弱**（広い系統改善でなく少数井の偶発flip）。

## 5. 敵対的検証で塞いだ 2 つのギャップ

[exp064-verify ワークフロー](.) 4エージェントが各クレームを反証。C1(decoder非レバー)/C3(emission律速)は**保持**。
C2/C4 で**正当な指摘**を受け、追試で確定:

### 5.1 C2「分布保持は無益（collapse）」— 当初主張が不正確 → 追試で**rigorousに確定**
指摘: wmean は best より微小(~1e-5ft)だが系統的に良い＝分布は非自明、かつ **temp_rel を実は走らせていなかった**。
→ [verify_distribution.py](verify_distribution.py) で確定:
- **temp_rel sweep**: 重みを強制的に広げても（temp_rel 0.3/1.0/3.0×std）**pooled は 14.7085 で不変**。
- **per-well beam spread**: K本パスの点別std **median 0.005ft / max 0.012ft / spread<0.1ftの井=100%** ＝**実際に collapse**。
- ⇒ **分布保持の寄与は厳密に 0**。CNN の SDF emission が **sharp** なので「分布する対象が無い」。
  PF の128シードが散るのは**生GR尤度が flat/多峰**だから。**doc前提「sharp尤度を保ちつつPFの分布機構を足す」は自己矛盾**（sharpさが分布を殺す）。

### 5.2 C4「stack増分は無視可」— 誤検出（ファイル未保存）→ 永続化して再確認
stack増分を `out/` に保存（[out/stack_gate.txt](out/stack_gate.txt)）。exp034 lin2(selPF+UK)=8.5676, 3.78M点100%整合:
| OOF | 3-arm refit Δ vs lin2 | w_cnn |
|---|---|---|
| exp063 CNN (fp16) | −0.119 | 0.252 |
| **viterbi-fp32 (control)** | **−0.145** | 0.291 |
| **beam-best (fp32)** | **−0.173** | 0.274 |
- **decoder単独のstack寄与 = −0.173 −(−0.145) = −0.028ft のみ**（global-refit上限。残りはfp16→fp32 numerics）。
- corr(resid, lin2)=0.50（GR系で半冗長）。honest typewell-CV + LB転移で更に目減り（[[rogii-exp041-gated-combiner]]型）＝**第2提出ヘッジ未満**（exp063 CNN −0.12と同カテゴリ）。

## 6. 総合解釈

- **律速は decoder でなく emission（GR aliasing天井 ≈ PF 11.08, exp031/050）。** beamはPFから3.6ft遠く、
  直すはずのwanderLO自壊も不変。PF風機構（慣性/多シード/分布）は**sharp SDF上では全て無効**で、唯一効くのは弱い平滑(=Viterbi遷移罰のチューニング相当, −0.16ft脆弱)。
- **★一般化できる機序**: PFのロバスト性は**flat/多峰な生GR尤度**の上で粒子が散ることから来る。それを**sharpなCNN推定(SDF)**に移植しても分布が collapse(spread 0.005ft)し、機構は空回りする。
  「強い(sharp)尤度」と「分布保持の恩恵」は**両立しない**。inference_redesign.md の狙いはこの点で内部矛盾していた。
- **採否**: 🔴 デプロイ価値なし（standalone改善なし・自壊未解消・PF未到達）。stack増分−0.028は第2提出ヘッジ未満。
  本命は依然オフセット井空間（[[rogii-key-lever-offset-well]]）。

### 未試行で唯一PFに近い変種（正直な留保）
ビームを**sharpなSDFでなく flatなemission（生GRコストボリューム / 温度軟化SDF）**で回せば分布が genuine に散る＝PF最忠実再現。
ただしプロジェクト事前知識（aliasing天井）から **これも ~PF 11.08 の壁に当たる公算大**。GR系の天井そのものは破れない見込み。

## 成果物
- `gen_sdf_cache.py`（SDF場キャッシュ生成）/ `decode.py`（Viterbi移植+採点+preload）/ `beam.py`（PF風ビーム）
- `run_cv.py`・`sweep_cfg.py`（CV/sweep）/ `diagnose.py`・`verify_noise.py`・`verify_distribution.py`（診断）
- `out/`: `extended_sweep.csv` / `beam_best_per_well.csv` / `beam_best_oof.csv` / `stack_gate.txt` / `diagnose.png` / `verify_dist.log`
- 敵対検証: exp064-verify ワークフロー（4クレーム反証, C1/C3保持・C2/C4ギャップ閉鎖）

関連: [exp063](../exp063/README.md)（CNN混在失敗の素材）/ [exp062](../exp062/README.md)（PFの強さ＝運動モデル×弱GR逐次×分布）/
[exp031](../exp031/README.md)・[exp050](../exp050/README.md)（GR aliasing天井）。
