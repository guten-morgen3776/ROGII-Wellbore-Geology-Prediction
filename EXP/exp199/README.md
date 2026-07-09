# exp199: 長尺GRギャップ区間でPFは信号を得ているか（アブレーション検証）

## 問い（ユーザ）
「ある程度欠損区間が長くてそれをただ線で繋いだだけなら、その区間にいるとき
PFから得られる信号はほぼ皆無では？」

## 結論
**本質的にユーザの直感は正しい。長尺ギャップ内では localizing 信号はほぼゼロ。**
ただし2点のニュアンス:
1. ギャップ内の補間ランプ尤度は**平均で無情報**（フル773 pooled でΔ≈0の thin-tail）。
2. しかし**稀に「負の情報」**になり得る（偽ランプが lik加重アンサンブルの seed選択を歪め、
   1井で発散 34.8→2.9ft の激変）。

## エンジン（`pf_gap.py`）
exp011 `predict_min.py` の `run_particle_filter`/`run_pf_lik_ensemble` を**ビット忠実複製**し、
`gap_min` パラメータのみ追加（元々GR欠損かつ連続欠損長≥`gap_min` の評価点で尤度更新をスキップ＝
遷移のみで通過）。`gap_min=None` は predict_min と厳密一致を検証済（4井×3seed pred/loglik bit一致）。

## 実験1: TVTトラック重ね描き（`viz_tracks.py` → `fig3_tracks.png`）
長尺ギャップ4井で baseline（ギャップも尤度更新）vs skip-gap（ギャップ尤度OFF）を真値に重ねる。
- **赤帯（ギャップ）内部で青と赤破線がほぼ重なる**（e149204f 最大差2.89ft, 13f598d9 0.98ft）
  = ギャップ内では補間ランプへの尤度更新は予測をほぼ動かさず、両者とも遷移(momentum漂流)で流れる。
- 差が出るのは**ギャップ出口の下流**（わずかなズレがmomentumで増幅）。
- RMSE影響は井により **−0.56〜+1.57ft と一貫符号なし**（4井中2改善2悪化）。

## 実験2: 入力レベルの機序（`viz_signal.py` → `fig4_signal.png`）
PFがTVTを局在させる信号の正体＝GRの局所的な揺らぎ（wiggle）。局所ラフネス（win25pt）で測ると:
| 井 | ギャップ内 | ギャップ外 | 比 |
|---|---|---|---|
| e149204f (263ft) | 0.20 | 6.28 | **0.03** |
| 155887bb (157ft) | 0.62 | 5.40 | **0.11** |

補間ランプは揺らぎを消すので、ギャップ内の localizing 信号は**外側の3〜11%まで崩落**。

## 実験3: フル773アブレーション（`run_ablation.py` → `ablation773.csv`/`.log`, `fig5_ablation.png`）
32-seed ens、同一seed集合でペア比較。**集計検算 persistence=15.9099 で exp001 と厳密一致**（=公式773 CV同一集計）。

| 手法 | pooled RMSE | Δ vs base |
|---|---|---|
| persistence | 15.9099 | — |
| baseline PF | 11.0106 | — |
| skip-gap L≥30 | 10.9363 | **−0.0744** |
| skip-gap L≥100 | 11.0163 | +0.0056 |

- **長尺ギャップ(≥30点)は稀**: 影響井 **34/773**、スキップ点は全評価点の **0.1%**（欠損の大半は
  exp198 の間引き型・短ギャップで補間は無害）。
- **影響34井の内訳は thin-tail**: 改善19/悪化15、**|Δ|<0.1ftが16井（ほぼ無影響）**、median Δ=−0.004。
  pooled −0.074 は**実質1井（a4f989c2）が支配**。L≥100 は wash。
- **a4f989c2 の機序＝アンサンブルseed選択の破綻（局所ではない）**:
  ギャップは末端(eval#4832)。個別seedはgap前まで base/skip ビット同一、64seed中**発散は1個だけ**。
  だが baseline の lik加重(scale=5)は winner-take-all で、末端30点の**偽ランプ尤度がこの発散seedの
  総loglikを押し上げ重み100%**に。ギャップ尤度OFFで勝者が良seedへ反転（重み0%）→ **34.8→2.9ft**。
  = 偽ランプは「負の情報」になり得るが、経路は**局所ダイナミクスでなくseed選択**。

## 採否・含意
検証・理解タスク。ユーザの直感を確認: **長尺ギャップ区間ではPFは実質「PS/直前アンカー＋遷移モデル
(momentum)」だけで走り、GRは localizing に寄与しない**。
- ギャップ尤度のsoft-mask/downweightは**mean-lever としては thin-tail**（[[exp181]]/[[exp184]]「PF内部ノブ打止め」と整合）。
- ただし**発散救済（downside保護）としては芽がある**（a4f989c2 34.8→2.9, edf885a3 11.1→1.9）。
  真因は lik加重アンサンブルが winner-take-all で発散seedを選び得ること（[[exp096]] seed発散 /
  [[exp127]][[exp128]] 選択が壁 と同根）。偽ランプはその選択を狂わせる一因。
  → もし攻めるなら「ギャップ尤度マスク」より「**アンサンブルのseed選択のロバスト化**」の方が本質。
  ただし exp168型 downside保護は thin-tail 賭けで LB要実測。

## 生成物
- `pf_gap.py` … gap_min付き忠実PFエンジン（bit一致検証済）
- `viz_tracks.py`/`fig3_tracks.png` … baseline vs skip-gap トラック（実験1）
- `viz_signal.py`/`fig4_signal.png` … 局在信号=GR揺らぎのギャップ内崩落（実験2）
- `run_ablation.py`/`ablation773.csv`/`.log` … フル773 pooled アブレーション（実験3）
- `viz_ablation.py`/`fig5_ablation.png` … thin-tail分布 + a4f989c2救済機序
