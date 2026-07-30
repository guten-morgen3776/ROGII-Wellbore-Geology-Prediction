# exp273 — 公開 NB(LB 6.49)の #3「GR尤度 ×1.3」と #2「大域 TVT bias」を GPU PF で 773 井 honest CV 測定

## 施策(ユーザ依頼)

[exp272](../exp272/README.md) で公開 6.49 の #1(PF seed-branch 二峰ヘッジ)を測り、**本物・頑健だが 773 CV −0.03 頭打ち**と判明。
「他のノブで効果がデカそうなのは?」の問いに対し、6.49 を作った残りノブのうち **honest で効きそうな本命 2 つ**を、
exp272 と同じ GPU PF ハーネスで測る(ユーザ指示「exp273 も exp272 と同じく Kaggle 上で回す設計で」)。

- **#3 `lik_pf` の GR 尤度スケール `gs` ×1.3** ← ★本命。**PF 自体の品質変更**(スカラー出力 shift でない)。
  公開 NB(top)は `gs *= 1.3`(GR を信じすぎない=尤度を柔らかく=粒子重みが平坦化=運動 prior を信頼)。
  裏付け: [[exp098-hgb-motion-pf-gr-hurts-good-prior]]「良 prior 下で GR は害」/ GR 非一意性([[exp090-gr-spectrum-is-scale-free-redbnoise]] 赤雑音・[[exp122-dgr-step-valley-non-unique]] 谷非一意)。
- **#2 大域 TVT bias β**: 予測全体を一様 β だけずらす。固定 52 井 public では最大レバー([[exp236-public-lb-is-predictable-fixed-52-wells]])だが
  honest では過学習の筆頭。dual-track NB は β=−0.50、top NB は撤去。**撤去が実利か過学習かを 773 で即断**。

## 設計(exp272 と同型・自己完結)

| ファイル | 役割 |
|---|---|
| `pf_gpu_engine273.py` | exp272 エンジンの **verbatim copy**(diff 0)。`gs` はエンジンがネイティブに使うので**改変不要**。`with_branch` は #1 積み上げ用に流用 |
| `build_cv_nb.py` | Kaggle ノート生成器(exp272 と同型) |
| `exp273_gpu_pf_gs_beta_cv.ipynb` | ★CV 計測ノート(提出しない) |

### 計測の仕組み
- **#3(gs)**: エンジンを 1 回だけ build(kernel compile)し、`GS_MULTS` を掃引。各 mult で `preps[w]["gs"] = base_gs[w]*mult` に
  上書きして `run_batched` を**再走**(gs は PF の GR 尤度幅なので post-hoc 不可 = 各点で再走が必須)。base/combined の pooled RMSE 曲線。
  `GS_MULTS=(0.70,0.85,1.00,1.15,1.30,1.50,2.00)` — 両方向に振って GR 信頼の最適点を見る。
- **#2(β)**: pooled MSE は β の二次式 `MSE(β)=MSE(0)+2βμ+β²` なので **解析的**。`β*=−μ`, `R(β*)=√(R²−μ²)`
  (μ=平均残差)。予測を保持せず**スカラー R,μ だけ**で最適化・parabola 描画。**各 gs で inline 算出**。
  → ★この解析式は brute force と **machine precision(8.88e-16)で一致**することをローカル検証済。
- **おまけ(#1+#3 積み上げ)**: 各 gs に exp272 確定の combined 最良 hedge(str1.0/cap5/mm.15/sep[4,40]/T5)を重ね、
  #1・#2・#3 を全部乗せた PF の到達点を見る。
- **健全性**: gs=1.0 の点が exp272 の base=10.7778 / comb=10.6276 を再現するはず(同一エンジン・同一 seed)= 交差検算。
  persistence=15.9099 の assert も持つ。

## 実行方法(Kaggle)

- **アタッチ**: コンペデータ `/kaggle/input/competitions/rogii-wellbore-geology-prediction` **のみ**。
- **Accelerator = GPU**。GPU PF を **gs 点数 × 2(base+comb)= 14 回**再走(kernel は 1 回 compile)。
- 出力(`/kaggle/working`): `exp273_gs_beta.csv` / `fig_exp273_gs_beta.png`。**提出ではなく CV 計測**。

## 判定軸

- **#3**: combined 最良 gs の RMSE が gs×1.0 に対し **有意に負**(< −0.03、#1 超え)なら「GR を緩めるのは honest 実レバー」
  = [[exp098]] の裏取り。曲線が gs 増で単調低下→頭打ちなら「GR はほぼ純害」、gs>1 に極小があるなら「GR 信頼の最適点」。
- **#2**: 各 gs の `β*` と bias 利得。**|β*| が小(≈0)なら dual の −0.50 は honest では過大**(top の撤去が実利側 or 中立)、
  `|β*|≈0.5` なら 773 でも大域 bias が効く実レバー。bias 利得が >0.01 かどうかで実レバー性を判定。
- **全部乗せ**: #1+#2+#3 の combined 到達点。ここが exp265 4arm への PF アーム差替候補の上限。

## 結果(Kaggle 実行後に記入)

> ⏳ 実行待ち。以下を埋める:
>
> | 項目 | 値 |
> |---|---|
> | gs×1.0 交差検算(base/comb) | ____ / ____(期待 10.7778 / 10.6276) |
> | #3 combined 最良 gs / RMSE / Δ | ____ / ____ / ____ |
> | 公開 gs×1.3 の combined RMSE | ____ |
> | #2 best-gs 上の β* / bias 利得 | ____ / ____ |
> | 全部乗せ(#1+#2+#3)combined | ____(Δ vs gs1.0 ____) |
> - 結論・採否: ____

## 注意
- PF standalone の CV。gs は momentum GPU PF の GR 尤度幅で、公開 NB の `lik_pf`(尤度 only PF)とは別 PF 変種だが、
  **「GR を緩める」仮説の momentum-PF 版**として妥当。効けば combined(配備 PF)に直接効く。
- 773 フル固定(部分集合は失敗テール取りこぼしで楽観化 [[feedback-subset-comparison-needs-independent-axis]])。
