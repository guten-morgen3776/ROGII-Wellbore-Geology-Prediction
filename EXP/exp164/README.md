# exp164 — selector の根拠特徴 z_span / n_eval はどれだけ信用に値するか

## 動機(ユーザ)
selector-PF の scale/blend 重みは([exp163](../exp163/README.md)で判明した通り)**評価ゾーンの
2幾何特徴だけ**で決まる:
- `n_eval` = 評価ゾーン長(行数, 1ft/行) … 閾値 4840
- `z_span` = 評価ゾーンの `max(Z)−min(Z)`(縦振れ) … 閾値 136.73 / 185.51

この2特徴が **(a) 井別 PF 難易度/発散の予測** と **(b) 井別オラクル最良処置(scale/hold/beam)の予測** に
**どれだけ信用できるか**を定量検証する。さらに他 EXP で出た **他の井別指標**(seed_std, lik分散,
confidence C, ESS, likpf, knerr, PS距離, dip, gs 等)と **同一773井・同一ハーネスで head-to-head 比較**する。

## 鉄則(CLAUDE.md)
- 全 773 honest CV。集計健全性 persistence pooled=15.9099。
- 重テール: pooled は worst-5% 支配 → 難易度 target は per-well RMSE/log-SSE と発散flagの両方で見る。
- **特徴は全て leak-free**(z_span/n_eval は test で既知の Z・行数から算出、他特徴も既知ゾーン/型井/PF出力のみ。
  eval 真 TVT は scoring とオラクル算出だけに使用)。

## 設計
1. `build_table.py` … PF(exp160 高速版 spread3, 128seed)を1回/井で走らせ per-seed 予測+lik を取得。そこから:
   - **候補特徴(leak-free)**: z_span, n_eval, ps_md_span, seed_std_mean/max, lik_std/range, lik_ess, lik_top,
     mean_loglik_per_step(GR適合度), pred_drift(|PF−persistence|), gs, ir_abs(dip), z_total_var。
   - **処置グリッド SSE**: scale{3,5,8,12} × hold{0,.05,.15,.2} × beam{0,.2} = 32処置 + persistence。
   - per-well 表(`table.npz`/`table.csv`)。
2. `analyze_table.py` … 
   - (A) 各特徴の **難易度予測力**: corr(feature, log per-well SSE) と **発散AUC**(RMSE>20)。z_span/n_eval の順位。
   - (B) **オラクル頭打ち**: best-single-global処置 vs selector(z_span/n_eval routing) vs oracle-per-well。
     z_span/n_eval routing がオラクル余地をどれだけ回収しているか。
   - (C) 他特徴で routing したらオラクルにより近づくか(leak-free 注意、descriptive)。
   - 図 → `fig_predictive.png` / `fig_oracle_headroom.png`。
3. 他 EXP 指標の **報告値カタログ**(別 workflow): 各 exp が自指標で報告した AUC/R²/corr・leak-free 性・転移可否。

## 結果（全773 honest CV, persist=15.9099✓, scale8_global=10.847）

### (A) 特徴の予測力（[fig_predictive.png](fig_predictive.png)）
14特徴を「log per-well MSE との spearman」「発散(RMSE>20, 47井)分離AUC」「オラクル処置の予測AUC」で比較。
**z_span/n_eval は最下位群**：

| feature | sp(logMSE) | AUC発散 | AUC.hold | AUC.scl≥8 | AUC.beam |
|---|---|---|---|---|---|
| seed_std_mean | **0.488** | **0.763** | 0.538 | 0.611 | 0.589 |
| seed_std_max | 0.465 | 0.738 | 0.538 | 0.580 | 0.580 |
| lik_top | 0.302 | 0.733 | 0.531 | **0.635** | 0.534 |
| lik_ess | −0.305 | 0.716 | 0.516 | 0.629 | 0.537 |
| lik_std / lik_range | 0.24/0.23 | 0.696 | ~0.50 | 0.62 | ~0.52 |
| mean_loglik_step | −0.064 | 0.687 | 0.502 | 0.636 | 0.504 |
| **z_span** | **0.160** | **0.508(≈乱数)** | 0.519 | 0.506 | 0.525 |
| pred_drift | 0.118 | 0.596 | ... | ... | ... |
| **n_eval / ps_md_span** | **0.082** | **0.521(≈乱数)** | 0.515 | 0.503 | 0.504 |
| gs | 0.021 | 0.531 | 0.508 | 0.612 | 0.543 |

- **z_span 発散AUC=0.508, n_eval=0.521 = ほぼ乱数**。難易度 spearman も 0.16/0.08 と弱い。
- **seed不一致系(seed_std/lik)が圧勝**(発散AUC 0.70–0.76)。カタログ(exp125 disagree 0.69 / C 0.75)を同一773で再現。
- **z_span/n_eval は「自分が決める処置」すら予測しない**: AUC.hold/scl≥8/beam すべて 0.50–0.53(乱数)。
  オラクル処置の予測でも seed系(scl≥8 で 0.61–0.64)に負ける。

### (B) オラクル頭打ち（[fig_oracle_headroom.png](fig_oracle_headroom.png)）
| | pooled |
|---|---|
| persistence | 15.910 |
| scale8_global (素PF) | 10.847 |
| **best_single_global** (scale5+hold0.2 を全井) | **10.402** |
| selector (z_span/n_eval routing) | 10.288 |
| oracle_per_well | 9.111 |

- **selector が best_single_global を上回るのは僅か 0.114ft**。routing余地(best_single→oracle)=1.29ft のうち
  **selector が回収するのは 8.8% だけ**。
- ★**selector の素PF比 0.56ft 利得のうち ~80%(0.445)は「良い global 処置(hold)を全井に適用」で説明でき、
  z_span/n_eval routing の正味寄与は ~0.11ft(8.8%)に過ぎない**。

### (C) leak-free CV router（5-fold, argmin 予測 rel-MSE）
| router 特徴集合 | pooled |
|---|---|
| **zspan_neval** | **10.481**(best_single 10.402 より悪い!) |
| confidence (seed_std/lik) | **10.273**(最良・selector も僅かに上回る) |
| geom+gs | 10.526 |
| all | 10.318 |
| (参考) selector hardcoded | 10.288 / best_single 10.402 / oracle 9.111 |

- **z_span/n_eval で学習した router は best_single_global より悪い** = この2特徴には**学習可能な routing 信号がほぼ無い**
  (学習すると過適合して、routing しない方がマシ)。
- **confidence(seed不一致)router だけが best_single と hardcoded selector を上回る**(10.273)が、その差は ~0.015–0.13ft。
  最良 leak-free router でもオラクル余地の **~10% しか回収できない**(per-well 難易度は leak-free では大半 irreducible、
  カタログ OOS R²~0.16 と整合)。

## 結論

**z_span / n_eval は selector の routing 根拠として「信用に値しない」。**

1. **予測力が乱数同然**: 発散AUC z_span 0.508 / n_eval 0.521、自分が割り当てる処置(hold/scale/beam)の予測AUCも
   0.50–0.53。難易度 spearman も最下位群(0.16/0.08)。
2. **selector が効く理由は z_span/n_eval routing でなく「良い global 処置(persistence hold)を全井に適用」**(利得の~80%)。
   z_span/n_eval による per-well 振り分けの正味寄与は ~0.11ft(オラクル余地の 8.8%)。[[exp163]] で routing 16% と
   出たのと整合し、さらにその routing が**実質ランダム**であることを直接実証。
3. **より良い leak-free 信号が実在**: seed不一致系(seed_std_mean 発散AUC 0.763, lik_ess/lik_top 0.71–0.73)が
   z_span/n_eval を圧倒(exp125 の C/disagree を同一773で裏取り)。confidence router(10.273)は hardcoded selector を
   僅かに上回る。
4. **ただし routing 自体の天井が低い**: 最良 router でもオラクル余地の ~10% 止まり(難易度は leak-free 大半 irreducible)。
   かつ「難易度信号で gate/route」は歴史的に thin-tail 非転移(exp105 全gate OOS悪化 / exp024 / exp132/133, selector
   自身 LB−CV −1.59)。→ **z_span/n_eval を seed不一致系に差し替えても honest 利得 ~0.015ft で、LB 転移は望み薄**。

**実務的含意**: selector の routing は飾りに近く、本体価値は「persistence hold を効かせる」こと([[exp163]] hold 57%)。
routing を真面目に良くしたいなら z_span/n_eval でなく **seed不一致(seed_std/lik_ess)** を使うべきだが、得られる量は微小。
PF系のレバーは依然 routing でなく [[exp159]] robust kernel / [[exp143]] likpf 直交特徴の側。

## 他EXP指標との比較（カタログ, workflow 4並列で裏取り）
leak-free 井別指標の予測力序列(報告値): **C=P_hit3−P_big10 (AUC0.75) ≈ max_absdrift_pred (OOS ΔR²0.178, 壊滅AUC0.75)
> seed不一致 disagree/seed_std (AUC0.69–0.76) > eucl=PS距離 (点単位 spearman0.33) > likpf (corr0.748, level軸)
≫ z_span/n_eval (発散AUC~0.5) > knerr(ΔR²0.05) > ESS(0.50)/bimodality(−0.07)/frac_extrap(−0.0005)=無価値**。
真に強い予測子(mean_abs_diperr ρ0.67 / frac_seed_div ρ0.64 / gr_match ρ0.24)は全てオラクル(真TVT使用)で test 不可。
**全カタログ共通の教訓**: leak-free per-well 難易度予測は OOS R²~0.16(オラクル0.43)が天井、gate/route 化は thin-tail 非転移。

## ファイル
- `build_table.py` … per-well 特徴+処置グリッド(32)SSE 構築(PF=exp163高速版 spread3 128seed)
- `analyze_table.py` … 予測力ランキング / オラクル頭打ち / CV router → `fig_predictive.png` / `fig_oracle_headroom.png`
- `table.npz` / `analyze_summary.json` … 結果
