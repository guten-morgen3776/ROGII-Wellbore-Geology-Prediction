# HANDOFF — GSN Direct Path Synthesis

日期：2026-08-02  
状态：实验完成，已保存 canonical Geo5 OOF；尚未实现最终 test 推理提交。

## 1. 目标

从 GSN direct 路径出发，直接生成一条更好的 hidden path，不再依赖候选池 selector，也不使用 teacher 或 candidate target loss。

## 2. 严格评估口径

- 协议：canonical Geo5 + future-only hidden segment + private-safe observable features。
- canonical frame：`/root/rogii/OOF/sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet`
- 行数：3,783,989。
- 井数：773。
- fold：`/root/rogii/OOF/geo_kmeans_5fold.csv`
- GSN baseline：`/root/rogii/OOF/OOF_exp265/gsn_d.npy`
- GSN baseline CV：`8.012345`。

canonical 的 path arms 来自可在推理阶段构造的 full249 物理/统计路径特征，主要包括 `pf_ancc_d`、`beam_mean_d`、`cal_proj_d`、`noc_proj_d`。没有读取隐藏 target 或候选 target loss。

## 3. 实验 A：井级连续系数修正

脚本：

`/root/rogii/cv/gsn_direct_continuous_correction_geo5_20260802.py`

对每口井的 `target - GSN` residual 拟合固定基函数：

```text
1, q, q * (1 - q)
```

其中 `q` 是 hidden 段归一化位置。然后用井级 observable features 预测 level、slope、curvature 系数。

结果：

| 方案 | RMSE |
|---|---:|
| GSN baseline | 8.012345 |
| Ridge level | 8.160459 |
| Ridge level+slope | 8.251904 |
| Ridge level+slope+curvature | **7.906292** |
| LightGBM level | 8.110195 |
| LightGBM level+slope | 8.341901 |
| LightGBM level+slope+curvature | 8.212523 |

结论：有弱信号，但井级系数预测能力不足。三个系数的严格 OOF 相关大约为 `0.17 / 0.29 / 0.27`，继续堆同类井级统计特征不应作为主线。

资产目录：

`/root/rogii/OOF/gsn_direct_continuous_correction_geo5_20260802/`

## 4. 实验 B：直接连续路径合成

脚本：

`/root/rogii/cv/gsn_direct_path_synthesis_geo5_20260802.py`

将每一行的 GSN 与其它可观测路径臂作为连续回归基函数，用 fold-honest Ridge 直接预测 target。没有候选排序，所有 hidden row 直接获得输出。

最佳 `relative_core` 的设计为：

```text
X = [
    GSN,
    pf_ancc_d    - GSN,
    beam_mean_d  - GSN,
    cal_proj_d   - GSN,
    noc_proj_d   - GSN,
]
```

形式上是对 GSN 与四个相对 path correction 做全局连续线性合成，Ridge 参数为 `alpha=100`，每个 held fold 单独训练。

### 结果

| 方案 | RMSE | 相对 GSN |
|---|---:|---:|
| GSN baseline | 8.012345 | 0 |
| `relative_core` | **7.364981** | -0.647364 |
| `fixed_core` | 7.364993 | -0.647352 |
| `relative_core_q` | 7.383586 | -0.628759 |
| `fixed_all` | 7.399642 | -0.612702 |
| `relative_all_q` | 7.428776 | -0.583569 |

`relative_core` 五折结果：

```text
fold 0: 8.098794
fold 1: 6.381444
fold 2: 6.029439
fold 3: 8.828640
fold 4: 7.093641
```

与 GSN residual 的相关性为 `0.911340`。这说明它不是简单复制 GSN，四个物理路径臂提供了有用的正交修正信号。

### 为什么不保留更复杂版本

- 加 `q`、`q*(1-q)` 深度交互后升到 `7.383586`，说明当前全局固定合成比位置变化权重更稳。
- 加入 `beam_med_d`、`ext_200`、`ext_50`、`sc_ens_d` 后升到 `7.399642`，这些额外臂在当前合成中增加了冗余/噪声。
- 因此当前主资产只保留 `relative_core`，不要继续无目的扩充 path arms。

## 5. 当前最佳资产

- 最佳 OOF：`/root/rogii/OOF/gsn_direct_path_synthesis_geo5_20260802/best_oof.npy`
- 同一结果：`/root/rogii/OOF/gsn_direct_path_synthesis_geo5_20260802/relative_core_oof.npy`
- 实验总结：`/root/rogii/OOF/gsn_direct_path_synthesis_geo5_20260802/SUMMARY.json`
- 指标明细：`/root/rogii/OOF/gsn_direct_path_synthesis_geo5_20260802/metrics.csv`
- 单臂指标：`/root/rogii/OOF/gsn_direct_path_synthesis_geo5_20260802/individual_metrics.csv`
- fold 模型：`/root/rogii/OOF/gsn_direct_path_synthesis_geo5_20260802/models/relative_core_fold{0..4}.joblib`
- 井级连续修正资产：`/root/rogii/OOF/gsn_direct_continuous_correction_geo5_20260802/`

OOF 数组审计：

- shape：`(3783989,)`
- dtype：`float32`
- 全部 finite：通过。

## 6. 与当前 selector 的关系

现有 GSN `self_relative` selector CV 为 `7.798810`。独立 OOF 网格检查显示 direct `relative_core` 与该 selector 融合在约 `70% direct + 30% selector` 时可到约 `7.273`，但这不是纯 direct path 结果，也不是本实验的主资产。后续若采用，必须单独记录为 direct+selector blend，不能把 `7.273` 标记为 direct CV。

## 7. 下一步

1. 实现 `relative_core` 的最终 test 推理：在 test 中复现四个 path arms，加载五个 fold 模型并明确采用 fold-average 还是其它固定聚合方式。
2. 对 test path arms 做字段、行顺序、hidden mask、finite 和 last-known anchor 审计。
3. 重点分析 fold 0 与 fold 3 的弱表现，尝试可观测 reliability gate 或轻量连续 shrinkage；不能回到候选 target 排序。
4. 若需要冲击更低 CV，优先寻找与 `pf_ancc_d / beam_mean_d / cal_proj_d / noc_proj_d` 机制不同的新 path arm，而不是继续增加它们的深度交互。

## 8. 复现命令

```bash
python /root/rogii/cv/gsn_direct_continuous_correction_geo5_20260802.py
python /root/rogii/cv/gsn_direct_path_synthesis_geo5_20260802.py
```

两个脚本均已通过 `py_compile`；本轮没有留下正在运行的实验进程。

## 9. 后续实验：family-level direct synthesis

脚本：

`/root/rogii/cv/gsn_direct_family_synthesis_geo5_20260802.py`

已确认每个 fold 的 `path_drift.npy` 正好对应 `rows.parquet` 行数乘 90，且 `record_start/record_len` 可以安全切出每条候选路径。使用全部 90 条候选，不读取 `target_rmse`，按 family 计算均值和离散度。

family 包括：`anchor`、`formation_contact`、`level_grid`、`piecewise_u`、`prefix_u_rate`、`selfgr`。

结果：

| 方案 | RMSE |
|---|---:|
| `family_all` | 7.796136 |
| `family_structural` | 7.816593 |
| `family_all_disp` | 7.830264 |
| `family_structural_disp` | 7.870703 |
| `family_structural_plus_core` | **7.294873** |

最佳设计把 `anchor/piecewise_u/prefix_u_rate/selfgr` family mean 与原四个物理臂 `pf_ancc_d/beam_mean_d/cal_proj_d/noc_proj_d` 一起做连续 Ridge 合成。family 单独合成效果有限，但与物理臂互补，较 `relative_core=7.364981` 再下降 `0.070108`。

资产：

`/root/rogii/OOF/gsn_direct_family_synthesis_geo5_20260802/`

重点文件：`family_mean.npy`、`family_std.npy`、`family_structural_plus_core_oof.npy`、`best_oof.npy`、`SUMMARY.json`、`metrics.csv`。

## 10. 后续实验：observable reliability gate

脚本：

`/root/rogii/cv/gsn_direct_family_reliability_gate_geo5_20260802.py`

目标是学习：

```text
prediction = GSN + alpha(well) * (family_direct - GSN)
```

每口井的 `alpha_star` 只在外层训练折中作为监督标签，验证折不参与 gate 训练。特征只使用 direct/base/path family 的 observable disagreement、dispersion、prefix context 和路径稳定性。

结果：

| 方案 | RMSE |
|---|---:|
| family direct | 7.294873 |
| global scalar gate | 7.342965 |
| Ridge gate alpha=10 | 7.210129 |
| Ridge gate alpha=30 | 7.208227 |
| Ridge gate alpha=100 | 7.206125 |
| Ridge gate alpha=300 | **7.203891** |

这证明提升不是简单的全局缩放。井级 reliability gate 进一步降低 `0.090983`，预测的 alpha 中位数约 `0.7206`，P10/P90 约为 `0.3491/1.1026`。

资产：

`/root/rogii/OOF/gsn_direct_family_reliability_gate_geo5_20260802/`

重点文件：`ridge_gate_a300_oof.npy`、`ridge_gate_a300_alpha_oof.npy`、`best_oof.npy`、`SUMMARY.json`、`metrics.csv`。

## 11. 后续实验：adaptive arm 与 boundary taper

### Adaptive arm

脚本：

`/root/rogii/cv/gsn_direct_adaptive_arm_synthesis_geo5_20260802.py`

测试让 8 个 family/core correction 的权重随 observable context 变化。最佳结果为 `7.539904`，比 `family_structural_plus_core=7.294873` 变差 `0.245030`。

结论：当前 773 口井不足以支持每条臂的 context interaction。该方向淘汰，不应继续增加交互维度。

### Boundary taper

脚本：

`/root/rogii/cv/gsn_direct_boundary_taper_geo5_20260802.py`

在 GSN 与 gate direct 的位移之间施加：

```text
h(md_since) = 1 - exp(-md_since / tau)
prediction = GSN + h(md_since) * (gated_direct - GSN)
```

每个 held fold 只用训练行选择 `tau`。最佳为：

| 方案 | RMSE |
|---|---:|
| gate Ridge alpha=300 | 7.203891 |
| gate + linear taper | 7.203231 |
| gate + exponential taper | **7.203141** |

额外收益只有 `0.000750`，因此 taper 可以作为当前最佳部署版本，但不是主要提升来源。

最佳资产：

`/root/rogii/OOF/gsn_direct_boundary_taper_geo5_20260802/best_oof.npy`

## 12. 当前结论与部署优先级

当前纯 direct 体系最佳 canonical OOF：**7.203141**。

推荐部署顺序：

1. family structural + original core continuous synthesis。
2. outer-fold honest Ridge reliability gate，alpha=300。
3. gate 后使用 exponential boundary taper；如果最终 test 推理中希望最少参数，也可以退回不 taper 的 gate 版本，CV 差异仅 `0.000750`。

当前尚未完成最终 test 推理。需要在 test 上复现：

- 90 candidate path 的 family mean/std；
- `family_structural_plus_core` 的五个 fold model 输入；
- gate 的 125 个井级 observable feature；
- 五个 fold 的 gate model 与 tau 聚合策略；
- hidden 起点、ID 顺序和 finite 审计。

不要把 adaptive arm 结果纳入最终资产，也不要把 selector blend 的分数写成 pure direct CV。
