# keep=60 ModelB-f 技术实验报告

**日期**：2026-07-18 ~ 2026-07-19  
**竞赛**：`rogii-wellbore-geology-prediction`  
**账号**：`yiyu0716`  
**默认解码超参**：`KEEP=60`（cluster selector 后 `vp_score` top-K；原线上硬编码为 24）  
**评估协议**：773 井 GroupKFold OOF；WARP/HMM 训练臂含 ensemble-replay，部分 CV 标记为 quarantined / 非严格 OOF  
**正式对照主线**：S00 / EXP2 = WARP35 + strict Scheme2 + ModelB-v2（keep24）→ local OOF **7.101739**，Public LB **6.461**

---

## 1. 摘要

本报告覆盖 keep=60 下 ModelB 家族 **f1 / f2 / f3** 的训练与门控矩阵（步骤 1–9），以及由此衍生的 Kaggle LB 提交。

| 模型 | 配方 | 直出 OOF | 来源 |
|------|------|--------:|------|
| **ModelB-f1** | full249 特征 + full249-anchor sg/member（无 warp sg） | **6.452** | 新训 |
| **ModelB-f2** | full249 + full249-anchor sg/member + **warp sg** + cross | **5.855** | 复用 keep60 ModelB-v2 |
| **ModelB-f3** | **exp249**-anchor sg/member + warp sg + cross | **5.676** | 复用 keep60 ModelB-v3 |

门控最优本地结果：

| 配置 | Gate | OOF |
|------|------|----:|
| full249_warp + f3 | PairGate | **6.408** |
| full249_warp + f2 | PairGate | **6.496** |
| full249_warp + f2 | Scheme2 | **7.083**（vs S00 −0.019） |

---

## 2. 背景与动机

### 2.1 线上解码中的 KEEP

在线路径（`sg_path_online_lib` / `member_path_online_lib`）在 cluster selector 打分后：

```text
vp_score = tab_score + 0.05 * member_score
keep = sort(vp_score).head(K)   # 历史硬编码 K=24
→ segmented posterior → ramped move
```

KEEP 控制进入分段后验的候选路径数量，影响 sg_prop / member 特征，进而影响 ModelB 训练与门控。

### 2.2 前置消融（中间过程）

在正式 f 矩阵之前，完成了若干 keep 相关探测：

| 实验 | 结论 |
|------|------|
| Diversity TOPK 20/30/60 | top-20 差；top-30 ≤ top-60 → **保留 TOPK=60** |
| Post-selector keep 24/42/60（sg_path CV） | keep=60 sg_prop RMSE **6.790** 最优 |
| keep=60 full249 sidecar + ModelB-v2 + Scheme2 | ModelB 直出 5.855；Scheme2 **7.083** |
| keep=60 Pair + ModelB-v2 | **6.496** |
| keep=60 Pair + ModelB-v3（P01 配方） | **6.408** |
| ModelB-v3 keep60 直出 LB | Public **7.632**（弱于门控线） |

硬编码 `.head(24)` 位置：

- `datasets_upload/rogii-online-common-memberpath-assets-v001/sg_path_online_lib.py`
- `.../member_path_online_lib.py`

实验中通过 monkeypatch 将 KEEP 改为 60，不改资产文件本体。

---

## 3. 符号与配方定义

### 3.1 Anchor 向量

| 名称 | 定义 |
|------|------|
| **full249** | public LGB 5-fold OOF drift |
| **full249_warp / WARP35** | `0.65 * full249 + 0.35 * WARP` |
| **exp249** | `0.60 * full249 + 0.20 * WARP + 0.20 * HMM-exp224` |

### 3.2 ModelB-f 特征配方（KEEP=60 sidecar）

| ID | base_source（sg/member） | warp sg | cross | 特征数 | 历史别名 |
|----|--------------------------|---------|-------|-------:|----------|
| f1 | full249 | ✗ | ✗ | **295** | `modelb_v1` |
| f2 | full249 | ✓ | ✓ | **329** | keep60 `modelb_v2_warpsg_rel` |
| f3 | exp249 | ✓ | ✓ | **329** | keep60 `modelb_v3_exp249_*` |

### 3.3 门控参数

**Loose PairGate**

```text
α=1.0, cap=±12, margin=0, gap=0, req_wins=1
score = 0.5 * traj_z + 1.0 * gr_z (+ support)
候选序：(anchor_slot, modelb_slot)  # 逻辑名仍用 full249 / modelb_v2
```

**Strict Scheme2**

```text
α=0.70, cap=±6, margin=0.75, gap=0.05, req_wins=1
候选序：(anchor, upf_level, sg_prop, upf_sg_modelb, modelb)
其中 anchor 槽位可注入 full249 / WARP35 / exp249
sg_prop 使用 keep60 重建的 sg_prop_oof
```

---

## 4. 中间过程：sidecar 与模型训练

### 4.1 keep=60 full249 sg + member

- 产物：`cv/artifacts/keep60_full_scheme2_20260718/full249_anchor_{sg,member}_path_features.parquet`
- 编排：`cv/keep60_full_scheme2_pipeline_20260718.py`
- 校验：`n_candidates_mean=60.00`；sg_prop RMSE **6.791**

### 4.2 keep=60 WARP-anchor sg

- 产物：`.../warp_anchor_sg_path_features.parquet`
- warp sg_prop RMSE **7.579**

### 4.3 keep=60 exp249-anchor sg + member（供 f3）

- 产物：`cv/artifacts/keep60_p01_modelb_v3_pairgate_20260719/exp249_anchor_sidecars/`
- 编排：`cv/keep60_p01_modelb_v3_pairgate_20260719.py` / `public_train19_exp249_modelb_v3.py`
- 锚点校验：`sg_base_d` / `memb_base_d` vs exp249 max_abs ≈ 0

### 4.4 步骤 1 — ModelB-f1

```text
训练脚本: public_train19_sgpath_member_warp_modelb_v2.py --profiles modelb_v1
sidecar:  keep60 full249 sg + member（warp sidecar 仅占位加载，不进特征）
lgb-jobs: 128
OOF:      6.452281  (295 features)
产物:     cv/artifacts/keep60_modelb_f_matrix_20260719/modelb_f1_full249_sgmember/
```

### 4.5 步骤 2 — ModelB-f2（复用）

```text
来源: keep60_full_scheme2_20260718/modelb_v2_keep60/.../modelb_v2_warpsg_rel
OOF:  5.854847  (329 features)
别名: modelb_f2_full249_warp → symlink
资产包: datasets_upload/rogii-modelb-f2-full249-warp-keep60-assets-v001
Kaggle: yiyu0716/rogii-modelb-f2-full249-warp-keep60-assets-v001
```

相对旧 keep24 ModelB-v2（OOF 6.415）直出改进约 **−0.56**。

### 4.6 步骤 3 — ModelB-f3（复用）

```text
来源: keep60_p01_modelb_v3_pairgate_20260719/run_*/modelb_v3_exp249_sgmember_warpsg_rel
OOF:  5.675662  (329 features, exp249 sidecar keep60)
别名: modelb_f3_exp249 → symlink
资产包: yiyu0716/rogii-modelb-v3-exp249-keep60-warpsg-assets-v001
本地别名目录: rogii-modelb-f3-exp249-keep60-warpsg-assets-v001
```

注意：训练 WARP 臂为 ensemble-replay，f3 CV 为 quarantined diagnostic。

---

## 5. 步骤 4–9：门控矩阵结果

编排脚本：`cv/keep60_modelb_f_matrix_20260719.py`  
总表：`cv/artifacts/keep60_modelb_f_matrix_20260719/STAGE_CV_TABLE.{md,csv}`

### 5.1 Direct baselines

| path | RMSE |
|------|-----:|
| full249 | 7.877 |
| full249_warp | 7.363 |
| exp249 | 7.238 |
| modelb_f1 | 6.452 |
| modelb_f2 | 5.855 |
| modelb_f3 | 5.676 |
| sg_prop_keep60 | 6.791 |

### 5.2 Gate CV 总表

| 步 | 配置 | PairGate | Scheme2 | Pair applied | Scheme2 applied |
|---:|------|--------:|--------:|-------------:|----------------:|
| 4 | full249 + f1 | **7.159** | **7.639** | 438 | 134 |
| 5 | full249 + f2 | **6.816** | **7.667** | 460 | 135 |
| 6 | full249 + f3 | **6.611** | **7.671** | 468 | 134 |
| 7 | full249_warp + f2 | **6.496** | **7.083** | 438 | 168 |
| 8 | full249_warp + f3 | **6.408** | **7.118** | 436 | 170 |
| 9 | exp249 + f3 | **6.507** | **7.100** | 388 | 110 |

### 5.3 关键选择（重点单元格）

| 单元格 | 选择分布（逻辑槽位名） |
|--------|------------------------|
| PAIR full249_warp+f2 | modelb 438 / anchor 335 |
| PAIR full249_warp+f3 | modelb 436 / anchor 337 |
| SCHEME2 full249_warp+f2 | anchor 605, sg 62, modelb 61, upf 24, upf_sg 21 |
| SCHEME2 full249_warp+f3 | anchor 603, modelb 68, sg 62, upf 23, upf_sg 17 |
| PAIR exp249+f3 | modelb 388 / anchor 385 |
| SCHEME2 exp249+f3 | anchor 663, modelb 40, sg 40, … |

### 5.4 解读

1. **直出**：f3 < f2 < f1，anchor 越强 + sidecar 越丰富，GBDT 越好。  
2. **PairGate**：在同 anchor 下随 f1→f3 单调变好；**最佳本地 Pair = full249_warp + f3（6.408）**。  
3. **Scheme2**：对 ModelB 直出增益很保守；raw full249 作锚时 Scheme2 全面恶化（~7.64–7.67）。  
4. **full249_warp + f2 Scheme2 = 7.083** 复现 keep60 EXP2，相对 S00（7.102）仅 −0.019。  
5. **exp249 作 Scheme2 锚**（7.100）略好于 WARP35+f3 Scheme2（7.118），但 Pair 仍不如 WARP35+f3。  
6. 历史经验：Pair 本地好看时 LB 风险仍高于 Scheme2（见 P01 keep24 LB 6.012 vs S00 6.461）。

---

## 6. Kaggle 部署与 LB 提交

### 6.1 已提交条目（截至文档打包时）

| ref | 描述 | 本地 CV | Public |
|-----|------|--------:|-------:|
| 54821842 | ModelB-v3/f3 **直出** keep60 | 5.676 | **7.632** |
| 54833215 | full249_warp + **f2 PairGate** keep60 | 6.496 | PENDING* |
| 54833216 | full249_warp + **f2 Scheme2** keep60 | 7.083 | PENDING* |
| 54833281 | full249_warp + **f3 PairGate** keep60 | 6.408 | PENDING* |

\*打包时仍为 PENDING；请以 Kaggle submissions 页为准。

对照历史：

| 提交 | Public |
|------|-------:|
| S00 Scheme2 WARP35+v2 keep24 | **6.461** |
| P01 Pair WARP35+v3 keep24 | **6.012** |
| Pair WARP35+v2 keep24 | 6.535 |

### 6.2 部署 Kernel

| Kernel slug | 内容 |
|-------------|------|
| `yiyu0716/rogii-modelb-v3-direct-keep60-v001` | f3 直出，KEEP=60，无 gate |
| `yiyu0716/rogii-modelb-f2-pairgate-warp35-keep60-v001` | WARP35 + f2 Pair |
| `yiyu0716/rogii-exp2-scheme2-warp35-modelb-f2-keep60-v001` | WARP35 + f2 Scheme2 |
| `yiyu0716/rogii-modelb-f3-pairgate-warp35-keep60-v001` | WARP35 + f3 Pair |

在线共性：

1. monkeypatch `KEEP=60`（`patch_keep`）  
2. 重建对应 anchor 的 sg/member（及 warp sg）  
3. 五折 LGB 均值 →（可选）Pair/Scheme2  
4. `tvt = last_tvt + drift`；private-safe（无隐藏目标）

---

## 7. 代码与产物索引

### 7.1 编排 / 训练

| 文件 | 作用 |
|------|------|
| `cv/keep60_modelb_f_matrix_20260719.py` | f1 训练 + f2/f3 别名 + 步骤 4–9 门控矩阵 |
| `cv/keep60_full_scheme2_pipeline_20260718.py` | keep60 full249/warp sidecar + f2 训练 + EXP2 Scheme2 |
| `cv/keep60_p01_modelb_v3_pairgate_20260719.py` | keep60 exp249 sidecar + f3 训练 + P01 Pair |
| `cv/public_train19_sgpath_member_warp_modelb_v2.py` | f1/f2 训练入口（profiles: modelb_v1 / warpsg_rel） |
| `cv/public_train19_exp249_modelb_v3.py` | f3 训练入口 |
| `cv/scheme2_candidate_pool_experiments_20260716.py` | Scheme2 / Pair 核心 |
| `cv/warp35_anchor_modelb_experiments_20260717.py` | `run_one` / LOOSE_PAIR |

### 7.2 主要 Artifacts

```text
cv/artifacts/keep60_full_scheme2_20260718/          # sidecars + f2 + EXP1/EXP2
cv/artifacts/keep60_p01_modelb_v3_pairgate_20260719/ # f3 + P01 Pair
cv/artifacts/keep60_modelb_f_matrix_20260719/        # f 矩阵总表与 12 个 gate 单元格
```

### 7.3 本包装内容

```text
documentation_package_20260719_keep60_modelb_f/
  TECH_REPORT_KEEP60_MODELB_F.md          # 本文档
  artifacts/                              # CV 表、gate summary、aliases
  handoffs/                               # 过程 HANDOFF
  code/cv/                                # 编排与依赖脚本
  code/kernels/                           # 已提交的 keep60 kernels
  assets_meta/                            # 模型资产 manifest（不含大模型权重）
  MANIFEST.txt
```

大模型 fold 权重（数十 MB）未打入文档包；完整路径见 `ASSET_ALIASES.json` 与 `datasets_upload/`。

---

## 8. 复现命令（摘要）

```bash
# 全矩阵（有资产则跳过重训）
/root/rogii/.venv_gbdt/bin/python -u cv/keep60_modelb_f_matrix_20260719.py --n-jobs 128

# 仅门控
... --gates-only

# 结果
cat cv/artifacts/keep60_modelb_f_matrix_20260719/STAGE_CV_TABLE.md
```

硬件约定：最高可用 **128 / 132** cores。

---

## 9. 决策板（截至 2026-07-19）

```text
正式主线对照：S00 Scheme2 LB 6.461 / local 7.102

keep60 本地：
  f3 direct 5.676 | f2 direct 5.855 | f1 direct 6.452
  best Pair:  WARP35 + f3 = 6.408
  best Scheme2 among matrix: WARP35 + f2 = 7.083 (−0.019 vs S00)
  exp249 + f3 Scheme2 = 7.100（接近）

LB（已出分）：
  f3 direct keep60 → 7.632（直出门控外，明显差）
  f2/f3 Pair & f2 Scheme2 keep60 → 提交时 PENDING

风险：
  Pair 本地优于 Scheme2 时，历史上可能 LB 波动更大
  f3 训练 WARP 臂非严格 OOF → quarantined
```

---

## 10. 附录：步骤对照清单

| # | 用户需求 | 实现状态 | 关键 CV |
|---|----------|----------|---------|
| 1 | full249 → ModelB-f1 keep60 | ✅ 新训 | direct **6.452** |
| 2 | full249+warp → ModelB-f2 keep60 | ✅ 复用 | direct **5.855** |
| 3 | exp249 → ModelB-f3 keep60 | ✅ 复用 | direct **5.676** |
| 4 | full249 + f1 Scheme2 & Pair | ✅ | Pair 7.159 / Scheme2 7.639 |
| 5 | full249 + f2 Scheme2 & Pair | ✅ | Pair 6.816 / Scheme2 7.667 |
| 6 | full249 + f3 Scheme2 & Pair | ✅ | Pair 6.611 / Scheme2 7.671 |
| 7 | full249_warp + f2 Scheme2 & Pair | ✅ + LB 提交 | Pair 6.496 / Scheme2 7.083 |
| 8 | full249_warp + f3 Scheme2 & Pair | ✅ Pair 已 LB；Scheme2 仅本地 | Pair 6.408 / Scheme2 7.118 |
| 9 | exp249 + f3 Scheme2 & Pair | ✅ 本地 | Pair 6.507 / Scheme2 7.100 |

---

*文档生成：2026-07-19 · 工作区 `/root/rogii`*
