## 简介

我是把 每口井的typewell–horizontal 原始数据 采样对齐成 `(T×H)` 多通道图(hotmap),然后用unet 提取特征，预测(TxH) tvt sdf + path segmentation。

## 数据

特征图在垂直方向根据ps的tvt作为中心来对齐，水平方向以24为采样步，最终图片尺寸为272x520

        #垂直井
        T_SIZE = 272 # Typewell image size(不需要采样,只统一了尺度)
        T_H = 128  # Typewell history image size
        T_F = T_SIZE - T_H   # Typewell future image size
        #水平井
        H_SIZE_ORIGINAL = 12480  #采样前
        H_SIZE_ORI_H = 2240   #需要留的历史长度
        H_SIZE_ORI_F = H_SIZE_ORIGINAL - H_SIZE_ORI_H   #需要留的未来长度
        H_S =24   # Horizontal sample step size
        H_SIZE = H_SIZE_ORIGINAL // H_S  # Horizontal image size(采样后)
        H_H = H_SIZE_ORI_H // H_S    # Horizontal history image size
        H_F = H_SIZE - H_H        # Horizontal future image size

### 特征通道

Typewell

*   `t_gr`（主匹配信号）

Horizontal

*   `h_gr`（仿射校准 GR，通过历史段fit仿射变换 gr\_obs与gr\_simulate）
*   PS-relative 几何：`dz, dx, dy, dmd`（相对ps的特征，比单纯的dz,dx,dy效果更好）
*   井斜/方位：`sin/cos_dip`, `sin/cos_dir` （重要特征，消融测试大概cv 12->10）

Derived 2D

*   `gr_diff = t_gr − h_gr`(主力特征，太多假瘠)
*   Learned correlation gr`(T,H)`（prebin GR → descriptor → cosine），idea来自于gr*diff在同一列会有多个与gt同样的值，此输入用于补充grdiff的这个问题,编码了局部gr correlation*
*   History TVT （无用，会让model在history段过拟合，走捷径）



    HORIZONTAL_FEATURES = [
        # ── ch0 GR：_h_gr_calib（仿射校准）────────────
        ("gr",          _h_gr_calib),
        # ── 轨迹：_h_*_ps（相对 PS）| _h_*_grad（旧版 gradient）────
        ("dz",          _h_dz_ps),
        ("dx",          _h_dx_ps),
        ("dy",          _h_dy_ps),
        # ── 井斜 / 方位切向（sin/cos，沿 MD 求导；取消注释即可消融对比）────────
        ("sin_dip",     _h_sin_dip),
        ("cos_dip",     _h_cos_dip),
        ("sin_dir",     _h_sin_dir),
        ("cos_dir",     _h_cos_dir),
        ("dmd",         _h_dmd_ps),       # 或 _h_dmd_grad
    ]
    TYPEWELL_FEATURES = [
        ("gr",        _tw_gr),
    ]

### 标签

*   `sdf = clip((h_tvt − t_tvt) / scale)`
*   `matched_idx`：列向最近 TVT 匹配(暂时无用)
*   `label`：GT 路径 anti-aliased line（seg）
    ```python
            label = np.zeros((T, H), dtype=np.float32)
            for i in range(H - 1):
                if matched_mask[i] == 0 or matched_mask[i + 1] == 0:
                    continue
                cv2.line(label, (i, matched[i]), (i + 1, matched[i + 1]), 1.0, self.config.SEG_LINE_THICKNESS, cv2.LINE_AA)
    ```

### CV split

根据每口井的x,y用kmean聚类，然后StratifiedGroupKFold，lb上表现比random k-fold表现更好。

## 数据增强（有效）

### Table of tricks

| Augmentation  | When  | What                                     | Why              |
| :------------ | :---- | :--------------------------------------- | :--------------- |
| PFE           | train | 伪 PS ∈ history（TVT/MD 约束）                | 加长有效 future、多样锚点 |
| H-flip        | train | 整条 H 轴翻转（含 mask/label）                   | 打破左右偏置           |
| Savgol window | train | `H_GR_FILTER` 随机窗                        | GR 平滑尺度鲁棒        |
| Bin offset    | train | 随机 in-bin 采样                             | 对抗固定相位           |
| **GRNoise**   | train | `sim(A)+noise(C)`，future-only；×`N_SYNTH` | 噪声形态迁移           |

*   PFE就是把ps点往history段随机移动(提升很大)，我也测试了往future随机移动(无用)



*   Bin offset是每口井每次调用都随机生成一个offset∈\[1,24]，然后根据这个offset以24采样步去采样



*   Savgol window就是对h\_gr做随机窗口滤波

上面的方法我没有详细记录cv，最终cv到了10.2878

*   GRNoise增强是主力，每口井都可以根据gt *tvt从twell线性插值得到gr\_sim(gt gr),如果你跟gr\_obs对比，会发现噪声并不是随机的，而且噪声也特别大，我尝试了ddpm来合成噪声 gr\_noise = gr\_obs - gr\_sim，以失败告终。本方法用最朴素的方法，也就是每口train 井 合成 n\_synth个，其他的feature都一样，只改变h\_gr,此时的h\_gr = h\_gr\_sim + h\_gr\_noise(其他随机train井)，作为一个新的数据加入训练。*

上面的方法最终用了N*SYNTH=4，cv从*10.28降低到8.0(其中也有其他各种小优化，但是基本上主力都是gr noise贡献)

## Model

### &#x20;Learned GR Correlation

*   动机：单点 GR 多解；局部波形更有辨识力
*   `GRDescriptorEncoder`：1D dilated CNN
*   T / H 独立权重（TVT vs MD 尺度不同）
*   H：分箱前高分辨率 GR → encode → 按 `H_S`/offset/mean/flip 与 dataset 一致地 pool
*   输出：cosine similarity `(B,T,H)` → 拼进 backbone 输入
*   cv能降低0.2-0.3

### &#x20;Backbone & head

*   `UNetResNet` + `ASPP`
*   Head：2 通道 → SDF（clamp）+ Seg logits
*   Dropout2d 位置（ASPP / decoder / deep encoder / head）

### &#x20;Losses

*   SDF：masked MSE + L1，零带指数加权；`FUTURE_ONLY`
*   Seg：BCE（pos\_weight）+ Focal Tversky（α/β/γ）
*   `loss = λ_sdf · sdf + SEG_LOSS_WEIGHT · seg`
*   目前优化方向，之前α=0.5,β=0.5,r=1，也就是普通的dice loss，我测试了a=0.1,β=0.9,部分fold能降低0.5的ft，目前在优化这里。

### &#x20;Decoding

*   Argmin：`t*(h) = argmin_t |sdf|` (目前表现更佳）
*   Viterbi：`cost = |sdf| − SEG_VITERBI_WEIGHT · seg_prob` + transition

### &#x20;Inference

*   Val/test：真 PS、mean binning、无 train-only 增强
*   线上scoring时间2分钟结束

##
