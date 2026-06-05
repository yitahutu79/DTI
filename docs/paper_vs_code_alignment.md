# 论文方法 vs 代码实现对照

论文：*Super-resolution mapping of anisotropic tissue structure with diffusion MRI and deep learning*  
论文 PDF：`s41598-025-90972-7.pdf`

## 1. 总体流程

| 论文内容 | 论文里的做法 | 我们当前实现 | 状态 | 备注 |
|---|---|---|---|---|
| 数据集 | HCP 100 unrelated adults，排除 5 个 WM 覆盖不完整的被试，最终 95 人 | `data/hcp_1200`，在 `scripts/run_hcp_paper_pipeline.py` 里做 subject 过滤 | 已对齐 | 默认会跳过论文里排除的 5 个 subject |
| 原始数据 | HCP minimal preprocessing 后的 diffusion MRI | HCP 下载 + 预处理脚本 | 已对齐 | 用的是论文要求的最小预处理数据 |
| shell | 论文只用 `b=3000` shell + b0 做 CSD | `scripts/prepare_sh_from_hcp_subject.py` | 已对齐 | 仅保留论文需要的 shell |
| 低分辨率模拟 | 在 DWI 空间做 `2×2×2` block average，得到低分辨率数据 | `--low-sh-from-low-dwi` 路径 | 论文对齐版已支持 | 这是现在最重要的修正：低分辨率不是从 `high_sh` 平均来的 |
| 组织分层 | 按 WM / GM / CSF 分析 | `src/tissue.py` + `scripts/run_hcp_paper_pipeline.py` | 基本对齐 | 通过 `wmparc` / `aparc+aseg` 映射到 diffusion space |

---

## 2. 数据处理

| 论文细节 | 论文怎么说 | 我们的实现 | 状态 | 差异点 |
|---|---|---|---|---|
| CSD 拟合 | 在每个 voxel 上估计 WM response，再做 CSD | `dipy.reconst.csdeconv.auto_response_ssst()` + `ConstrainedSphericalDeconvModel` | 基本对齐 | 论文没有把所有 DIPY 默认参数逐项展开 |
| SH 基底 | Descoteaux SH basis，`lmax=8`，共 `45` 个实系数 | `sh_order=8`，保留 45 个系数，再去掉 `l=0` | 已对齐 | 系数数目和顺序一致 |
| SH 归一化 | 论文对系数做 `sqrt(4π) * A0` 归一化，使 `A0` 变成常数 | `--normalize-a0` 支持这一操作 | 开关已支持 | 这是当前最可能影响 MSE 尺度的因素之一 |
| 输出通道数 | 去掉 `l=0` 后，网络使用 44 个系数 | `high_sh = shm[..., 1:45]` | 已对齐 | 输入输出都是 44 通道 |
| low_sh 生成 | 低分辨率 DWI 要单独做 CSD/SH，不是从 high_sh 平均出来 | `--low-sh-from-low-dwi` | 现在已对齐论文 | 这是我们后来修正的关键点 |
| 背景处理 | 论文只描述了按 voxel 处理，没有把所有背景细节写死 | `high_sh[~mask] = 0.0`，同时保存 `high_mask.npy` / `low_mask.npy` | 部分对齐 | mask 规则可能仍影响 MSE 数值 |

### 这里最重要的一点

我们最初的简化版是：

```text
high-res DWI -> high_sh -> block average -> low_sh
```

这个做法是在 **SH 空间** 里平均，得到的是 `high_sh` 的平滑版。

论文真正要的是：

```text
high-res DWI -> 2×2×2 average -> low-dwi -> low_sh
high-res DWI -> high_sh
```

也就是说：

> **low_sh 不是 high_sh 平均来的，而是从 low-dwi 独立重新估计出来的。**

这也是后来我们数值和 Figure 2 变化最明显的关键修正。

---

## 3. 超分网络

| 论文细节 | 论文怎么说 | 我们的实现 | 状态 |
|---|---|---|---|
| 输入 patch | `3×3×3×44 = 1188` | `src/model.py` + `src/subject_dataset.py` + `scripts/run_hcp_paper_pipeline.py` | 已对齐 |
| 输出 block | `2×2×2×44 = 352` | 同上 | 已对齐 |
| 网络结构 | 3 层全连接，每层 1000 节点，BN + ReLU | `SHSuperResMLP(1188,1000,352)` | 已对齐 |
| 损失函数 | MSE | `torch.nn.MSELoss()` | 已对齐 |
| 优化器 | Adam | `torch.optim.Adam()` | 已对齐 |
| batch size | 512 | CLI 默认 `--batch-size 512` | 已对齐 |
| epochs | 100 | CLI 默认 `--epochs 100` | 已对齐 |
| 训练划分 | subject-level 50 / 10 / 35 | `scripts/run_hcp_paper_pipeline.py` | 已对齐 |
| 空间上下文 | 最终用 3×3×3，5×5×5 不再作为主结果 | 当前主线只保留 3×3×3 | 已对齐 |

---

## 4. 插值 baseline

| 论文细节 | 论文怎么说 | 我们的实现 | 状态 | 备注 |
|---|---|---|---|---|
| 插值方法 | nearest / linear / quadratic | `src/interpolation.py` + `scripts/run_hcp_paper_pipeline.py` | 已对齐 | 三种 baseline 都在 |
| 逐系数插值 | 每个 SH coefficient 单独插值 | 同样逐系数做 | 已对齐 | 和论文一致 |
| 坐标放置 | 低分辨率 voxel center 按 2×2×2 几何对应高分辨率位置 | `scipy.ndimage.map_coordinates` | 基本对齐 | 坐标定义仍是一个可继续微调的点 |

---

## 5. 评估和图

| 论文图 / 结果 | 论文内容 | 我们的实现 | 状态 | 备注 |
|---|---|---|---|---|
| Figure 2 | 按 SH index 画 MSE / correlation，分 full brain / WM / GM / CSF | `src/evaluate.py::plot_paper_style_figure2()` | 基本对齐 | 现在已经是 2×4 版式，且共享坐标轴 |
| Figure 3 | 单个 SH coefficient 的 slice 差异图 | `src/evaluate.py::plot_demo_slice()` | 已对齐 | 可以输出单张 slice 对比 |
| Figure 4 | 各组织里 fODF peaks 数量 | 还没做 | 未对齐 | 需要峰值提取算法 |
| 合成数据实验 | synthetic / EMD / angular error | 还没做完整 | 未对齐 | 当前主线不在这里 |
| 追踪 / connectome | 后续更完整的 tractography / connectome 分析 | 还没做成论文级结果 | 未对齐 | 目前只做到了方法迁移的 pilot 思路 |

---

## 6. 目前最可能影响数值差异的地方

这些是我们现在最值得关注的“残余差异源”：

1. `--normalize-a0` 是否启用  
   这个会明显改变 SH 数值尺度。
2. `scale` 是否启用  
   `scale` 只是整体放大 / 缩小 SH，主要影响 MSE。
3. 插值坐标定义  
   这是 nearest / linear / quadratic 曲线位置可能偏一点的来源。
4. tissue mask 的构造  
   `wmparc` / `aparc+aseg` 重采样到 diffusion space 的方式会影响 WM / GM / CSF。
5. 评估时的体素包含规则  
   论文只画了平均曲线，但没有把所有边界处理细节完全展开。

---

## 7. 当前已经“稳稳对上”的部分

- 论文的主任务：`low-res SH -> high-res SH`
- 论文的 MLP 结构和训练设置
- 三种插值 baseline
- subject-level 划分
- HCP subject 数量和排除规则
- Figure 2 的整体趋势
- `DSR` 优于 `nearest / linear / quadratic`

---

## 8. 现在的实验结论

我们在 `100307` 上试过很多 `scale`：

- `1.0 / 1.1 / 1.2 / 1.3 / 1.5 / 1.7`

目前单 subject 的视觉对比里：

- `1.1` 最接近论文 Figure 2


---

## 9. 总结

我们现在的代码已经把论文第一阶段的主线基本对齐了：

- `high-res DWI` 是原始高分辨率 HCP 数据
- `low-dwi` 是由 `high-res DWI` 做 `2×2×2` average 得到
- `low_sh` 必须从 `low-dwi` 独立做 CSD/SH
- `DSR`、插值 baseline、Figure 2 的主趋势都已经复现出来

真正还需要继续微调的，主要是 **SH 数值尺度、mask、插值坐标和组织分层的细节**。

