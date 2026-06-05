# `src/` 目录说明
`src/` 里主要分成 7 块：

- `dataset.py`：合成数据、样本切块、训练/测试拆分
- `model.py`：SH-SR 的 MLP 模型
- `interpolation.py`：nearest / linear / quadratic 插值 baseline
- `subject_dataset.py`：真实 HCP 多 subject 数据集
- `tissue.py`：WM / GM / CSF 组织掩膜
- `train.py`：训练循环
- `evaluate.py`：评估、重建、画图、保存 CSV
- `utils.py`：通用工具函数

---

## 1. `src/dataset.py`

### 作用
这是最早的“玩具版 / synthetic 版”数据模块。

### 它负责什么
- 生成模拟的 `high_sh`
- 从 `high_sh` 生成 `low_sh`
- 把高低分辨率 SH 切成训练样本
- 随机拆分 train / val / test
- 构造 PyTorch DataLoader
“先拿合成数据把整条训练链路跑通的工具箱”。

### 里面最重要的函数
- `generate_synthetic_sh()`
  - 造一份假的 high/low SH 数据，方便 smoke test
- `block_average_2x2x2()`
  - 把 high-res SH 做 2×2×2 平均
- `build_samples()`
  - 形成监督学习样本：
    - 输入：`3×3×3×44`
    - 输出：`2×2×2×44`
- `split_indices()`
  - 随机拆分 train / val / test
- `build_dataloaders()`
  - 生成 PyTorch 的训练/验证/测试加载器

### 什么时候会用到
- 最开始做 synthetic demo
- 检查网络和训练是否能跑通

---

## 2. `src/model.py`

### 作用
定义 SH-SR 的神经网络。

### 具体是什么模型
一个 3 层 MLP：
- 输入维度：`1188`
- 隐藏层：`1000`
- 输出维度：`352`

结构大概是：

```text
Linear -> BatchNorm -> ReLU
Linear -> BatchNorm -> ReLU
Linear -> BatchNorm -> ReLU
Linear
```
“把 low-res 3×3×3 上下文映射成 high-res 2×2×2 block 的回归器”。

### 什么时候会用到
- 论文复现主流程
- PPMI pilot 的小模型训练

---

## 3. `src/interpolation.py`

### 作用
实现三种传统插值 baseline：

- nearest
- linear
- quadratic

### 它干什么
把 `low_sh` 上采样到 `high_sh` 的空间大小，作为和 DSR 对比的 baseline。

### 为什么重要
论文里不是只看我们模型，还要和这三种插值做比较。

### 里面最重要的函数
- `_low_to_high_coords()`
  - 负责把低分辨率坐标映射到高分辨率插值坐标
- `upsample_sh()`
  - 对每个 SH 系数单独插值

### 什么时候会用到
- 评估阶段
- 画 Figure 2 时

---

## 4. `src/subject_dataset.py`

### 作用
这是 **真实 HCP 多 subject** 的数据集模块。

### 它负责什么
- 从 `data/real_sh/...` 或类似目录里找出每个 subject 的：
  - `high_sh.npy`
  - `low_sh.npy`
- 在训练时按 subject 级别取 patch
- 支持多 subject 的训练 / 验证 / 测试
“真实数据版的训练样本生成器”。

### 核心点
- `SubjectPatchDataset`
  - 一个样本就是：
    - 输入：`3×3×3×44` 的 low-res patch
    - 输出：`2×2×2×44` 的 high-res block
- `SingleSubjectPatchIndexer`
  - 用于单 subject 的整图重建 / 推理
- `discover_subject_sh_entries()`
  - 找出哪些 subject 的 `high_sh / low_sh` 都已经准备好了
真正做 HCP 论文复现时的“数据入口”。

---

## 5. `src/tissue.py`

### 作用
把 parcellation 文件转成 WM / GM / CSF 的掩膜。

### 它干什么
- 读取 `wmparc.nii.gz` 或 `aparc+aseg.nii.gz`
- resample 到 diffusion space
- 按 label 生成：
  - white matter mask
  - gray matter mask
  - CSF mask
“论文 Figure 2 里组织分层的那一部分”。

### 为什么重要
因为论文不是只看全脑，还要看：

- full brain
- WM
- GM
- CSF

### 里面的关键点
- `label_to_tissue()`
  - 把 FreeSurfer label 映射成 tissue 类型
- `tissue_masks_from_parcellation()`
  - 真正生成三个组织的 mask

---

## 6. `src/train.py`

### 作用
训练循环。

### 它做什么
- 训练 MLP
- 算 train loss / val loss
- 发现最好模型时保存 `best.pt`
- 每个 epoch 都写日志到 CSV
“只负责训练，不负责数据和画图”。

### 核心函数
- `evaluate_loss()`
  - 在验证集上算 loss
- `train_model()`
  - 主训练循环

### 训练时保存什么
- `checkpoints/best.pt`
- `train_log.csv`

### 为什么重要
它让你能：
- 中断后续训
- 回看训练过程
- 找到最好的 checkpoint

---

## 7. `src/evaluate.py`

### 作用
评估、重建、保存表格、画图。

### 它负责什么
- 把模型预测的 block 拼回完整 high-res volume
- 算 MSE / correlation
- 按组织分组算指标
- 保存 CSV
- 画普通曲线图和 paper-style Figure 2
“训练完以后，把结果变成能看懂的图和表”。

### 核心函数
- `predict_blocks()`
  - 批量推理
- `reconstruct_from_blocks()`
  - 把每个 2×2×2 block 拼回高分辨率体积
- `compute_metrics()`
  - 算 MSE 和 correlation
- `compute_grouped_metrics()`
  - 按 tissue 分组算指标
- `save_metric_tables()`
  - 保存 CSV
- `plot_curves()`
  - 普通折线图
- `plot_paper_style_figure2()`
  - 论文风格 8 面板图


---

## 8. `src/utils.py`

### 作用
一些通用小工具。

### 它负责什么
- 创建目录
- 设随机种子
- 解析 subject 列表
- 保存 CSV
- 打印 shape
- 处理 device 选择
“所有脚本都会用到的杂项工具箱”。

### 关键内容
- `ensure_dir()`
- `set_seed()`
- `resolve_device()`
- `parse_subject_ids_file()`
- `PAPER_EXCLUDED_SUBJECTS`

---

## 这几个模块怎么串起来

你可以把主流程理解成：

1. `download_hcp_100unrelated.sh`
   - 先下载原始 HCP 数据
2. `prepare_sh_from_hcp_subject.py` / `prepare_sh_for_subjects.py`
   - 先做 `high_sh / low_sh`
3. `subject_dataset.py` + `model.py` + `train.py`
   - 训练 SH-SR 模型
4. `evaluate.py` + `interpolation.py`
   - 评估模型，和插值 baseline 比较
5. `tissue.py`
   - 再按 WM / GM / CSF 分组织分析

---

## 总结
- `dataset.py`：造数据、切样本
- `model.py`：定义网络
- `interpolation.py`：做 baseline
- `subject_dataset.py`：真实 HCP 多 subject 读取
- `tissue.py`：分 WM / GM / CSF
- `train.py`：训练模型
- `evaluate.py`：算指标、画图
- `utils.py`：通用工具

