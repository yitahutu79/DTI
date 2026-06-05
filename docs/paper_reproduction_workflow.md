# 论文复现流程说明（s41598-025-90972-7）

1. 先把 HCP 数据整理成 `high_sh / low_sh`
2. 再训练 paper-style 的 SH-SR 模型
3. 最后和 nearest / linear / quadratic 三种插值方法比较

如果你想看“每个脚本具体干什么”，请看 [`scripts_guide.md`](./scripts_guide.md)。  
如果你想看“每个模块具体负责什么”，请看 [`src_guide.md`](./src_guide.md)。

---

## 1. 这篇论文我们复现的是哪一段

我们当前复现的是论文的**第一阶段核心任务**：

- 输入：`low_sh [X/2, Y/2, Z/2, 44]`
- 输出：`high_sh [X, Y, Z, 44]`
- 方法：3 层 MLP
- baseline：nearest / linear / quadratic 插值

论文 Figure 2 就是在比较：

- 我们的方法（DSR）
- 和三种传统插值方法

它们在：

- 全脑（full brain）
- 白质（WM）
- 灰质（GM）
- 脑脊液（CSF）

上的 MSE 和 correlation。

---

## 2. 论文里 low-dwi 到底怎么来的

这个点很重要，也最容易和“简化版”混在一起。

### 论文版

论文真正要的是：

1. 从 **high-res DWI** 出发
2. 先做 `2×2×2 average`
3. 得到 **low-dwi**
4. 再分别对 `high-res DWI` 和 `low-dwi` 做 CSD / SH
5. 最后得到 `high_sh` 和 `low_sh`

也就是说：

> **low_sh 不是 high_sh 的平均值，而是从 low-dwi 独立重新估计出来的。**

### 我们最初的简化版

最开始我们做的是：

1. 先在 `high-res DWI` 上做 CSD，得到 `high_sh`
2. 再把 `high_sh` 做 `2×2×2 block average`
3. 当成 `low_sh`

这个做法相当于：

> 在 **SH 空间** 里降采样

它能帮我们先把流程通电跑通，但不等于论文真正的 low-res 构造方式。

---

## 3. `high-res DWI` 是什么

这里的 `high-res DWI` 指的是：

- HCP 原始的高分辨率 DWI
- 已经过 minimal preprocessing
- 是更高空间分辨率的原始参考数据

然后我们把它做 `2×2×2 average`，才得到 `low-dwi`。

所以可以这样记：

- `high-res DWI`：原始高分辨率数据
- `low-dwi`：由 `high-res DWI` 下采样得到

---

## 4. 为什么是 `3×3×3 -> 2×2×2`

这不是随便写的维度，而是一个**严格的空间配对**：

- 一个 low-res voxel 对应一个 `2×2×2` 的 high-res block
- 模型输入是这个 low-res voxel 周围的 `3×3×3` 邻域
- 模型输出是这个 low-res voxel 对应的 `2×2×2` high-res block

所以可以理解为：

- 输入：`3×3×3×44 = 1188`
- 输出：`2×2×2×44 = 352`
> 模型用周围的 low-res context，恢复中心 voxel 对应的 8 个 high-res 位置。

---

## 5. 我们为什么会调 `scale`

`scale` 是对所有 SH 系数做全局缩放。

它的作用很简单：

- 不改变空间结构
- 只改变数值幅度

所以它主要影响：

- MSE

通常对：

- correlation

影响较小。

我们试 `1.0 / 1.1 / 1.2 / 1.3 / 1.5 / 1.7`，就是在看：

> 论文和我们的结果是不是只差一个整体幅度的问题。

---

## 6. 我们已经做了什么

### 已完成

- synthetic demo 已跑通
- 真实 HCP 单 subject 已验证
- Figure 2 风格图已画出来
- tissue-wise 分析已经能做
- low-dwi 单独做 CSD/SH 的版本已经对齐

### 主要结论

- 在 100307 的单 subject 对比里，`1.1` 是目前视觉上最接近论文 Figure 2 的版本

---

## 7. 目前的主流程

### Step 1: 下载 HCP 数据
使用：

```bash
bash scripts/download_hcp_100unrelated.sh \
  --subject-list data/hcp_subjects.txt \
  --out-dir data/hcp_1200
```

### Step 2: 批量生成 `high_sh / low_sh`
使用：

```bash
python scripts/prepare_sh_for_subjects.py \
  --subject-list data/hcp_subjects.txt \
  --hcp-root data/hcp_1200 \
  --out-root data/real_sh \
  --sh-order 8 \
  --bval-shell 3000 \
  --bval-tol 50 \
  --normalize-a0
```

### Step 3: 训练和评估
使用：

```bash
python scripts/run_hcp_paper_pipeline.py \
  --subject-list data/hcp_subjects.txt \
  --hcp-root data/hcp_1200 \
  --sh-root data/real_sh \
  --out-dir outputs/hcp_paper_like \
  --train-subjects 50 \
  --val-subjects 10 \
  --test-subjects 35 \
  --epochs 100 \
  --batch-size 512 \
  --device mps
```

### Step 4: 画图
使用：

```bash
python scripts/make_paper_style_figure2.py \
  --out-dir outputs/hcp_paper_like_eval
```

如果要做和论文的拼图对照，再用：

```bash
python scripts/make_paper_comparison_figure2.py
```

---

## 8. 输出文件怎么看

### 最重要的几个

- `metrics_summary.csv`
  - 看整体 MSE
- `metrics_per_sh.csv`
  - 看每个 SH 系数的 MSE / correlation
- `metrics_summary_tissue.csv`
  - 看 WM / GM / CSF 分组织结果
- `figure2_paper_style.png`
  - 论文风格 8 面板图
- `figure2_comparison.png`
  - 论文图和我们图的并排对照

---

## 9. 目前哪些内容不算主线

 `deprecated/`：
- smoke demo
- ablation sweep
- 旧的 remote / PPMI pilot 脚本
- 早期的临时连接脚本
- 早期的中间实验结果

---



