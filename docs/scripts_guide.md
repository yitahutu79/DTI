# Scripts Guide

- `download_hcp_100unrelated.sh`：下载 HCP 原始数据
- `prepare_sh_from_hcp_subject.py`：把单个 HCP subject 处理成 `high_sh / low_sh`
- `prepare_sh_for_subjects.py`：批量处理多个 HCP subject
- `run_hcp_paper_pipeline.py`：HCP 论文复现主流程
- `make_paper_style_figure2.py`：把结果画成论文风格 Figure 2
- `make_paper_comparison_figure2.py`：把论文图和我们的图拼在一起比较

---

## 1. `scripts/download_hcp_100unrelated.sh`

### 作用
从 HCP OpenAccess / AWS 镜像批量下载数据。

### 主要输入
- `--subject-list`：一个 subject ID 列表文件
- `--out-dir`：下载后存到哪里

### 主要输出
- 每个 subject 的 `T1w/Diffusion/` 目录
- 可选的 `wmparc.nii.gz`、`aparc+aseg.nii.gz`

### 什么时候用
- 还没有 HCP 数据的时候
- 想重新补下载 parcellation 的时候

---

## 2. `scripts/prepare_sh_from_hcp_subject.py`

### 作用
处理 **单个 HCP subject**，把原始 DWI 变成：

- `high_sh`
- `low_sh`
- 以及对应的 mask / affine 等辅助文件
“论文复现的最小单样本预处理器”。

### 核心逻辑
1. 读取 subject 的 DWI、bvals、bvecs、mask
2. 对 high-res DWI 做 CSD / SH，得到 `high_sh`
3. 按论文方式把 high-res DWI 做 `2×2×2` average，得到 `low-dwi`
4. 再对 `low-dwi` 单独做 CSD / SH，得到 `low_sh`

`low_sh` 不是“从 high_sh 简单平均来的”，而是先降采样 DWI，再重新估计 SH

### 常见参数
- `--low-sh-from-low-dwi`
- `--normalize-a0`
- `--sh-scale`

### 什么时候用
- 要先调一个 subject 看数值对不对
- 要检查某个预处理假设是否影响 Figure 2

---

## 3. `scripts/prepare_sh_for_subjects.py`

### 作用
批量处理多个 HCP subject。
“`prepare_sh_from_hcp_subject.py` 的批量版”。

### 主要输入
- `--subject-list`
- `--hcp-root`
- `--out-root`

### 主要输出
- 每个 subject 一个子目录
- `prepared_subjects.tsv`

### 额外行为
- 自动跳过论文里排除的 subject
- 已有结果会跳过，不会重复算

### 什么时候用
- 从 1 个 subject 试过之后，想扩到 10 个 / 20 个 / 95 个

---

## 4. `scripts/run_hcp_paper_pipeline.py`

### 作用
这是 **HCP 论文复现的主流程脚本**。
“从 `high_sh / low_sh` 到训练、评估、画图的一条龙”。

### 它会做什么
1. 读取 subject 列表
2. 按 subject-level 划分 train / val / test
3. 训练一个 paper-style 的 SH-SR MLP
4. 用模型预测高分辨率 SH
5. 和 nearest / linear / quadratic 三种插值 baseline 比较
6. 计算 MSE / correlation
7. 画出 Figure 2 风格图
8. 如果有组织分区，还会做 WM / GM / CSF 分层评估

### 主要输出
- `train/checkpoints/best.pt`
- `train_log.csv`
- `metrics_summary.csv`
- `metrics_per_sh.csv`
- `metrics_summary_tissue.csv`
- `figure2_paper_style.png`
- `demo_slice.png`

### 什么时候用
- 要真正跑论文复现结果的时候
- 要比较 DSR 和三种插值 baseline 的时候

---

## 5. `scripts/make_paper_style_figure2.py`

### 作用
把已经算好的 CSV 指标重新画成论文风格的 Figure 2。
“不重新训练，只重新画图”。

### 主要输入
- `metrics_summary.csv`
- `metrics_per_sh.csv`
- `metrics_summary_tissue.csv`
- `metrics_per_sh_tissue.csv`

### 主要输出
- `figure2_paper_style.png`

### 什么时候用
- 改了画图尺度
- 换了汇总口径
- 只想重画图，不想重训

---

## 6. `scripts/make_paper_comparison_figure2.py`

### 作用
把论文原图和我们的复现图拼成一张对照图。

### 你可以把它理解成
“论文 vs 我们”的左右并排比较页。

### 主要输入
- 论文 Figure 2 的截图 / PDF 页图
- 我们生成的 `figure2_paper_style.png`

### 主要输出
- `figure2_comparison.png`

---

## 现在 `scripts/` 里保留的是主线脚本

目前 `scripts/` 下的主线：

- `download_hcp_100unrelated.sh`
- `prepare_sh_from_hcp_subject.py`
- `prepare_sh_for_subjects.py`
- `run_hcp_paper_pipeline.py`
- `make_paper_style_figure2.py`
- `make_paper_comparison_figure2.py`

---

## 已经归档到 `deprecated/` 的内容

这些是旧 smoke、旧 ablation、旧 remote/PPMI 辅助脚本，不建议放在主 GitHub 版本里：

- smoke demo
- ablation sweep
- remote 5090 pilot
- 旧的临时连接/跑图脚本

如果需要回看，可以去 `deprecated/`。

---

## 主线三步：

1. `download_hcp_100unrelated.sh` 先拿数据  
2. `prepare_sh_from_hcp_subject.py / prepare_sh_for_subjects.py` 先做 `high_sh / low_sh`  
3. `run_hcp_paper_pipeline.py` 训练和评估，`make_paper_style_figure2.py` 出图

