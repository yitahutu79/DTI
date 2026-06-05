# HCP 数据快速上手

## 1. 数据来源

- 论文：*Super-resolution mapping of anisotropic tissue structure with diffusion MRI and deep learning*
- 数据集：WU-Minn HCP 1200
- 官方入口：<https://db.humanconnectome.org/data/projects/HCP_1200>
- 脚本默认使用的公开镜像：`s3://hcp-openaccess/HCP_1200`

---

## 2. 每个 subject 最少要下载什么

做 SH / CSD / SR 复现时，单个 subject 至少需要下面这些文件：

- `T1w/Diffusion/data.nii.gz`
- `T1w/Diffusion/bvals`
- `T1w/Diffusion/bvecs`
- `T1w/Diffusion/nodif_brain_mask.nii.gz`

这四个文件就足够开始生成：

- `high_sh`
- `low_sh`
- 训练 / 评估所需的中间数据

如果想做 WM / GM / CSF 分组织评估，还可以额外下载：

- `T1w/wmparc.nii.gz`
- `T1w/aparc+aseg.nii.gz`

---

## 3. subject 列表怎么准备

准备一个文本文件，比如：

```text
data/hcp_subjects.txt
```

格式要求：

- 每行一个 subject ID
- 可以有空行
- 可以有注释行

例如：

```text
100206
100307
100408
```

### 论文里排除的 5 个 subject

论文因为 WM 覆盖不完整，排除了这 5 个被试：

- `101309`
- `108828`
- `131217`
- `131722`
- `189450`

我们的脚本默认也会跳过它们，除非你显式打开保留选项。

---

## 4. 下载脚本怎么用

先 dry-run 看看会下载什么：

```bash
bash scripts/download_hcp_100unrelated.sh \
  --subject-list data/hcp_subjects.txt \
  --out-dir data/hcp_1200 \
  --dry-run
```

确认没问题后，正式下载：

```bash
bash scripts/download_hcp_100unrelated.sh \
  --subject-list data/hcp_subjects.txt \
  --out-dir data/hcp_1200
```

### 常用可选项

- `--include-parcellation`
  - 同时下载 `wmparc` / `aparc+aseg`
  - 适合后面做 WM / GM / CSF 分组织分析
- `--keep-paper-excluded`
  - 不跳过论文排除的 5 个 subject
  - 默认是不保留
- `--anonymous`
  - 用匿名 S3 访问
- `--no-requester-pays`
  - 不使用 requester pays

### 说明

- 这个脚本依赖 `aws cli`
- 如果遇到 403，通常需要重新配置 HCP / ConnectomeDB 的 AWS 访问权限

---

## 5. 下载完以后接什么

下载完只是拿到了 HCP 的最小原始输入，还不能直接出论文图。  
接下来要做的是：

1. 先把 diffusion 数据转成 SH / CSD 中间结果
2. 再训练 / 评估 SR 模型
3. 最后画论文 Figure 2 风格的图

我们当前主线脚本是：

- `scripts/prepare_sh_from_hcp_subject.py`
- `scripts/prepare_sh_for_subjects.py`
- `scripts/run_hcp_paper_pipeline.py`

### 最推荐的主流程

如果你已经把 HCP 数据下载到 `data/hcp_1200`，可以直接跑整套主流程：

```bash
python scripts/run_hcp_paper_pipeline.py \
  --subject-list data/hcp_subjects.txt \
  --hcp-root data/hcp_1200 \
  --sh-root data/real_sh \
  --out-dir outputs/hcp_paper_like \
  --train-subjects 50 \
  --val-subjects 10 \
  --test-subjects 35
```

这个命令会把：

- HCP 原始 diffusion 数据
- SH 预处理
- MLP 训练
- 插值 baseline
- Figure 2 风格评估图

串成一条完整链路。

---

## 6. 这份 quickstart 和别的文档怎么分工

- 这份文档：只讲 **怎么把 HCP 数据准备好**
- `docs/paper_reproduction_workflow.md`：讲 **论文复现主线和实验逻辑**
- `docs/paper_vs_code_alignment.md`：讲 **论文方法和代码实现的逐项对照**
- `docs/scripts_guide.md`：讲 **每个脚本干什么**
- `docs/src_guide.md`：讲 **src/ 里每个模块干什么**

---

## 7. 总结

> 先用 `download_hcp_100unrelated.sh` 把 HCP diffusion 数据拉到 `data/hcp_1200`，再用 `run_hcp_paper_pipeline.py` 把数据处理、训练、评估串起来。

