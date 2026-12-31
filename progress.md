# 项目进度

最后整理：2026-12-31

## 1. 项目目标

使用 Haxby 2001 fMRI 数据集，学习并探索视觉类别在腹侧颞叶（VT）区域中的多体素表征。

当前核心研究问题：

> 能否利用 VT 区域的多体素活动模式，识别被试正在观看的视觉类别？这种识别能力能否泛化到未参与训练的 Run？

当前分析对象为 Subject 2，使用 VT ROI 内的 464 个 voxel。

## 2. 当前环境

- 项目目录：项目根目录
- 虚拟环境：`.venv`
- Python：3.14.6
- Nilearn：0.14.1
- NumPy：2.6.0
- Pandas：3.1.2
- Scikit-learn：1.10.0
- Matplotlib：3.11.2
- `pip check` 无依赖冲突。

后续运行脚本前，先激活 `.venv`。

## 3. 数据集与实验结构

- 数据集：Haxby 2001，使用 Nilearn `fetch_haxby()` 获取 Subject 2。
- 功能影像 shape：`(40, 64, 64, 1452)`。
- TR：2.5 秒。
- 共 12 个 Run，每个 Run 121 个 Volume。
- 8 种视觉类别：`bottle, cat, chair, face, house, scissors, scrambledpix, shoe`。
- 另有 `rest` 条件。
- VT ROI shape：`(40, 64, 64)`，包含 464 个 voxel。
- 原始 VT 信号矩阵：`(1452, 464)`，每行是一个 Volume，每列是一个 voxel。

标签文件 `labels.txt` 包含 `labels` 和 `chunks` 两列，分别记录条件标签和 Run 编号。

## 4. 已完成的分析

### 4.1 数据探索与信号提取

主要脚本：

- `data_exploration.py`
- `visualize_fmri.py`
- `visualize_roi.py`
- `extract_roi_signals.py`

使用 Nilearn `NiftiMasker` 提取 VT ROI 时间序列。

结果：
- 信号矩阵 shape：`(1452, 464)`。
- 无 NaN/Inf。
- 未进行平滑、去趋势或标准化。

主要输出：
- `outputs/haxby_subject2_vt_signals.npy`
- `outputs/haxby_subject2_volume_0.png`
- `outputs/haxby_subject2_mean_image.png`
- `outputs/haxby_subject2_vt_roi_overlay.png`

### 4.2 PSC 探索

使用每个 Run 内所有时间点的均值作为 baseline，计算 Percent Signal Change：

\[
PSC(t)=\frac{S(t)-\overline{S}_{run}}{\overline{S}_{run}}\times100\%
\]

结果 shape：`(1452, 464)`。

主要输出：
- `outputs/haxby_subject2_vt_signals_psc_per_run.npy`
- 相关时间序列可视化图片。

注意：该 baseline 包含任务和 rest 时间点，并非纯静息态基线。PSC 分析仅用于探索性观察，后续 GLM 和分类使用原始信号估计的 Beta，不使用 PSC 矩阵。

### 4.3 Design Matrix 与 GLM

主要脚本：

- `build_design_matrix.py`
- `fit_run0_glm.py`
- `fit_all_runs_glm.py`

使用 Nilearn `make_first_level_design_matrix` 构建设计矩阵：

- TR = 2.5 秒。
- HRF 模型：SPM。
- 8 个视觉刺激条件作为显式预测变量。
- rest 作为 implicit baseline。
- 包含 constant。
- `drift_model=None`。

模型形式：

\[
Y=X\beta+\varepsilon
\]

其中：
- X：根据实验时间表和 HRF 构建的设计矩阵。
- Y：实际测量的 BOLD 信号。
- Beta：各条件在每个 voxel 上的回归系数。

已完成全部 12 个 Run 的独立 GLM 拟合，没有拼接不同 Run 的时间序列。

结果：
- 每个 Run 的设计矩阵：`(121, 9)`。
- 每个 Run 的条件 Beta：`(8, 464)`。
- 全部 Beta 矩阵：`(12, 8, 464)`。
- Constant Beta 单独保存。
- 所有设计矩阵 rank 均为 `9/9`，无 NaN/Inf。
- 新旧 Run 0 Beta 完全一致。

主要输出：
- `outputs/haxby_subject2_betas_all_runs.npy`
- `outputs/haxby_subject2_constant_betas_all_runs.npy`
- `outputs/haxby_subject2_glm_all_runs_summary.csv`
- `outputs/haxby_run0_design_matrix.png`

### 4.4 跨 Run Beta 模式相关性

脚本：`analyze_all_runs_pattern_correlations.py`

读取全部 Run 的 Beta 矩阵，在 464 个 voxel 构成的特征空间中计算 Pearson 相关。

仅比较不同 Run：
- 12 个 Run 共 66 个无序 Run 对。
- 同类别跨 Run 相关：528 个配对。
- 异类别跨 Run 相关：3696 个配对。

结果：

| 配对类型 | 平均相关系数 | 中位数 |
|---|---:|---:|
| 同类别、跨 Run | 0.1363 | 0.1525 |
| 异类别、跨 Run | 0.0724 | 0.0795 |

同类别平均相关性高于异类别，但差异不大，相关值分布较宽。

这说明同类别的跨 Run Beta 模式具有一定相似性，但尚不能据此判断统计显著性或分类准确率。

主要输出：
- `outputs/haxby_subject2_cross_run_pattern_correlations.csv`
- `outputs/haxby_subject2_cross_run_correlation_summary.csv`
- `outputs/haxby_subject2_cross_run_correlation_matrices.png`
- `outputs/haxby_subject2_cross_run_correlation_distributions.png`
- `outputs/haxby_subject2_cross_run_correlation_report.txt`

### 4.5 首次跨 Run SVM 解码

脚本：`decode_all_runs_svm.py`

将 Beta 矩阵整理为：

- X：`(96, 464)`，96 个样本，每个样本 464 个 voxel 特征。
- y：96 个类别标签。
- groups：每个样本所属的 Run。

分类器与评估方法：

- `StandardScaler + LinearSVC(C=1)`。
- 使用 `Pipeline`，每折只在训练集上拟合 StandardScaler。
- 使用 `LeaveOneGroupOut`，每次留出一个完整 Run 测试。
- 共 12 折，每折训练 88 个样本、测试 8 个样本。
- 使用 `DummyClassifier(strategy="stratified")` 作为随机预测基准。
- 未进行超参数调优或特征选择。

结果：

| 指标 | 准确率 |
|---|---:|
| LinearSVC | 76.04%（73/96） |
| DummyClassifier | 12.50%（12/96） |
| 理论随机猜测 | 12.50% |

各类别 F1：

| 类别 | F1 |
|---|---:|
| bottle | 0.667 |
| cat | 0.640 |
| chair | 0.880 |
| face | 0.783 |
| house | 0.960 |
| scissors | 0.667 |
| scrambledpix | 0.800 |
| shoe | 0.667 |

初步结果表明：该被试 VT 区域的多体素 Beta 模式包含能够跨 Run 泛化的视觉类别判别信息。

但目前只有一名被试，尚未进行置换检验，不能据此推断群体层面的规律或神经机制。

主要输出：
- `outputs/haxby_subject2_svm_predictions.csv`
- `outputs/haxby_subject2_svm_confusion_matrix.csv`
- `outputs/haxby_subject2_svm_confusion_matrix.png`
- `outputs/haxby_subject2_svm_summary.txt`

目前没有保存每一折训练完成的模型，仅保存了预测结果和评估指标。

## 5. 关键方法限制

1. **单被试限制：** 当前只分析 Subject 2，不能直接推广到其他被试或人群。
2. **事件时间近似：** onset 和 duration 根据 `labels.txt` 中连续 Volume 标签及 TR 推算，并非原始刺激呈现时间的精确记录。
3. **时间对齐限制：** 标签行数与 Volume 数量一致，不足以单独证明二者的实际采集时序完全对齐。
4. **HRF 模型限制：** 使用标准 SPM HRF，尚未估计个体化 HRF。
5. **ROI 范围限制：** 当前只分析 VT ROI 的 464 个 voxel，不能据此推断全脑其他区域的表征。
6. **统计检验限制：** 跨 Run 相关性尚未进行正式统计检验；SVM 尚未进行置换检验。
7. **模型评估限制：** 当前 SVM 使用 C=1，尚未调参，也未进行嵌套交叉验证。

## 6. 当前结论

目前已完成从原始 fMRI 数据到跨 Run 多分类解码的完整探索流程：

数据探索 → VT 信号提取 → PSC 可视化 → Design Matrix → GLM → Beta 模式相关性 → SVM 分类。

当前最重要的发现：

- 同类别 Beta 模式的跨 Run 平均相关性高于异类别。
- LinearSVC 留一 Run 交叉验证准确率达到 76.04%，高于 12.5% 的理论随机猜测水平。
- 初步支持该被试 VT 区域包含能够跨 Run 泛化的视觉类别判别信息。

这些结果属于单被试探索性分析，仍需要进一步统计检验和稳健性评估。

## 7. 下一步

建议按以下顺序推进：

1. **置换检验：** 检查当前 76.04% 的解码准确率是否显著高于保留实验结构的随机标签基准。
2. **模型权重分析：** 检查 LinearSVC 不同类别的 voxel 权重模式，以及不同训练折之间的稳定性。
3. **超参数敏感性分析：** 比较不同 C 值下的跨 Run 解码表现，必要时使用嵌套交叉验证。
4. **方法扩展：** 尝试原论文式跨 Run pattern correlation 的统计分析，进一步理解分布式表征。

每完成一个阶段，更新本文件中的结果、限制和下一步。