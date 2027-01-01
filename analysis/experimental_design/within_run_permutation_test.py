from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


PROJECT_DIR = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"

BETAS_PATH = OUTPUT_DIR / "haxby_subject2_betas_all_runs.npy"
CONDITIONS_PATH = OUTPUT_DIR / "haxby_run0_beta_conditions.txt"
GLM_SUMMARY_PATH = OUTPUT_DIR / "haxby_subject2_glm_all_runs_summary.csv"
ORIGINAL_PREDICTIONS_PATH = OUTPUT_DIR / "haxby_subject2_svm_predictions.csv"

N_RUNS = 12
N_CONDITIONS = 8
N_VOXELS = 464
N_PERMUTATIONS = 10_000
PERMUTATION_RANDOM_SEED = 20270101
SVM_C = 1.0
SVM_RANDOM_STATE = 0
SVM_MAX_ITER = 10_000

RESULTS_PATH = ANALYSIS_DIR / "within_run_permutation_results.csv"
SUMMARY_PATH = ANALYSIS_DIR / "within_run_permutation_summary.md"
FIGURE_PATH = ANALYSIS_DIR / "within_run_permutation_distribution.png"
OUTPUT_PATHS = (RESULTS_PATH, SUMMARY_PATH, FIGURE_PATH)


def load_inputs() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    pd.DataFrame,
]:
    required_inputs = (
        BETAS_PATH,
        CONDITIONS_PATH,
        GLM_SUMMARY_PATH,
        ORIGINAL_PREDICTIONS_PATH,
    )
    missing_inputs = [path for path in required_inputs if not path.is_file()]
    if missing_inputs:
        raise FileNotFoundError(
            "Required existing SVM inputs are missing: "
            + ", ".join(str(path) for path in missing_inputs)
        )

    betas = np.load(BETAS_PATH, allow_pickle=False)
    conditions = np.asarray(
        CONDITIONS_PATH.read_text(encoding="utf-8").splitlines(),
        dtype=object,
    )
    glm_summary = pd.read_csv(GLM_SUMMARY_PATH)
    saved_predictions = pd.read_csv(ORIGINAL_PREDICTIONS_PATH)

    if betas.shape != (N_RUNS, N_CONDITIONS, N_VOXELS):
        raise ValueError(
            f"Expected Beta shape {(N_RUNS, N_CONDITIONS, N_VOXELS)}, "
            f"got {betas.shape}; stopping before permutation."
        )
    if not np.isfinite(betas).all():
        raise ValueError("Beta matrix contains NaN or Inf; stopping before permutation.")
    if conditions.shape != (N_CONDITIONS,) or len(set(conditions.tolist())) != N_CONDITIONS:
        raise ValueError("Condition file must contain exactly eight unique labels.")
    if glm_summary.empty or "condition_order" not in glm_summary:
        raise ValueError("All-run GLM summary has no condition_order field.")
    expected_condition_order = "|".join(conditions.tolist())
    if (
        glm_summary["condition_order"].nunique() != 1
        or glm_summary["condition_order"].iloc[0] != expected_condition_order
    ):
        raise ValueError(
            "Beta condition order differs from the GLM summary; "
            "stopping before permutation."
        )

    X = betas.reshape(N_RUNS * N_CONDITIONS, N_VOXELS)
    y = np.tile(conditions, N_RUNS)
    groups = np.repeat(np.arange(N_RUNS), N_CONDITIONS)
    expected_sample_indices = np.arange(N_RUNS * N_CONDITIONS)
    if X.shape != (96, 464) or y.shape != (96,) or groups.shape != (96,):
        raise ValueError(
            f"Unexpected data shapes: X={X.shape}, y={y.shape}, groups={groups.shape}."
        )

    required_prediction_columns = {
        "sample_index",
        "run_id",
        "true_label",
        "svm_predicted_label",
        "svm_correct",
    }
    missing_prediction_columns = required_prediction_columns - set(
        saved_predictions.columns
    )
    if missing_prediction_columns:
        raise ValueError(
            "Saved SVM predictions are missing columns: "
            f"{sorted(missing_prediction_columns)}"
        )
    if len(saved_predictions) != len(y):
        raise ValueError(
            f"Expected 96 saved predictions, got {len(saved_predictions)}."
        )
    if not np.array_equal(
        saved_predictions["sample_index"].to_numpy(dtype=int),
        expected_sample_indices,
    ):
        raise ValueError("Saved SVM predictions are not in the expected sample order.")
    if not np.array_equal(saved_predictions["run_id"].to_numpy(dtype=int), groups):
        raise ValueError("Saved prediction Run IDs do not match the Beta sample groups.")
    if not np.array_equal(saved_predictions["true_label"].astype(str).to_numpy(), y):
        raise ValueError(
            "Saved prediction labels do not match the Beta condition mapping."
        )

    for run_id in range(N_RUNS):
        run_labels = y[groups == run_id]
        if len(run_labels) != N_CONDITIONS or set(run_labels) != set(conditions):
            raise ValueError(
                f"Run {run_id} does not contain each condition exactly once."
            )

    saved_predicted = saved_predictions["svm_predicted_label"].astype(str).to_numpy()
    saved_correct = saved_predictions["svm_correct"].astype(bool).to_numpy()
    if not np.array_equal(saved_correct, y == saved_predicted):
        raise ValueError("Saved SVM correctness flags disagree with their labels.")
    observed_accuracy = float(accuracy_score(y, saved_predicted))
    observed_balanced_accuracy = float(
        balanced_accuracy_score(y, saved_predicted)
    )
    if not np.isclose(observed_accuracy, 73 / 96, rtol=0, atol=1e-12):
        raise ValueError(
            "Saved SVM accuracy differs from the expected 73/96; "
            "stopping before permutation."
        )
    if not np.isclose(
        observed_accuracy, observed_balanced_accuracy, rtol=0, atol=1e-12
    ):
        raise ValueError(
            "Original accuracy and balanced accuracy differ unexpectedly."
        )

    return (
        X,
        y,
        groups,
        saved_predicted,
        observed_accuracy,
        saved_predictions,
    )


def validate_folds(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    folds = list(LeaveOneGroupOut().split(X, y, groups))
    if len(folds) != N_RUNS:
        raise ValueError(f"Expected {N_RUNS} CV folds, got {len(folds)}.")

    for fold_index, (train_indices, test_indices) in enumerate(folds):
        train_runs = np.unique(groups[train_indices])
        test_runs = np.unique(groups[test_indices])
        if (
            len(test_runs) != 1
            or np.intersect1d(train_runs, test_runs).size != 0
            or len(train_indices) != 88
            or len(test_indices) != 8
        ):
            raise ValueError(
                f"Fold {fold_index} is not a complete 88/8 Leave-One-Run-Out split."
            )
        if set(y[train_indices]) != set(y) or set(y[test_indices]) != set(y):
            raise ValueError(
                f"Fold {fold_index} does not contain all eight labels in train/test."
            )
    return folds


def make_model() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LinearSVC(
                    C=SVM_C,
                    dual="auto",
                    max_iter=SVM_MAX_ITER,
                    random_state=SVM_RANDOM_STATE,
                ),
            ),
        ]
    )


def score_one_labeling(
    X: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float]:
    predictions = np.empty(labels.shape, dtype=object)
    predicted_mask = np.zeros(labels.shape, dtype=bool)

    for train_indices, test_indices in folds:
        if predicted_mask[test_indices].any():
            raise RuntimeError("A sample is present in more than one test fold.")
        model = make_model()
        model.fit(X[train_indices], labels[train_indices])
        predictions[test_indices] = model.predict(X[test_indices])
        predicted_mask[test_indices] = True

    if not predicted_mask.all():
        raise RuntimeError("Not every sample received an out-of-fold prediction.")
    accuracy = float(accuracy_score(labels, predictions))
    balanced_accuracy = float(balanced_accuracy_score(labels, predictions))
    return accuracy, balanced_accuracy


def write_summary(
    original_accuracy: float,
    permutation_results: pd.DataFrame,
    observed_predictions: pd.DataFrame,
) -> tuple[str, dict[str, float | int]]:
    accuracies = permutation_results["accuracy"].to_numpy(dtype=float)
    extreme_count = int(np.count_nonzero(accuracies >= original_accuracy))
    monte_carlo_p = (1 + extreme_count) / (N_PERMUTATIONS + 1)
    stats = {
        "mean": float(np.mean(accuracies)),
        "std": float(np.std(accuracies, ddof=1)),
        "median": float(np.median(accuracies)),
        "q95": float(np.quantile(accuracies, 0.95)),
        "q99": float(np.quantile(accuracies, 0.99)),
        "extreme_count": extreme_count,
        "p_value": float(monte_carlo_p),
        "min": float(np.min(accuracies)),
        "max": float(np.max(accuracies)),
    }
    if not np.array_equal(
        permutation_results["accuracy"].to_numpy(),
        permutation_results["balanced_accuracy"].to_numpy(),
    ):
        raise RuntimeError(
            "Accuracy and balanced accuracy differ in permutation results."
        )

    minimum_p_note = (
        "本次没有置换准确率达到或超过原始准确率，因此 p 值为当前 10,000 次模拟下的最小可报告值 1/10001。"
        if extreme_count == 0
        else ""
    )
    return minimum_p_note, stats


def save_distribution_plot(
    accuracies: np.ndarray,
    original_accuracy: float,
    q95: float,
    q99: float,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.hist(accuracies, bins=40, color="#4C78A8", edgecolor="white", alpha=0.9)
    axis.axvline(
        original_accuracy,
        color="#E45756",
        linestyle="-",
        linewidth=2.5,
        label=f"Original accuracy = {original_accuracy:.4f}",
    )
    axis.axvline(
        q95,
        color="#F2CF5B",
        linestyle="--",
        linewidth=2,
        label=f"Permutation 95th percentile = {q95:.4f}",
    )
    axis.axvline(
        q99,
        color="#72B7B2",
        linestyle=":",
        linewidth=2.5,
        label=f"Permutation 99th percentile = {q99:.4f}",
    )
    axis.set(
        xlabel="Accuracy",
        ylabel="Count",
        title="Within-Run label permutation null distribution",
    )
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(FIGURE_PATH, dpi=180, bbox_inches="tight")
    plt.close(figure)


def markdown_table(headers: tuple[str, ...], rows: list[tuple[object, ...]]) -> str:
    header = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rows
    ]
    return "\n".join((header, separator, *body))


def main() -> None:
    existing_outputs = [path for path in OUTPUT_PATHS if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing permutation outputs: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    X, y, groups, _, observed_accuracy, observed_predictions = load_inputs()
    folds = validate_folds(X, y, groups)

    print(
        f"Validated X={X.shape}, y={y.shape}, groups={groups.shape}; "
        f"original accuracy={observed_accuracy:.6f}."
    )
    print(
        f"Starting {N_PERMUTATIONS:,} independent within-Run permutations "
        f"(seed={PERMUTATION_RANDOM_SEED})."
    )

    rng = np.random.default_rng(PERMUTATION_RANDOM_SEED)
    permutation_rows = []
    for permutation_id in range(1, N_PERMUTATIONS + 1):
        permuted_y = y.copy()
        for run_id in range(N_RUNS):
            run_mask = groups == run_id
            permuted_y[run_mask] = rng.permutation(y[run_mask])
            if set(permuted_y[run_mask]) != set(y[run_mask]):
                raise RuntimeError(
                    f"Permutation {permutation_id}, Run {run_id} "
                    "did not preserve all eight labels."
                )

        accuracy, balanced_accuracy = score_one_labeling(
            X,
            permuted_y,
            groups,
            folds,
        )
        if not np.isclose(accuracy, balanced_accuracy, rtol=0, atol=1e-12):
            raise RuntimeError(
                f"Permutation {permutation_id}: accuracy and balanced "
                "accuracy are not equal."
            )
        permutation_rows.append(
            {
                "permutation_id": permutation_id,
                "accuracy": accuracy,
                "balanced_accuracy": balanced_accuracy,
            }
        )
        if permutation_id % 1000 == 0:
            print(f"Completed {permutation_id:,}/{N_PERMUTATIONS:,} permutations.")

    permutation_results = pd.DataFrame(permutation_rows)
    if len(permutation_results) != N_PERMUTATIONS:
        raise RuntimeError(
            f"Expected {N_PERMUTATIONS} results, got {len(permutation_results)}."
        )

    minimum_p_note, stats = write_summary(
        observed_accuracy,
        permutation_results,
        observed_predictions,
    )
    existing_outputs = [path for path in OUTPUT_PATHS if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite outputs that appeared during analysis: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    observed_correct = int(observed_predictions["svm_correct"].sum())
    permutation_results.to_csv(RESULTS_PATH, index=False, float_format="%.8f")
    save_distribution_plot(
        permutation_results["accuracy"].to_numpy(),
        observed_accuracy,
        stats["q95"],
        stats["q99"],
    )

    p_value_text = f"{stats['p_value']:.8f}"
    if stats["extreme_count"] == 0:
        p_value_text += " (1/10001)"
    balanced_equal = bool(
        np.array_equal(
            permutation_results["accuracy"].to_numpy(),
            permutation_results["balanced_accuracy"].to_numpy(),
        )
    )
    summary = f"""# Run 内标签置换检验：跨 Run 类别 SVM

## 研究问题与检验类型

问题是：在当前方案下，观察到的跨 Run 类别准确率是否高于 Run 内随机重新分配类别标签时的准确率。本分析是基于**Run 内标签可交换性假设的条件 Monte Carlo 置换检验**，不代表该交换性已由 Haxby 原始实验随机化程序证明。

## 原始 SVM 流程核查

- Beta 输入 `{BETAS_PATH.name}`，shape `(12, 8, 464)`；按 Run-major、类别-major 展开为 `X=(96, 464)`。
- 标签 `y` 使用 GLM 已存类别顺序，每 Run 8 类各一次；`groups` 标记 12 个 Run。
- 原分类结果来自保存的 out-of-fold 预测，准确率为 **{observed_correct}/96 = {observed_accuracy:.6f} ({observed_accuracy:.2%})**；由原预测计算的 Balanced Accuracy 也为 {observed_accuracy:.6f}。
- 原分析使用 Leave-One-Run-Out：12 折，每折 88 个训练样本、留出完整 Run 的 8 个测试样本。
- `StandardScaler` 与 `LinearSVC(C={SVM_C:g}, dual='auto', random_state={SVM_RANDOM_STATE})` 位于同一 Pipeline；标准化在每折只使用训练样本拟合。复核代码未发现测试 Run 进入训练/标准化拟合的路径。

## 置换实现

- 共进行 **{N_PERMUTATIONS:,}** 次 Monte Carlo 置换，NumPy 随机种子为 `{PERMUTATION_RANDOM_SEED}`。
- 每次保持 `X`、Beta 样本顺序及 Run 分组不变；对每个 Run 的 8 个现有类别标签独立随机排列，所以每个 Run 仍恰好包含每类一次。
- 每一次置换都重新执行完整 12 折 Leave-One-Run-Out；每折重新拟合训练折内的 `StandardScaler` 并重新训练固定参数的 LinearSVC。没有复用原始拟合模型，没有用全数据预拟合标准化器，也没有进行调参。
- 每次置换 Overall Accuracy 与 Balanced Accuracy 相等：每个 Run 的测试集和全数据均保持 8 类等量支持（各 12 个）。本程序逐次检查了这一点。

## 置换分布和单侧检验

| 指标 | 结果 |
|---|---:|
| 原始准确率 | {observed_accuracy:.6f} ({observed_accuracy:.2%}) |
| 置换次数 | {N_PERMUTATIONS:,} |
| 置换准确率均值 | {stats['mean']:.6f} |
| 置换准确率标准差（样本 SD） | {stats['std']:.6f} |
| 置换准确率中位数 | {stats['median']:.6f} |
| 置换准确率 95% 分位数 | {stats['q95']:.6f} |
| 置换准确率 99% 分位数 | {stats['q99']:.6f} |
| 置换准确率范围 | {stats['min']:.6f}–{stats['max']:.6f} |
| 准确率与 Balanced Accuracy 每次均相等 | {'是' if balanced_equal else '否'} |
| 准确率 ≥ 原始准确率的置换次数 | {stats['extreme_count']} |
| Monte Carlo 单侧 p 值 | {p_value_text} |

使用公式：

`p = (1 + 极端置换次数) / (置换次数 + 1)`

{minimum_p_note}

直观上，置换分布表示：如果在每个 Run 内类别标签与各 Beta 模式的对应关系可以自由交换，而 Run 结构保持不变，固定分类流程通常能得到怎样的准确率。原始准确率相对于该分布的位置由上面的分位数、极端次数和直方图展示。

## 如何解释结果，以及不能解释什么

1. **我们打乱了什么？** 每个 Run 内的 8 个类别标签与 8 个固定 Beta 样本之间的对应关系；各 Run 独立打乱。
2. **为什么不打乱 Beta？** Beta 是观测到的特征数据。该检验构造的是“标签与模式无对应关系”的零分布，保留特征及其 Run 结构，只随机化标签对应关系；打乱 Beta 会改变不同的统计对象。
3. **10,000 次准确率代表什么？** 它们是 10,000 个随机标签配置在同一完整交叉验证流程下产生的 Monte Carlo 零分布，不是 10,000 个新的被试或独立实验。
4. **p 值支持什么？** 它量化在所采用的 Run 内自由置换方案下，随机标签配置得到不低于观察准确率的比例（加有限模拟修正）。只有在置换单位可交换等假设成立时，才能据此评价观察表现相对该条件零分布的极端程度。
5. **仍不能确认什么？** 目前没有原始实验随机化程序或刺激呈现日志，无法确认实验是否允许每个 Run 全部 `8!` 种标签排列，或它们是否等概率。因此本 p 值不能被解释为已被原实验随机化机制完全验证的精确检验。

之前的诊断显示 Beta 模式可能包含时间位置相关信息，且类别—序位频数不完全均衡。这里保留了 Beta，因此时间位置模式仍在特征中；同时 Run 内标签置换会破坏类别与其实际位置的对应。若真实随机化方案对顺序有限制，或 Beta 的位置效应与类别顺序产生依赖，这种自由置换零分布的适用性就需要重新评估。**不能因为 p 值小就忽略这些问题；也不能仅凭本检验确认 Run 内自由置换合法。**

## 文件

- 每次置换的准确率：`within_run_permutation_results.csv`
- 分布图：`within_run_permutation_distribution.png`
"""
    SUMMARY_PATH.write_text(summary, encoding="utf-8")

    print(f"Original accuracy: {observed_accuracy:.6f} ({observed_accuracy:.2%})")
    print(f"Permutation mean (SD): {stats['mean']:.6f} ({stats['std']:.6f})")
    print(f"Median: {stats['median']:.6f}")
    print(f"95th percentile: {stats['q95']:.6f}")
    print(f"99th percentile: {stats['q99']:.6f}")
    print(f"Extreme permutations: {stats['extreme_count']}/{N_PERMUTATIONS}")
    print(f"Monte Carlo p-value: {p_value_text}")
    print(f"Results: {RESULTS_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print(f"Distribution plot: {FIGURE_PATH}")


if __name__ == "__main__":
    main()
