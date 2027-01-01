from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


PROJECT_DIR = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = Path(__file__).resolve().parent
BETA_PATH = PROJECT_DIR / "outputs" / "haxby_subject2_betas_all_runs.npy"
RUN_ORDER_PATH = ANALYSIS_DIR / "run_order_comparison.csv"
BLOCKS_PATH = ANALYSIS_DIR / "run_block_sequences.csv"

N_RUNS = 12
N_POSITIONS = 8
N_VOXELS = 464
POSITIONS = np.arange(1, N_POSITIONS + 1)
CONDITIONS = (
    "bottle",
    "cat",
    "chair",
    "face",
    "house",
    "scissors",
    "scrambledpix",
    "shoe",
)
RANDOM_ACCURACY = 1 / N_POSITIONS
SVM_C = 1.0

PREDICTIONS_PATH = ANALYSIS_DIR / "beta_position_classification_results.csv"
CONFUSION_PATH = ANALYSIS_DIR / "beta_position_confusion_matrix.csv"
REPORT_PATH = ANALYSIS_DIR / "beta_position_classification.md"
CONFUSION_FIGURE_PATH = ANALYSIS_DIR / "beta_position_confusion_matrix.png"
ACCURACY_FIGURE_PATH = ANALYSIS_DIR / "beta_position_classification_accuracy.png"
PREDICTION_FIGURE_PATH = ANALYSIS_DIR / "beta_position_prediction_comparison.png"
OUTPUT_PATHS = (
    PREDICTIONS_PATH,
    CONFUSION_PATH,
    REPORT_PATH,
    CONFUSION_FIGURE_PATH,
    ACCURACY_FIGURE_PATH,
    PREDICTION_FIGURE_PATH,
)


def load_and_validate_inputs() -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    for path in (BETA_PATH, RUN_ORDER_PATH, BLOCKS_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required existing input is missing: {path}")

    betas = np.load(BETA_PATH, allow_pickle=False)
    if betas.shape != (N_RUNS, N_POSITIONS, N_VOXELS):
        raise ValueError(
            f"Expected Beta shape {(N_RUNS, N_POSITIONS, N_VOXELS)}, "
            f"got {betas.shape}; stopping rather than guessing the mapping."
        )
    if not np.isfinite(betas).all():
        raise ValueError("Beta matrix contains NaN or Inf values.")

    run_order = pd.read_csv(RUN_ORDER_PATH)
    required_order_columns = {
        "run_id",
        "stimulus_order",
        *(f"condition_at_position_{position}" for position in POSITIONS),
        *(f"position_{position}_start_volume_run_1based" for position in POSITIONS),
        *(f"position_{position}_start_time_s" for position in POSITIONS),
    }
    missing_order_columns = required_order_columns - set(run_order.columns)
    if missing_order_columns:
        raise ValueError(
            f"Run order file is missing required columns: {sorted(missing_order_columns)}"
        )
    run_order["run_id"] = pd.to_numeric(run_order["run_id"], errors="raise").astype(int)
    run_order = run_order.sort_values("run_id").reset_index(drop=True)
    expected_runs = np.arange(N_RUNS)
    if not np.array_equal(run_order["run_id"].to_numpy(), expected_runs):
        raise ValueError(
            "Run order file must contain each Run ID 0 through 11 exactly once."
        )

    for row in run_order.itertuples(index=False):
        position_conditions = [
            getattr(row, f"condition_at_position_{position}")
            for position in POSITIONS
        ]
        parsed_order = str(row.stimulus_order).split(" > ")
        if parsed_order != position_conditions:
            raise ValueError(
                f"Run {row.run_id}: stimulus_order and position columns disagree."
            )
        if len(position_conditions) != N_POSITIONS or set(position_conditions) != set(
            CONDITIONS
        ):
            raise ValueError(
                f"Run {row.run_id}: expected each of the eight categories exactly once."
            )

    blocks = pd.read_csv(BLOCKS_PATH)
    required_block_columns = {
        "run_id",
        "block_number",
        "condition_label",
        "block_type",
        "start_volume_run_1based",
        "start_time_run_s",
    }
    missing_block_columns = required_block_columns - set(blocks.columns)
    if missing_block_columns:
        raise ValueError(
            f"Block file is missing required columns: {sorted(missing_block_columns)}"
        )
    blocks["run_id"] = pd.to_numeric(blocks["run_id"], errors="raise").astype(int)
    stimulus_blocks = blocks.loc[blocks["block_type"] == "stimulus"].copy()
    if len(stimulus_blocks) != N_RUNS * N_POSITIONS:
        raise ValueError(
            f"Expected {N_RUNS * N_POSITIONS} stimulus blocks, "
            f"found {len(stimulus_blocks)}."
        )

    for run_id in expected_runs:
        run_blocks = stimulus_blocks.loc[stimulus_blocks["run_id"] == run_id].sort_values(
            "start_volume_run_1based"
        )
        if len(run_blocks) != N_POSITIONS:
            raise ValueError(
                f"Run {run_id}: expected {N_POSITIONS} stimulus blocks, "
                f"found {len(run_blocks)}."
            )
        order_row = run_order.loc[run_order["run_id"] == run_id].iloc[0]
        actual_conditions = run_blocks["condition_label"].tolist()
        expected_conditions = [
            order_row[f"condition_at_position_{position}"]
            for position in POSITIONS
        ]
        if actual_conditions != expected_conditions:
            raise ValueError(
                f"Run {run_id}: block sequence does not match run_order_comparison.csv."
            )
        actual_starts = run_blocks["start_volume_run_1based"].to_numpy(dtype=int)
        expected_starts = np.array(
            [
                order_row[f"position_{position}_start_volume_run_1based"]
                for position in POSITIONS
            ],
            dtype=int,
        )
        if not np.array_equal(actual_starts, expected_starts):
            raise ValueError(
                f"Run {run_id}: stimulus block start volumes do not match "
                "run_order_comparison.csv."
            )

    return betas, run_order, stimulus_blocks


def build_samples(
    betas: np.ndarray,
    run_order: pd.DataFrame,
    stimulus_blocks: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    condition_indices = {condition: index for index, condition in enumerate(CONDITIONS)}
    block_lookup = {
        (int(row.run_id), row.condition_label): row
        for row in stimulus_blocks.itertuples(index=False)
    }
    sample_features = []
    sample_positions = []
    sample_groups = []
    sample_rows = []

    for run_row in run_order.itertuples(index=False):
        run_id = int(run_row.run_id)
        for position in POSITIONS:
            condition = getattr(run_row, f"condition_at_position_{position}")
            block = block_lookup[(run_id, condition)]
            sample_features.append(betas[run_id, condition_indices[condition], :])
            sample_positions.append(position)
            sample_groups.append(run_id)
            sample_rows.append(
                {
                    "run_id": run_id,
                    "category": condition,
                    "true_position": int(position),
                    "start_volume_run_1based": int(block.start_volume_run_1based),
                    "start_time_run_s": float(block.start_time_run_s),
                    "beta_row_index": condition_indices[condition],
                }
            )

    X = np.asarray(sample_features, dtype=np.float64)
    y = np.asarray(sample_positions, dtype=int)
    groups = np.asarray(sample_groups, dtype=int)
    sample_metadata = pd.DataFrame(sample_rows)
    if X.shape != (N_RUNS * N_POSITIONS, N_VOXELS):
        raise ValueError(f"Unexpected feature matrix shape: {X.shape}.")
    if y.shape != (N_RUNS * N_POSITIONS,) or groups.shape != y.shape:
        raise ValueError("Unexpected label or Run group vector shape.")
    if not np.array_equal(np.unique(y), POSITIONS):
        raise ValueError("Position labels must contain exactly integers 1 through 8.")
    if not np.array_equal(np.unique(groups), np.arange(N_RUNS)):
        raise ValueError("Run groups must contain exactly IDs 0 through 11.")
    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains NaN or Inf values.")
    return X, y, groups, sample_metadata


def run_cross_validation(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    predictions = np.full(y.shape, -1, dtype=int)
    test_run_ids = np.full(y.shape, -1, dtype=int)
    splitter = LeaveOneGroupOut()
    fold_count = 0

    for train_indices, test_indices in splitter.split(X, y, groups):
        train_runs = np.unique(groups[train_indices])
        test_runs = np.unique(groups[test_indices])
        if len(test_runs) != 1 or np.intersect1d(train_runs, test_runs).size:
            raise RuntimeError("Leave-One-Run-Out fold has an invalid Run split.")
        if len(test_indices) != N_POSITIONS:
            raise RuntimeError(
                f"Held-out Run should have {N_POSITIONS} samples, got {len(test_indices)}."
            )

        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LinearSVC(C=SVM_C, max_iter=10000, random_state=0),
                ),
            ]
        )
        model.fit(X[train_indices], y[train_indices])
        predictions[test_indices] = model.predict(X[test_indices])
        test_run_ids[test_indices] = int(test_runs[0])
        fold_count += 1

    if fold_count != N_RUNS:
        raise RuntimeError(f"Expected {N_RUNS} folds, completed {fold_count}.")
    if np.any(predictions < 0) or not np.array_equal(test_run_ids, groups):
        raise RuntimeError("Some samples were not predicted exactly once in their held-out Run.")
    return predictions, test_run_ids


def make_figures(
    matrix: np.ndarray,
    results: pd.DataFrame,
    run_accuracy: pd.DataFrame,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, cmap="Blues", interpolation="nearest")
    axis.set(
        xticks=np.arange(N_POSITIONS),
        yticks=np.arange(N_POSITIONS),
        xticklabels=POSITIONS,
        yticklabels=POSITIONS,
        xlabel="Predicted block position",
        ylabel="True block position",
        title="Beta-pattern prediction of block position",
    )
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(N_POSITIONS):
        for column in range(N_POSITIONS):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.colorbar(image, ax=axis, label="Number of held-out samples")
    figure.tight_layout()
    figure.savefig(CONFUSION_FIGURE_PATH, dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.bar(
        run_accuracy["run_id"].astype(str),
        run_accuracy["accuracy"],
        color="#4C78A8",
    )
    axis.axhline(
        RANDOM_ACCURACY,
        color="#E45756",
        linestyle="--",
        label="8-class random reference (12.5%)",
    )
    axis.set(
        xlabel="Held-out Run",
        ylabel="Accuracy",
        ylim=(0, 1),
        title="Leave-One-Run-Out accuracy by held-out Run",
    )
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(ACCURACY_FIGURE_PATH, dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 7))
    run_offsets = {
        run_id: offset
        for run_id, offset in zip(
            range(N_RUNS), np.linspace(-0.22, 0.22, N_RUNS)
        )
    }
    x_values = results["true_position"].to_numpy(dtype=float) + results[
        "run_id"
    ].map(run_offsets).to_numpy()
    scatter = axis.scatter(
        x_values,
        results["predicted_position"],
        c=results["run_id"],
        cmap="turbo",
        s=45,
        alpha=0.8,
        edgecolors="white",
        linewidths=0.35,
    )
    axis.plot([1, 8], [1, 8], color="black", linestyle="--", linewidth=1)
    axis.set(
        xticks=POSITIONS,
        yticks=POSITIONS,
        xlim=(0.5, 8.5),
        ylim=(0.5, 8.5),
        xlabel="True block position",
        ylabel="Predicted block position",
        title="True and predicted positions for all held-out samples",
    )
    figure.colorbar(scatter, ax=axis, label="Held-out Run ID")
    figure.tight_layout()
    figure.savefig(PREDICTION_FIGURE_PATH, dpi=180)
    plt.close(figure)


def markdown_table(headers: tuple[str, ...], rows: list[tuple[object, ...]]) -> str:
    header_row = "| " + " | ".join(headers) + " |"
    separator_row = "| " + " | ".join("---" for _ in headers) + " |"
    body_rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rows
    ]
    return "\n".join((header_row, separator_row, *body_rows))


def build_report(
    results: pd.DataFrame,
    confusion: pd.DataFrame,
    accuracy: float,
    balanced_accuracy: float,
    run_accuracy: pd.DataFrame,
) -> str:
    position_recall = np.diag(confusion.to_numpy()) / confusion.to_numpy().sum(axis=1)
    easiest = [
        int(position)
        for position, recall in zip(POSITIONS, position_recall)
        if recall == position_recall.max()
    ]
    hardest = [
        int(position)
        for position, recall in zip(POSITIONS, position_recall)
        if recall == position_recall.min()
    ]
    confusion_pairs = []
    matrix_values = confusion.to_numpy()
    for true_index, predicted_index in zip(*np.where(~np.eye(N_POSITIONS, dtype=bool))):
        count = int(matrix_values[true_index, predicted_index])
        if count:
            confusion_pairs.append(
                (count, true_index + 1, predicted_index + 1)
            )
    confusion_pairs.sort(reverse=True)
    top_confusions = (
        "; ".join(
            f"真实第 {true_pos} 位 → 预测第 {pred_pos} 位（{count} 次）"
            for count, true_pos, pred_pos in confusion_pairs[:5]
        )
        if confusion_pairs
        else "未观察到错误分类。"
    )

    run_table = markdown_table(
        ("Run", "Accuracy"),
        [
            (int(row.run_id), f"{row.accuracy:.3f}")
            for row in run_accuracy.itertuples(index=False)
        ],
    )
    position_table = markdown_table(
        ("真实序位", "正确预测数", "召回率"),
        [
            (int(position), int(matrix_values[index, index]), f"{position_recall[index]:.3f}")
            for index, position in enumerate(POSITIONS)
        ],
    )
    confusion_table = markdown_table(
        ("真实\\预测", *(str(position) for position in POSITIONS)),
        [
            (str(position), *(int(value) for value in matrix_values[index]))
            for index, position in enumerate(POSITIONS)
        ],
    )
    run_mean = float(run_accuracy["accuracy"].mean())
    run_sd = float(run_accuracy["accuracy"].std(ddof=1))
    run_min = float(run_accuracy["accuracy"].min())
    run_max = float(run_accuracy["accuracy"].max())
    observed_relation = (
        "明显高于" if accuracy > RANDOM_ACCURACY else "未高于"
    )

    return f"""# Beta 模式跨 Run 预测刺激 block 序位

## 直观结论

模型在完全留出的 Run 上正确预测 **{accuracy:.1%}** 的刺激 block 序位，Balanced Accuracy 为 **{balanced_accuracy:.1%}**。8 分类的随机准确率参考为 **12.5%**，本次观察准确率{observed_relation}该参考值。这个参考值不是显著性检验，也没有据此计算置换检验 p 值。

真实序位中，最容易预测的是第 {", ".join(map(str, easiest))} 位（召回率 {position_recall.max():.1%}）；最难预测的是第 {", ".join(map(str, hardest))} 位（召回率 {position_recall.min():.1%}）。最常见的错误方向：{top_confusions}

## 数据和映射核验

- 数据来自项目已有的 `outputs/haxby_subject2_betas_all_runs.npy`，没有重新下载或修改数据。
- Beta 矩阵实际形状为 `(12, 8, 464)`；构造出的 `X` 为 `(96, 464)`，`y` 为 `(96,)`，Run groups 为 `(96,)`。
- Beta 的类别轴使用 GLM 固定类别顺序：{", ".join(CONDITIONS)}。真实标签 `y` 是 1–8 的刺激 block 序位，不是图片类别。
- 序位映射来自 `run_order_comparison.csv`；并逐 Run 与 `run_block_sequences.csv` 中按起始 volume 排序的 8 个刺激 block 及其起始 volume 交叉核对。核验不一致时脚本会停止，不会猜测映射。
- block 时间来自 volume 级标签的分析记录，不应解释为精确的原始刺激呈现时间戳。

## 训练与验证

使用固定参数 `LinearSVC(C={SVM_C:g}, max_iter=10000)`。Leave-One-Run-Out 共训练 {N_RUNS} 次，每次以 11 个 Run 训练、完整留出 1 个 Run 测试。`StandardScaler` 与 `LinearSVC` 位于同一个 sklearn `Pipeline` 中，因此每折标准化参数只由该折训练 Run 拟合；测试 Run 不参与预处理拟合或模型训练。没有全数据调参。

| 指标 | 结果 |
|---|---:|
| Overall Accuracy | {accuracy:.4f} ({accuracy:.1%}) |
| Balanced Accuracy | {balanced_accuracy:.4f} ({balanced_accuracy:.1%}) |
| 8 分类随机准确率参考 | {RANDOM_ACCURACY:.4f} (12.5%) |
| Run 准确率均值 ± 标准差 | {run_mean:.3f} ± {run_sd:.3f} |
| Run 准确率范围 | {run_min:.3f}–{run_max:.3f} |

## 各 Run 的预测表现

{run_table}

每 Run 只有 8 个样本，单个预测会使该 Run 的准确率改变 12.5 个百分点。Run 间差异应谨慎描述；这里不是 12 个独立受试者的群体推断。

## 各序位及混淆

{position_table}

混淆矩阵行是真实序位、列是预测序位：

{confusion_table}

## 图表

- 混淆矩阵：`beta_position_confusion_matrix.png`
- 各 Run 准确率：`beta_position_classification_accuracy.png`
- 真实与预测序位：`beta_position_prediction_comparison.png`

## 对研究问题的解释与限制

如果跨 Run 准确率明显超过 12.5%，这说明 Beta 模式中可能包含能够跨 Run 泛化的时间位置线索，值得进一步检验这些线索是否会影响类别分类。若准确率接近随机参考，也不能证明 Beta 完全不受时间位置影响；位置线索可能较弱、非线性、与 Run 有关，或被当前固定模型遗漏。

无论本结果如何，都**不能单独判断 Run 内 Beta 标签自由置换是否合法**。可交换性仍需结合原始实验随机化机制、刺激呈现日志和统计零假设判断。模型的分类表现是辅助诊断，不是置换方案的合法性证明。

本分析是单个被试、12 个 Run 的探索性预测；96 个 Beta 样本不是 96 个独立被试。它也没有检验显著性，没有建立时间位置与类别之间因果关系，不能证明具体的时间线索机制。
"""


def main() -> None:
    existing_outputs = [path for path in OUTPUT_PATHS if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing analysis outputs: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    betas, run_order, stimulus_blocks = load_and_validate_inputs()
    X, y, groups, sample_metadata = build_samples(betas, run_order, stimulus_blocks)
    predictions, test_run_ids = run_cross_validation(X, y, groups)

    results = sample_metadata.copy()
    results["predicted_position"] = predictions
    results["correct"] = results["true_position"] == predictions
    results["test_run"] = test_run_ids
    run_accuracy = (
        results.groupby("run_id", as_index=False)["correct"]
        .mean()
        .rename(columns={"correct": "accuracy"})
    )
    results["test_run_accuracy"] = results["run_id"].map(
        run_accuracy.set_index("run_id")["accuracy"]
    )

    accuracy = float(accuracy_score(y, predictions))
    balanced_accuracy = float(balanced_accuracy_score(y, predictions))
    matrix = confusion_matrix(y, predictions, labels=POSITIONS)
    confusion = pd.DataFrame(
        matrix,
        index=[f"true_position_{position}" for position in POSITIONS],
        columns=[f"predicted_position_{position}" for position in POSITIONS],
    )

    # Recheck before writing so a newly appeared output is never overwritten.
    existing_outputs = [path for path in OUTPUT_PATHS if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite outputs that appeared during analysis: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    report = build_report(
        results,
        confusion,
        accuracy,
        balanced_accuracy,
        run_accuracy,
    )
    results.to_csv(PREDICTIONS_PATH, index=False, float_format="%.8g")
    confusion.to_csv(CONFUSION_PATH, index_label="true_position")
    make_figures(matrix, results, run_accuracy)
    REPORT_PATH.write_text(report, encoding="utf-8")

    print(f"Validated inputs: Beta shape={betas.shape}, samples={X.shape}")
    print(f"Cross-validation: {N_RUNS} Leave-One-Run-Out folds")
    print(f"Overall Accuracy: {accuracy:.4f} ({accuracy:.1%})")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f} ({balanced_accuracy:.1%})")
    print(f"8-class random accuracy reference: {RANDOM_ACCURACY:.1%}")
    print(
        "Run accuracies: "
        + ", ".join(
            f"Run {int(row.run_id)}={row.accuracy:.1%}"
            for row in run_accuracy.itertuples(index=False)
        )
    )
    print("Confusion matrix (rows=true positions, columns=predicted positions):")
    print(confusion.to_string())
    print("Generated files:")
    for path in (*OUTPUT_PATHS,):
        print(f"  {path}")


if __name__ == "__main__":
    main()
