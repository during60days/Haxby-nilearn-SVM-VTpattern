from __future__ import annotations

import argparse
import hashlib
import os
import re
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits


PROJECT_DIR = Path(__file__).resolve().parents[3]
ANALYSIS_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
CHECKPOINT_DIR = ANALYSIS_DIR / "checkpoint"
LOG_PATH = ANALYSIS_DIR / "execution_log.txt"

BETAS_PATH = OUTPUT_DIR / "haxby_subject2_betas_all_runs.npy"
CONDITIONS_PATH = OUTPUT_DIR / "haxby_run0_beta_conditions.txt"
GLM_SUMMARY_PATH = OUTPUT_DIR / "haxby_subject2_glm_all_runs_summary.csv"
ORIGINAL_PREDICTIONS_PATH = OUTPUT_DIR / "haxby_subject2_svm_predictions.csv"

RESULTS_PATH = ANALYSIS_DIR / "permutation_results.csv"
SUMMARY_PATH = ANALYSIS_DIR / "permutation_summary.md"
FIGURE_PATH = ANALYSIS_DIR / "permutation_distribution.png"

N_RUNS = 12
N_CONDITIONS = 8
N_VOXELS = 464
N_SAMPLES = N_RUNS * N_CONDITIONS
N_PERMUTATIONS = 10_000
N_WORKERS = 4
BATCH_SIZE = 100
BENCHMARK_PERMUTATIONS = 100
MASTER_SEED = 20270101
SVM_C = 1.0
SVM_RANDOM_STATE = 0
SVM_MAX_ITER = 10_000
CONFIG_ID = "haxby_s2_within_run_shuffle_loro_scaler_linearsvc_c1_v1"
RESULT_COLUMNS = (
    "permutation_id",
    "accuracy",
    "balanced_accuracy",
    "master_seed",
    "config_id",
    "label_digest",
    "record_digest",
)


def timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log_event(message: str) -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(f"[{timestamp()}] {message}\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(message, flush=True)


def output_guard() -> None:
    if RESULTS_PATH.exists() or SUMMARY_PATH.exists() or FIGURE_PATH.exists():
        existing = [
            path.name
            for path in (RESULTS_PATH, SUMMARY_PATH, FIGURE_PATH)
            if path.exists()
        ]
        raise FileExistsError(
            "Refusing to overwrite completed output files: " + ", ".join(existing)
        )


def load_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    required = (
        BETAS_PATH,
        CONDITIONS_PATH,
        GLM_SUMMARY_PATH,
        ORIGINAL_PREDICTIONS_PATH,
    )
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required input files are missing: " + ", ".join(str(path) for path in missing)
        )

    betas = np.load(BETAS_PATH, allow_pickle=False)
    conditions = np.asarray(
        CONDITIONS_PATH.read_text(encoding="utf-8").splitlines(),
        dtype=object,
    )
    glm_summary = pd.read_csv(GLM_SUMMARY_PATH)
    predictions = pd.read_csv(ORIGINAL_PREDICTIONS_PATH)

    if betas.shape != (N_RUNS, N_CONDITIONS, N_VOXELS):
        raise ValueError(
            f"Expected Beta shape {(N_RUNS, N_CONDITIONS, N_VOXELS)}, "
            f"got {betas.shape}."
        )
    if not np.isfinite(betas).all():
        raise ValueError("Beta data contains NaN or Inf.")
    if conditions.shape != (N_CONDITIONS,) or len(set(conditions)) != N_CONDITIONS:
        raise ValueError("Expected eight unique class labels.")
    expected_order = "|".join(conditions.tolist())
    if (
        glm_summary.empty
        or glm_summary["condition_order"].nunique() != 1
        or glm_summary["condition_order"].iloc[0] != expected_order
    ):
        raise ValueError("Beta class order does not match the GLM summary.")

    X = betas.reshape(N_SAMPLES, N_VOXELS)
    y = np.tile(conditions, N_RUNS)
    groups = np.repeat(np.arange(N_RUNS), N_CONDITIONS)
    if X.shape != (96, 464) or y.shape != (96,) or groups.shape != (96,):
        raise ValueError(f"Unexpected X/y/groups shapes: {X.shape}/{y.shape}/{groups.shape}.")
    required_prediction_columns = {
        "sample_index",
        "run_id",
        "true_label",
        "svm_predicted_label",
        "svm_correct",
    }
    if not required_prediction_columns.issubset(predictions.columns):
        raise ValueError("Original SVM prediction file has unexpected columns.")
    if len(predictions) != N_SAMPLES:
        raise ValueError(f"Expected {N_SAMPLES} saved predictions.")
    if not np.array_equal(predictions["sample_index"].to_numpy(dtype=int), np.arange(N_SAMPLES)):
        raise ValueError("Original prediction sample indices are not in expected order.")
    if not np.array_equal(predictions["run_id"].to_numpy(dtype=int), groups):
        raise ValueError("Original SVM Run mapping differs from Beta groups.")
    if not np.array_equal(predictions["true_label"].astype(str).to_numpy(), y):
        raise ValueError("Original SVM labels differ from Beta condition mapping.")
    for run_id in range(N_RUNS):
        run_labels = y[groups == run_id]
        if len(run_labels) != N_CONDITIONS or set(run_labels) != set(conditions):
            raise ValueError(f"Run {run_id} does not contain each class once.")

    original_prediction = predictions["svm_predicted_label"].astype(str).to_numpy()
    original_accuracy = float(accuracy_score(y, original_prediction))
    saved_correct = predictions["svm_correct"].astype(bool).to_numpy()
    if not np.array_equal(saved_correct, original_prediction == y):
        raise ValueError("Original SVM correctness flags are inconsistent.")
    if not np.isclose(original_accuracy, 73 / 96, rtol=0, atol=1e-12):
        raise ValueError(
            f"Expected original accuracy 73/96, got {original_accuracy:.12f}."
        )
    if not np.isclose(
        original_accuracy,
        balanced_accuracy_score(y, original_prediction),
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("Original accuracy and balanced accuracy differ.")
    return X, y, groups, original_accuracy


def make_folds(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    folds = list(LeaveOneGroupOut().split(X, y, groups))
    if len(folds) != N_RUNS:
        raise ValueError(f"Expected {N_RUNS} Leave-One-Run-Out folds.")
    for train_indices, test_indices in folds:
        train_runs = np.unique(groups[train_indices])
        test_runs = np.unique(groups[test_indices])
        if (
            len(train_indices) != 88
            or len(test_indices) != 8
            or len(test_runs) != 1
            or np.intersect1d(train_runs, test_runs).size
            or set(y[train_indices]) != set(y)
            or set(y[test_indices]) != set(y)
        ):
            raise ValueError("Invalid Leave-One-Run-Out split.")
    return folds


def labels_for_permutation(
    permutation_id: int,
    y: np.ndarray,
    groups: np.ndarray,
) -> np.ndarray:
    rng = np.random.default_rng(
        np.random.SeedSequence([MASTER_SEED, int(permutation_id)])
    )
    permuted_y = y.copy()
    for run_id in range(N_RUNS):
        run_mask = groups == run_id
        permuted_y[run_mask] = rng.permutation(y[run_mask])
        if set(permuted_y[run_mask]) != set(y[run_mask]):
            raise RuntimeError(
                f"Permutation {permutation_id}: Run {run_id} lost or duplicated labels."
            )
    return permuted_y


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


def label_digest(labels: np.ndarray) -> str:
    payload = "\0".join(str(label) for label in labels).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def result_digest(
    permutation_id: int,
    accuracy: float,
    balanced_accuracy: float,
    labels_hash: str,
) -> str:
    payload = (
        f"{permutation_id}\t{accuracy:.17g}\t{balanced_accuracy:.17g}\t"
        f"{MASTER_SEED}\t{CONFIG_ID}\t{labels_hash}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def score_permutation(
    permutation_id: int,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    permuted_y = labels_for_permutation(permutation_id, y, groups)
    predictions = np.empty(y.shape, dtype=object)
    predicted = np.zeros(y.shape, dtype=bool)

    with threadpool_limits(limits=1):
        for train_indices, test_indices in folds:
            if predicted[test_indices].any():
                raise RuntimeError(
                    f"Permutation {permutation_id}: a test sample was predicted twice."
                )
            model = make_model()
            model.fit(X[train_indices], permuted_y[train_indices])
            predictions[test_indices] = model.predict(X[test_indices])
            predicted[test_indices] = True
    if not predicted.all():
        raise RuntimeError(
            f"Permutation {permutation_id}: not all samples received predictions."
        )
    accuracy = float(accuracy_score(permuted_y, predictions))
    balanced_accuracy = float(balanced_accuracy_score(permuted_y, predictions))
    if not np.isclose(accuracy, balanced_accuracy, rtol=0, atol=1e-12):
        raise RuntimeError(
            f"Permutation {permutation_id}: accuracy metrics are inconsistent."
        )
    labels_hash = label_digest(permuted_y)
    result = {
        "permutation_id": int(permutation_id),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "master_seed": MASTER_SEED,
        "config_id": CONFIG_ID,
        "label_digest": labels_hash,
    }
    result["record_digest"] = result_digest(
        int(permutation_id),
        accuracy,
        balanced_accuracy,
        labels_hash,
    )
    return result


def score_chunk(
    permutation_ids: list[int],
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> list[dict[str, Any]]:
    return [
        score_permutation(permutation_id, X, y, groups, folds)
        for permutation_id in permutation_ids
    ]


def chunk_ids(ids: list[int], count: int) -> list[list[int]]:
    return [part.astype(int).tolist() for part in np.array_split(np.asarray(ids), count) if len(part)]


def compute_parallel(
    ids: list[int],
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> list[dict[str, Any]]:
    chunks = chunk_ids(ids, N_WORKERS)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(
            n_jobs=N_WORKERS,
            batch_size=1,
            pre_dispatch=N_WORKERS,
            max_nbytes="1M",
            mmap_mode="r",
        ) as parallel:
            results_by_chunk = parallel(
                delayed(score_chunk)(chunk, X, y, groups, folds)
                for chunk in chunks
            )
    results = [row for chunk_result in results_by_chunk for row in chunk_result]
    return sorted(results, key=lambda row: row["permutation_id"])


def compute_serial(
    ids: list[int],
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> list[dict[str, Any]]:
    return [
        score_permutation(permutation_id, X, y, groups, folds)
        for permutation_id in ids
    ]


def run_benchmark(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float | int | bool]:
    benchmark_ids = list(range(BENCHMARK_PERMUTATIONS))
    reproducible_labels = all(
        np.array_equal(
            labels_for_permutation(permutation_id, y, groups),
            labels_for_permutation(permutation_id, y, groups),
        )
        for permutation_id in benchmark_ids
    )
    if not reproducible_labels:
        raise RuntimeError("Permutation label generation is not reproducible.")

    serial_start = time.perf_counter()
    log_event(f"BENCHMARK_SERIAL_START count={BENCHMARK_PERMUTATIONS}")
    serial_results = compute_serial(benchmark_ids, X, y, groups, folds)
    serial_seconds = time.perf_counter() - serial_start
    log_event(f"BENCHMARK_SERIAL_COMPLETE elapsed_seconds={serial_seconds:.6f}")

    parallel_start = time.perf_counter()
    log_event(f"BENCHMARK_PARALLEL_START workers={N_WORKERS} count={BENCHMARK_PERMUTATIONS}")
    parallel_results = compute_parallel(benchmark_ids, X, y, groups, folds)
    parallel_seconds = time.perf_counter() - parallel_start
    log_event(f"BENCHMARK_PARALLEL_COMPLETE elapsed_seconds={parallel_seconds:.6f}")

    serial_frame = pd.DataFrame(serial_results).sort_values("permutation_id")
    parallel_frame = pd.DataFrame(parallel_results).sort_values("permutation_id")
    if not serial_frame["permutation_id"].equals(parallel_frame["permutation_id"]):
        raise RuntimeError("Serial/parallel benchmark permutation IDs differ.")
    if not serial_frame["label_digest"].equals(parallel_frame["label_digest"]):
        raise RuntimeError("Serial/parallel benchmark label permutations differ.")
    if not np.array_equal(
        serial_frame[["accuracy", "balanced_accuracy"]].to_numpy(),
        parallel_frame[["accuracy", "balanced_accuracy"]].to_numpy(),
    ):
        raise RuntimeError("Serial/parallel benchmark scores differ.")
    if not serial_frame["record_digest"].equals(parallel_frame["record_digest"]):
        raise RuntimeError("Serial/parallel benchmark result digests differ.")
    if not np.all(serial_frame["config_id"] == CONFIG_ID) or not np.all(
        parallel_frame["config_id"] == CONFIG_ID
    ):
        raise RuntimeError("Serial/parallel benchmark configurations differ.")

    return {
        "serial_seconds": serial_seconds,
        "parallel_seconds": parallel_seconds,
        "speedup": serial_seconds / parallel_seconds,
        "identical_labels": True,
        "identical_scores": True,
        "reproducible_labels": reproducible_labels,
        "benchmark_count": BENCHMARK_PERMUTATIONS,
    }


def checkpoint_path(batch_start: int) -> Path:
    batch_end = min(batch_start + BATCH_SIZE, N_PERMUTATIONS) - 1
    return CHECKPOINT_DIR / f"permutations_{batch_start:05d}_{batch_end:05d}.csv"


def save_csv_atomically(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {destination}")
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        suffix=".tmp",
        prefix=f".{destination.stem}.",
        dir=destination.parent,
        delete=False,
    ) as stream:
        temporary_path = Path(stream.name)
        frame.to_csv(stream, index=False, float_format="%.17g")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary_path, destination)


def load_checkpoints(y: np.ndarray, groups: np.ndarray) -> dict[int, dict[str, Any]]:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    temporary_files = sorted(CHECKPOINT_DIR.glob("*.tmp"))
    if temporary_files:
        raise ValueError(
            "Temporary/incomplete checkpoint files found; inspect before resuming: "
            + ", ".join(path.name for path in temporary_files)
        )

    completed: dict[int, dict[str, Any]] = {}
    pattern = re.compile(r"permutations_(\d{5})_(\d{5})\.csv$")
    for path in sorted(CHECKPOINT_DIR.glob("permutations_*.csv")):
        match = pattern.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unrecognized checkpoint filename: {path.name}")
        start, end = map(int, match.groups())
        if start % BATCH_SIZE != 0 or end != min(start + BATCH_SIZE, N_PERMUTATIONS) - 1:
            raise ValueError(f"Checkpoint has an invalid ID range: {path.name}")
        frame = pd.read_csv(path)
        if tuple(frame.columns) != RESULT_COLUMNS:
            raise ValueError(f"Checkpoint columns are invalid: {path.name}")
        expected_ids = list(range(start, end + 1))
        ids = frame["permutation_id"].to_numpy(dtype=int)
        if len(ids) != len(expected_ids) or ids.tolist() != expected_ids:
            raise ValueError(f"Checkpoint IDs are missing, duplicated, or unordered: {path.name}")
        if frame["master_seed"].nunique() != 1 or int(frame["master_seed"].iloc[0]) != MASTER_SEED:
            raise ValueError(f"Checkpoint master seed mismatch: {path.name}")
        if frame["config_id"].nunique() != 1 or frame["config_id"].iloc[0] != CONFIG_ID:
            raise ValueError(f"Checkpoint configuration mismatch: {path.name}")
        values = frame[["accuracy", "balanced_accuracy"]].to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
            raise ValueError(f"Checkpoint has invalid accuracy values: {path.name}")
        if not np.allclose(values[:, 0], values[:, 1], rtol=0, atol=1e-12):
            raise ValueError(f"Checkpoint accuracy metrics differ: {path.name}")
        if frame["label_digest"].isna().any():
            raise ValueError(f"Checkpoint has missing label digests: {path.name}")
        for record in frame.to_dict(orient="records"):
            permutation_id = int(record["permutation_id"])
            if permutation_id in completed:
                raise ValueError(f"Duplicate permutation ID across checkpoints: {permutation_id}")
            expected_labels = labels_for_permutation(permutation_id, y, groups)
            expected_label_digest = label_digest(expected_labels)
            if record["label_digest"] != expected_label_digest:
                raise ValueError(
                    f"Checkpoint label mapping digest mismatch: {path.name}, "
                    f"permutation {permutation_id}."
                )
            expected_record_digest = result_digest(
                permutation_id,
                float(record["accuracy"]),
                float(record["balanced_accuracy"]),
                str(record["label_digest"]),
            )
            if record["record_digest"] != expected_record_digest:
                raise ValueError(
                    f"Checkpoint record digest mismatch: {path.name}, "
                    f"permutation {permutation_id}."
                )
            completed[permutation_id] = record
    return completed


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def save_plot(accuracies: np.ndarray, observed_accuracy: float, q95: float, q99: float) -> None:
    temporary_path = FIGURE_PATH.with_name(f".{FIGURE_PATH.stem}.tmp.png")
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.hist(accuracies, bins=40, color="#4C78A8", edgecolor="white", alpha=0.9)
    axis.axvline(
        observed_accuracy,
        color="#E45756",
        linewidth=2.5,
        label=f"Original accuracy = {observed_accuracy:.4f}",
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
        xlabel="Permutation accuracy",
        ylabel="Count",
        title="Within-Run label permutation null distribution",
    )
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(temporary_path, format="png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    os.replace(temporary_path, FIGURE_PATH)


def write_summary(
    results: pd.DataFrame,
    original_accuracy: float,
    total_seconds: float,
    benchmark: dict[str, float | int | bool],
    failed_batch_attempts: int,
) -> None:
    accuracies = results["accuracy"].to_numpy(dtype=float)
    extreme_count = int(np.count_nonzero(accuracies >= original_accuracy))
    p_value = (extreme_count + 1) / (N_PERMUTATIONS + 1)
    mean = float(np.mean(accuracies))
    std = float(np.std(accuracies, ddof=1))
    median = float(np.median(accuracies))
    q95 = float(np.quantile(accuracies, 0.95))
    q99 = float(np.quantile(accuracies, 0.99))
    minimum = float(np.min(accuracies))
    maximum = float(np.max(accuracies))
    max_metric_difference = float(
        np.max(
            np.abs(
                results["accuracy"].to_numpy(dtype=float)
                - results["balanced_accuracy"].to_numpy(dtype=float)
            )
        )
    )
    p_text = f"{p_value:.8f}"
    min_p_note = ""
    if extreme_count == 0:
        p_text += " (= 1/10001)"
        min_p_note = (
            "没有置换准确率达到或超过原始准确率；因此 p=1/10001，"
            "这是当前 10,000 次模拟下的最小可报告值，并非 p=0。"
        )
    duration = format_duration(total_seconds)

    summary = f"""# Run 内标签置换检验（4-worker 可恢复版本）

## 检验目标和适用假设

本分析比较原始类别 Beta 映射下的跨 Run SVM 准确率与 Run 内独立打乱类别标签所产生的零分布。它是**以 Run 内标签可交换性为条件的 Monte Carlo 置换检验**，不是由原始随机化程序证明的无条件精确检验。

## 原始流程核查

- Beta shape `(12, 8, 464)`；按 Run-major、类别-major 展开为 `X=(96, 464)`。
- `y` 为已有 GLM condition order，每 Run 每类恰好一个；`groups` 为 12 个 Run。
- 原始 SVM 的已保存 out-of-fold 预测为 **73/96 = {original_accuracy:.6f} ({original_accuracy:.2%})**；没有重新训练原始分类器或调参。
- 12 折 Leave-One-Run-Out 每折留出一个完整 Run（8 个测试样本），其余 11 个 Run（88 个训练样本）用于训练；训练 Run 与测试 Run 不重叠。
- 每折使用 `Pipeline(StandardScaler, LinearSVC(C={SVM_C:g}, dual='auto', random_state={SVM_RANDOM_STATE}))`，Scaler 仅在该折训练数据拟合。

## 并行计算、基准与可恢复性

- Worker 数：**{N_WORKERS}**；每批 **{BATCH_SIZE}** 个 permutation ID；总量 **{N_PERMUTATIONS:,}**；Master seed `{MASTER_SEED}`。
- ID 范围为 0–9999；每个 ID 用 `SeedSequence([master_seed, permutation_id])` 派生独立、可重复随机流；每 Run 标签分别打乱，X、样本顺序、groups 均不变。
- 每次置换都重新训练 12 折模型。每折 scaler 和 LinearSVC 均重新拟合；BLAS/OpenMP 内层线程限制为 1，避免 worker 过度订阅。
- Serial 与 4-worker 基准各运行 {int(benchmark['benchmark_count'])} 个相同 permutation ID；标签 digest 与 accuracy/Balanced Accuracy **逐 ID 完全一致**。串行耗时 {float(benchmark['serial_seconds']):.3f} 秒，并行耗时 {float(benchmark['parallel_seconds']):.3f} 秒，加速比 **{float(benchmark['speedup']):.2f}×**。
- 完整置换实际耗时：**{duration}**；已通过检查点实现中断后跳过完整已保存批次。检查点按批次原子写入，且由主进程单独写入。
- 最终核验：{len(results):,} 条有效记录，ID 覆盖 0–9999，无重复/缺失 ID、无无效分数、无未解决失败；Accuracy 与 Balanced Accuracy 在绝对误差 1e-12 容差内相等，最大差值为 {max_metric_difference:.3g}。运行期间失败批次尝试数：{failed_batch_attempts}。

## 置换零分布与单侧检验

| 统计量 | 结果 |
|---|---:|
| 原始准确率 | {original_accuracy:.6f} ({original_accuracy:.2%}) |
| 置换次数 | {len(results):,} |
| 置换准确率均值 | {mean:.6f} |
| 置换准确率标准差（样本 SD） | {std:.6f} |
| 中位数 | {median:.6f} |
| 95% 分位数 | {q95:.6f} |
| 99% 分位数 | {q99:.6f} |
| 置换准确率范围 | {minimum:.6f}–{maximum:.6f} |
| Accuracy 与 Balanced Accuracy 一致（atol=1e-12） | 是 |
| 置换准确率 ≥ 原始准确率次数 | {extreme_count} |
| Monte Carlo 单侧 p 值 | {p_text} |

`p = (1 + count(A_perm >= A_obs)) / (B + 1)`，其中 `B = {N_PERMUTATIONS:,}`。

{min_p_note}

直观上，这 10,000 个准确率是：在每个 Run 内随机重配类别标签、但保留 Beta 矩阵和 Run 结构时，同一分类流程会得到的准确率分布。原始准确率相对于该分布的位置由分位数、极端次数和图中竖线表示。

## 解释边界

每次打乱的是类别标签与固定 Beta 样本之间的对应关系，不是 Beta 特征本身。这样构造的是“在 Run 内标签可交换的零假设下”的准确率分布；10,000 次模拟不是 10,000 个新被试。

之前的诊断发现 Beta 模式含有可能跨 Run 泛化的时间位置相关信息，且类别—序位频数不完全均衡。本检验保留了这些 Beta 特征，但每次重配标签会改变它们与类别标签的对应关系。原始实验随机化程序和呈现日志尚未确认，因此无法证明每个 Run 的全部 `8!` 种排列都符合实际实验机制或等概率。本 p 值只能在 Run 内自由置换可交换这一假设下解释；即使 p 很小，也不能忽略时间位置线索或据此宣称自由置换已获原始实验机制验证。

## 文件

- 每个 permutation ID 的结果：`permutation_results.csv`
- 运行日志：`execution_log.txt`
- 分批检查点：`checkpoint/`
- 置换分布图：`permutation_distribution.png`
"""
    if SUMMARY_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite summary: {SUMMARY_PATH}")
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".tmp",
        prefix=".permutation_summary.",
        dir=ANALYSIS_DIR,
        delete=False,
    ) as stream:
        temp_path = Path(stream.name)
        stream.write(summary)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp_path, SUMMARY_PATH)
    save_plot(accuracies, original_accuracy, q95, q99)


def benchmark_mode() -> None:
    output_guard()
    benchmark_record = ANALYSIS_DIR / "benchmark_results.txt"
    if benchmark_record.exists():
        raise FileExistsError(f"Refusing to overwrite benchmark record: {benchmark_record}")
    X, y, groups, observed_accuracy = load_inputs()
    folds = make_folds(X, y, groups)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    log_event(
        f"BENCHMARK_START count={BENCHMARK_PERMUTATIONS} workers={N_WORKERS} "
        f"master_seed={MASTER_SEED} config={CONFIG_ID}"
    )
    try:
        benchmark = run_benchmark(X, y, groups, folds)
        persist_benchmark_record(benchmark)
    except Exception:
        log_event("BENCHMARK_FAILED\n" + traceback.format_exc())
        raise
    log_event(
        "BENCHMARK_PASS "
        + " ".join(f"{key}={value}" for key, value in benchmark.items())
    )
    log_event(
        f"Observed accuracy validated={observed_accuracy:.10f}; "
        "full permutation task was not started in benchmark mode."
    )


def full_run() -> None:
    output_guard()
    benchmark = benchmark_metadata()
    if (
        int(benchmark["benchmark_count"]) != BENCHMARK_PERMUTATIONS
        or not benchmark["identical_labels"]
        or not benchmark["identical_scores"]
        or not benchmark["reproducible_labels"]
    ):
        raise ValueError(
            "The serial/parallel benchmark has not passed all required checks."
        )
    X, y, groups, original_accuracy = load_inputs()
    folds = make_folds(X, y, groups)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    completed = load_checkpoints(y, groups)
    if any(permutation_id < 0 or permutation_id >= N_PERMUTATIONS for permutation_id in completed):
        raise ValueError("Checkpoint contains a permutation_id outside 0–9999.")

    prior_elapsed_seconds = logged_batch_seconds()
    log_event(
        f"RUN_START completed_from_checkpoints={len(completed)} "
        f"total={N_PERMUTATIONS} workers={N_WORKERS} batch_size={BATCH_SIZE} "
        f"master_seed={MASTER_SEED} config={CONFIG_ID} "
        f"observed_accuracy={original_accuracy:.10f} "
        f"prior_logged_compute_seconds={prior_elapsed_seconds:.3f}"
    )
    started = time.perf_counter()
    last_batch_seconds: float | None = None

    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(
            n_jobs=N_WORKERS,
            batch_size=1,
            pre_dispatch=N_WORKERS,
            max_nbytes="1M",
            mmap_mode="r",
        ) as parallel:
            for batch_start in range(0, N_PERMUTATIONS, BATCH_SIZE):
                batch_ids = list(
                    range(
                        batch_start,
                        min(batch_start + BATCH_SIZE, N_PERMUTATIONS),
                    )
                )
                if all(permutation_id in completed for permutation_id in batch_ids):
                    continue
                if any(permutation_id in completed for permutation_id in batch_ids):
                    raise ValueError(
                        f"Partial checkpoint coverage within batch starting {batch_start}."
                    )

                batch_started = time.perf_counter()
                chunks = chunk_ids(batch_ids, N_WORKERS)
                try:
                    chunk_results = parallel(
                        delayed(score_chunk)(chunk, X, y, groups, folds)
                        for chunk in chunks
                    )
                except Exception:
                    failed_batch_seconds = time.perf_counter() - batch_started
                    log_event(
                        f"BATCH_FAILED ids={batch_ids[0]}-{batch_ids[-1]} "
                        f"failed_batch_seconds={failed_batch_seconds:.6f}\n"
                        + traceback.format_exc()
                    )
                    raise
                batch_results = [
                    row for chunk_result in chunk_results for row in chunk_result
                ]
                batch_results.sort(key=lambda row: row["permutation_id"])
                actual_ids = [row["permutation_id"] for row in batch_results]
                if actual_ids != batch_ids:
                    raise RuntimeError(
                        f"Batch {batch_start}: result IDs do not match requested IDs."
                    )
                batch_frame = pd.DataFrame(batch_results, columns=RESULT_COLUMNS)
                batch_file = checkpoint_path(batch_start)
                save_csv_atomically(batch_frame, batch_file)
                for row in batch_results:
                    permutation_id = int(row["permutation_id"])
                    if permutation_id in completed:
                        raise RuntimeError(
                            f"Duplicate completed permutation ID {permutation_id}."
                        )
                    completed[permutation_id] = row

                last_batch_seconds = time.perf_counter() - batch_started
                elapsed = time.perf_counter() - started
                cumulative_elapsed = prior_elapsed_seconds + elapsed
                completed_count = len(completed)
                average_rate = (
                    completed_count / cumulative_elapsed if cumulative_elapsed else 0.0
                )
                remaining_count = N_PERMUTATIONS - completed_count
                eta_seconds = remaining_count / average_rate if average_rate else float("inf")
                recent_rate = len(batch_ids) / last_batch_seconds
                progress = (
                    f"CHECKPOINT saved={batch_file.name} completed={completed_count}/"
                    f"{N_PERMUTATIONS} ({completed_count / N_PERMUTATIONS:.1%}) "
                    f"elapsed={format_duration(cumulative_elapsed)} "
                    f"batch_seconds={last_batch_seconds:.6f} "
                    f"recent_rate={recent_rate:.3f}_perm/s "
                    f"average_rate={average_rate:.3f}_perm/s "
                    f"eta={format_duration(eta_seconds)}"
                )
                log_event(progress)

    if len(completed) != N_PERMUTATIONS or set(completed) != set(range(N_PERMUTATIONS)):
        missing = sorted(set(range(N_PERMUTATIONS)) - set(completed))
        duplicate_or_extra = sorted(set(completed) - set(range(N_PERMUTATIONS)))
        raise RuntimeError(
            f"Final ID coverage invalid: count={len(completed)}, "
            f"missing={missing[:10]}, extra={duplicate_or_extra[:10]}."
        )
    results = pd.DataFrame(
        [completed[permutation_id] for permutation_id in range(N_PERMUTATIONS)],
        columns=RESULT_COLUMNS,
    )
    if results["permutation_id"].duplicated().any():
        raise RuntimeError("Duplicate permutation IDs found in final results.")
    score_values = results[["accuracy", "balanced_accuracy"]].to_numpy(dtype=float)
    if not np.isfinite(score_values).all() or np.any(score_values < 0) or np.any(score_values > 1):
        raise RuntimeError("Final results contain invalid accuracy values.")
    if not np.allclose(score_values[:, 0], score_values[:, 1], rtol=0, atol=1e-12):
        raise RuntimeError("Final accuracy and balanced accuracy differ beyond tolerance.")
    if (
        results["master_seed"].nunique() != 1
        or int(results["master_seed"].iloc[0]) != MASTER_SEED
        or results["config_id"].nunique() != 1
        or results["config_id"].iloc[0] != CONFIG_ID
    ):
        raise RuntimeError("Final result metadata does not match this run.")

    total_seconds = prior_elapsed_seconds + time.perf_counter() - started
    failed_batch_attempts = count_failed_batches()
    if RESULTS_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite results: {RESULTS_PATH}")
    save_csv_atomically(results, RESULTS_PATH)
    write_summary(
        results,
        original_accuracy,
        total_seconds,
        benchmark,
        failed_batch_attempts,
    )
    log_event(
        f"RUN_COMPLETE valid={len(results)} duplicate_ids=0 missing_ids=0 "
        f"failed_ids=0 failed_batch_attempts={failed_batch_attempts} "
        f"elapsed={format_duration(total_seconds)}"
    )


def benchmark_metadata() -> dict[str, float | int | bool]:
    path = ANALYSIS_DIR / "benchmark_results.txt"
    if not path.is_file():
        raise FileNotFoundError(
            "Benchmark record is missing; run --benchmark successfully before full run."
        )
    fields: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            fields[key] = value
    required = ("serial_seconds", "parallel_seconds", "speedup")
    if any(key not in fields for key in required):
        raise ValueError("Benchmark record is incomplete.")
    return {
        "serial_seconds": float(fields["serial_seconds"]),
        "parallel_seconds": float(fields["parallel_seconds"]),
        "speedup": float(fields["speedup"]),
        "identical_labels": fields.get("identical_labels") == "True",
        "identical_scores": fields.get("identical_scores") == "True",
        "reproducible_labels": fields.get("reproducible_labels") == "True",
        "benchmark_count": int(fields.get("benchmark_count", "0")),
    }


def logged_batch_seconds() -> float:
    if not LOG_PATH.is_file():
        return 0.0
    total = 0.0
    pattern = re.compile(r"(?:batch_seconds|failed_batch_seconds)=([0-9.]+)")
    for line in LOG_PATH.read_text(encoding="utf-8").splitlines():
        match = pattern.search(line)
        if match:
            total += float(match.group(1))
    return total


def count_failed_batches() -> int:
    if not LOG_PATH.is_file():
        return 0
    return sum(
        line.startswith("[") and " BATCH_FAILED " in line
        for line in LOG_PATH.read_text(encoding="utf-8").splitlines()
    )


def persist_benchmark_record(benchmark: dict[str, float | int | bool]) -> None:
    path = ANALYSIS_DIR / "benchmark_results.txt"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite benchmark record: {path}")
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".tmp",
        prefix=".benchmark_results.",
        dir=ANALYSIS_DIR,
        delete=False,
    ) as stream:
        temporary_path = Path(stream.name)
        for key, value in benchmark.items():
            stream.write(f"{key}={value}\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary_path, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run only the 100-ID serial/parallel benchmark; do not start 10,000 IDs.",
    )
    arguments = parser.parse_args()
    if arguments.benchmark:
        benchmark_mode()
    else:
        full_run()


if __name__ == "__main__":
    main()
