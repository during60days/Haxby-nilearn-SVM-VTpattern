from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
BETAS_PATH = OUTPUT_DIR / "haxby_subject2_betas_all_runs.npy"
CONDITIONS_PATH = OUTPUT_DIR / "haxby_run0_beta_conditions.txt"
GLM_SUMMARY_PATH = OUTPUT_DIR / "haxby_subject2_glm_all_runs_summary.csv"

PREDICTIONS_PATH = OUTPUT_DIR / "haxby_subject2_svm_predictions.csv"
CONFUSION_CSV_PATH = OUTPUT_DIR / "haxby_subject2_svm_confusion_matrix.csv"
SUMMARY_PATH = OUTPUT_DIR / "haxby_subject2_svm_summary.txt"
CONFUSION_PLOT_PATH = OUTPUT_DIR / "haxby_subject2_svm_confusion_matrix.png"

N_RUNS = 12
N_CONDITIONS = 8
N_VOXELS = 464
C_VALUE = 1.0
SVM_RANDOM_STATE = 0
DUMMY_RANDOM_STATE_BASE = 31


def main() -> None:
    output_paths = (
        PREDICTIONS_PATH,
        CONFUSION_CSV_PATH,
        SUMMARY_PATH,
        CONFUSION_PLOT_PATH,
    )
    existing_outputs = [path for path in output_paths if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing decoding outputs: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    required_inputs = (BETAS_PATH, CONDITIONS_PATH, GLM_SUMMARY_PATH)
    missing_inputs = [path for path in required_inputs if not path.is_file()]
    if missing_inputs:
        raise FileNotFoundError(
            "Required all-run GLM inputs are missing: "
            + ", ".join(str(path) for path in missing_inputs)
        )

    betas = np.load(BETAS_PATH)
    conditions = CONDITIONS_PATH.read_text(encoding="utf-8").splitlines()
    glm_summary = pd.read_csv(GLM_SUMMARY_PATH)
    if betas.shape != (N_RUNS, N_CONDITIONS, N_VOXELS):
        raise ValueError(
            f"Expected Beta shape ({N_RUNS}, {N_CONDITIONS}, {N_VOXELS}), "
            f"got {betas.shape}."
        )
    if len(conditions) != N_CONDITIONS or glm_summary.empty:
        raise ValueError("Condition names or the all-run GLM summary are invalid.")
    if glm_summary["condition_order"].nunique() != 1 or (
        glm_summary["condition_order"].iloc[0] != "|".join(conditions)
    ):
        raise ValueError("Beta condition order does not match the GLM summary.")
    if not np.isfinite(betas).all():
        raise ValueError("Beta input contains NaN or Inf.")

    X = betas.reshape(N_RUNS * N_CONDITIONS, N_VOXELS)
    y = np.tile(np.asarray(conditions, dtype=object), N_RUNS)
    groups = np.repeat(np.arange(N_RUNS), N_CONDITIONS)
    sample_indices = np.arange(len(y))
    if X.shape != (96, N_VOXELS) or y.shape != (96,) or groups.shape != (96,):
        raise ValueError(
            f"Unexpected classification data shapes: X={X.shape}, "
            f"y={y.shape}, groups={groups.shape}."
        )

    for run_id in range(N_RUNS):
        run_mask = groups == run_id
        run_labels = y[run_mask].tolist()
        if len(run_labels) != N_CONDITIONS or sorted(run_labels) != sorted(conditions):
            raise ValueError(
                f"Run {run_id} does not contain every condition exactly once."
            )

    logo = LeaveOneGroupOut()
    splits = list(logo.split(X, y, groups))
    if len(splits) != N_RUNS:
        raise ValueError(f"Expected {N_RUNS} LeaveOneGroupOut folds, got {len(splits)}.")

    svm_predictions = np.full(len(y), "", dtype=object)
    dummy_predictions = np.full(len(y), "", dtype=object)
    fold_results = []

    for fold_index, (train_indices, test_indices) in enumerate(splits):
        test_runs = np.unique(groups[test_indices])
        train_runs = np.unique(groups[train_indices])
        if len(test_runs) != 1 or np.intersect1d(train_runs, test_runs).size:
            raise ValueError(
                f"Fold {fold_index}: a test Run appears in both train and test."
            )
        run_id = int(test_runs[0])
        if len(train_indices) != 88 or len(test_indices) != 8:
            raise ValueError(
                f"Run {run_id}: expected train/test sizes 88/8, "
                f"got {len(train_indices)}/{len(test_indices)}."
            )
        if set(y[train_indices]) != set(conditions) or set(y[test_indices]) != set(
            conditions
        ):
            raise ValueError(f"Run {run_id}: train or test fold is missing a class.")

        svm = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LinearSVC(
                        C=C_VALUE,
                        dual="auto",
                        max_iter=10_000,
                        random_state=SVM_RANDOM_STATE,
                    ),
                ),
            ]
        )
        svm.fit(X[train_indices], y[train_indices])
        fold_svm_predictions = svm.predict(X[test_indices])

        dummy = DummyClassifier(
            strategy="stratified",
            random_state=DUMMY_RANDOM_STATE_BASE + run_id,
        )
        dummy.fit(X[train_indices], y[train_indices])
        fold_dummy_predictions = dummy.predict(X[test_indices])

        svm_predictions[test_indices] = fold_svm_predictions
        dummy_predictions[test_indices] = fold_dummy_predictions
        fold_results.append(
            {
                "run_id": run_id,
                "train_run_ids": ",".join(str(int(value)) for value in train_runs),
                "test_samples": len(test_indices),
                "svm_accuracy": float(
                    accuracy_score(y[test_indices], fold_svm_predictions)
                ),
                "dummy_accuracy": float(
                    accuracy_score(y[test_indices], fold_dummy_predictions)
                ),
            }
        )

    if np.any(svm_predictions == "") or np.any(dummy_predictions == ""):
        raise ValueError("At least one sample did not receive an out-of-fold prediction.")
    if not np.array_equal(np.sort(sample_indices), np.arange(len(y))):
        raise ValueError("Unexpected sample index sequence.")

    svm_accuracy = float(accuracy_score(y, svm_predictions))
    dummy_accuracy = float(accuracy_score(y, dummy_predictions))
    precision, recall, f1, support = precision_recall_fscore_support(
        y,
        svm_predictions,
        labels=conditions,
        average=None,
        zero_division=0,
    )
    per_class = pd.DataFrame(
        {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        },
        index=conditions,
    )
    matrix = confusion_matrix(y, svm_predictions, labels=conditions)
    confusion_df = pd.DataFrame(
        matrix,
        index=pd.Index(conditions, name="true_label"),
        columns=pd.Index(conditions, name="predicted_label"),
    )
    predictions_df = pd.DataFrame(
        {
            "sample_index": sample_indices,
            "run_id": groups,
            "true_label": y,
            "svm_predicted_label": svm_predictions,
            "svm_correct": y == svm_predictions,
            "dummy_predicted_label": dummy_predictions,
            "dummy_correct": y == dummy_predictions,
        }
    )
    folds_df = pd.DataFrame(fold_results).sort_values("run_id")
    chance_accuracy = 1.0 / N_CONDITIONS

    summary_lines = [
        "Haxby Subject 2: Leave-One-Run-Out multiclass decoding",
        "",
        f"Input: {BETAS_PATH.name}; shape={betas.shape}.",
        f"Condition order: {', '.join(conditions)}.",
        "Samples are ordered Run-major, then condition-major: 12 Runs x 8 conditions.",
        f"X shape={X.shape}; y shape={y.shape}; groups shape={groups.shape}.",
        "Cross-validation: LeaveOneGroupOut; each fold tests one whole Run and trains on the other 11.",
        "Leakage control: StandardScaler is the first step of the SVM Pipeline and is fit on each training fold only.",
        f"Classifier: LinearSVC(C={C_VALUE:g}, dual='auto', random_state={SVM_RANDOM_STATE}); no tuning or feature selection.",
        f"Dummy baseline: DummyClassifier(strategy='stratified'); fold-specific deterministic seeds starting at {DUMMY_RANDOM_STATE_BASE}.",
        "No random train_test_split was used.",
        "",
        f"Chance baseline (1/8): {chance_accuracy:.6f} ({chance_accuracy:.2%}).",
        f"Overall SVM accuracy: {svm_accuracy:.6f} ({svm_accuracy:.2%}; {int((y == svm_predictions).sum())}/{len(y)}).",
        f"Overall stratified Dummy accuracy: {dummy_accuracy:.6f} ({dummy_accuracy:.2%}; {int((y == dummy_predictions).sum())}/{len(y)}).",
        "",
        "Per-Run held-out accuracies:",
        folds_df.to_string(
            index=False,
            formatters={
                "svm_accuracy": lambda value: f"{value:.6f}",
                "dummy_accuracy": lambda value: f"{value:.6f}",
            },
        ),
        "",
        "Per-class metrics for LinearSVC:",
        per_class.to_string(float_format=lambda value: f"{value:.6f}"),
        "",
        "Confusion matrix (rows=true label, columns=predicted label):",
        confusion_df.to_string(),
        "",
        "Interpretation limits: decoding accuracy is predictive performance under this split, "
        "not evidence of a causal neural mechanism. All samples come from one subject and "
        "single-run Beta estimates; results are exploratory.",
    ]
    summary_text = "\n".join(summary_lines) + "\n"

    existing_outputs = [path for path in output_paths if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite outputs that appeared during decoding: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    predictions_df.to_csv(PREDICTIONS_PATH, index=False)
    confusion_df.to_csv(CONFUSION_CSV_PATH)
    SUMMARY_PATH.write_text(summary_text, encoding="utf-8")

    figure, axis = plt.subplots(figsize=(9, 7.5))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, label="Number of test samples")
    axis.set(
        xticks=np.arange(N_CONDITIONS),
        yticks=np.arange(N_CONDITIONS),
        xticklabels=conditions,
        yticklabels=conditions,
        xlabel="Predicted label",
        ylabel="True label",
        title=f"Leave-One-Run-Out LinearSVC confusion matrix (accuracy={svm_accuracy:.3f})",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{matrix[row, column]}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(CONFUSION_PLOT_PATH, dpi=180, bbox_inches="tight")
    plt.close(figure)

    predictions_check = pd.read_csv(PREDICTIONS_PATH)
    confusion_check = pd.read_csv(CONFUSION_CSV_PATH, index_col="true_label")
    if len(predictions_check) != 96 or confusion_check.shape != (8, 8):
        raise ValueError("Saved prediction or confusion matrix output failed validation.")
    if predictions_check["run_id"].nunique() != N_RUNS:
        raise ValueError("Saved predictions do not cover all 12 held-out Runs.")

    print(f"X={X.shape}; y={y.shape}; groups={groups.shape}")
    print(f"Condition order: {conditions}")
    print("Per-Run held-out accuracy (SVM and stratified Dummy):")
    print(
        folds_df.to_string(
            index=False,
            formatters={
                "svm_accuracy": lambda value: f"{value:.6f}",
                "dummy_accuracy": lambda value: f"{value:.6f}",
            },
        )
    )
    print(f"Chance baseline: {chance_accuracy:.6f} ({chance_accuracy:.2%})")
    print(f"Overall LinearSVC accuracy: {svm_accuracy:.6f} ({svm_accuracy:.2%})")
    print(f"Overall stratified Dummy accuracy: {dummy_accuracy:.6f} ({dummy_accuracy:.2%})")
    print("Per-class precision / recall / F1 / support:")
    print(per_class.to_string(float_format=lambda value: f"{value:.6f}"))
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_df.to_string())
    print(f"Predictions CSV: {PREDICTIONS_PATH}")
    print(f"Confusion matrix CSV: {CONFUSION_CSV_PATH}")
    print(f"Confusion matrix PNG: {CONFUSION_PLOT_PATH}")
    print(f"Summary text: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
