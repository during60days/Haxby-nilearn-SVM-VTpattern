from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
BETAS_PATH = OUTPUT_DIR / "haxby_subject2_betas_all_runs.npy"
CONDITIONS_PATH = OUTPUT_DIR / "haxby_run0_beta_conditions.txt"
SUMMARY_INPUT_PATH = OUTPUT_DIR / "haxby_subject2_glm_all_runs_summary.csv"

MATRICES_PLOT_PATH = OUTPUT_DIR / "haxby_subject2_cross_run_correlation_matrices.png"
DISTRIBUTION_PLOT_PATH = OUTPUT_DIR / "haxby_subject2_cross_run_correlation_distributions.png"
CORRELATIONS_PATH = OUTPUT_DIR / "haxby_subject2_cross_run_pattern_correlations.csv"
SUMMARY_PATH = OUTPUT_DIR / "haxby_subject2_cross_run_correlation_summary.csv"
REPORT_PATH = OUTPUT_DIR / "haxby_subject2_cross_run_correlation_report.txt"

N_RUNS = 12
N_VOXELS = 464
EXPECTED_CONDITIONS = (
    "bottle",
    "cat",
    "chair",
    "face",
    "house",
    "scissors",
    "scrambledpix",
    "shoe",
)


def pearson_correlation(first: np.ndarray, second: np.ndarray) -> float:
    first_centered = first - first.mean()
    second_centered = second - second.mean()
    denominator = np.linalg.norm(first_centered) * np.linalg.norm(second_centered)
    if denominator == 0:
        raise ValueError("A Beta pattern has zero variance across voxels.")
    return float(np.dot(first_centered, second_centered) / denominator)


def summarize(values: np.ndarray, group: str, condition: str) -> dict[str, object]:
    return {
        "group": group,
        "condition": condition,
        "n_correlations": int(values.size),
        "mean_r": float(values.mean()),
        "median_r": float(np.median(values)),
        "std_r_ddof0": float(values.std(ddof=0)),
    }


def main() -> None:
    plot_paths = (MATRICES_PLOT_PATH, DISTRIBUTION_PLOT_PATH)
    data_paths = (CORRELATIONS_PATH, SUMMARY_PATH, REPORT_PATH)
    output_paths = (*plot_paths, *data_paths)
    existing_outputs = [path for path in output_paths if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing correlation outputs: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    required_inputs = (BETAS_PATH, CONDITIONS_PATH, SUMMARY_INPUT_PATH)
    missing_inputs = [path for path in required_inputs if not path.is_file()]
    if missing_inputs:
        raise FileNotFoundError(
            "Required all-run GLM inputs are missing: "
            + ", ".join(str(path) for path in missing_inputs)
        )

    betas = np.load(BETAS_PATH)
    conditions = CONDITIONS_PATH.read_text(encoding="utf-8").splitlines()
    glm_summary = pd.read_csv(SUMMARY_INPUT_PATH)
    expected_order_string = "|".join(EXPECTED_CONDITIONS)

    if betas.shape != (N_RUNS, len(EXPECTED_CONDITIONS), N_VOXELS):
        raise ValueError(
            "Expected all-run Beta shape "
            f"({N_RUNS}, {len(EXPECTED_CONDITIONS)}, {N_VOXELS}), got {betas.shape}."
        )
    if conditions != list(EXPECTED_CONDITIONS):
        raise ValueError(
            f"Unexpected Beta condition order: {conditions}; "
            f"expected {list(EXPECTED_CONDITIONS)}."
        )
    if not np.isfinite(betas).all():
        raise ValueError("All-run Beta input contains NaN or Inf.")
    if len(glm_summary) != N_RUNS or not glm_summary["condition_order"].eq(
        expected_order_string
    ).all():
        raise ValueError("The all-run GLM summary does not confirm the expected order.")
    if not np.all(np.std(betas, axis=2) > 0):
        raise ValueError("At least one condition/run Beta pattern has zero variance.")

    run_pairs = list(combinations(range(N_RUNS), 2))
    condition_matrices = {
        condition: np.full((N_RUNS, N_RUNS), np.nan, dtype=np.float64)
        for condition in conditions
    }
    records = []
    same_condition_values = []
    different_condition_values = []

    for run_a, run_b in run_pairs:
        for condition_a_index, condition_a in enumerate(conditions):
            for condition_b_index, condition_b in enumerate(conditions):
                value = pearson_correlation(
                    betas[run_a, condition_a_index],
                    betas[run_b, condition_b_index],
                )
                relation = (
                    "same_condition"
                    if condition_a == condition_b
                    else "different_condition"
                )
                records.append(
                    {
                        "run_a": run_a,
                        "run_b": run_b,
                        "condition_a": condition_a,
                        "condition_b": condition_b,
                        "relation": relation,
                        "pearson_r": value,
                    }
                )
                if condition_a == condition_b:
                    same_condition_values.append(value)
                    condition_matrices[condition_a][run_a, run_b] = value
                    condition_matrices[condition_a][run_b, run_a] = value
                else:
                    different_condition_values.append(value)

    correlations = pd.DataFrame.from_records(records)
    same_values = np.asarray(same_condition_values, dtype=np.float64)
    different_values = np.asarray(different_condition_values, dtype=np.float64)
    expected_run_pairs = N_RUNS * (N_RUNS - 1) // 2
    if len(run_pairs) != expected_run_pairs:
        raise ValueError(f"Expected {expected_run_pairs} distinct run pairs.")
    if same_values.size != expected_run_pairs * len(conditions):
        raise ValueError(f"Unexpected same-condition correlation count: {same_values.size}.")
    if different_values.size != expected_run_pairs * len(conditions) * (
        len(conditions) - 1
    ):
        raise ValueError(
            f"Unexpected different-condition correlation count: {different_values.size}."
        )
    if not np.isfinite(correlations["pearson_r"].to_numpy()).all():
        raise ValueError("Correlation results contain NaN or Inf.")
    for condition, matrix in condition_matrices.items():
        if not np.allclose(matrix, matrix.T, equal_nan=True):
            raise ValueError(f"{condition} cross-run correlation matrix is not symmetric.")
        if not np.isnan(np.diag(matrix)).all():
            raise ValueError(f"{condition} matrix diagonal should exclude same-run pairs.")

    summary_rows = [
        summarize(
            np.asarray(
                [
                    record["pearson_r"]
                    for record in records
                    if record["relation"] == "same_condition"
                    and record["condition_a"] == condition
                ],
                dtype=np.float64,
            ),
            "same_condition_by_category",
            condition,
        )
        for condition in conditions
    ]
    summary_rows.extend(
        [
            summarize(same_values, "same_condition_all", "all_conditions"),
            summarize(different_values, "different_condition_all", "all_conditions"),
        ]
    )
    summary = pd.DataFrame(summary_rows)

    figure, axes = plt.subplots(2, 4, figsize=(18, 9), constrained_layout=True)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#d9d9d9")
    image = None
    run_labels = [f"Run {run_id}" for run_id in range(N_RUNS)]
    for axis, condition in zip(axes.flat, conditions):
        matrix = np.ma.masked_invalid(condition_matrices[condition])
        image = axis.imshow(
            matrix,
            vmin=-1,
            vmax=1,
            cmap=cmap,
            interpolation="nearest",
            aspect="equal",
        )
        axis.set_title(condition)
        axis.set_xticks(np.arange(N_RUNS))
        axis.set_xticklabels(run_labels, rotation=45, ha="right", fontsize=7)
        axis.set_yticks(np.arange(N_RUNS))
        axis.set_yticklabels(run_labels, fontsize=7)
        axis.set_xlabel("Run")
        axis.set_ylabel("Run")
    figure.suptitle(
        "Haxby Subject 2: Same-condition Beta pattern correlations across runs",
        fontsize=14,
    )
    colorbar = figure.colorbar(image, ax=axes.ravel().tolist(), shrink=0.82, pad=0.02)
    colorbar.set_label("Pearson correlation across 464 VT voxels")
    figure.text(
        0.5,
        0.002,
        "Gray diagonal = same-run comparisons excluded; all other cells compare different runs.",
        ha="center",
        fontsize=9,
    )
    figure.savefig(MATRICES_PLOT_PATH, dpi=180, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5.5))
    bins = np.linspace(-1, 1, 51)
    axis.hist(
        same_values,
        bins=bins,
        density=True,
        alpha=0.55,
        color="#3478bf",
        label=f"Same condition (n={same_values.size})",
    )
    axis.hist(
        different_values,
        bins=bins,
        density=True,
        alpha=0.5,
        color="#e08235",
        label=f"Different conditions (n={different_values.size})",
    )
    axis.axvline(
        same_values.mean(),
        color="#164a7b",
        linestyle="--",
        linewidth=1.6,
        label=f"Same-condition mean = {same_values.mean():.3f}",
    )
    axis.axvline(
        different_values.mean(),
        color="#a44f12",
        linestyle="--",
        linewidth=1.6,
        label=f"Different-condition mean = {different_values.mean():.3f}",
    )
    axis.set_xlim(-1, 1)
    axis.set_xlabel("Pearson correlation across 464 VT voxels")
    axis.set_ylabel("Density")
    axis.set_title("Cross-run Beta pattern similarity: same vs different conditions")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(DISTRIBUTION_PLOT_PATH, dpi=180, bbox_inches="tight")
    plt.close(figure)

    existing_outputs = [path for path in data_paths if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite outputs that appeared during analysis: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    correlations.to_csv(CORRELATIONS_PATH, index=False, float_format="%.17g")
    summary.to_csv(SUMMARY_PATH, index=False, float_format="%.17g")

    report_lines = [
        "Haxby Subject 2: Run 0-11 cross-run Beta pattern correlation analysis",
        "",
        f"Input: {BETAS_PATH.name}; shape={betas.shape}.",
        "Condition order: " + ", ".join(conditions) + ".",
        "Pearson correlations compare Beta vectors across 464 VT voxels.",
        "Beta inputs were not standardized or otherwise transformed before correlation.",
        "Only unordered pairs of different runs were included; no within-run pairs were used.",
        f"Run pairs: {expected_run_pairs}; same-condition comparisons: {same_values.size}; "
        f"different-condition comparisons: {different_values.size}.",
        "Per-condition 12x12 matrices have NaN diagonals because same-run comparisons are excluded.",
        "Summary standard deviations use ddof=0.",
        "",
        "Same-condition cross-run correlation summary:",
        summary.loc[
            summary["group"].eq("same_condition_by_category"),
            ["condition", "n_correlations", "mean_r", "median_r", "std_r_ddof0"],
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}"),
        "",
        "Pooled same-vs-different condition summary:",
        summary.loc[
            summary["group"].isin(
                ["same_condition_all", "different_condition_all"]
            ),
            ["group", "n_correlations", "mean_r", "median_r", "std_r_ddof0"],
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}"),
        "",
        "Interpretation limits: correlations describe spatial pattern similarity, not causal effects, "
        "statistical significance, or classification accuracy.",
        "The GLM event onsets/durations were approximated from contiguous Volume-label blocks within "
        "each Run; they are not exact original stimulus presentation times. Result interpretation "
        "should account for possible design timing/modeling error.",
        "",
        f"Matrix plot: {MATRICES_PLOT_PATH.name}",
        f"Distribution plot: {DISTRIBUTION_PLOT_PATH.name}",
        f"Underlying cross-run correlations (all 4,224 different-run condition pairs): "
        f"{CORRELATIONS_PATH.name}",
        f"Summary CSV: {SUMMARY_PATH.name}",
    ]
    REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    correlations_check = pd.read_csv(CORRELATIONS_PATH)
    summary_check = pd.read_csv(SUMMARY_PATH)
    if len(correlations_check) != 4_224 or len(summary_check) != 10:
        raise ValueError("Saved CSV outputs failed row-count verification.")
    if not np.isfinite(correlations_check["pearson_r"].to_numpy()).all():
        raise ValueError("Saved correlation CSV contains NaN or Inf.")

    print(f"Input Beta shape: {betas.shape}")
    print(f"Condition order: {conditions}")
    print(f"Different-run pairs: {expected_run_pairs}")
    print("Same-condition cross-run correlations (66 pairs per category):")
    print(
        summary.loc[
            summary["group"].eq("same_condition_by_category"),
            ["condition", "n_correlations", "mean_r", "median_r", "std_r_ddof0"],
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print("Pooled same-vs-different condition correlations:")
    print(
        summary.loc[
            summary["group"].isin(
                ["same_condition_all", "different_condition_all"]
            ),
            ["group", "n_correlations", "mean_r", "median_r", "std_r_ddof0"],
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print(f"Correlation matrices plot: {MATRICES_PLOT_PATH}")
    print(f"Correlation distribution plot: {DISTRIBUTION_PLOT_PATH}")
    print(f"Underlying correlations CSV: {CORRELATIONS_PATH}")
    print(f"Summary CSV: {SUMMARY_PATH}")
    print(f"Text report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
