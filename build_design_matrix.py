from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from nilearn.glm.first_level import make_first_level_design_matrix


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
CACHE_DIR = Path.home() / "nilearn_data" / "haxby2001"
FUNCTIONAL_PATH = CACHE_DIR / "subj2" / "bold.nii.gz"
LABELS_PATH = CACHE_DIR / "subj2" / "labels.txt"
OUTPUT_PATH = OUTPUT_DIR / "haxby_run0_design_matrix.png"

RUN_ID = 0
TR_SECONDS = 2.5
N_RUN_VOLUMES = 121
STIMULUS_CONDITIONS = (
    "bottle",
    "cat",
    "chair",
    "face",
    "house",
    "scissors",
    "scrambledpix",
    "shoe",
)


def create_run_design_matrix(run_id: int) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    tuple[int, ...],
]:
    if not FUNCTIONAL_PATH.is_file() or not LABELS_PATH.is_file():
        raise FileNotFoundError(
            "Expected cached Haxby Subject 2 bold.nii.gz and labels.txt; "
            "this script does not download data."
        )

    functional_shape = nib.load(FUNCTIONAL_PATH).shape
    labels = pd.read_csv(LABELS_PATH, sep=r"\s+")
    if not {"labels", "chunks"}.issubset(labels.columns):
        raise ValueError("labels.txt must contain 'labels' and 'chunks' columns.")
    if len(labels) != functional_shape[-1]:
        raise ValueError(
            "Functional volume count and labels row count differ: "
            f"{functional_shape[-1]} vs {len(labels)}."
        )

    run_indices = np.flatnonzero(labels["chunks"].to_numpy() == run_id)
    if len(run_indices) != N_RUN_VOLUMES:
        raise ValueError(
            f"Expected {N_RUN_VOLUMES} Run {run_id} rows, found {len(run_indices)}."
        )
    if not np.array_equal(
        run_indices,
        np.arange(run_indices[0], run_indices[-1] + 1),
    ):
        raise ValueError(f"Run {run_id} rows are not contiguous in labels.txt.")

    run_labels = labels.iloc[run_indices]["labels"].astype("string").reset_index(drop=True)
    if run_labels.isna().any():
        raise ValueError(f"Run {run_id} contains missing labels.")
    allowed_labels = set(STIMULUS_CONDITIONS) | {"rest"}
    unexpected_labels = set(run_labels.astype(str)) - allowed_labels
    if unexpected_labels:
        raise ValueError(f"Unexpected Run {run_id} labels: {sorted(unexpected_labels)}")

    label_values = run_labels.to_numpy()
    block_starts = np.r_[0, np.flatnonzero(label_values[1:] != label_values[:-1]) + 1]
    block_ends = np.r_[block_starts[1:] - 1, len(run_labels) - 1]

    event_rows = []
    for start, end in zip(block_starts, block_ends):
        condition = str(run_labels.iloc[start])
        if condition == "rest":
            continue
        event_rows.append(
            {
                "onset": int(start) * TR_SECONDS,
                "duration": (int(end) - int(start) + 1) * TR_SECONDS,
                "trial_type": condition,
            }
        )

    events = pd.DataFrame(event_rows, columns=["onset", "duration", "trial_type"])
    event_conditions = set(events["trial_type"])
    if event_conditions != set(STIMULUS_CONDITIONS):
        raise ValueError(
            f"Run {run_id} events do not contain exactly the expected eight classes: "
            f"{sorted(event_conditions)}"
        )

    frame_times = np.arange(N_RUN_VOLUMES, dtype=float) * TR_SECONDS
    design_matrix = make_first_level_design_matrix(
        frame_times=frame_times,
        events=events,
        hrf_model="spm",
        drift_model=None,
    )
    expected_columns = [*STIMULUS_CONDITIONS, "constant"]
    if design_matrix.shape != (N_RUN_VOLUMES, 9):
        raise ValueError(f"Unexpected design matrix shape: {design_matrix.shape}")
    if set(design_matrix.columns) != set(expected_columns):
        raise ValueError(
            "Unexpected design matrix columns: "
            f"{list(design_matrix.columns)}"
        )
    design_matrix = design_matrix.loc[:, expected_columns]
    if "rest" in design_matrix.columns:
        raise ValueError("Rest should be an implicit baseline, not a separate column.")
    if not np.isfinite(design_matrix.to_numpy()).all():
        raise ValueError("Design matrix contains NaN or Inf values.")

    return design_matrix, events, run_indices, frame_times, functional_shape


def create_run0_design_matrix() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    tuple[int, ...],
]:
    return create_run_design_matrix(RUN_ID)


def main() -> None:
    (
        design_matrix,
        events,
        run_indices,
        frame_times,
        functional_shape,
    ) = create_run0_design_matrix()

    matrix_values = design_matrix.to_numpy(dtype=float)
    column_norms = np.linalg.norm(matrix_values, axis=0)
    if np.any(column_norms == 0):
        raise ValueError("Cannot visualize a zero-valued design matrix column.")
    display_values = (matrix_values / column_norms).T
    color_limit = float(np.max(np.abs(display_values)))

    figure, axis = plt.subplots(figsize=(13, 5.5))
    image = axis.imshow(
        display_values,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-color_limit, vcenter=0, vmax=color_limit),
        extent=(-0.5, N_RUN_VOLUMES - 0.5, len(design_matrix.columns) - 0.5, -0.5),
    )
    volume_ticks = np.arange(0, N_RUN_VOLUMES, 10)
    axis.set_xticks(volume_ticks)
    axis.set_xticklabels([f"{frame_times[index]:g}" for index in volume_ticks])
    axis.set_yticks(np.arange(len(design_matrix.columns)))
    axis.set_yticklabels(design_matrix.columns)
    axis.set_xlabel("Scan time from Run 0 start (seconds; TR = 2.5 s)")
    axis.set_ylabel("Model variable")
    axis.set_title("Haxby Subject 2 Run 0 GLM design matrix (SPM HRF)")
    colorbar = figure.colorbar(image, ax=axis, pad=0.02)
    colorbar.set_label("Per-column L2-normalized value (display only)")
    figure.text(
        0.5,
        0.015,
        "Columns are normalized only for visualization; the design matrix values are unchanged. "
        "Rest is implicit; no GLM was fitted.",
        ha="center",
        fontsize=9,
    )
    figure.subplots_adjust(left=0.16, right=0.92, top=0.9, bottom=0.14)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight")
    plt.close(figure)

    print(f"Functional image shape: {functional_shape}")
    print(f"Run {RUN_ID} volumes: {len(run_indices)}")
    print(f"TR: {TR_SECONDS} s")
    print("Stimulus events passed to Nilearn (rest omitted):")
    print(events.to_string(index=False))
    print(f"Design matrix columns: {list(design_matrix.columns)}")
    print(f"Design matrix shape: {design_matrix.shape}")
    print(f"Rows align with frame times: {len(design_matrix) == len(frame_times)}")
    print(f"Design matrix heatmap saved: {OUTPUT_PATH}")
    print("No GLM was fitted; no beta estimates were computed.")


if __name__ == "__main__":
    main()
