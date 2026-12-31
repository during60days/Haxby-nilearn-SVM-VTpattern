from pathlib import Path

import numpy as np
import pandas as pd

from build_design_matrix import (
    N_RUN_VOLUMES,
    TR_SECONDS,
    create_run0_design_matrix,
)


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
RAW_SIGNALS_PATH = OUTPUT_DIR / "haxby_subject2_vt_signals.npy"
LABELS_PATH = Path.home() / "nilearn_data" / "haxby2001" / "subj2" / "labels.txt"
BETA_PATH = OUTPUT_DIR / "haxby_run0_betas.npy"
CONDITION_NAMES_PATH = OUTPUT_DIR / "haxby_run0_beta_conditions.txt"
CONSTANT_BETA_PATH = OUTPUT_DIR / "haxby_run0_constant_beta.npy"
EXPECTED_VOXELS = 464


def main() -> None:
    output_paths = (BETA_PATH, CONDITION_NAMES_PATH, CONSTANT_BETA_PATH)
    existing_outputs = [path for path in output_paths if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing GLM outputs: "
            + ", ".join(str(path) for path in existing_outputs)
        )
    if not RAW_SIGNALS_PATH.is_file() or not LABELS_PATH.is_file():
        raise FileNotFoundError("The existing raw VT signals or labels.txt are missing.")

    raw_signals = np.load(RAW_SIGNALS_PATH)
    labels = pd.read_csv(LABELS_PATH, sep=r"\s+")
    if raw_signals.ndim != 2 or raw_signals.shape[1] != EXPECTED_VOXELS:
        raise ValueError(
            f"Expected raw signal shape (timepoints, {EXPECTED_VOXELS}), "
            f"got {raw_signals.shape}."
        )
    if len(labels) != raw_signals.shape[0]:
        raise ValueError(
            "Raw signal and label row counts differ: "
            f"{raw_signals.shape[0]} vs {len(labels)}."
        )

    run0_indices = np.flatnonzero(labels["chunks"].to_numpy() == 0)
    expected_run0_indices = np.arange(N_RUN_VOLUMES)
    if not np.array_equal(run0_indices, expected_run0_indices):
        raise ValueError(
            "Run 0 labels do not map exactly to the first 121 raw-signal rows; "
            "stopping rather than guessing an alignment."
        )
    if not np.isfinite(raw_signals[run0_indices]).all():
        raise ValueError("Run 0 raw BOLD signals contain NaN or Inf.")

    design_matrix, events, design_run_indices, frame_times, _ = (
        create_run0_design_matrix()
    )
    if not np.array_equal(design_run_indices, run0_indices):
        raise ValueError("Design-matrix and raw-signal Run 0 indices do not match.")
    if design_matrix.shape[0] != len(run0_indices):
        raise ValueError(
            "Design-matrix rows do not match Run 0 BOLD volumes: "
            f"{design_matrix.shape[0]} vs {len(run0_indices)}."
        )
    expected_frame_times = np.arange(N_RUN_VOLUMES, dtype=float) * TR_SECONDS
    if not np.array_equal(frame_times, expected_frame_times):
        raise ValueError("Design-matrix frame times do not match TR and Run 0 volumes.")
    if not np.array_equal(design_matrix.index.to_numpy(dtype=float), frame_times):
        raise ValueError("Design-matrix row times do not match the BOLD frame times.")

    condition_names = [
        column for column in design_matrix.columns if column != "constant"
    ]
    if len(condition_names) != 8 or "constant" not in design_matrix.columns:
        raise ValueError(
            f"Expected 8 condition columns plus constant, got {list(design_matrix.columns)}."
        )

    design_values = design_matrix.to_numpy(dtype=np.float64)
    run0_bold = raw_signals[run0_indices].astype(np.float64, copy=False)
    if design_values.shape != (N_RUN_VOLUMES, 9):
        raise ValueError(f"Unexpected X shape: {design_values.shape}")
    if run0_bold.shape != (N_RUN_VOLUMES, EXPECTED_VOXELS):
        raise ValueError(f"Unexpected Run 0 Y shape: {run0_bold.shape}")

    beta_all, _, rank, _ = np.linalg.lstsq(design_values, run0_bold, rcond=None)
    if rank != design_values.shape[1]:
        raise ValueError(
            f"Design matrix is rank deficient ({rank}/{design_values.shape[1]}), "
            "so unique beta estimates cannot be guaranteed."
        )
    if not np.isfinite(beta_all).all():
        raise ValueError("Fitted beta coefficients contain NaN or Inf.")

    condition_indices = [
        design_matrix.columns.get_loc(condition) for condition in condition_names
    ]
    constant_index = design_matrix.columns.get_loc("constant")
    condition_betas = beta_all[condition_indices, :]
    constant_betas = beta_all[constant_index, :]
    if condition_betas.shape != (8, EXPECTED_VOXELS):
        raise ValueError(f"Unexpected condition beta shape: {condition_betas.shape}")
    if not np.isfinite(condition_betas).all() or not np.isfinite(constant_betas).all():
        raise ValueError("Condition or constant beta values contain NaN or Inf.")

    np.save(BETA_PATH, condition_betas)
    CONDITION_NAMES_PATH.write_text("\n".join(condition_names) + "\n", encoding="utf-8")
    np.save(CONSTANT_BETA_PATH, constant_betas)

    sample = pd.DataFrame(
        condition_betas[:, :5],
        index=condition_names,
        columns=[f"Voxel {index}" for index in range(5)],
    )
    print(f"Raw VT signal matrix shape: {raw_signals.shape}")
    print(f"Run 0 BOLD shape used for fitting: {run0_bold.shape}")
    print(f"Design matrix shape: {design_values.shape}; rank: {rank}")
    print(f"Condition Beta shape: {condition_betas.shape}")
    print(f"Condition row order: {condition_names}")
    print("Any NaN in condition Betas:", bool(np.isnan(condition_betas).any()))
    print("Any Inf in condition Betas:", bool(np.isinf(condition_betas).any()))
    print("First 5 voxels' Betas (first 8 rows follow the condition-name file):")
    print(sample.to_string(float_format=lambda value: f"{value:.6f}"))
    print(
        "Constant is an intercept, not a stimulus class; its beta is saved separately "
        f"with shape {constant_betas.shape} to {CONSTANT_BETA_PATH}."
    )
    print(f"Condition Betas saved: {BETA_PATH}")
    print(f"Condition names saved in matching row order: {CONDITION_NAMES_PATH}")
    print(
        f"Alignment checks passed: {len(run0_indices)} rows, "
        f"TR={TR_SECONDS} s, {len(events)} stimulus events."
    )
    print("Exploratory Run 0 OLS only; no classifier or accuracy was computed.")


if __name__ == "__main__":
    main()
