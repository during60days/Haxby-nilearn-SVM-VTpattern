from pathlib import Path

import numpy as np
import pandas as pd

from build_design_matrix import (
    N_RUN_VOLUMES,
    STIMULUS_CONDITIONS,
    TR_SECONDS,
    create_run_design_matrix,
)


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
RAW_SIGNALS_PATH = OUTPUT_DIR / "haxby_subject2_vt_signals.npy"
LABELS_PATH = Path.home() / "nilearn_data" / "haxby2001" / "subj2" / "labels.txt"
RUN0_BETAS_PATH = OUTPUT_DIR / "haxby_run0_betas.npy"
RUN0_CONDITIONS_PATH = OUTPUT_DIR / "haxby_run0_beta_conditions.txt"
ALL_RUN_BETAS_PATH = OUTPUT_DIR / "haxby_subject2_betas_all_runs.npy"
ALL_RUN_CONSTANTS_PATH = OUTPUT_DIR / "haxby_subject2_constant_betas_all_runs.npy"
SUMMARY_PATH = OUTPUT_DIR / "haxby_subject2_glm_all_runs_summary.csv"

N_RUNS = 12
EXPECTED_VOXELS = 464
RUN0_BETA_TOLERANCE = 1e-10
EVENT_TIMING_NOTE = (
    "Run-local onsets/durations are approximated from contiguous Volume labels "
    "in labels.txt; they are not exact original stimulus presentation times."
)


def main() -> None:
    output_paths = (ALL_RUN_BETAS_PATH, ALL_RUN_CONSTANTS_PATH, SUMMARY_PATH)
    existing_outputs = [path for path in output_paths if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing all-run GLM outputs: "
            + ", ".join(str(path) for path in existing_outputs)
        )
    required_inputs = (
        RAW_SIGNALS_PATH,
        LABELS_PATH,
        RUN0_BETAS_PATH,
        RUN0_CONDITIONS_PATH,
    )
    missing_inputs = [path for path in required_inputs if not path.is_file()]
    if missing_inputs:
        raise FileNotFoundError(
            "Required existing inputs are missing: "
            + ", ".join(str(path) for path in missing_inputs)
        )

    raw_signals = np.load(RAW_SIGNALS_PATH)
    labels = pd.read_csv(LABELS_PATH, sep=r"\s+")
    existing_run0_betas = np.load(RUN0_BETAS_PATH)
    existing_run0_conditions = RUN0_CONDITIONS_PATH.read_text(
        encoding="utf-8"
    ).splitlines()

    if raw_signals.shape != (N_RUNS * N_RUN_VOLUMES, EXPECTED_VOXELS):
        raise ValueError(
            "Expected raw signal shape "
            f"({N_RUNS * N_RUN_VOLUMES}, {EXPECTED_VOXELS}), got {raw_signals.shape}."
        )
    if not np.isfinite(raw_signals).all():
        raise ValueError("Raw VT signals contain NaN or Inf.")
    if not {"labels", "chunks"}.issubset(labels.columns):
        raise ValueError("labels.txt must contain 'labels' and 'chunks' columns.")
    if labels[["labels", "chunks"]].isna().any().any():
        raise ValueError("labels.txt contains missing labels or chunk IDs.")
    if len(labels) != raw_signals.shape[0]:
        raise ValueError(
            f"Signal rows ({raw_signals.shape[0]}) do not match label rows ({len(labels)})."
        )

    chunk_values = labels["chunks"].to_numpy()
    run_ids = np.sort(pd.unique(chunk_values))
    expected_run_ids = np.arange(N_RUNS)
    if not np.array_equal(run_ids, expected_run_ids):
        raise ValueError(
            f"Expected chunk IDs 0 through {N_RUNS - 1}, got {run_ids.tolist()}."
        )
    run_counts = labels.groupby("chunks", sort=True).size()
    if not np.array_equal(run_counts.to_numpy(), np.full(N_RUNS, N_RUN_VOLUMES)):
        raise ValueError(
            f"Every Run must have {N_RUN_VOLUMES} volumes; got {run_counts.to_dict()}."
        )

    if existing_run0_betas.shape != (len(STIMULUS_CONDITIONS), EXPECTED_VOXELS):
        raise ValueError(
            f"Unexpected existing Run 0 Beta shape: {existing_run0_betas.shape}."
        )
    if not np.isfinite(existing_run0_betas).all():
        raise ValueError("Existing Run 0 Betas contain NaN or Inf.")
    if existing_run0_conditions != list(STIMULUS_CONDITIONS):
        raise ValueError(
            "Existing Run 0 condition order differs from the fixed output order: "
            f"{existing_run0_conditions}"
        )

    all_run_betas = np.empty(
        (N_RUNS, len(STIMULUS_CONDITIONS), EXPECTED_VOXELS),
        dtype=np.float64,
    )
    all_run_constants = np.empty((N_RUNS, EXPECTED_VOXELS), dtype=np.float64)
    summary_rows = []
    run0_max_abs_difference = None
    run0_mean_abs_difference = None

    for run_id in range(N_RUNS):
        design_matrix, events, design_run_indices, frame_times, _ = (
            create_run_design_matrix(run_id)
        )
        expected_indices = np.flatnonzero(chunk_values == run_id)
        if not np.array_equal(design_run_indices, expected_indices):
            raise ValueError(f"Run {run_id}: design and signal indices do not match.")
        if len(design_run_indices) != N_RUN_VOLUMES:
            raise ValueError(
                f"Run {run_id}: expected {N_RUN_VOLUMES} volumes, "
                f"got {len(design_run_indices)}."
            )
        if design_matrix.shape != (N_RUN_VOLUMES, 9):
            raise ValueError(
                f"Run {run_id}: unexpected design matrix shape {design_matrix.shape}."
            )
        if list(design_matrix.columns) != [*STIMULUS_CONDITIONS, "constant"]:
            raise ValueError(
                f"Run {run_id}: unexpected design column order "
                f"{list(design_matrix.columns)}."
            )

        design_values = design_matrix.to_numpy(dtype=np.float64)
        if not np.isfinite(design_values).all():
            raise ValueError(f"Run {run_id}: design matrix contains NaN or Inf.")
        if not np.array_equal(
            frame_times, np.arange(N_RUN_VOLUMES, dtype=np.float64) * TR_SECONDS
        ):
            raise ValueError(f"Run {run_id}: frame times do not match the TR.")
        if not np.array_equal(
            design_matrix.index.to_numpy(dtype=np.float64), frame_times
        ):
            raise ValueError(f"Run {run_id}: design rows do not match frame times.")

        design_rank = int(np.linalg.matrix_rank(design_values))
        if design_rank != design_values.shape[1]:
            raise ValueError(
                f"Run {run_id}: design matrix is rank deficient "
                f"({design_rank}/{design_values.shape[1]})."
            )

        run_bold = raw_signals[design_run_indices].astype(np.float64, copy=False)
        if run_bold.shape != (N_RUN_VOLUMES, EXPECTED_VOXELS):
            raise ValueError(f"Run {run_id}: unexpected BOLD shape {run_bold.shape}.")
        coefficients, _, fit_rank, _ = np.linalg.lstsq(
            design_values, run_bold, rcond=None
        )
        if fit_rank != design_values.shape[1]:
            raise ValueError(
                f"Run {run_id}: fit rank is {fit_rank}/{design_values.shape[1]}."
            )
        if not np.isfinite(coefficients).all():
            raise ValueError(f"Run {run_id}: fitted coefficients contain NaN or Inf.")

        condition_betas = coefficients[:-1, :]
        constant_betas = coefficients[-1, :]
        if condition_betas.shape != (len(STIMULUS_CONDITIONS), EXPECTED_VOXELS):
            raise ValueError(
                f"Run {run_id}: unexpected condition Beta shape {condition_betas.shape}."
            )
        if not np.isfinite(condition_betas).all() or not np.isfinite(constant_betas).all():
            raise ValueError(f"Run {run_id}: Beta values contain NaN or Inf.")

        all_run_betas[run_id] = condition_betas
        all_run_constants[run_id] = constant_betas

        beta_difference = None
        if run_id == 0:
            differences = np.abs(condition_betas - existing_run0_betas)
            run0_max_abs_difference = float(differences.max())
            run0_mean_abs_difference = float(differences.mean())
            beta_difference = run0_max_abs_difference
            print(
                "Run 0 comparison with existing Betas: "
                f"max_abs_diff={run0_max_abs_difference:.12g}, "
                f"mean_abs_diff={run0_mean_abs_difference:.12g}"
            )
            if not np.allclose(
                condition_betas,
                existing_run0_betas,
                rtol=RUN0_BETA_TOLERANCE,
                atol=RUN0_BETA_TOLERANCE,
            ):
                raise ValueError(
                    "New Run 0 Betas differ from the existing result beyond "
                    f"tolerance {RUN0_BETA_TOLERANCE:g} "
                    f"(max_abs_diff={run0_max_abs_difference:.12g}); "
                    "no all-run output files were written."
                )

        summary_rows.append(
            {
                "run_id": run_id,
                "volume_count": len(design_run_indices),
                "event_count": len(events),
                "design_rows": design_matrix.shape[0],
                "design_columns": design_matrix.shape[1],
                "design_rank": design_rank,
                "design_full_column_rank": design_rank == design_values.shape[1],
                "design_has_nan": bool(np.isnan(design_values).any()),
                "design_has_inf": bool(np.isinf(design_values).any()),
                "design_condition_number": float(np.linalg.cond(design_values)),
                "beta_rows": condition_betas.shape[0],
                "beta_voxels": condition_betas.shape[1],
                "beta_has_nan": bool(np.isnan(condition_betas).any()),
                "beta_has_inf": bool(np.isinf(condition_betas).any()),
                "beta_min": float(condition_betas.min()),
                "beta_max": float(condition_betas.max()),
                "beta_mean": float(condition_betas.mean()),
                "beta_std": float(condition_betas.std()),
                "constant_beta_min": float(constant_betas.min()),
                "constant_beta_max": float(constant_betas.max()),
                "constant_beta_mean": float(constant_betas.mean()),
                "constant_beta_std": float(constant_betas.std()),
                "run0_max_abs_diff_from_existing": beta_difference,
                "condition_order": "|".join(STIMULUS_CONDITIONS),
                "event_timing_basis": EVENT_TIMING_NOTE,
            }
        )

        print(
            f"Run {run_id}: X={design_matrix.shape}, rank={design_rank}/9, "
            f"events={len(events)}, Beta={condition_betas.shape}, "
            f"finite=True"
        )

    if run0_max_abs_difference is None or run0_mean_abs_difference is None:
        raise RuntimeError("Run 0 comparison was not completed.")
    if all_run_betas.shape != (N_RUNS, 8, EXPECTED_VOXELS):
        raise ValueError(f"Unexpected all-run Beta shape: {all_run_betas.shape}.")
    if all_run_constants.shape != (N_RUNS, EXPECTED_VOXELS):
        raise ValueError(f"Unexpected constant Beta shape: {all_run_constants.shape}.")
    if not np.isfinite(all_run_betas).all() or not np.isfinite(all_run_constants).all():
        raise ValueError("All-run Beta arrays contain NaN or Inf.")

    existing_outputs = [path for path in output_paths if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite outputs that appeared during fitting: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    summary = pd.DataFrame(summary_rows)
    np.save(ALL_RUN_BETAS_PATH, all_run_betas)
    np.save(ALL_RUN_CONSTANTS_PATH, all_run_constants)
    summary.to_csv(SUMMARY_PATH, index=False, float_format="%.12g")

    print(f"Fixed condition order: {list(STIMULUS_CONDITIONS)}")
    print(f"All-run condition Beta array saved: {ALL_RUN_BETAS_PATH} {all_run_betas.shape}")
    print(
        f"All-run constant Beta array saved: "
        f"{ALL_RUN_CONSTANTS_PATH} {all_run_constants.shape}"
    )
    print(f"Per-run summary saved: {SUMMARY_PATH} ({len(summary)} rows)")
    print(
        f"Run 0 difference: max absolute={run0_max_abs_difference:.12g}, "
        f"mean absolute={run0_mean_abs_difference:.12g}"
    )
    print(
        "Timing note: onsets/durations are approximate Run-local timings from "
        "Volume label blocks, not exact original stimulus presentation times."
    )
    print("No GLM was refit for an existing run, no Beta scaling, and no classifier was trained.")


if __name__ == "__main__":
    main()
