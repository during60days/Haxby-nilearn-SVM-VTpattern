from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
SIGNALS_PATH = OUTPUT_DIR / "haxby_subject2_vt_signals.npy"
LABELS_PATH = Path.home() / "nilearn_data/haxby2001/subj2/labels.txt"
PSC_PATH = OUTPUT_DIR / "haxby_subject2_vt_signals_psc_per_run.npy"


def main() -> None:
    signals = np.load(SIGNALS_PATH)
    labels = pd.read_csv(LABELS_PATH, sep=r"\s+")

    if signals.ndim != 2:
        raise ValueError(f"Expected a 2D signal matrix, got shape {signals.shape}")
    if "chunks" not in labels.columns:
        raise ValueError("The labels file must contain a 'chunks' column.")
    if len(labels) != signals.shape[0]:
        raise ValueError(
            "Signal and label row counts differ: "
            f"{signals.shape[0]} signal rows vs {len(labels)} labels"
        )

    chunk_ids = labels["chunks"].to_numpy()
    run_ids = pd.unique(chunk_ids)
    psc = np.empty(signals.shape, dtype=np.float32)
    max_abs_run_mean = 0.0

    for run_id in run_ids:
        run_indices = np.flatnonzero(chunk_ids == run_id)
        run_signals = signals[run_indices]

        # Use each voxel's mean within this run as its PSC baseline.
        baseline = run_signals.mean(axis=0, dtype=np.float64)
        if not np.isfinite(baseline).all():
            raise ValueError(f"Non-finite baseline detected in run {run_id}.")
        if np.any(baseline == 0):
            raise ValueError(f"Zero baseline detected in run {run_id}.")

        psc[run_indices] = (
            (run_signals - baseline) / baseline * 100.0
        ).astype(np.float32)
        run_mean_error = np.abs(psc[run_indices].mean(axis=0)).max()
        max_abs_run_mean = max(max_abs_run_mean, float(run_mean_error))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(PSC_PATH, psc)

    print(f"原始矩阵 shape: {signals.shape}")
    print(f"PSC 矩阵 shape: {psc.shape}")
    print(f"按 run 计算的 run 数量: {len(run_ids)}")
    print(f"PSC 是否包含 NaN: {np.isnan(psc).any()}")
    print(f"PSC 是否包含 Inf: {np.isinf(psc).any()}")
    print(f"各 run 内 PSC 均值最大绝对值 (%): {max_abs_run_mean:.8g}")
    print(f"PSC 矩阵已保存: {PSC_PATH}")
    print(
        "说明：PSC 是信号表示方式转换，不会自动解决 HRF 延迟、"
        "时间自相关或实验条件混杂问题。"
    )


if __name__ == "__main__":
    main()
