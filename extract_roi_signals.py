from pathlib import Path

import numpy as np
import pandas as pd
from nilearn.datasets import fetch_haxby
from nilearn.maskers import NiftiMasker


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"


def main() -> None:
    # fetch_haxby reuses the locally cached Subject 2 dataset.
    dataset = fetch_haxby()

    # Keep extraction unprocessed: no scaling, detrending, smoothing, or filtering.
    masker = NiftiMasker(
        mask_img=dataset.mask_vt[0],
        standardize=False,
        detrend=False,
        smoothing_fwhm=None,
        high_variance_confounds=False,
        low_pass=None,
        high_pass=None,
        reports=False,
    )
    signals = masker.fit_transform(dataset.func[0])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    signals_path = OUTPUT_DIR / "haxby_subject2_vt_signals.npy"
    np.save(signals_path, signals)

    time_points, voxel_count = signals.shape
    print(f"提取矩阵 shape: {signals.shape}")
    print(f"时间点数量: {time_points}")
    print(f"voxel 特征数量: {voxel_count}")
    print(f"是否存在 NaN: {np.isnan(signals).any()}")
    print(f"是否存在 Inf: {np.isinf(signals).any()}")
    print(f"信号矩阵已保存: {signals_path}")

    labels = pd.read_csv(dataset.session_target[0], sep=r"\s+")
    labels_match = len(labels) == time_points
    print(f"标签行数: {len(labels)}")
    print(f"标签行数与提取矩阵行数一致: {labels_match}")


if __name__ == "__main__":
    main()
