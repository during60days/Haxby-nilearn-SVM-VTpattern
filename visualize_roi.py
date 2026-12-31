from pathlib import Path

import numpy as np
from nilearn import plotting
from nilearn.datasets import fetch_haxby
from nilearn.image import load_img, mean_img


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"


def main() -> None:
    # Reuse Nilearn's local Haxby cache and load Subject 2's functional image.
    dataset = fetch_haxby()
    func_img = load_img(dataset.func[0])

    # Load the ventral temporal ROI mask and inspect its spatial metadata.
    mask_img = load_img(dataset.mask_vt[0])
    mask_data = np.asanyarray(mask_img.dataobj)
    spatial_resolution = mask_img.header.get_zooms()[:3]
    spatial_unit, _ = mask_img.header.get_xyzt_units()
    nonzero_voxels = np.count_nonzero(mask_data)

    print(f"mask_vt 影像维度: {mask_img.shape}")
    print(f"mask_vt 空间分辨率: {spatial_resolution} {spatial_unit}")
    print(f"mask_vt 非零 voxel 数量: {nonzero_voxels}")

    # Average the functional signal over all time points before plotting.
    functional_mean = mean_img(func_img)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "haxby_subject2_vt_roi_overlay.png"

    display = plotting.plot_epi(
        functional_mean,
        display_mode="ortho",
        title="Haxby Subject 2: Ventral Temporal ROI",
    )
    display.add_overlay(
        mask_img,
        threshold=0.5,
        cmap="autumn",
        transparency=0.8,
    )
    display.savefig(output_path)
    display.close()
    print(f"ROI 三正交切面图: {output_path}")


if __name__ == "__main__":
    main()
