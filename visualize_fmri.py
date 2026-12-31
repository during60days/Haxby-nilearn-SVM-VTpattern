from pathlib import Path

from nilearn import plotting
from nilearn.datasets import fetch_haxby
from nilearn.image import index_img, load_img, mean_img


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"


def main() -> None:
    # fetch_haxby reuses the cached Haxby Subject 2 files when they are present.
    dataset = fetch_haxby()
    func_img = load_img(dataset.func[0])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Select one actual volume (time point) from the 4D functional image.
    first_volume = index_img(func_img, 0)
    volume_output = OUTPUT_DIR / "haxby_subject2_volume_0.png"
    plotting.plot_epi(
        first_volume,
        display_mode="ortho",
        title="Haxby Subject 2: Functional Volume 0",
        output_file=volume_output,
    )
    print(f"单个 Volume 三正交切面图: {volume_output}")

    # Average the functional signal across all time points (the 4th dimension).
    average_img = mean_img(func_img)
    mean_output = OUTPUT_DIR / "haxby_subject2_mean_image.png"
    plotting.plot_epi(
        average_img,
        display_mode="ortho",
        title="Haxby Subject 2: Mean Functional Image",
        output_file=mean_output,
    )
    print(f"4D 影像平均图: {mean_output}")


if __name__ == "__main__":
    main()
