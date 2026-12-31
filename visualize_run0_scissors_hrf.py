from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from nilearn.glm.first_level import spm_hrf


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
LABELS_PATH = Path.home() / "nilearn_data" / "haxby2001" / "subj2" / "labels.txt"
OUTPUT_PATH = OUTPUT_DIR / "haxby_subject2_run0_scissors_hrf_prediction.png"

TR_SECONDS = 2.5
HRF_OVERSAMPLING = 50
HRF_TIME_LENGTH_SECONDS = 32.0
PLOT_END_SECONDS = 80.0


def main() -> None:
    labels = pd.read_csv(LABELS_PATH, sep=r"\s+")
    if not {"labels", "chunks"}.issubset(labels.columns):
        raise ValueError("labels.txt must contain 'labels' and 'chunks' columns.")

    run0_indices = np.flatnonzero(labels["chunks"].to_numpy() == 0)
    if not len(run0_indices) or not np.array_equal(
        run0_indices,
        np.arange(run0_indices[0], run0_indices[-1] + 1),
    ):
        raise ValueError("Run 0 labels are missing or are not a contiguous interval.")

    run0_labels = labels.iloc[run0_indices]["labels"].astype("string").reset_index(drop=True)
    if run0_labels.isna().any():
        raise ValueError("Run 0 contains missing labels.")

    block_starts = np.r_[0, np.flatnonzero(run0_labels.to_numpy()[1:] != run0_labels.to_numpy()[:-1]) + 1]
    block_ends = np.r_[block_starts[1:] - 1, len(run0_labels) - 1]
    scissors_blocks = [
        (int(start), int(end))
        for start, end in zip(block_starts, block_ends)
        if run0_labels.iloc[start] == "scissors"
    ]
    if len(scissors_blocks) != 1:
        raise ValueError(
            f"Expected one scissors block in Run 0, found {len(scissors_blocks)}."
        )

    start_volume, end_volume = scissors_blocks[0]
    n_volumes = end_volume - start_volume + 1
    onset_seconds = start_volume * TR_SECONDS
    duration_seconds = n_volumes * TR_SECONDS
    offset_seconds = onset_seconds + duration_seconds

    dt = TR_SECONDS / HRF_OVERSAMPLING
    time_seconds = np.arange(
        0.0,
        PLOT_END_SECONDS + dt / 2,
        dt,
    )
    stimulus = (
        (time_seconds >= onset_seconds) & (time_seconds < offset_seconds)
    ).astype(float)
    hrf = spm_hrf(
        t_r=TR_SECONDS,
        oversampling=HRF_OVERSAMPLING,
        time_length=HRF_TIME_LENGTH_SECONDS,
    )
    predicted_response = np.convolve(stimulus, hrf, mode="full")[: len(time_seconds)] * dt
    if not np.isfinite(predicted_response).all() or predicted_response.max() <= 0:
        raise ValueError("The illustrative HRF convolution produced an invalid response.")
    predicted_response /= predicted_response.max()
    peak_seconds = float(time_seconds[np.argmax(predicted_response)])

    figure, (stimulus_axis, response_axis) = plt.subplots(
        2,
        1,
        figsize=(11, 6.5),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 2], "hspace": 0.14},
    )
    stimulus_axis.step(time_seconds, stimulus, where="post", color="#3b6fb6", linewidth=2)
    stimulus_axis.fill_between(
        time_seconds,
        0,
        stimulus,
        step="post",
        color="#3b6fb6",
        alpha=0.2,
    )
    response_axis.plot(
        time_seconds,
        predicted_response,
        color="#c44e52",
        linewidth=2.2,
        label="SPM canonical HRF convolution (normalized)",
    )
    response_axis.scatter(
        [peak_seconds],
        [1.0],
        color="#c44e52",
        s=24,
        zorder=3,
    )
    response_axis.annotate(
        f"illustrative peak: {peak_seconds:.1f} s",
        xy=(peak_seconds, 1.0),
        xytext=(peak_seconds + 4, 0.88),
        arrowprops={"arrowstyle": "->", "color": "#555555"},
        fontsize=9,
    )

    for axis in (stimulus_axis, response_axis):
        axis.axvline(onset_seconds, color="#3b6fb6", linestyle="--", linewidth=1)
        axis.axvline(offset_seconds, color="#3b6fb6", linestyle=":", linewidth=1)
        axis.grid(axis="y", alpha=0.25)
    stimulus_axis.text(
        (onset_seconds + offset_seconds) / 2,
        0.5,
        f"scissors: Vol {start_volume}–{end_volume}",
        ha="center",
        va="center",
        fontsize=9,
    )
    stimulus_axis.set_ylabel("Stimulus\n(boxcar)")
    stimulus_axis.set_yticks([0, 1], labels=["off", "on"])
    response_axis.set_ylabel("Relative predicted\nresponse (max = 1)")
    response_axis.set_xlabel("Time from Run 0 start (seconds)")
    response_axis.set_xlim(0, PLOT_END_SECONDS)
    response_axis.set_ylim(-0.06, 1.12)
    response_axis.legend(loc="upper right", frameon=False)

    onset_handle = Line2D(
        [0], [0], color="#3b6fb6", linestyle="--", label=f"onset {onset_seconds:g} s"
    )
    offset_handle = Line2D(
        [0], [0], color="#3b6fb6", linestyle=":", label=f"offset {offset_seconds:g} s"
    )
    stimulus_axis.legend(handles=[onset_handle, offset_handle], loc="upper right", frameon=False)
    figure.suptitle(
        "Haxby Subject 2 Run 0: scissors block and illustrative HRF response",
        y=0.98,
    )
    figure.text(
        0.5,
        0.015,
        "Illustration only: boxcar timing from labels.txt convolved with Nilearn's canonical SPM HRF; "
        "not measured BOLD, a fitted subject-specific HRF, or a GLM result.",
        ha="center",
        fontsize=8.5,
    )
    figure.subplots_adjust(top=0.89, bottom=0.11, left=0.12, right=0.97)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight")
    plt.close(figure)

    print(f"Run 0 scissors block: Vol {start_volume}–{end_volume}")
    print(f"Assumed boxcar onset: {onset_seconds:.1f} s")
    print(f"Assumed boxcar duration: {duration_seconds:.1f} s")
    print(f"Assumed boxcar offset: {offset_seconds:.1f} s")
    print(f"Illustrative normalized response peak: {peak_seconds:.1f} s")
    print(f"Figure saved: {OUTPUT_PATH}")
    print("This is an explanatory canonical-HRF illustration, not a GLM fit or observed BOLD response.")


if __name__ == "__main__":
    main()
