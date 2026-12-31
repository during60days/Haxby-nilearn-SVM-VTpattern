from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
SIGNALS_PATH = OUTPUT_DIR / "haxby_subject2_vt_signals.npy"
LABELS_PATH = Path.home() / "nilearn_data/haxby2001/subj2/labels.txt"
OUTPUT_PATH = OUTPUT_DIR / "haxby_subject2_vt_run0_signal_timeline.png"


def main() -> None:
    signals = np.load(SIGNALS_PATH)
    labels = pd.read_csv(LABELS_PATH, sep=r"\s+")

    if len(labels) != signals.shape[0]:
        raise ValueError(
            "标签行数与信号时间点数不一致，不能按行序绘制类别时间带："
            f"{len(labels)} labels vs {signals.shape[0]} volumes"
        )

    run_id = labels["chunks"].iloc[0]
    run_indices = np.flatnonzero(labels["chunks"].to_numpy() == run_id)
    if not np.array_equal(
        run_indices,
        np.arange(run_indices[0], run_indices[-1] + 1),
    ):
        raise ValueError(f"chunks={run_id} 的记录不是连续区段，不能直接绘制单段 run。")

    run_labels = labels.iloc[run_indices]["labels"].to_numpy()
    run_signals = signals[run_indices, :5]

    block_starts = np.r_[0, np.flatnonzero(run_labels[1:] != run_labels[:-1]) + 1]
    block_ends = np.r_[block_starts[1:], len(run_labels)]
    categories = list(dict.fromkeys(run_labels))
    palette = plt.get_cmap("tab10")
    category_colors = {
        category: palette(index % palette.N)
        for index, category in enumerate(categories)
    }

    figure, (signal_axis, label_axis) = plt.subplots(
        2,
        1,
        figsize=(15, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [5, 0.7], "hspace": 0.08},
    )

    for start, end in zip(block_starts, block_ends):
        category = run_labels[start]
        left, right = start - 0.5, end - 0.5
        signal_axis.axvspan(
            left,
            right,
            color=category_colors[category],
            alpha=0.16 if category != "rest" else 0.27,
            zorder=0,
        )
        label_axis.axvspan(
            left,
            right,
            color=category_colors[category],
            alpha=0.8,
            zorder=0,
        )
        label_axis.text(
            (start + end - 1) / 2,
            0.5,
            category,
            ha="center",
            va="center",
            fontsize=7,
            clip_on=True,
        )

        if start > 0:
            for axis in (signal_axis, label_axis):
                axis.axvline(
                    left,
                    color="black",
                    linewidth=0.7,
                    linestyle=":",
                    alpha=0.7,
                )

    volume_indices = np.arange(len(run_indices))
    for voxel_index in range(run_signals.shape[1]):
        signal_axis.plot(
            volume_indices,
            run_signals[:, voxel_index],
            linewidth=0.9,
            label=f"Voxel {voxel_index}",
        )

    figure.suptitle(
        f"Haxby Subject 2 VT ROI — Run {run_id} "
        "(temporal inspection; not a decoding result)",
        y=0.985,
    )
    figure.text(
        0.5,
        0.95,
        "Labels are aligned by row order for inspection; matching row counts "
        "alone do not prove acquisition-time alignment.",
        ha="center",
        fontsize=9,
    )
    signal_axis.set_ylabel("Raw BOLD signal")
    signal_axis.legend(loc="upper right", ncol=5)
    signal_axis.grid(axis="y", alpha=0.25)

    label_axis.set_yticks([])
    label_axis.set_xlim(-0.5, len(run_indices) - 0.5)
    label_axis.set_xlabel("Volume index (TR = 2.5 s)")
    label_axis.set_xticks(np.arange(0, len(run_indices), 10))
    label_axis.spines[["left", "right", "top"]].set_visible(False)

    condition_handles = [
        Patch(
            facecolor=category_colors[category],
            label=category,
        )
        for category in categories
    ]
    figure.legend(
        handles=condition_handles,
        title="Label blocks",
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=min(5, len(categories)),
        frameon=False,
    )
    figure.subplots_adjust(
        left=0.08,
        right=0.98,
        top=0.91,
        bottom=0.18,
        hspace=0.08,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight")
    plt.close(figure)

    print(f"信号矩阵 shape: {signals.shape}")
    print(f"标签行数: {len(labels)}")
    print(f"首个 run (chunks): {run_id}")
    print(f"首个 run 时间点数: {len(run_indices)}")
    print(f"首个 run 连续标签 block 数: {len(block_starts)}")
    print(f"TR: 2.5 s")
    print(f"时间轴图已保存: {OUTPUT_PATH}")
    print(
        "注意：图中按信号与标签的行序叠放，仅用于观察时间结构和 BOLD 信号；"
        "这不表示类别已被成功解码。"
    )


if __name__ == "__main__":
    main()
