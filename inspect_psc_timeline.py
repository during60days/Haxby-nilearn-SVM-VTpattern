from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
PSC_PATH = OUTPUT_DIR / "haxby_subject2_vt_signals_psc_per_run.npy"
LABELS_PATH = Path.home() / "nilearn_data/haxby2001/subj2/labels.txt"
OUTPUT_PATH = OUTPUT_DIR / "haxby_subject2_vt_run0_psc_timeline.png"


def main() -> None:
    # PSC uses a separate mean baseline within each run, not a pure-rest baseline.
    # This plot is for exploratory visualization only, not formal classification.
    psc = np.load(PSC_PATH)
    labels = pd.read_csv(LABELS_PATH, sep=r"\s+")

    if len(labels) != psc.shape[0]:
        raise ValueError(
            "标签行数与 PSC 时间点数不一致，不能按行序绘制类别时间带："
            f"{len(labels)} labels vs {psc.shape[0]} volumes"
        )

    run_id = labels["chunks"].iloc[0]
    run_indices = np.flatnonzero(labels["chunks"].to_numpy() == run_id)
    if not np.array_equal(
        run_indices,
        np.arange(run_indices[0], run_indices[-1] + 1),
    ):
        raise ValueError(f"chunks={run_id} 的记录不是连续区段，不能直接绘制单段 run。")

    run_labels = labels.iloc[run_indices]["labels"].to_numpy()
    run_psc = psc[run_indices, :5]

    block_starts = np.r_[0, np.flatnonzero(run_labels[1:] != run_labels[:-1]) + 1]
    block_ends = np.r_[block_starts[1:], len(run_labels)]
    categories = list(dict.fromkeys(run_labels))
    palette = plt.get_cmap("tab10")
    category_colors = {
        category: palette(index % palette.N)
        for index, category in enumerate(categories)
    }

    figure, (psc_axis, label_axis) = plt.subplots(
        2,
        1,
        figsize=(15, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [5, 0.7], "hspace": 0.08},
    )

    for start, end in zip(block_starts, block_ends):
        category = run_labels[start]
        left, right = start - 0.5, end - 0.5
        psc_axis.axvspan(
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
            for axis in (psc_axis, label_axis):
                axis.axvline(
                    left,
                    color="black",
                    linewidth=0.7,
                    linestyle=":",
                    alpha=0.7,
                )

    volume_indices = np.arange(len(run_indices))
    for voxel_index in range(run_psc.shape[1]):
        psc_axis.plot(
            volume_indices,
            run_psc[:, voxel_index],
            linewidth=0.9,
            label=f"Voxel {voxel_index}",
        )

    figure.suptitle(
        f"Haxby Subject 2 VT ROI — Run {run_id} PSC "
        "(exploratory visualization only)",
        y=0.985,
    )
    figure.text(
        0.5,
        0.95,
        "Baseline: run-wise mean (not pure-rest); labels are shown by row order "
        "for inspection only.",
        ha="center",
        fontsize=9,
    )
    psc_axis.set_ylabel("Percent signal change (%)")
    psc_axis.legend(loc="upper right", ncol=5)
    psc_axis.grid(axis="y", alpha=0.25)

    label_axis.set_yticks([])
    label_axis.set_xlim(-0.5, len(run_indices) - 0.5)
    label_axis.set_xlabel("Volume index (TR = 2.5 s)")
    label_axis.set_xticks(np.arange(0, len(run_indices), 10))
    label_axis.spines[["left", "right", "top"]].set_visible(False)

    condition_handles = [
        Patch(facecolor=category_colors[category], label=category)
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

    print(f"PSC 矩阵 shape: {psc.shape}")
    print(f"基线: 每个 run、每个 voxel 的 run-wise mean（非纯静息态基线）")
    print(f"首个 run (chunks): {run_id}")
    print(f"首个 run 时间点数: {len(run_indices)}")
    print(f"首个 run 连续标签 block 数: {len(block_starts)}")
    print(f"时间轴图已保存: {OUTPUT_PATH}")
    print("图仅用于探索性可视化，不用于正式分类分析或声称类别解码成功。")


if __name__ == "__main__":
    main()
