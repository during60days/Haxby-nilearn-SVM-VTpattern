from pathlib import Path

import pandas as pd
from nilearn.datasets import fetch_haxby
from nilearn.image import load_img


def print_paths(name: str, paths: str | Path | list[str] | tuple[str, ...]) -> None:
    """Print one or more paths returned by the Haxby dataset fetcher."""
    if isinstance(paths, (str, Path)):
        paths = [paths]

    for path in paths:
        print(f"  {path}")


def inspect_labels(
    func_paths: list[str], label_paths: list[str], first_func_img
) -> None:
    label_tables = []

    for label_path in label_paths:
        labels_df = pd.read_csv(label_path, sep=r"\s+")
        label_tables.append(labels_df)

        print(f"\n标签检查: {label_path}")
        print(f"列名: {labels_df.columns.tolist()}")
        print(f"总行数: {len(labels_df)}")
        print("前 10 行:")
        print(labels_df.head(10).to_string(index=False))

        if "labels" not in labels_df.columns:
            raise ValueError(f"标签文件缺少 'labels' 列: {label_path}")

        print("各标签记录数量:")
        print(labels_df["labels"].value_counts(dropna=False).to_string())

        run_columns = [
            column for column in ("chunks", "run") if column in labels_df.columns
        ]
        if not run_columns:
            print("未发现 chunks 或 run 列，跳过 run 统计。")
            continue

        for run_column in run_columns:
            print(f"{run_column} 记录数量:")
            print(
                labels_df.groupby(run_column, dropna=False)
                .size()
                .to_string()
            )
            print(f"每个 {run_column} 中各标签的记录数量:")
            run_label_counts = (
                labels_df.groupby([run_column, "labels"], dropna=False)
                .size()
                .unstack(fill_value=0)
            )
            print(run_label_counts.to_string())

    if len(func_paths) != len(label_tables):
        print(
            "\n功能影像文件数与标签文件数不一致；"
            "不按列表位置强行配对，因此无法逐文件比较时间维和标签行数。"
        )
        return

    for index, labels_df in enumerate(label_tables):
        func_img = first_func_img if index == 0 else load_img(func_paths[index])
        label_rows = len(labels_df)
        if len(func_img.shape) < 4:
            print(
                f"\n功能影像没有 4D 时间维，无法与 {label_rows} 条标签记录比较。"
            )
            continue

        time_points = func_img.shape[3]
        print(f"\n功能影像时间点数: {time_points}")
        print(f"标签记录数: {label_rows}")
        if time_points == label_rows:
            print(
                "时间点数与标签行数一致；数量相等本身不证明时序对齐，"
                "后续仍需依据数据定义确认。"
            )
        else:
            print(
                "时间点数与标签行数不一致；不截断数据，也不假设逐时间点一一对应。"
                "可能原因包括预处理移除了部分时间点、标签覆盖的 run 不同，"
                "或标签记录并非按每个影像时间点生成；需要结合数据说明核实。"
            )


def main() -> None:
    # With no arguments, fetch_haxby loads subject 2 and uses Nilearn's data cache.
    dataset = fetch_haxby()

    # These Bunch fields contain file paths; t_r and description are not paths.
    path_fields = (
        "anat",
        "func",
        "session_target",
        "mask_vt",
        "mask_face",
        "mask_house",
        "mask_face_little",
        "mask_house_little",
        "mask",
    )
    print("数据集文件路径：")
    for field in path_fields:
        print(f"{field}:")
        print_paths(field, dataset[field])

    # fetch_haxby returns one functional image path per requested subject.
    subject_count = len(dataset.func)
    print(f"\n被试数量: {subject_count}")

    func_path = dataset.func[0]
    label_paths = dataset.session_target
    print(f"功能影像文件路径: {func_path}")
    print("标签文件路径:")
    for label_path in label_paths:
        print(f"  {label_path}")

    # Load the image header and metadata to inspect shape, voxel size, and dtype.
    func_img = load_img(func_path)
    spatial_resolution = func_img.header.get_zooms()[:3]
    spatial_unit, _ = func_img.header.get_xyzt_units()
    print(f"\n功能影像维度: {func_img.shape}")
    print(f"空间分辨率: {spatial_resolution} {spatial_unit}")
    print(f"影像数据类型: {func_img.get_data_dtype()}")

    inspect_labels(dataset.func, label_paths, func_img)


if __name__ == "__main__":
    main()
