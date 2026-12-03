"""
Step 2a: 输入流水线体检与标签校验 (Input & Label Checks)
-----------------------------------------------------------------
在真正把图片送进 CNN 训练之前，业内工程师一定会做一轮“数据体检”：
1. 检查图片文件是否缺失、损坏、尺寸或色彩通道 (RGB) 是否异常。
2. 检查标签是否合法（有没有 NaN、越界类别、label_name 与 label_id 不一致）。
3. 检查 Train / Val / Test 之间有没有路径重叠（防止同一张图既在训练集又在测试集）。
4. 统计各类别比例（发现严重类别不平衡时，评估指标就不能只看 Accuracy，必须看 F1！）。
5. 抽样画出一张输入网格图 (outputs/sample_input_checks.png)，肉眼确认“图与标签没贴错”。
"""

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from configs.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    IMAGE_DIR,
    METADATA_PATH,
    NUM_CLASSES,
    OUTPUT_DIR,
)


def run_label_and_image_checks(
    metadata_path: Path = METADATA_PATH,
    image_dir: Path = IMAGE_DIR,
    save_preview_path: Path = OUTPUT_DIR / "sample_input_checks.png",
) -> Dict:
    df = pd.read_csv(metadata_path)
    assert not df.empty, "metadata.csv 为空！"

    # 1. 标签合法性检查
    assert df["label_name"].isin(CLASS_NAMES).all(), "发现未知的 label_name！"
    assert df["label_id"].between(0, NUM_CLASSES - 1).all(), "发现越界的 label_id！"
    expected_ids = df["label_name"].map(CLASS_TO_IDX)
    assert (df["label_id"] == expected_ids).all(), "发现 label_name 与 label_id 不一致！"

    # 2. 防数据泄漏检查：不同 split 不得有重复路径
    train_paths = set(df[df["split"] == "train"]["image_rel_path"])
    val_paths = set(df[df["split"] == "val"]["image_rel_path"])
    test_paths = set(df[df["split"] == "test"]["image_rel_path"])
    assert len(train_paths & val_paths) == 0, "Train 与 Val 存在重复图片！"
    assert len(train_paths & test_paths) == 0, "Train 与 Test 存在重复图片！"
    assert len(val_paths & test_paths) == 0, "Val 与 Test 存在重复图片！"

    # 3. 逐张检查图片可读性与色彩通道
    corrupted = []
    modes = set()
    sizes = set()
    for rel_path in df["image_rel_path"]:
        full_path = image_dir / rel_path
        if not full_path.exists():
            corrupted.append(rel_path)
            continue
        try:
            with Image.open(full_path) as img:
                modes.add(img.mode)
                sizes.add(img.size)
        except Exception:
            corrupted.append(rel_path)

    assert len(corrupted) == 0, f"发现损坏或缺失图片: {corrupted[:5]}"
    assert modes == {"RGB"}, f"期望所有图片为 RGB，实际发现: {modes}"

    print("[DataChecks] 数据与标签体检全部通过！")
    print(f"  - 图片总计: {len(df)} 张 | 色彩模式: {modes} | 原始尺寸: {sizes}")
    print("  - 各 Split 类别分布:")
    dist_table = pd.crosstab(df["split"], df["label_name"])
    print(dist_table.to_string())

    # 4. 绘制抽样图 + 标签核对网格（每类挑 2 张，共 8 张）
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.8))
    train_df = df[df["split"] == "train"]
    sample_rows = []
    for cname in CLASS_NAMES:
        sub = train_df[train_df["label_name"] == cname].head(2)
        for _, r in sub.iterrows():
            sample_rows.append(r)

    for ax, row in zip(axes.flat, sample_rows):
        with Image.open(image_dir / row["image_rel_path"]) as img:
            ax.imshow(img)
        ax.set_title(f"{row['label_name']} (id={row['label_id']})", fontsize=9)
        ax.axis("off")

    fig.suptitle("Step 2: Input Pipeline Sanity Check (Sample Checks & Labels)", fontsize=12)
    plt.tight_layout()
    save_preview_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_preview_path, dpi=150)
    plt.close()
    print(f"  - 已保存输入样本核对图: {save_preview_path}")

    return {"total_images": len(df), "modes": list(modes), "sizes": [list(s) for s in sizes]}


if __name__ == "__main__":
    run_label_and_image_checks()
