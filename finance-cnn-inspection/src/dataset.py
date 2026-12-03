"""
Step 2b & Step 3: 图像预处理与数据增强 (Resize, Normalize & Augmentation)
-----------------------------------------------------------------
这里严格区分两组变换：
1. 基础变换 (Eval / No-Aug Baseline)：
   - Resize((128, 128))
   - ToTensor() -> 把像素从 [0, 255] 变成 [0.0, 1.0]
   - Normalize(IMAGENET_MEAN, IMAGENET_STD) -> 迁移学习必须使用与 ImageNet 一致的均值方差！

2. 训练集数据增强 (With Augmentation)：
   - RandomResizedCrop(128, scale=(0.82, 1.0)) : 模拟手机拍照远近与轻微裁剪偏移
   - RandomRotation(degrees=8)                 : 模拟手持拍摄票据时的轻微歪斜
   - ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.04) : 模拟室内黄光、阴影、扫描仪对比度差异
   - RandomHorizontalFlip(p=0.5)             : 水平镜像增强（注意：在真实 OCR 文本识别任务中翻转会让数字变镜像，
     但在这里我们的特征是印章有无/涂改色块/模糊纹理，水平镜像不会改变票据是否缺章或被涂改；
     同时我们在教程文档中重点强调了“金融领域用 Flip 必须检查标签不变性”！）
"""

from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from configs.config import (
    BATCH_SIZE,
    IMAGE_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_IMAGE_SIZE,
    METADATA_PATH,
    OUTPUT_DIR,
)


def build_transforms(use_augmentation: bool) -> transforms.Compose:
    """根据是否开启数据增强，返回对应的 torchvision Transform 流水线。"""
    if use_augmentation:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    INPUT_IMAGE_SIZE, scale=(0.82, 1.0), ratio=(0.9, 1.1)
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=8),
                transforms.ColorJitter(
                    brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((INPUT_IMAGE_SIZE, INPUT_IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class FinancialCheckDataset(Dataset):
    """金融支票图像 PyTorch Dataset。"""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: Path = IMAGE_DIR,
        transform: transforms.Compose = None,
    ):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple:
        row = self.df.iloc[idx]
        img_path = self.image_dir / row["image_rel_path"]
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                img_tensor = self.transform(img)
            else:
                img_tensor = transforms.ToTensor()(img)

        label = int(row["label_id"])
        return img_tensor, label


def create_dataloaders(
    metadata_path: Path = METADATA_PATH,
    use_augmentation: bool = True,
    batch_size: int = BATCH_SIZE,
) -> Tuple[DataLoader, DataLoader, DataLoader, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(metadata_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # 验证集和测试集绝对不能加随机数据增强！必须保持确定性的 Resize + Normalize
    train_tf = build_transforms(use_augmentation=use_augmentation)
    eval_tf = build_transforms(use_augmentation=False)

    train_loader = DataLoader(
        FinancialCheckDataset(train_df, transform=train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        FinancialCheckDataset(val_df, transform=eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        FinancialCheckDataset(test_df, transform=eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, val_loader, test_loader, train_df, val_df, test_df


def save_augmentation_preview(
    metadata_path: Path = METADATA_PATH,
    image_dir: Path = IMAGE_DIR,
    save_path: Path = OUTPUT_DIR / "augmentation_preview.png",
) -> None:
    """直观展示同一张支票原图经过 Step 3 数据增强后的 5 种不同模样。"""
    df = pd.read_csv(metadata_path)
    sample = df[(df["split"] == "train") & (df["label_name"] == "valid_clear")].iloc[0]

    visual_aug = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                INPUT_IMAGE_SIZE, scale=(0.82, 1.0), ratio=(0.9, 1.1)
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=8),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04),
        ]
    )

    with Image.open(image_dir / sample["image_rel_path"]) as orig:
        orig_rgb = orig.convert("RGB").resize((INPUT_IMAGE_SIZE, INPUT_IMAGE_SIZE))

        fig, axes = plt.subplots(1, 6, figsize=(14, 2.8))
        axes[0].imshow(orig_rgb)
        axes[0].set_title("Original", fontsize=9)
        axes[0].axis("off")

        for i in range(1, 6):
            aug_img = visual_aug(orig.convert("RGB"))
            axes[i].imshow(aug_img)
            axes[i].set_title(f"Augmented #{i}", fontsize=9)
            axes[i].axis("off")

    fig.suptitle("Step 3: Image Data Augmentation Preview (Crops / Flip / Rotation / ColorJitter)", fontsize=11)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Dataset] 已保存数据增强对比预览图: {save_path}")
