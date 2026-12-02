"""
Step 3: PyTorch Dataset 与 DataLoader 封装
-----------------------------------------------------------------
把 numpy 数组包装成 PyTorch 可以分批 (mini-batch) 读取的 Dataset 对象。
"""

from typing import Dict

import torch
from torch.utils.data import DataLoader, Dataset


class CTRDataset(Dataset):
    """封装 Wide 稀疏特征、Deep 类别特征、数值特征和二分类标签。"""

    def __init__(self, features: Dict[str, object]):
        self.deep_cat = torch.tensor(features["deep_cat"], dtype=torch.long)
        self.wide_sparse = torch.tensor(features["wide_sparse"], dtype=torch.long)
        self.num_features = torch.tensor(features["num_features"], dtype=torch.float32)
        self.has_labels = "labels" in features
        if self.has_labels:
            self.labels = torch.tensor(features["labels"], dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.deep_cat)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {
            "deep_cat": self.deep_cat[idx],
            "wide_sparse": self.wide_sparse[idx],
            "num_features": self.num_features[idx],
        }
        if self.has_labels:
            item["label"] = self.labels[idx]
        return item


def create_dataloader(
    features: Dict[str, object],
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = CTRDataset(features)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
