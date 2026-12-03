"""
Step 1 & Step 4: CNN 基线模型与迁移学习封装 (ResNet-18 & MobileNetV2)
-----------------------------------------------------------------
把模型构建拆分成“骨干网络 (Backbone)”和“新分类头 (Head)”两部分：
- 从头训练 (Scratch)：所有权重随机初始化，适合从零对比基线。
- 迁移学习 (Transfer Learning)：加载 ImageNet 上训练好的底层视觉特征（边缘、纹理、形状），
  只替换最后的 4 分类输出头，并用“差异化学习率”微调（骨干小步微调，新头大步学习）。
"""

from typing import List, Tuple

import torch.nn as nn
from torchvision.models import (
    MobileNet_V2_Weights,
    ResNet18_Weights,
    mobilenet_v2,
    resnet18,
)

from configs.config import NUM_CLASSES


def build_cnn_model(
    backbone: str = "resnet18",
    pretrained: bool = True,
    num_classes: int = NUM_CLASSES,
    dropout: float = 0.2,
) -> Tuple[nn.Module, List[nn.Parameter], List[nn.Parameter]]:
    """
    构建 CNN 模型并返回 (model, backbone_params, head_params)。
    """
    backbone = backbone.lower()

    if backbone == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        head_params = list(model.fc.parameters())
        backbone_params = [
            p for name, p in model.named_parameters() if not name.startswith("fc.")
        ]
        return model, backbone_params, head_params

    if backbone == "mobilenet_v2":
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        head_params = list(model.classifier.parameters())
        backbone_params = [
            p
            for name, p in model.named_parameters()
            if not name.startswith("classifier.")
        ]
        return model, backbone_params, head_params

    raise ValueError(f"不支持的骨干网络: {backbone}，请选择 'resnet18' 或 'mobilenet_v2'。")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
