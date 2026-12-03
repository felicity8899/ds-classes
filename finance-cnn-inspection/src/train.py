"""
Step 4: CNN 训练流水线 (Optimizers, LR Schedule & Early Stopping)
-----------------------------------------------------------------
严格对比 4 组实验，用实验数据证明 PPT 中的核心论断：
  "Data, optimization, and transfer learning matter as much as architecture"

4 组渐进式对比实验：
  1) exp1_scratch_no_aug     : ResNet-18 从头训练 + 无数据增强 + 固定学习率 (纯基线)
  2) exp2_scratch_aug_opt    : ResNet-18 从头训练 + 数据增强 + SGD(Momentum) + CosineLR + 早停
  3) exp3_transfer_resnet18  : ImageNet 预训练 ResNet-18 + 数据增强 + 差异化 AdamW + CosineLR + 早停
  4) exp4_transfer_mobilenet : ImageNet 预训练 MobileNetV2 (轻量级端侧手机银行模型) + 数据增强 + 早停
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from configs.config import (
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    LR_SCRATCH,
    LR_TRANSFER_BACKBONE,
    LR_TRANSFER_HEAD,
    METADATA_PATH,
    OUTPUT_DIR,
    SEED,
    WEIGHT_DECAY,
)
from src.data_checks import run_label_and_image_checks
from src.data_generator import generate_financial_dataset
from src.dataset import create_dataloaders, save_augmentation_preview
from src.models import build_cnn_model, count_parameters


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    running_loss = 0.0
    total = 0
    all_preds = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        bs = labels.size(0)
        running_loss += loss.item() * bs
        total += bs

        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    avg_loss = running_loss / max(total, 1)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    return avg_loss, acc, macro_f1


def run_single_experiment(
    exp_name: str,
    backbone: str,
    pretrained: bool,
    use_augmentation: bool,
    optimizer_type: str,
    use_lr_schedule: bool,
    use_early_stopping: bool,
    device: torch.device,
) -> Dict:
    print(f"\n{'=' * 72}")
    print(
        f"实验 [{exp_name}] | backbone={backbone} | pretrained={pretrained} | "
        f"aug={use_augmentation} | opt={optimizer_type} | schedule={use_lr_schedule}"
    )
    print(f"{'=' * 72}")

    set_seed(SEED)
    train_loader, val_loader, _, _, _, _ = create_dataloaders(
        metadata_path=METADATA_PATH,
        use_augmentation=use_augmentation,
        batch_size=BATCH_SIZE,
    )

    model, backbone_params, head_params = build_cnn_model(
        backbone=backbone,
        pretrained=pretrained,
        dropout=0.2,
    )
    model.to(device)
    param_count = count_parameters(model)
    print(f"  可训练参数量: {param_count / 1e6:.2f}M")

    criterion = nn.CrossEntropyLoss()

    if optimizer_type == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.01 if use_lr_schedule else LR_SCRATCH,
            momentum=0.9,
            weight_decay=WEIGHT_DECAY,
        )
    elif optimizer_type == "adamw_diff" and pretrained:
        # 迁移学习黄金法则：骨干网络用极小学习率微调，新分类头用较大学习率快速收敛
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": LR_TRANSFER_BACKBONE},
                {"params": head_params, "lr": LR_TRANSFER_HEAD},
            ],
            weight_decay=WEIGHT_DECAY,
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LR_SCRATCH,
            weight_decay=WEIGHT_DECAY,
        )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
        if use_lr_schedule
        else None
    )

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    patience = 0
    ckpt_path = OUTPUT_DIR / f"{exp_name}_best.pt"

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr": [],
    }

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            bs = labels.size(0)
            running_loss += loss.item() * bs
            total += bs

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(total, 1)
        val_loss, val_acc, val_f1 = evaluate_loader(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[-1]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)
        history["lr"].append(current_lr)

        # 以 Val Macro-F1 为主指标（同分时看 Val Loss 更低者）
        is_better = (val_f1 > best_val_f1 + 1e-4) or (
            abs(val_f1 - best_val_f1) <= 1e-4 and val_loss < best_val_loss
        )
        saved_tag = ""
        if is_better:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            patience = 0
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)
            saved_tag = " <-- [Saved Best]"
        else:
            patience += 1

        print(
            f"  Epoch {epoch:02d}/{EPOCHS} | LR={current_lr:.5f} | "
            f"TrainLoss={train_loss:.4f} | ValLoss={val_loss:.4f} | "
            f"ValAcc={val_acc:.3f} | ValF1={val_f1:.3f}{saved_tag}"
        )

        if use_early_stopping and patience >= EARLY_STOPPING_PATIENCE:
            print(f"  [EarlyStopping] 验证集连续 {EARLY_STOPPING_PATIENCE} 轮无提升，提前结束。")
            break

    return {
        "exp_name": exp_name,
        "backbone": backbone,
        "pretrained": pretrained,
        "use_augmentation": use_augmentation,
        "optimizer": optimizer_type,
        "use_lr_schedule": use_lr_schedule,
        "params_millions": round(param_count / 1e6, 2),
        "best_val_f1": round(best_val_f1, 4),
        "history": history,
    }


def run_all_experiments() -> Dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] 使用计算设备: {device}")

    if not METADATA_PATH.exists():
        generate_financial_dataset()

    run_label_and_image_checks()
    save_augmentation_preview()

    experiments_cfg = [
        {
            "exp_name": "exp1_scratch_no_aug",
            "backbone": "resnet18",
            "pretrained": False,
            "use_augmentation": False,
            "optimizer_type": "adamw",
            "use_lr_schedule": False,
            "use_early_stopping": False,
        },
        {
            "exp_name": "exp2_scratch_aug_opt",
            "backbone": "resnet18",
            "pretrained": False,
            "use_augmentation": True,
            "optimizer_type": "sgd",
            "use_lr_schedule": True,
            "use_early_stopping": True,
        },
        {
            "exp_name": "exp3_transfer_resnet18",
            "backbone": "resnet18",
            "pretrained": True,
            "use_augmentation": True,
            "optimizer_type": "adamw_diff",
            "use_lr_schedule": True,
            "use_early_stopping": True,
        },
        {
            "exp_name": "exp4_transfer_mobilenet",
            "backbone": "mobilenet_v2",
            "pretrained": True,
            "use_augmentation": True,
            "optimizer_type": "adamw_diff",
            "use_lr_schedule": True,
            "use_early_stopping": True,
        },
    ]

    results = {}
    for cfg in experiments_cfg:
        res = run_single_experiment(device=device, **cfg)
        results[cfg["exp_name"]] = res

    with open(OUTPUT_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n[Train] 全部 4 组实验训练完成！日志已保存至: {OUTPUT_DIR / 'training_history.json'}")
    return results


if __name__ == "__main__":
    run_all_experiments()
