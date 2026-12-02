"""
Step 5: 统一训练流水线 (Training Pipeline)
-----------------------------------------------------------------
按照图片中推荐的新手最佳实践工作流 (Beginner Takeaway) 依次训练 3 个模型：
  1) Linear Baseline (WideModel)      -> 先用线性模型 + 交叉特征跑通全流程基线
  2) MLP Upgrade (DeepModel)          -> 再用 Embedding + MLP 验证泛化能力提升
  3) Wide & Deep (WideAndDeepModel)   -> 最后把两者联合训练，集“记忆”与“泛化”于一身

业内细节体现：
- 按时间切分数据集 (Time-based Split)，严防未来数据穿越。
- 只用训练集拟合特征工程，避免数据泄漏。
- 用验证集 LogLoss 做早停 (Early Stopping)，保证输出概率的准确性 (Calibration)。
- Wide 侧使用 L1 稀疏正则，Deep 侧使用 AdamW 的 L2 正则，各司其职。
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import log_loss, roc_auc_score

from configs.config import (
    BATCH_SIZE,
    DROPOUT_RATE,
    EARLY_STOPPING_PATIENCE,
    EMBEDDING_DIM,
    EPOCHS,
    LEARNING_RATE,
    MLP_HIDDEN_DIMS,
    OUTPUT_DIR,
    RAW_DATA_PATH,
    SEED,
    TRAIN_END_DAY,
    VAL_END_DAY,
    WEIGHT_DECAY,
    WIDE_L1_REG,
)
from src.data_generator import generate_dataset
from src.dataset import create_dataloader
from src.features import WideDeepFeatureProcessor
from src.models import DeepModel, WideAndDeepModel, WideModel


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_and_split_data(
    csv_path: Path = RAW_DATA_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not csv_path.exists():
        print("[Train] 未检测到数据集，自动生成中...")
        generate_dataset(save_path=csv_path)

    df = pd.read_csv(csv_path)

    # 按天进行 Time-based Split（模拟真实工业界：用过去预测未来）
    train_df = df[df["day"] <= TRAIN_END_DAY].reset_index(drop=True)
    val_df = df[(df["day"] > TRAIN_END_DAY) & (df["day"] <= VAL_END_DAY)].reset_index(drop=True)
    test_df = df[df["day"] > VAL_END_DAY].reset_index(drop=True)

    print(f"[Split] 按时间切分完成:")
    print(f"  - Train (Day 1~{TRAIN_END_DAY}): {len(train_df):,} 条 (正样本率 {train_df['is_install'].mean():.2%})")
    print(f"  - Val   (Day {TRAIN_END_DAY+1}~{VAL_END_DAY}): {len(val_df):,} 条 (正样本率 {val_df['is_install'].mean():.2%})")
    print(f"  - Test  (Day {VAL_END_DAY+1}~14): {len(test_df):,} 条 (正样本率 {test_df['is_install'].mean():.2%})")
    return train_df, val_df, test_df


@torch.no_grad()
def predict_probs(
    model: nn.Module,
    loader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_probs = []
    all_labels = []
    for batch in loader:
        wide_sparse = batch["wide_sparse"].to(device)
        deep_cat = batch["deep_cat"].to(device)
        num_features = batch["num_features"].to(device)
        logits = model(wide_sparse, deep_cat, num_features)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        if "label" in batch:
            all_labels.append(batch["label"].numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0) if all_labels else np.array([])
    return probs_arr, labels_arr


def build_optimizer(model: nn.Module, model_name: str) -> torch.optim.Optimizer:
    """为 Wide 侧和 Deep 侧配置不同的权重衰减策略。"""
    if model_name == "wide":
        return torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE * 2.5, weight_decay=0.0)
    if model_name == "deep":
        return torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    # wide_and_deep: Wide 组不做 L2 衰减（靠 L1 保持稀疏），Deep 组做 L2 防过拟合
    wide_params = list(model.wide.parameters())
    deep_params = list(model.deep.parameters())
    return torch.optim.AdamW(
        [
            {"params": wide_params, "lr": LEARNING_RATE * 1.5, "weight_decay": 0.0},
            {"params": deep_params, "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY},
        ]
    )


def train_single_model(
    model_name: str,
    model: nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    save_path: Path,
) -> Dict[str, List[float]]:
    print(f"\n{'=' * 60}")
    print(f"开始训练模型: {model_name.upper()}")
    print(f"{'=' * 60}")

    model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer(model, model_name)

    best_val_logloss = float("inf")
    patience_counter = 0

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_logloss": [],
        "val_auc": [],
    }

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for batch in train_loader:
            wide_sparse = batch["wide_sparse"].to(device)
            deep_cat = batch["deep_cat"].to(device)
            num_features = batch["num_features"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(wide_sparse, deep_cat, num_features)
            loss = criterion(logits, labels)

            # 对 Wide 侧施加轻微 L1 正则，保留关键交叉特征、压缩噪声特征
            if hasattr(model, "l1_penalty"):
                loss = loss + WIDE_L1_REG * model.l1_penalty()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            batch_sz = labels.size(0)
            running_loss += loss.item() * batch_sz
            total_samples += batch_sz

        avg_train_loss = running_loss / total_samples

        # 在验证集上评估
        val_probs, val_labels = predict_probs(model, val_loader, device)
        val_ll = float(log_loss(val_labels, np.clip(val_probs, 1e-6, 1 - 1e-6)))
        val_auc = float(roc_auc_score(val_labels, val_probs))

        history["train_loss"].append(avg_train_loss)
        history["val_logloss"].append(val_ll)
        history["val_auc"].append(val_auc)

        improved = ""
        if val_ll < best_val_logloss - 1e-5:
            best_val_logloss = val_ll
            patience_counter = 0
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            improved = "  <-- [Saved Best]"
        else:
            patience_counter += 1

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val LogLoss: {val_ll:.4f} | "
            f"Val AUC: {val_auc:.4f}{improved}"
        )

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"[EarlyStopping] 验证集连续 {EARLY_STOPPING_PATIENCE} 轮未提升，提前结束训练。")
            break

    return history


def run_training() -> None:
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] 使用计算设备: {device}")

    # 1. 加载与按时间切分数据
    train_df, val_df, test_df = load_and_split_data()

    # 2. 特征工程（只在 Train 上 fit！）
    processor = WideDeepFeatureProcessor()
    processor.fit(train_df)
    processor.save(OUTPUT_DIR / "feature_processor.json")

    train_feats = processor.transform(train_df)
    val_feats = processor.transform(val_df)

    train_loader = create_dataloader(train_feats, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = create_dataloader(val_feats, batch_size=BATCH_SIZE, shuffle=False)

    # 3. 实例化三个对比模型
    models = {
        "wide": WideModel(
            wide_vocab_size=processor.wide_vocab_size,
            num_numerical=processor.num_numerical_features,
        ),
        "deep": DeepModel(
            deep_vocab_sizes=processor.deep_vocab_sizes,
            num_numerical=processor.num_numerical_features,
            embedding_dim=EMBEDDING_DIM,
            hidden_dims=MLP_HIDDEN_DIMS,
            dropout=DROPOUT_RATE,
        ),
        "wide_and_deep": WideAndDeepModel(
            wide_vocab_size=processor.wide_vocab_size,
            deep_vocab_sizes=processor.deep_vocab_sizes,
            num_numerical=processor.num_numerical_features,
            embedding_dim=EMBEDDING_DIM,
            hidden_dims=MLP_HIDDEN_DIMS,
            dropout=DROPOUT_RATE,
        ),
    }

    # 4. 依次训练并保存最佳权重与训练曲线
    all_history = {}
    for name, model in models.items():
        hist = train_single_model(
            model_name=name,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            save_path=OUTPUT_DIR / f"{name}_best.pt",
        )
        all_history[name] = hist

    with open(OUTPUT_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(all_history, f, indent=2)

    print(f"\n[Train] 所有模型训练完毕，权重与历史记录已保存到: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_training()
