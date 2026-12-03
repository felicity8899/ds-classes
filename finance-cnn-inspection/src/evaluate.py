"""
Step 5: 独立测试集评估与错题深度复盘 (Held-out Test Evaluation & Failure Inspection)
-----------------------------------------------------------------
1. 在训练和早停阶段完全未见过的 Test Set 上评估 4 组实验：
   - Accuracy（整体准确率）
   - Macro-F1（各类别平等权重，防少数欺诈类被淹没）
   - Fraud Recall（高危涂改欺诈类的召回率 —— 银行风控最核心红线！）
2. 绘制混淆矩阵 (Confusion Matrix)，看清模型最容易把哪两类搞混。
3. 错题复盘 (Inspect Failures)：自动把预测错的（以及置信度最低的难例）原图拼成网格保存下来，
   让工程师一眼看出错在哪里，指导下一轮数据清洗与特征改进。
"""

import json
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from configs.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    IMAGE_DIR,
    METADATA_PATH,
    OUTPUT_DIR,
)
from src.dataset import create_dataloaders
from src.models import build_cnn_model


@torch.no_grad()
def predict_test_set(
    model: torch.nn.Module,
    loader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_probs = []
    all_preds = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(labels.numpy())

    return (
        np.concatenate(all_probs, axis=0),
        np.concatenate(all_preds, axis=0),
        np.concatenate(all_labels, axis=0),
    )


def plot_training_curves(history_dict: Dict, save_path) -> None:
    label_map = {
        "exp1_scratch_no_aug": "1. Scratch (No Aug)",
        "exp2_scratch_aug_opt": "2. Scratch + Aug + CosineLR",
        "exp3_transfer_resnet18": "3. Transfer ResNet-18",
        "exp4_transfer_mobilenet": "4. Transfer MobileNetV2",
    }
    colors = {
        "exp1_scratch_no_aug": "#8c8c8c",
        "exp2_scratch_aug_opt": "#f58518",
        "exp3_transfer_resnet18": "#54a24b",
        "exp4_transfer_mobilenet": "#4c78a8",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for exp_name, payload in history_dict.items():
        hist = payload["history"]
        epochs = range(1, len(hist["val_loss"]) + 1)
        axes[0].plot(epochs, hist["val_loss"], marker="o", markersize=3, label=label_map[exp_name], color=colors[exp_name])
        axes[1].plot(epochs, hist["val_macro_f1"], marker="o", markersize=3, label=label_map[exp_name], color=colors[exp_name])

    axes[0].set_title("Validation Loss (Lower is Better)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Validation Macro-F1 (Higher is Better)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_experiment_comparison(test_results: Dict, save_path) -> None:
    keys = list(test_results.keys())
    short_names = [
        "1. Scratch\n(No Aug)",
        "2. Scratch\n(+Aug/Opt)",
        "3. Transfer\n(ResNet-18)",
        "4. Transfer\n(MobileNetV2)",
    ]
    accs = [test_results[k]["accuracy"] for k in keys]
    f1s = [test_results[k]["macro_f1"] for k in keys]

    x = np.arange(len(keys))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    b1 = ax.bar(x - width / 2, accs, width, label="Test Accuracy", color="#4c78a8")
    b2 = ax.bar(x + width / 2, f1s, width, label="Test Macro-F1", color="#54a24b")

    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.set_ylim(0.0, 1.22)
    ax.set_title("Held-out Test Performance: Data, Optimization & Transfer Learning Impact")
    ax.set_ylabel("Score")
    ax.legend(loc="upper center", ncol=2)
    ax.grid(axis="y", alpha=0.3)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, title: str, save_path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(CLASS_NAMES)))
    ax.set_yticks(np.arange(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=25, ha="right", fontsize=9)
    ax.set_yticklabels(CLASS_NAMES, fontsize=9)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def inspect_and_plot_failures(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    model_label: str,
    save_path,
    max_cases: int = 8,
) -> List[Dict]:
    """收集预测错误样本（若不足 8 个则补充最低置信度边界样本）并画图复盘。"""
    pred_conf = y_probs[np.arange(len(y_pred)), y_pred]
    is_wrong = y_pred != y_true

    wrong_indices = np.where(is_wrong)[0].tolist()
    # 按置信度从高到低排：高置信度犯错 (Overconfident Error) 最危险！
    wrong_indices.sort(key=lambda idx: pred_conf[idx], reverse=True)

    selected = []
    for idx in wrong_indices[:max_cases]:
        selected.append((idx, "MISCLASSIFIED"))

    # 如果错题不足 8 个，补充预测正确但置信度最低的“险胜边界样本”供复盘
    if len(selected) < max_cases:
        correct_indices = np.where(~is_wrong)[0].tolist()
        correct_indices.sort(key=lambda idx: pred_conf[idx])
        for idx in correct_indices[: max_cases - len(selected)]:
            selected.append((idx, "LOW_CONF_BORDERLINE"))

    cols = 4
    rows = 2
    fig, axes = plt.subplots(rows, cols, figsize=(13, 6.4))
    failure_records = []

    for ax_idx, ax in enumerate(axes.flat):
        if ax_idx >= len(selected):
            ax.axis("off")
            continue

        sample_idx, tag = selected[ax_idx]
        row = test_df.iloc[sample_idx]
        t_name = CLASS_NAMES[int(y_true[sample_idx])]
        p_name = CLASS_NAMES[int(y_pred[sample_idx])]
        conf = float(pred_conf[sample_idx])

        with Image.open(IMAGE_DIR / row["image_rel_path"]) as img:
            ax.imshow(img)

        title_color = "#c92a2a" if tag == "MISCLASSIFIED" else "#d97706"
        prefix = "[WRONG]" if tag == "MISCLASSIFIED" else "[HARD]"
        ax.set_title(
            f"{prefix} True: {t_name}\nPred: {p_name} ({conf:.1%})",
            fontsize=8.5,
            color=title_color,
        )
        ax.axis("off")

        failure_records.append(
            {
                "image": row["image_rel_path"],
                "status": tag,
                "true_label": t_name,
                "pred_label": p_name,
                "confidence": round(conf, 4),
            }
        )

    fig.suptitle(f"Step 5: Failure & Borderline Inspection ({model_label})", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return failure_records


def run_evaluation() -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(OUTPUT_DIR / "training_history.json", "r", encoding="utf-8") as f:
        history_dict = json.load(f)

    _, _, test_loader, _, _, test_df = create_dataloaders(
        metadata_path=METADATA_PATH,
        use_augmentation=False,
        batch_size=BATCH_SIZE,
    )

    test_results = {}
    cached_preds = {}

    print("\n" + "=" * 78)
    print(f"独立测试集评估结果 (Held-out Test Set: {len(test_df)} Financial Checks)")
    print("=" * 78)
    header = f"{'Experiment':<26} | {'Params':>7} | {'Test Acc':>8} | {'Macro-F1':>8} | {'Tampered Recall':>15}"
    print(header)
    print("-" * len(header))

    for exp_name, meta in history_dict.items():
        model, _, _ = build_cnn_model(
            backbone=meta["backbone"],
            pretrained=False,
            dropout=0.2,
        )
        ckpt_path = OUTPUT_DIR / f"{exp_name}_best.pt"
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.to(device)

        probs, preds, labels = predict_test_set(model, test_loader, device)
        acc = float(accuracy_score(labels, preds))
        macro_f1 = float(f1_score(labels, preds, average="macro"))
        per_class_report = classification_report(
            labels, preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        )
        tampered_recall = float(per_class_report["tampered_erasure"]["recall"])

        test_results[exp_name] = {
            "backbone": meta["backbone"],
            "params_millions": meta["params_millions"],
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "tampered_recall": round(tampered_recall, 4),
            "per_class": per_class_report,
        }
        cached_preds[exp_name] = (probs, preds, labels)

        print(
            f"{exp_name:<26} | "
            f"{meta['params_millions']:>5.2f}M | "
            f"{acc:>8.4f} | "
            f"{macro_f1:>8.4f} | "
            f"{tampered_recall:>15.4f}"
        )

    best_exp = max(test_results.keys(), key=lambda k: test_results[k]["macro_f1"])
    best_probs, best_preds, best_labels = cached_preds[best_exp]

    print(f"\n[Best Model] {best_exp} 详细分类报告:")
    print(classification_report(best_labels, best_preds, target_names=CLASS_NAMES, digits=4, zero_division=0))

    # 绘制 4 张分析图
    plot_training_curves(history_dict, OUTPUT_DIR / "training_curves.png")
    plot_experiment_comparison(test_results, OUTPUT_DIR / "experiment_comparison.png")
    plot_confusion_matrix(
        best_labels,
        best_preds,
        title=f"Confusion Matrix ({best_exp})",
        save_path=OUTPUT_DIR / "confusion_matrix.png",
    )
    failure_records = inspect_and_plot_failures(
        test_df=test_df,
        y_true=best_labels,
        y_pred=best_preds,
        y_probs=best_probs,
        model_label=best_exp,
        save_path=OUTPUT_DIR / "failure_cases.png",
    )

    num_errors = int((best_preds != best_labels).sum())
    print(f"[Failure Inspection] 测试集共 {len(best_labels)} 张，错题数: {num_errors} 张。")
    for rec in failure_records[:5]:
        print(f"  - {rec['image']} [{rec['status']}] True={rec['true_label']} -> Pred={rec['pred_label']} ({rec['confidence']:.1%})")

    final_payload = {
        "best_experiment": best_exp,
        "experiments": test_results,
        "failure_inspection": failure_records,
    }
    with open(OUTPUT_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_payload, f, ensure_ascii=False, indent=2)

    print(f"\n[Evaluate] 评估报告与分析图表已保存至: {OUTPUT_DIR}")
    return final_payload


if __name__ == "__main__":
    run_evaluation()
