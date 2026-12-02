"""
Step 6: 全面评估与可解释性分析 (Evaluation & Slice Analysis)
-----------------------------------------------------------------
业内评估 CTR / 安装率预测模型，绝对不能只看 Accuracy（准确率）！
因为正样本（安装）通常只有 10%~20%，模型全猜 0 准确率也能达到 80% 以上。

真正看的核心指标：
1. ROC-AUC：衡量排序能力（把会安装的用户排在不会安装的用户前面的能力）。
2. PR-AUC (Average Precision)：正负样本不平衡时更敏感的排序指标。
3. LogLoss (交叉熵损失)：衡量预测概率本身准不准（用于出价竞价、ROI 计算）。
4. Calibration Ratio (校准比 = 平均预测概率 / 实际安装率)：越接近 1.00 说明没有整体高估或低估。
5. Slice Analysis (切片评估)：分别查看“常规泛化样本”和“罕见交叉规则样本”的表现，
   直观验证 Wide 负责记忆、Deep 负责泛化、Wide & Deep 强强联合的效果！
"""

import json
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from configs.config import (
    BATCH_SIZE,
    DROPOUT_RATE,
    EMBEDDING_DIM,
    MLP_HIDDEN_DIMS,
    OUTPUT_DIR,
)
from src.dataset import create_dataloader
from src.features import WideDeepFeatureProcessor
from src.models import DeepModel, WideAndDeepModel, WideModel
from src.train import load_and_split_data, predict_probs


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    pred_mean = float(np.mean(y_prob))
    true_mean = float(np.mean(y_true))
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "logloss": float(log_loss(y_true, clipped)),
        "calibration_ratio": float(pred_mean / max(true_mean, 1e-8)),
        "pred_ctr": pred_mean,
        "actual_ctr": true_mean,
    }


def load_trained_models(processor: WideDeepFeatureProcessor, device: torch.device):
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
    for name, model in models.items():
        ckpt_path = OUTPUT_DIR / f"{name}_best.pt"
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.to(device)
        model.eval()
    return models


def extract_top_wide_cross_features(
    wide_and_deep_model: WideAndDeepModel,
    processor: WideDeepFeatureProcessor,
    top_k: int = 6,
) -> Dict[str, List[Dict[str, float]]]:
    """查看 Wide 分支到底记住了哪些正/负向交叉特征规则。"""
    weights = wide_and_deep_model.wide.sparse_weights.weight.detach().cpu().numpy().squeeze(-1)
    cross_items = []
    for idx, w in enumerate(weights):
        name = processor.wide_id_to_name.get(idx, "<UNK>")
        # 只看交叉特征（名字里包含 __x__）
        if "__x__" in name:
            cross_items.append({"feature": name, "weight": float(w)})

    cross_items.sort(key=lambda x: x["weight"], reverse=True)
    return {
        "top_positive": cross_items[:top_k],
        "top_negative": sorted(cross_items[-top_k:], key=lambda x: x["weight"]),
    }


def plot_training_curves(history_path, save_path) -> None:
    with open(history_path, "r", encoding="utf-8") as f:
        history = json.load(f)

    labels_map = {
        "wide": "Wide Only (Linear + Cross)",
        "deep": "Deep Only (Emb + MLP)",
        "wide_and_deep": "Wide & Deep (Joint)",
    }
    colors = {"wide": "#1f77b4", "deep": "#ff7f0e", "wide_and_deep": "#2ca02c"}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, hist in history.items():
        epochs = range(1, len(hist["val_logloss"]) + 1)
        axes[0].plot(epochs, hist["val_logloss"], marker="o", markersize=3, label=labels_map[name], color=colors[name])
        axes[1].plot(epochs, hist["val_auc"], marker="o", markersize=3, label=labels_map[name], color=colors[name])

    axes[0].set_title("Validation LogLoss (Lower is Better)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("LogLoss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Validation ROC-AUC (Higher is Better)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_model_comparison(metrics: Dict, save_path) -> None:
    model_keys = ["wide", "deep", "wide_and_deep"]
    model_names = ["Wide Only\n(Linear)", "Deep Only\n(MLP)", "Wide & Deep\n(Joint)"]
    colors = ["#4c78a8", "#f58518", "#54a24b"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    # 1. Overall ROC-AUC & PR-AUC
    roc_vals = [metrics[k]["overall"]["roc_auc"] for k in model_keys]
    pr_vals = [metrics[k]["overall"]["pr_auc"] for k in model_keys]
    x = np.arange(len(model_keys))
    width = 0.35

    b1 = axes[0].bar(x - width / 2, roc_vals, width, label="ROC-AUC", color="#4c78a8")
    b2 = axes[0].bar(x + width / 2, pr_vals, width, label="PR-AUC", color="#72b7b2")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_names)
    axes[0].set_ylim(0.4, max(roc_vals) + 0.16)
    axes[0].set_title("Overall Ranking Metrics (Test Set)")
    axes[0].legend(loc="upper right")
    axes[0].grid(axis="y", alpha=0.3)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    # 2. Overall LogLoss
    ll_vals = [metrics[k]["overall"]["logloss"] for k in model_keys]
    b3 = axes[1].bar(model_names, ll_vals, color=colors, width=0.5)
    axes[1].set_ylim(min(ll_vals) - 0.04, max(ll_vals) + 0.04)
    axes[1].set_title("Test LogLoss (Lower is Better)")
    axes[1].grid(axis="y", alpha=0.3)
    for bar in b3:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.002, f"{h:.4f}", ha="center", va="bottom", fontsize=9)

    # 3. Slice Comparison: General vs Rare Rule (Memorization vs Generalization)
    gen_aucs = [metrics[k]["slices"]["general"]["roc_auc"] for k in model_keys]
    rare_aucs = [metrics[k]["slices"]["rare_rule"]["roc_auc"] for k in model_keys]
    b4 = axes[2].bar(x - width / 2, gen_aucs, width, label="General Slice (Generalize)", color="#f58518")
    b5 = axes[2].bar(x + width / 2, rare_aucs, width, label="Rare Rule Slice (Memorize)", color="#54a24b")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(model_names)
    axes[2].set_ylim(0.5, max(max(gen_aucs), max(rare_aucs)) + 0.14)
    axes[2].set_title("Slice AUC: General vs Rare Rules")
    axes[2].legend(loc="upper left", fontsize=8)
    axes[2].grid(axis="y", alpha=0.3)
    for bar in list(b4) + list(b5):
        h = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_calibration_and_weights(
    y_true: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    top_cross: Dict[str, List[Dict[str, float]]],
    save_path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Reliability / Calibration Curve
    axes[0].plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    labels_map = {
        "wide": "Wide Only",
        "deep": "Deep Only",
        "wide_and_deep": "Wide & Deep",
    }
    for name, probs in probs_dict.items():
        prob_true, prob_pred = calibration_curve(y_true, probs, n_bins=10, strategy="quantile")
        axes[0].plot(prob_pred, prob_true, marker="o", label=labels_map[name])
    axes[0].set_title("Probability Calibration Curve (Test Set)")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Fraction of Positives (Actual Rate)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # Right: Top Memorized Cross Features in Wide Branch
    top_items = top_cross["top_negative"][:4] + top_cross["top_positive"][:4][::-1]
    names = [item["feature"].replace("__x__", " x\n") for item in top_items]
    weights = [item["weight"] for item in top_items]
    bar_colors = ["#e45756" if w < 0 else "#54a24b" for w in weights]

    axes[1].barh(range(len(names)), weights, color=bar_colors)
    axes[1].set_yticks(range(len(names)))
    axes[1].set_yticklabels(names, fontsize=8)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("Top Memorized Cross-Features (Wide Branch)")
    axes[1].set_xlabel("Learned Wide Weight (Logit Shift)")
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def run_evaluation() -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = WideDeepFeatureProcessor.load(OUTPUT_DIR / "feature_processor.json")
    _, _, test_df = load_and_split_data()

    test_feats = processor.transform(test_df)
    test_loader = create_dataloader(test_feats, batch_size=BATCH_SIZE, shuffle=False)

    models = load_trained_models(processor, device)

    results: Dict = {}
    probs_dict: Dict[str, np.ndarray] = {}
    y_test = test_df["is_install"].values
    general_mask = (test_df["slice_type"] == "general").values
    rare_mask = (test_df["slice_type"] == "rare_rule").values

    print("\n" + "=" * 72)
    print("测试集评估结果 (Test Set: Day 13 ~ Day 14)")
    print("=" * 72)
    header = f"{'Model':<16} | {'ROC-AUC':>8} | {'PR-AUC':>8} | {'LogLoss':>8} | {'General AUC':>11} | {'RareRule AUC':>12}"
    print(header)
    print("-" * len(header))

    for name, model in models.items():
        probs, _ = predict_probs(model, test_loader, device)
        probs_dict[name] = probs

        overall_m = compute_metrics(y_test, probs)
        general_m = compute_metrics(y_test[general_mask], probs[general_mask])
        rare_m = compute_metrics(y_test[rare_mask], probs[rare_mask])

        results[name] = {
            "overall": overall_m,
            "slices": {
                "general": general_m,
                "rare_rule": rare_m,
            },
        }
        print(
            f"{name:<16} | "
            f"{overall_m['roc_auc']:>8.4f} | "
            f"{overall_m['pr_auc']:>8.4f} | "
            f"{overall_m['logloss']:>8.4f} | "
            f"{general_m['roc_auc']:>11.4f} | "
            f"{rare_m['roc_auc']:>12.4f}"
        )

    top_cross = extract_top_wide_cross_features(models["wide_and_deep"], processor, top_k=5)
    results["top_memorized_cross_features"] = top_cross

    print("\n[可解释性] Wide 分支学到的正向强记忆交叉特征 (Top Positive):")
    for item in top_cross["top_positive"]:
        print(f"  + {item['feature']:<55s} weight = {item['weight']:+.3f}")

    print("\n[可解释性] Wide 分支学到的负向强记忆交叉特征 (Top Negative):")
    for item in top_cross["top_negative"]:
        print(f"  - {item['feature']:<55s} weight = {item['weight']:+.3f}")

    with open(OUTPUT_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 生成可视化图表
    plot_training_curves(OUTPUT_DIR / "training_history.json", OUTPUT_DIR / "training_curves.png")
    plot_model_comparison(results, OUTPUT_DIR / "model_comparison.png")
    plot_calibration_and_weights(
        y_test,
        probs_dict,
        top_cross,
        OUTPUT_DIR / "calibration_and_weights.png",
    )

    print(f"\n[Evaluate] 评估指标与 3 张分析图已保存到: {OUTPUT_DIR}")
    return results


if __name__ == "__main__":
    run_evaluation()
