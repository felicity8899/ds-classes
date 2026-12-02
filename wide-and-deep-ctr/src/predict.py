"""
Step 7: 线上单条推理与可解释性拆解 (Online Serving Demo)
-----------------------------------------------------------------
模拟真实线上推荐/广告服务收到一条请求时，Wide & Deep 如何共同给出一个概率，
并把最终输出拆解为：
  P(install) = Sigmoid(Wide_Logit + Deep_Logit)
让初学者亲眼看到“记忆分支”和“泛化分支”是怎么各自打分的！
"""

from typing import Dict

import pandas as pd
import torch

from configs.config import (
    DROPOUT_RATE,
    EMBEDDING_DIM,
    MLP_HIDDEN_DIMS,
    OUTPUT_DIR,
)
from src.features import WideDeepFeatureProcessor
from src.models import WideAndDeepModel


def predict_single_request(
    request: Dict,
    model: WideAndDeepModel,
    processor: WideDeepFeatureProcessor,
    device: torch.device,
) -> Dict[str, float]:
    df = pd.DataFrame([request])
    feats = processor.transform(df, include_label=False)

    wide_sparse = torch.tensor(feats["wide_sparse"], dtype=torch.long, device=device)
    deep_cat = torch.tensor(feats["deep_cat"], dtype=torch.long, device=device)
    num_features = torch.tensor(feats["num_features"], dtype=torch.float32, device=device)

    with torch.no_grad():
        total_logit, wide_logit, deep_logit = model.forward_with_breakdown(
            wide_sparse, deep_cat, num_features
        )
        prob = torch.sigmoid(total_logit).item()

    return {
        "install_probability": float(prob),
        "total_logit": float(total_logit.item()),
        "wide_logit": float(wide_logit.item()),
        "deep_logit": float(deep_logit.item()),
    }


def run_serving_demo() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = WideDeepFeatureProcessor.load(OUTPUT_DIR / "feature_processor.json")

    model = WideAndDeepModel(
        wide_vocab_size=processor.wide_vocab_size,
        deep_vocab_sizes=processor.deep_vocab_sizes,
        num_numerical=processor.num_numerical_features,
        embedding_dim=EMBEDDING_DIM,
        hidden_dims=MLP_HIDDEN_DIMS,
        dropout=DROPOUT_RATE,
    )
    model.load_state_dict(
        torch.load(OUTPUT_DIR / "wide_and_deep_best.pt", map_location=device, weights_only=True)
    )
    model.to(device)
    model.eval()

    sample_requests = [
        (
            "Case 1 [泛化场景] 学生用户看到高评分免费教育 App",
            {
                "user_segment": "student",
                "device_os": "iOS",
                "city_tier": "Tier1",
                "app_category": "Education",
                "app_id": "app_09",
                "ad_slot": "search_top",
                "time_bucket": "evening",
                "user_hist_ctr": 0.28,
                "app_rating": 4.85,
                "app_size_mb": 45.0,
                "user_active_days": 180,
                "app_price_usd": 0.0,
            },
        ),
        (
            "Case 2 [正向记忆规则] 游戏玩家在 search_top 看到效率类 App",
            {
                "user_segment": "gamer",
                "device_os": "Android",
                "city_tier": "Tier2",
                "app_category": "Productivity",
                "app_id": "app_07",
                "ad_slot": "search_top",
                "time_bucket": "evening",
                "user_hist_ctr": 0.16,
                "app_rating": 4.10,
                "app_size_mb": 60.0,
                "user_active_days": 90,
                "app_price_usd": 0.0,
            },
        ),
        (
            "Case 3 [负向记忆规则] iOS 用户看到已知有兼容问题的 app_03",
            {
                "user_segment": "professional",
                "device_os": "iOS",
                "city_tier": "Tier1",
                "app_category": "Education",
                "app_id": "app_03",
                "ad_slot": "detail_rec",
                "time_bucket": "afternoon",
                "user_hist_ctr": 0.25,
                "app_rating": 4.70,
                "app_size_mb": 50.0,
                "user_active_days": 200,
                "app_price_usd": 0.0,
            },
        ),
        (
            "Case 4 [冷启动容错] 从未见过的新 App ID + 新城市等级 (<UNK> 降级)",
            {
                "user_segment": "gamer",
                "device_os": "Android",
                "city_tier": "Tier4_NEW",
                "app_category": "Game",
                "app_id": "app_999_NEW",
                "ad_slot": "home_banner",
                "time_bucket": "evening",
                "user_hist_ctr": 0.20,
                "app_rating": 4.50,
                "app_size_mb": 120.0,
                "user_active_days": 60,
                "app_price_usd": 0.0,
            },
        ),
    ]

    print("\n" + "=" * 72)
    print("线上推理演示 (Wide & Deep Score Breakdown)")
    print("=" * 72)
    for title, req in sample_requests:
        res = predict_single_request(req, model, processor, device)
        print(f"\n{title}")
        print(
            f"  -> 最终预测安装概率 P(install) = {res['install_probability']:.2%} "
            f"(Total Logit = {res['total_logit']:+.3f})"
        )
        print(
            f"     ├─ Wide 分支贡献 (记忆): {res['wide_logit']:+.3f}\n"
            f"     └─ Deep 分支贡献 (泛化): {res['deep_logit']:+.3f}"
        )


if __name__ == "__main__":
    run_serving_demo()
