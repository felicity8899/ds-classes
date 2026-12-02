"""
Step 1: 生成贴近真实 App Store 广告/推荐场景的模拟数据集
-----------------------------------------------------------------
为什么要自己生成数据而不是随便找个黑盒数据集？
1. 100% 本地可复现，不依赖外网下载链接失效问题。
2. 真实模拟了业务里最核心的两种信号：
   - 【泛化信号 (Generalization)】：连续特征之间的非线性交互（例如：用户历史点击率高 × App 评分高、价格对不同人群的非线性敏感度等）。这是 Deep (MLP) 擅长的。
   - 【记忆信号 (Memorization)】：少数特定组合下的“强例外规则”（例如：某款特定 App 在 iOS 上有闪退导致安装率暴跌，或者游戏玩家在搜索顶部看到效率工具时意外转化率极高）。这是 Wide (Linear + Cross Features) 擅长的。
"""

import numpy as np
import pandas as pd

from configs.config import NUM_DAYS, NUM_SAMPLES, RAW_DATA_PATH, SEED


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def generate_app_catalog(rng: np.random.Generator, num_apps: int = 40) -> pd.DataFrame:
    """构建 App 商店的商品池（每个 App 有固定的品类、评分、大小、价格）。"""
    categories = ["Game", "Productivity", "Social", "Education", "Finance", "Health"]
    app_rows = []
    for i in range(num_apps):
        app_id = f"app_{i:02d}"
        category = categories[i % len(categories)]
        rating = np.round(rng.uniform(3.0, 4.95), 2)
        size_mb = np.round(
            rng.uniform(80, 480) if category == "Game" else rng.uniform(15, 180), 1
        )
        # 80% 免费，20% 付费
        price = 0.0 if rng.random() < 0.80 else float(rng.choice([0.99, 1.99, 4.99, 9.99]))
        # 长尾热度权重（少数头部 App 曝光高，多数长尾 App 曝光低）
        popularity = 1.0 / ((i + 1) ** 0.7)
        app_rows.append(
            {
                "app_id": app_id,
                "app_category": category,
                "app_rating": rating,
                "app_size_mb": size_mb,
                "app_price_usd": price,
                "popularity": popularity,
            }
        )
    catalog = pd.DataFrame(app_rows)
    catalog["popularity"] = catalog["popularity"] / catalog["popularity"].sum()
    return catalog


def generate_dataset(
    num_samples: int = NUM_SAMPLES,
    seed: int = SEED,
    save_path=RAW_DATA_PATH,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    catalog = generate_app_catalog(rng, num_apps=40)

    user_segments = ["gamer", "student", "professional", "parent", "traveler"]
    device_oses = ["iOS", "Android"]
    city_tiers = ["Tier1", "Tier2", "Tier3"]
    ad_slots = ["home_banner", "search_top", "detail_rec", "feed_native"]
    time_buckets = ["morning", "afternoon", "evening", "late_night"]

    # 1. 采样时间（Day 1 ~ 14，用于按时间切分训练/验证/测试集）
    days = rng.integers(1, NUM_DAYS + 1, size=num_samples)

    # 2. 采样用户与上下文特征
    user_segment = rng.choice(user_segments, size=num_samples, p=[0.28, 0.22, 0.24, 0.14, 0.12])
    device_os = rng.choice(device_oses, size=num_samples, p=[0.42, 0.58])
    city_tier = rng.choice(city_tiers, size=num_samples, p=[0.35, 0.40, 0.25])
    ad_slot = rng.choice(ad_slots, size=num_samples, p=[0.30, 0.22, 0.25, 0.23])
    time_bucket = rng.choice(time_buckets, size=num_samples, p=[0.20, 0.25, 0.35, 0.20])

    # 用户历史行为特征
    user_hist_ctr = np.round(rng.beta(2.0, 10.0, size=num_samples), 4)
    user_active_days = rng.integers(1, 366, size=num_samples)

    # 3. 按热度分布采样被曝光的 App
    sampled_app_idx = rng.choice(len(catalog), size=num_samples, p=catalog["popularity"].values)
    sampled_apps = catalog.iloc[sampled_app_idx].reset_index(drop=True)

    df = pd.DataFrame(
        {
            "day": days,
            "user_segment": user_segment,
            "device_os": device_os,
            "city_tier": city_tier,
            "app_category": sampled_apps["app_category"].values,
            "app_id": sampled_apps["app_id"].values,
            "ad_slot": ad_slot,
            "time_bucket": time_bucket,
            "user_hist_ctr": user_hist_ctr,
            "app_rating": sampled_apps["app_rating"].values,
            "app_size_mb": sampled_apps["app_size_mb"].values,
            "user_active_days": user_active_days,
            "app_price_usd": sampled_apps["app_price_usd"].values,
        }
    )

    # =========================================================================
    # 4. 构建真实的点击安装概率 (Logit = 基础偏置 + 泛化非线性项 + 罕见记忆规则项)
    # =========================================================================
    logit = np.full(num_samples, -2.2, dtype=np.float64)

    # (A) 非线性泛化信号（Deep MLP 最擅长捕捉的高阶交互与阈值规律）
    # 1. 用户历史点击率与 App 评分的非线性乘积与阈值爆发（高分 + 高活跃用户才有强正反馈）
    norm_ctr = (df["user_hist_ctr"].values - 0.16) / 0.10
    norm_rating = (df["app_rating"].values - 4.0) / 0.55
    logit += 0.70 * np.tanh(norm_ctr * 1.1 + norm_rating * 0.8)
    logit += 0.90 * np.maximum(0.0, norm_ctr) * np.maximum(0.0, norm_rating)
    # 评分低于 3.6 时出现断崖式信任惩罚（非线性折线效应）
    logit -= 1.35 * np.maximum(0.0, 3.7 - df["app_rating"].values)

    # 2. 活跃天数的非线性甜区（新用户前 30 天转化低，30~180 天快速上升，之后趋于平稳）
    logit += 0.45 * np.tanh((df["user_active_days"].values - 45.0) / 60.0)

    # 3. 付费价格对不同人群 × 城市等级的三阶非线性门槛效应
    is_paid = (df["app_price_usd"].values > 0).astype(np.float64)
    is_student = (df["user_segment"].values == "student").astype(np.float64)
    is_pro = (df["user_segment"].values == "professional").astype(np.float64)
    is_tier1 = (df["city_tier"].values == "Tier1").astype(np.float64)
    logit -= is_paid * (0.40 + 0.15 * df["app_price_usd"].values)
    logit -= is_paid * is_student * (1.20 + 0.20 * df["app_price_usd"].values)
    logit += is_paid * is_pro * is_tier1 * 1.15

    # 4. 安装包大小 × 低线城市 × Android × 非游戏品类的复杂交互（Wide 未显式构造此交叉）
    large_size = np.maximum(0.0, (df["app_size_mb"].values - 150.0) / 120.0)
    is_tier3_android = (
        (df["city_tier"].values == "Tier3") & (df["device_os"].values == "Android")
    ).astype(np.float64)
    non_game = (df["app_category"].values != "Game").astype(np.float64)
    logit -= 1.10 * large_size * is_tier3_android * (0.5 + 0.8 * non_game)

    # 5. 广告位 × 时段 × 设备系统的隐含交互（Deep Embedding 能自动学到，Wide 未手工交叉）
    evening_ios_search = (
        (df["time_bucket"].values == "evening")
        & (df["device_os"].values == "iOS")
        & (df["ad_slot"].values == "search_top")
    )
    logit[evening_ios_search] += 1.15

    morning_pro_feed = (
        (df["time_bucket"].values == "morning")
        & (df["user_segment"].values == "professional")
        & (df["ad_slot"].values == "feed_native")
    )
    logit[morning_pro_feed] += 1.05

    # 广告位基础影响
    slot_bias = {
        "search_top": 0.65,
        "detail_rec": 0.30,
        "home_banner": 0.05,
        "feed_native": -0.25,
    }
    logit += df["ad_slot"].map(slot_bias).values

    # 人群与品类的自然兴趣匹配（平滑匹配）
    affinity_pairs = {
        ("gamer", "Game"): 0.85,
        ("student", "Education"): 0.90,
        ("professional", "Productivity"): 0.80,
        ("professional", "Finance"): 0.65,
        ("parent", "Education"): 0.60,
        ("parent", "Health"): 0.45,
        ("traveler", "Social"): 0.50,
    }
    for (seg, cat), boost in affinity_pairs.items():
        mask = (df["user_segment"].values == seg) & (df["app_category"].values == cat)
        logit[mask] += boost

    # (B) 罕见记忆规则 (Rare Cross-Feature Rules) —— Wide 交叉特征最擅长捕捉！
    # 这些规则通常在整体样本中占比很小（约 5%~8%），且打破了常规平滑趋势（属于“例外规则”）
    rare_rule_mask = np.zeros(num_samples, dtype=bool)

    # 规则 1：游戏玩家在搜索顶部搜到的效率类 App（比如游戏加速器/录屏/语音），安装率暴涨
    r1 = (
        (df["user_segment"].values == "gamer")
        & (df["app_category"].values == "Productivity")
        & (df["ad_slot"].values == "search_top")
    )
    logit[r1] += 3.2
    rare_rule_mask |= r1

    # 规则 2：app_03 这款 App 在 iOS 上有兼容性 Bug（或弹窗过多），iOS 转化断崖式下跌
    r2 = (df["app_id"].values == "app_03") & (df["device_os"].values == "iOS")
    logit[r2] -= 3.4
    rare_rule_mask |= r2

    # 规则 3：一线城市用户在深夜看理财 App，属于强意图人群，转化率显著升高
    r3 = (
        (df["city_tier"].values == "Tier1")
        & (df["time_bucket"].values == "late_night")
        & (df["app_category"].values == "Finance")
    )
    logit[r3] += 2.9
    rare_rule_mask |= r3

    # 规则 4：app_11 在详情页推荐位转化极高（口碑爆款联动）
    r4 = (df["app_id"].values == "app_11") & (df["ad_slot"].values == "detail_rec")
    logit[r4] += 3.0
    rare_rule_mask |= r4

    # 规则 5：旅行者看到 app_06 完全不感兴趣
    r5 = (df["user_segment"].values == "traveler") & (df["app_id"].values == "app_06")
    logit[r5] -= 3.1
    rare_rule_mask |= r5

    # 加入少量现实中的随机噪声（避免数据过于理想化）
    logit += rng.normal(0.0, 0.30, size=num_samples)

    # 转成 0~1 安装概率，再按伯努利分布采样真实的 0/1 点击安装标签
    true_prob = sigmoid(logit)
    is_install = rng.binomial(1, true_prob)

    df["is_install"] = is_install
    # 仅用于评估阶段的切片分析（训练时绝对不会作为特征传入模型）
    df["slice_type"] = np.where(rare_rule_mask, "rare_rule", "general")

    # 按天排序，模拟真实按时间顺序收集到的日志流
    df = df.sort_values("day").reset_index(drop=True)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)

    print(f"[DataGenerator] 成功生成数据集: {save_path}")
    print(f"  - 总样本数: {len(df):,}")
    print(f"  - 正样本率 (整体安装率): {df['is_install'].mean():.2%}")
    print(f"  - 罕见规则切片 (rare_rule) 占比: {(df['slice_type'] == 'rare_rule').mean():.2%}")
    return df


if __name__ == "__main__":
    generate_dataset()
