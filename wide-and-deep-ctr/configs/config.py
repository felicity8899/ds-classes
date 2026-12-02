"""
全局配置文件 (Configuration)
这里集中管理所有的路径、特征定义和训练超参数，方便统一调参，避免把数字硬编码散落在各个文件里。
"""

from pathlib import Path

# 项目根目录: wide-and-deep-ctr/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

RAW_DATA_PATH = DATA_DIR / "app_install_ctr.csv"

# 随机种子：保证每次运行结果可复现
SEED = 42

# 样本规模与时间切分（业内常用 Time-based Split，防止未来数据泄漏到训练集）
NUM_SAMPLES = 30000
NUM_DAYS = 14
TRAIN_END_DAY = 10   # Day 1 ~ 10 作为训练集 (Train)
VAL_END_DAY = 12     # Day 11 ~ 12 作为验证集 (Validation)
# Day 13 ~ 14 作为测试集 (Test)

# 目标列名称（1 = 用户点击并安装了 App，0 = 未安装）
TARGET_COL = "is_install"

# 类别特征 (Sparse / Categorical Features)
CATEGORICAL_COLS = [
    "user_segment",   # 用户群体：gamer, student, professional, parent, traveler
    "device_os",      # 操作系统：iOS, Android
    "city_tier",      # 城市等级：Tier1, Tier2, Tier3
    "app_category",   # App 品类：Game, Productivity, Social, Education, Finance, Health
    "app_id",         # 具体 App ID：app_00 ~ app_39
    "ad_slot",        # 广告位：home_banner, search_top, detail_rec, feed_native
    "time_bucket",    # 时段：morning, afternoon, evening, late_night
]

# 数值特征 (Dense / Numerical Features)
NUMERICAL_COLS = [
    "user_hist_ctr",     # 用户历史点击/安装率
    "app_rating",        # App 商店评分
    "app_size_mb",       # App 安装包大小 (MB)
    "user_active_days",  # 用户活跃天数
    "app_price_usd",     # App 价格 (美元，0 代表免费)
]

# Wide 侧使用的显式交叉特征 (Cross Features) —— 用于"记忆"特定规则和罕见组合
CROSS_FEATURE_PAIRS = [
    ("user_segment", "app_category"),
    ("user_segment", "app_category", "ad_slot"),
    ("app_id", "device_os"),
    ("app_id", "ad_slot"),
    ("user_segment", "app_id"),
    ("city_tier", "time_bucket", "app_category"),
]

# 模型与训练超参数
EMBEDDING_DIM = 12
MLP_HIDDEN_DIMS = [128, 64, 32]
DROPOUT_RATE = 0.1

BATCH_SIZE = 256
EPOCHS = 30
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4      # L2 正则（防止 Deep 过拟合）
WIDE_L1_REG = 1e-5       # Wide 侧 L1 正则（模仿业内 FTRL 的稀疏性，让无用交叉特征权重趋近 0）
EARLY_STOPPING_PATIENCE = 6
