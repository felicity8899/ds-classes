"""
全局配置文件 (Configuration)
集中管理金融支票/票据视觉质检项目的所有路径、类别定义、图像预处理参数与训练超参。
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
METADATA_PATH = DATA_DIR / "metadata.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

SEED = 42

# 4 类金融票据质检业务标签（模拟真实银行移动端支票入账 / 报销单审核场景）
CLASS_NAMES = [
    "valid_clear",       # 0: 合规清晰票据（可直接进入自动入账流程）
    "tampered_erasure",  # 1: 涂改/PS 篡改欺诈票据（高危风控拦截！）
    "missing_seal",      # 2: 缺少银行红章或手写签名（不合规退回补件）
    "blurry_glare",      # 3: 拍摄模糊或强反光遮挡（提示用户重拍）
]

CLASS_CN_DESC = {
    "valid_clear": "合规清晰",
    "tampered_erasure": "涂改篡改(高危)",
    "missing_seal": "缺章/缺签",
    "blurry_glare": "模糊/反光",
}

NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# 数据集规模与类别不平衡比例（真实金融场景中，正常票据最多，欺诈涂改样本偏少）
NUM_TRAIN = 360
NUM_VAL = 120
NUM_TEST = 160
CLASS_PROBS = [0.42, 0.18, 0.20, 0.20]

# 图像输入规格（Step 2: Resize + ImageNet Normalize）
RAW_IMAGE_SIZE = (160, 160)
INPUT_IMAGE_SIZE = 96
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# 训练超参数（Step 4: Optimizer, LR Schedule, Early Stopping）
BATCH_SIZE = 32
EPOCHS = 8
EARLY_STOPPING_PATIENCE = 4
WEIGHT_DECAY = 1e-4

# 不同训练策略的学习率设置
LR_SCRATCH = 1e-3
LR_TRANSFER_HEAD = 2e-3
LR_TRANSFER_BACKBONE = 3e-4  # 迁移学习骨干网络用更小学习率微调，防止破坏预训练特征

# 银行风控高置信度阈值：低于此概率一律转人工复核 (Human-in-the-loop)
MANUAL_REVIEW_THRESHOLD = 0.75
