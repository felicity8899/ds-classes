"""
一键运行完整 Wide & Deep 工业级工作流：
1. 生成模拟数据 (data_generator)
2. 特征工程 + 训练 3 个模型: Wide -> Deep -> Wide & Deep (train)
3. 测试集评估 + 切片对比 + 生成可视化图表 (evaluate)
4. 线上推理演示与分数拆解 (predict)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data_generator import generate_dataset
from src.evaluate import run_evaluation
from src.predict import run_serving_demo
from src.train import run_training


def main() -> None:
    print(">>> [1/4] 生成数据集...")
    generate_dataset()

    print("\n>>> [2/4] 特征工程与三阶段模型训练 (Wide -> Deep -> Wide & Deep)...")
    run_training()

    print("\n>>> [3/4] 测试集评估、切片对比与生成图表...")
    run_evaluation()

    print("\n>>> [4/4] 线上推理演示...")
    run_serving_demo()


if __name__ == "__main__":
    main()
