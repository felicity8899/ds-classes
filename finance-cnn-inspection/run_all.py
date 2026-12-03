"""
一键运行金融支票 CNN 视觉质检全流程：
1. 生成 4 类银行支票图像数据集 (data_generator)
2. 输入流水线体检与数据增强预览 (data_checks & dataset)
3. 运行 4 组渐进式对比实验 (train: Scratch无增强 -> Scratch增强+调度 -> 迁移ResNet18 -> 迁移MobileNetV2)
4. 独立测试集评估、混淆矩阵与错题复盘 (evaluate)
5. 银行风控实时推理演示 (predict)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data_generator import generate_financial_dataset
from src.evaluate import run_evaluation
from src.predict import run_serving_demo
from src.train import run_all_experiments


def main() -> None:
    print(">>> [1/4] 生成金融支票图像数据集...")
    generate_financial_dataset()

    print("\n>>> [2/4] 数据体检、增强预览与 4 组 CNN 对比训练...")
    run_all_experiments()

    print("\n>>> [3/4] 测试集评估、混淆矩阵与错题可视化复盘...")
    run_evaluation()

    print("\n>>> [4/4] 银行风控实时推理路由演示...")
    run_serving_demo()


if __name__ == "__main__":
    main()
