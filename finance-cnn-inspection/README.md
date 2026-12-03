# 金融场景 CNN 实战：银行支票 / 票据视觉质检与防欺诈系统

基于业界 **"Training CNNs in practice"** 5 步实战方法论打造的金融视觉风控项目。通过 **4 组渐进式消融实验**，直观验证核心结论：

> **Data, optimization, and transfer learning matter as much as architecture.**
> （数据质量、训练优化与迁移学习，与网络结构选型同样重要！）

> **零基础新手必看**：本项目附带逐行逻辑拆解的保姆级教程 👉 [**STEP_BY_STEP_GUIDE.md**](./STEP_BY_STEP_GUIDE.md)，把每一步“做了什么、为什么做、金融业务里有什么坑”用大白话讲透。

---

## 课程 5 步实战法则 → 金融代码落地对照表

| 实战步骤 | 本项目对应实现 |
| :--- | :--- |
| **1) Pick a baseline (ResNet-18 / MobileNet) and a metric (accuracy, F1)** | `src/models.py` 封装 `ResNet-18`（11.18M 服务端主力）与 `MobileNetV2`（2.23M 手机端轻量级模型）；采用 **Accuracy + Macro-F1 + 欺诈类 Recall** 评估 |
| **2) Build the input pipeline: resize, normalize, label checks** | `src/data_checks.py` 自动检查坏图、通道、路径防泄漏并输出核对图；`src/dataset.py` 执行 `Resize(96)` + ImageNet 标准化 |
| **3) Add augmentation: flips/crops/color jitter (for images)** | `src/dataset.py` 仅对训练集施加 `RandomResizedCrop`、`RandomRotation`、`ColorJitter`、`RandomHorizontalFlip`，并在教程中深度解析金融 Flip 语义安全边界 |
| **4) Train: optimizer (SGD/Adam), LR schedule, early stopping** | `src/train.py` 对比固定 LR、SGD+Momentum+余弦退火 (`CosineAnnealingLR`)、迁移学习差异化 `AdamW` 与基于验证集 `Macro-F1` 的早停 |
| **5) Evaluate on a held-out test set; inspect failures** | `src/evaluate.py` 在 160 张独立测试集上出分、画混淆矩阵，并自动生成 `failure_cases.png` 复盘错题；`src/predict.py` 演示 `<75%` 置信度转人工复核 |

---

## 业务流程与架构

```mermaid
flowchart LR
    A["客户手机拍摄支票/凭证"] --> B["Step 2: 输入体检 & Resize + ImageNet Normalize"]
    B --> C["Step 3: 训练集图像增强<br/>(Crop / Rotation / ColorJitter / Flip)"]
    C --> D["Step 1 & 4: CNN 骨干网络<br/>ResNet-18 / MobileNetV2 + 迁移学习微调"]
    D --> E{"置信度 >= 75% ?"}
    E -- "是" --> F["自动路由：<br/>valid_clear 自动入账 / tampered 欺诈拦截 / 退回补件 / 提示重拍"]
    E -- "否" --> G["Human-in-the-loop<br/>转银行风控人工复核队列"]
```

---

## 快速开始 (Quick Start)

```bash
cd finance-cnn-inspection
pip install -r requirements.txt

# 一键运行全流程（生成数据 -> 体检与增强预览 -> 4组训练对比 -> 测试集评估与错题复盘 -> 风控推理）
python run_all.py

# 运行冒烟单元测试
python -m unittest discover -s tests -v
```

---

## 4 组实验真实测试结果（独立测试集 160 张支票）

| 实验配置 | 骨干网络 | 参数量 | Test Accuracy ↑ | Test Macro-F1 ↑ | 涂改欺诈 Recall ↑ | 核心观察 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Scratch (No Aug)** | ResNet-18 | 11.18M | 0.9750 | 0.9766 | 1.0000 | 无增强时训练曲线剧烈震荡（Val F1 从 0.706 跌至 0.360 再拉回），极易过拟合 |
| **2. Scratch + Aug + CosineLR** | ResNet-18 | 11.18M | 0.8375 | 0.8201 | 0.5556 | 开启强增强后从头训练收敛更稳但需要更多轮次，8 轮内尚未充分收敛 |
| **3. Transfer Learning (Best)** | **ResNet-18** | 11.18M | **0.9938** | **0.9944** | **1.0000** | **第 3 轮验证集 F1 即达 1.000！** 迁移学习 + 差异化 LR 在小样本金融数据上降维打击 |
| **4. Mobile Transfer (Edge)** | MobileNetV2 | **2.23M** | 0.9688 | 0.9671 | 0.8519 | 参数量仅为 ResNet-18 的 1/5，适合部署在手机银行 App 端侧秒级初筛 |

### 关键可视化结果

1. **Step 2 & Step 3 输入体检与数据增强预览**：
   ![Input Checks](outputs/sample_input_checks.png)
   ![Augmentation Preview](outputs/augmentation_preview.png)

2. **Step 4 验证曲线与 4 组实验对比**：
   ![Training Curves](outputs/training_curves.png)
   ![Experiment Comparison](outputs/experiment_comparison.png)

3. **Step 5 混淆矩阵与错题深度复盘 (Failure Inspection)**：
   - 最优模型在 160 张测试集上仅错 1 张（`check_0083.jpg`：有红章但缺少手写签名，被误判为 `valid_clear`）。
   - 值得注意的是，模型对该错题给出的置信度只有 **51.6%** —— 低于银行风控阈值 **75%**，在实际生产中会被 `predict.py` 的 **Human-in-the-loop 人工复核机制** 自动拦截，避免错误放行！
   ![Confusion Matrix](outputs/confusion_matrix.png)
   ![Failure Cases](outputs/failure_cases.png)

---

## 项目文件结构

- [`configs/config.py`](configs/config.py) — 类别定义、图像尺寸、ImageNet 归一化参数、学习率与风控阈值配置
- [`src/data_generator.py`](src/data_generator.py) — 生成 4 类金融支票模拟图像（合规清晰、涂改欺诈、缺章/缺签、模糊/反光）
- [`src/data_checks.py`](src/data_checks.py) — 输入流水线体检（坏图检查、防泄漏检查、输入核对图）
- [`src/dataset.py`](src/dataset.py) — Resize / Normalize / Augmentation 变换流水线与增强对比图
- [`src/models.py`](src/models.py) — `ResNet-18` 与 `MobileNetV2` 封装（支持从头训练与迁移学习骨干/分类头拆分）
- [`src/train.py`](src/train.py) — 4 组对比实验训练主流程（`SGD` / 差异化 `AdamW`、`CosineAnnealingLR`、早停）
- [`src/evaluate.py`](src/evaluate.py) — 独立测试集评估、混淆矩阵与错题网格复盘
- [`src/predict.py`](src/predict.py) — 银行实时风控路由演示
- [`STEP_BY_STEP_GUIDE.md`](STEP_BY_STEP_GUIDE.md) — **零基础保姆级分步教程**
