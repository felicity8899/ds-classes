# Wide & Deep App Install / CTR Prediction Project

基于业界经典 **Wide & Deep (Linear + MLP)** 联合训练架构实现的 **App 点击安装率预测 (CTR / Install Prediction)** 完整实战项目。

> **适合完全零基础的新手吗？**
> 非常适合！请直接阅读项目内附带的保姆级教程：👉 [**STEP_BY_STEP_GUIDE.md**](./STEP_BY_STEP_GUIDE.md) —— 里面把每一个文件的每一行设计思路都用大白话拆解清楚，并附带了真实工业界避坑经验。

---

## 核心知识点映射（来自课程理论 → 工业级代码落地）

| 理论要点 | 本项目对应实现 |
| :--- | :--- |
| **Linear part "memorizes" rare rules with cross features** | `WideBranch` (`src/models.py`) + `CROSS_FEATURE_PAIRS` (`src/features.py`)：显式构造交叉特征 + L1 稀疏正则，精准记住特定人群/App/广告位的强规则 |
| **Deep part "generalizes" with embeddings + hidden layers** | `DeepBranch` (`src/models.py`)：类别特征通过 Embedding 映射为 12 维稠密向量，与标准化数值特征拼接后输入 3 层 MLP (`128 → 64 → 32`) |
| **Joint training produces one probability (e.g., click or install)** | `WideAndDeepModel` (`src/models.py`)：`P(install) = Sigmoid(logit_wide + logit_deep)`，使用 `BCEWithLogitsLoss` 联合反向传播 |
| **Beginner takeaway: linear baseline + MLP upgrade is a great workflow** | `src/train.py` 严格按 **① Wide 基线 → ② Deep MLP 升级 → ③ Wide & Deep 联合** 三阶段顺序训练并对比评估 |

---

## 模型架构图

```mermaid
flowchart LR
    A["原始请求数据<br/>(类别特征 + 数值特征)"] --> B["Wide 特征处理<br/>(基础类别 + 显式交叉特征)"]
    A --> C["Deep 特征处理<br/>(类别 ID + 标准化数值)"]

    B --> D["Wide Branch<br/>Embedding(V, 1) 求和 + 线性层<br/>(负责记忆 Memorization)"]
    C --> E["Deep Branch<br/>12D Embeddings + 3层 MLP<br/>(负责泛化 Generalization)"]

    D --> F["Logit 相加<br/>logit_wide + logit_deep"]
    E --> F
    F --> G["Sigmoid 输出统一概率<br/>P(install) ∈ (0, 1)"]
```

---

## 快速开始 (Quick Start)

### 1. 安装依赖
```bash
cd wide-and-deep-ctr
pip install -r requirements.txt
```

### 2. 一键运行完整流水线（生成数据 → 训练 3 个模型 → 评估出图 → 线上推理演示）
```bash
python run_all.py
```

### 3. 也可以分步单独运行
```bash
python -m src.data_generator   # Step 1: 生成模拟 App 安装数据 (data/app_install_ctr.csv)
python -m src.train            # Step 2: 特征工程并依次训练 Wide / Deep / Wide & Deep
python -m src.evaluate         # Step 3: 测试集评估、切片对比与生成可视化图表
python -m src.predict          # Step 4: 模拟线上请求，拆解 Wide 与 Deep 各自打分贡献
python -m unittest discover -s tests -v  # 运行单元测试
```

---

## 实验结果（测试集 Day 13 ~ Day 14，共 4,251 条样本）

数据按**真实时间顺序切分**（Day 1~10 训练，Day 11~12 验证，Day 13~14 测试），杜绝未来数据穿越：

| 模型阶段 | ROC-AUC ↑ | PR-AUC ↑ | LogLoss ↓ | General 切片 AUC ↑ | RareRule 切片 AUC ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Wide Only** (Linear + Cross) | 0.7881 | **0.5534** | 0.4016 | 0.7603 | 0.9319 |
| **2. Deep Only** (Embedding + MLP) | 0.7867 | 0.5528 | 0.4023 | 0.7605 | 0.9340 |
| **3. Wide & Deep** (Joint Training) | **0.7882** | 0.5501 | **0.4009** | **0.7621** | **0.9520** |

### 结果亮点与可视化分析

1. **验证曲线与早停** (`outputs/training_curves.png`)：
   ![Training Curves](outputs/training_curves.png)

2. **整体指标与“泛化 vs 记忆”切片对比** (`outputs/model_comparison.png`)：
   ![Model Comparison](outputs/model_comparison.png)

3. **概率校准曲线 & Wide 分支自动记住的交叉规则** (`outputs/calibration_and_weights.png`)：
   - Wide 分支精准学出了业务里隐藏的强规则：例如 `Tier1|late_night|Finance (+0.926)`、`gamer|Productivity|search_top (+0.786)`、`app_03|iOS (-0.901)`。
   ![Calibration and Top Cross Features](outputs/calibration_and_weights.png)

---

## 线上推理分数拆解示例 (`src/predict.py`)

```text
Case 2 [正向记忆规则] 游戏玩家在 search_top 看到效率类 App
  -> 最终预测安装概率 P(install) = 77.58% (Total Logit = +1.242)
     ├─ Wide 分支贡献 (记忆): +1.562
     └─ Deep 分支贡献 (泛化): -0.320

Case 3 [负向记忆规则] iOS 用户看到已知有兼容问题的 app_03
  -> 最终预测安装概率 P(install) = 15.92% (Total Logit = -1.665)
     ├─ Wide 分支贡献 (记忆): -1.802
     └─ Deep 分支贡献 (泛化): +0.137
```

---

## 项目目录说明

- [`configs/config.py`](configs/config.py) — 数据路径、特征列定义、交叉特征配置、训练超参数
- [`src/data_generator.py`](src/data_generator.py) — 构造含非线性泛化信号与罕见记忆规则的数据集
- [`src/features.py`](src/features.py) — 无数据泄漏的特征处理器（`<UNK>` 兜底、低频交叉过滤、数值标准化）
- [`src/dataset.py`](src/dataset.py) — PyTorch `Dataset` 与 `DataLoader` 封装
- [`src/models.py`](src/models.py) — `WideModel`、`DeepModel`、`WideAndDeepModel` 实现
- [`src/train.py`](src/train.py) — 统一训练流程（L1/L2 差异化正则 + 验证集 LogLoss 早停）
- [`src/evaluate.py`](src/evaluate.py) — 指标计算、切片评估、权重解释与 3 张图表生成
- [`src/predict.py`](src/predict.py) — 线上单条推理及 Wide/Deep 贡献拆解演示
- [`STEP_BY_STEP_GUIDE.md`](STEP_BY_STEP_GUIDE.md) — **零基础保姆级分步教程**
