# 零基础保姆级指南：手把手构建工业级 Wide & Deep 推荐/广告点击安装预测项目

> 这份文档专为**零基础或刚入门机器学习/深度学习的同学**编写。不需要你提前背过复杂公式，每一步都会讲清楚：**“我们在做什么”、“为什么要这么做”、“对应哪一段代码”**，以及**真实工业界工程师的实战经验**。

---

## 第 0 步：1 分钟用大白话看懂课程核心知识点

先把这张经典知识图翻译成生活场景。假设你正在做一个**应用商店（比如 App Store）的推荐系统**，当用户刷到某个 App 时，我们要预测：**“他有多大概率会点击并安装这个 App？”（即 CTR / 安装率预测）**。

这个场景里，业界最经典的解决方案叫做 **Wide & Deep**（最早由 Google 在 2016 年提出并用于 Google Play 应用商店推荐，至今仍是各大厂推荐/广告系统的核心基石）：

1. **Wide 部分（线性模型 + 交叉特征）= “死记硬背的错题本” → 负责【记忆 Memorization】**
   - **它干嘛？** 记住历史上非常具体、甚至有点反常识的“硬规则”。
   - **生活例子**：按理说，游戏玩家（`gamer`）不太会下载效率办公软件（`Productivity`）。但数据里有一条罕见规律：当游戏玩家在**搜索框顶部**（`search_top`）看到效率软件（比如游戏录屏、语音工具）时，下载率突然暴涨！或者某款 `app_03` 在 `iOS` 上经常闪退，只要碰上 `app_03 × iOS` 下载率就暴跌。
   - Wide 模型通过把特征强行拼在一起（比如 `用户=gamer × 品类=Productivity × 位置=search_top`），直接给这个组合分配一个权重，**把这条规律死死记住**。

2. **Deep 部分（Embedding + MLP 神经网络）= “举一反三的直觉” → 负责【泛化 Generalization】**
   - **它干嘛？** 把离散的文字/ID 变成一串有含义的数字向量（**Embedding**），再通过多层神经网络（**MLP**）总结抽象规律。
   - **生活例子**：即使系统以前从未见过“某个新用户 + 某款新上线的 4.8 分免费教育 App”这个具体组合，Deep 部分也能通过“学生通常喜欢高分免费教育类 App + 这个用户历史点击率高”这种通用规律，**合理推测出他很可能会下载**。

3. **Joint Training（联合训练）= “两个大脑一起商量，共同打一个分”**
   - **注意误区**：Wide & Deep **不是**分别训练两个互不相干的模型再把结果求平均（那叫 Ensemble 集成）。
   - **真实做法**：在训练时，把 Wide 算出的分数（`wide_logit`）和 Deep 算出的分数（`deep_logit`）**直接相加**，通过 Sigmoid 函数变成一个最终的 `0% ~ 100%` 安装概率。报错了（Loss）之后，**同时更新 Wide 和 Deep 的参数**！这样 Deep 专心学大规律，Wide 专心给 Deep 打“特殊情况补丁”。

4. **新手黄金工作流（Beginner Takeaway）**：
   > **先做 Linear 基线 → 再升级成 Deep MLP → 最后合体成 Wide & Deep。**
   - 千万不要一上来就写最复杂的网络！先用最简单的线性模型跑通数据、特征、评估流程，拿到一个基准分数（Baseline），然后再一步步升级模型、用数据证明每一步改动确实有效。这就是本项目代码的组织方式！

---

## 第 1 步：认识项目结构（每个文件负责什么）

```text
wide-and-deep-ctr/
├── configs/
│   └── config.py              # 【总控台】集中存放文件路径、特征列名、模型超参数
├── src/
│   ├── data_generator.py      # 【Step 1】生成逼真的 App 安装日志数据（含泛化规律 + 罕见规则）
│   ├── features.py            # 【Step 2】特征工程（构建 Wide 交叉特征 + Deep 词表与数值标准化）
│   ├── dataset.py             # 【Step 3】PyTorch 数据加载器（把数据打包成一批批小测验卷子）
│   ├── models.py              # 【Step 4】三个核心模型代码：Wide、Deep、Wide & Deep
│   ├── train.py               # 【Step 5】训练脚本（依次训练 3 个模型并保存最佳权重）
│   ├── evaluate.py            # 【Step 6】评估与画图（计算 AUC/LogLoss，对比记忆与泛化表现）
│   └── predict.py             # 【Step 7】模拟真实线上服务：输入一条新请求，拆解 Wide 与 Deep 得分
├── run_all.py                 # 【一键启动器】按顺序自动跑完 Step 1 ~ Step 7
├── requirements.txt           # 项目需要安装的 Python 工具包列表
├── data/                      # 存放生成的 CSV 数据集
└── outputs/                   # 存放训练好的模型权重 (.pt)、指标 (.json) 和可视化图表 (.png)
```

---

## 第 2 步：准备环境与一键跑通（先看到结果，再细读原理）

在终端中进入 `wide-and-deep-ctr` 目录，安装依赖并运行：

```bash
cd wide-and-deep-ctr
pip install -r requirements.txt
python run_all.py
```

运行完成后，你会在终端看到：
1. 生成了 30,000 条模拟 App 安装记录；
2. 依次训练完 `WIDE`、`DEEP`、`WIDE_AND_DEEP` 三个模型；
3. 打印出一张测试集对比成绩单；
4. 打印出 4 个线上单条预测案例的分数拆解；
5. 在 `outputs/` 文件夹生成 3 张清晰的可视化分析图。

下面我们逐文件拆解，**每一步到底做了什么、为什么这么做**！

---

## 第 3 步：理解数据与按时间切分（`configs/config.py` & `src/data_generator.py`）

### 1. 我们有哪些数据特征？
在 `configs/config.py` 中，我们把特征清晰地分成两类：
- **类别特征（`CATEGORICAL_COLS`）**：本质上是文字或编号，没有大小之分（比如 `iOS` 不比 `Android` 大）。
  - `user_segment`（用户群体：gamer, student, professional, parent, traveler）
  - `device_os`（系统：iOS, Android）
  - `city_tier`（城市等级：Tier1, Tier2, Tier3）
  - `app_category`（App 品类：Game, Productivity, Social, Education, Finance, Health）
  - `app_id`（具体某款 App 的 ID：`app_00` ~ `app_39`）
  - `ad_slot`（广告展示位置：home_banner, search_top, detail_rec, feed_native）
  - `time_bucket`（时段：morning, afternoon, evening, late_night）
- **数值特征（`NUMERICAL_COLS`）**：有连续大小意义的数字。
  - `user_hist_ctr`（用户历史点击率）、`app_rating`（评分）、`app_size_mb`（安装包大小）、`user_active_days`（活跃天数）、`app_price_usd`（价格）。
- **预测目标（`TARGET_COL = "is_install"`）**：`1` 代表用户最终安装了，`0` 代表没安装。

### 2. 业内常识：为什么要按时间切分（Time-based Split），而不是随机打乱？
看 `src/train.py` 中的 `load_and_split_data()`：
- **Day 1 ~ 10** 作为训练集（Train，用来教模型）
- **Day 11 ~ 12** 作为验证集（Val，用来调参和决定什么时候停止训练）
- **Day 13 ~ 14** 作为测试集（Test，用来模拟未来上线后的真实考试成绩）

> 💡 **个人理解与避坑**：新手最常犯的错就是用 `sklearn` 的 `train_test_split(..., shuffle=True)` 把时间序列行为数据随机打乱。但在真实推荐/风控场景里，你永远只能**用过去的数据预测未来**。如果随机打乱，相当于用周日的用户习惯去预测周一的行为，会造成“未来数据穿越（Data Leakage）”，离线指标虚高，一上线就崩！

---

## 第 4 步：特征工程（`src/features.py`）—— 最容易踩坑的核心环节

原始表格里的 `"gamer"`、`"iOS"` 这些文字，神经网络是不认识的，必须翻译成数字。`WideDeepFeatureProcessor` 类做了三件关键的事：

### 1. 构建 Wide 侧特征（记硬规则的武器）
我们在 `configs/config.py` 的 `CROSS_FEATURE_PAIRS` 里定义了 6 组显式交叉特征，例如：
- `("user_segment", "app_category", "ad_slot")`
- `("app_id", "device_os")`

代码 `_build_cross_series()` 会把它们用 `|` 拼接成新字符串，比如 `"gamer|Productivity|search_top"`，然后给每个组合分配一个全局唯一的编号。
- **工程细节（低频过滤）**：如果某个组合在训练集里总共只出现过 1 次（`counts < min_cross_freq`），它很可能是偶然噪声而不是规律，我们直接把它归入 `<UNK>`（未知词，编号为 0），防止模型死记硬背噪声导致过拟合。

### 2. 构建 Deep 侧特征（泛化的武器）
- **词表与 `<UNK>` 兜底**：每个类别列（如 `app_id`）会建立自己的词表字典 `{"<UNK>": 0, "app_00": 1, ...}`。**为什么一定要留 `0` 给 `<UNK>`？** 因为测试集或线上环境随时可能上架一款新 App（比如 `app_999`），如果没有 `<UNK>` 兜底，程序查表找不到就会直接报错崩溃！
- **数值特征标准化（StandardScaler）与截断（Clip）**：把年龄、价格、文件大小等量纲完全不同的数字，统一缩放到**均值 0、标准差 1**，并截断在 `[-5, 5]` 之间。否则 `app_size_mb`（几百）会把 `user_hist_ctr`（0.15）的梯度完全淹没，导致神经网络学不动。

### 3. 防数据泄漏铁律：`fit` 只在训练集运行！
```python
processor.fit(train_df)          # 只能看训练集！算出均值、方差、词表
train_feats = processor.transform(train_df)
val_feats   = processor.transform(val_df)   # 验证集/测试集只能套用训练集的规则
```
如果把测试集的数据也拿来一起算均值方差或建词表，就相当于考前偷看了考卷分布，是机器学习大忌。

---

## 第 5 步：数据加载器（`src/dataset.py`）

`CTRDataset` 和 `create_dataloader()` 的作用很简单：把几万条样本切成大小相等的小包裹（`BATCH_SIZE = 256`）。
- 训练集设置 `shuffle=True`（每次做题打乱顺序，防止模型背题号）；
- 验证集/测试集设置 `shuffle=False`（按固定顺序批改考卷即可）。

---

## 第 6 步：搭建三个模型（`src/models.py`）—— 看懂架构精髓

在 `src/models.py` 里，我们刻意用完全一致的输入输出接口写了三个模型，对应图片里的演进路线：

### 1. `WideModel`（线性基线 + 交叉特征）
```text
稀疏 ID (单特征 + 交叉特征) ──▶ Embedding(vocab_size, 1) 查表相加 ──┐
                                                                      ├──▶ (+) ──▶ logit_wide
数值特征 (5维) ───────────────▶ Linear(5, 1) ─────────────────────────┘
```
> 💡 **个人理解（工业界 PyTorch 小技巧）**：教科书上常说线性模型是把类别特征变成几千维的 0/1 One-Hot 向量再乘权重矩阵 `W * x`。但在 PyTorch 里，直接建一个 `nn.Embedding(vocab_size, 1)`，只查出当前样本为 `1` 的那几个位置并相加（`.sum(dim=1)`），**数学结果一模一样**，却省去了构造巨大稀疏矩阵的内存开销，速度快上百倍！

### 2. `DeepModel`（Embedding + MLP 升级）
```text
7 个类别列 ID ──▶ 7 个独立的 Embedding(vocab_size, 12) ──▶ 拼接成 84 维向量 ──┐
                                                                               ├──▶ 拼接(89维) ──▶ MLP (128 → 64 → 32 → 1) ──▶ logit_deep
5 维数值特征 ──────────────────────────────────────────────────────────────────┘
```
- **MLP 内部结构**：`Linear -> LayerNorm -> ReLU -> Dropout`。
  - `LayerNorm` 稳住每层数值分布（且对单条推理非常友好）；
  - `ReLU` 提供非线性弯折能力（让模型能学“既要评分高、又要价格便宜”这种复杂条件）；
  - `Dropout(0.1)` 随机屏蔽 10% 神经元，强迫模型不依赖单一路径，提升泛化能力。

### 3. `WideAndDeepModel`（联合训练 Joint Training）
```python
wide_logit = self.wide(wide_sparse, num_features)
deep_logit = self.deep(deep_cat, num_features)
return wide_logit + deep_logit
```
就是这么简洁而强大！最后再整体经过一个 `Sigmoid` 函数：`P(install) = 1 / (1 + e^(-(wide_logit + deep_logit)))`。

---

## 第 7 步：训练细节与业内套路（`src/train.py`）

在 `src/train.py` 里，有几个非常值得新手记住的工业级训练习惯：
1. **损失函数用 `BCEWithLogitsLoss`**：直接把线性输出 `logit` 传给它，比自己先算 `sigmoid` 再算 `BCELoss` 在数值上更稳定（不容易出现 `log(0) = NaN`）。
2. **Wide 和 Deep 用不同的正则化策略（模仿原论文！）**：
   - **Wide 侧加 L1 正则（`WIDE_L1_REG`）**：Google 原论文里 Wide 侧用 FTRL 优化器，核心目的就是**稀疏化**——把绝大多数没用的交叉特征权重压成接近 `0`，只留下真正强相关的几条硬规则！我们在 PyTorch 里用 `l1_penalty()` 实现了同样的思想。
   - **Deep 侧用 L2 正则（`WEIGHT_DECAY`）**：让神经网络参数保持平滑，防止过拟合。
3. **早停机制（Early Stopping）**：每个 Epoch 结束都在验证集上算一次 `LogLoss`。如果连续 6 轮（`EARLY_STOPPING_PATIENCE = 6`）验证集效果都没有变好，就自动停止，并只保留历史上表现最好的那一版模型权重（`*_best.pt`）。

---

## 第 8 步：怎么看懂评估指标与分析图表（`src/evaluate.py`）

### 为什么不看“准确率 (Accuracy)”？
假设 100 个人里只有 15 个人会安装 App。如果一个蠢模型闭着眼睛全部预测“不安装”，它的准确率也能高达 **85%**，但它在业务上毫无价值（一个用户也推荐不出去）。

所以业内 CTR 评估真正看以下 4 个指标：
1. **ROC-AUC（越高越好，0.5 是瞎猜，1.0 是神仙）**：衡量模型的**排序能力**——随机抽一个“安装了的人”和一个“没安装的人”，模型把前者的分数排在后者前面的概率。
2. **PR-AUC（越高越好）**：在正样本很少（不平衡）时，比 ROC-AUC 更挑剔、更能看出模型找准正样本的能力。
3. **LogLoss（越低越好）**：衡量预测出的概率**准不准确**。在广告竞价（oCPC / CPA 出价）里，系统需要用准确的预估概率乘以出价，哪怕排序对了但概率整体偏高一倍，广告主也会亏钱！
4. **Calibration Ratio（校准比 = 预测平均概率 / 实际安装率，越接近 1.00 越好）**：检查模型整体有没有“过度乐观”或“过度悲观”。

### 切片评估（Slice Analysis）：亲眼验证 Wide 与 Deep 的分工！
我们把测试集拆成两块来看：
- **`general` 切片（约占 92% 流量）**：常规泛化规律主导的样本。你会看到 **`Deep` 明显吊打 `Wide`**，因为线性模型学不会非线性数值交互。
- **`rare_rule` 切片（约占 8% 流量）**：触发了罕见交叉规则的样本。你会看到 **`Wide` 明显反超 `Deep`**，因为 Deep 神经网络倾向于向大众平均水平平滑（过度泛化），而 Wide 精准记住了这些特例！
- **最终赢家 `Wide & Deep`**：在两个切片上都保持顶尖水平，综合指标（Overall ROC-AUC、PR-AUC、LogLoss）全面第一！

---

## 第 9 步：线上推理与单条拆解（`src/predict.py`）

在 `src/predict.py` 中，我们模拟了 4 个真实线上请求（`predict_single_request`），并用 `forward_with_breakdown()` 把总分拆成了 `wide_logit` 和 `deep_logit`：
- **Case 1（常规学生 + 高分教育 App）**：Deep 分支给出了高正分（泛化起效）；
- **Case 2（游戏玩家 + 搜索顶部 + 效率 App）**：Deep 可能觉得游戏玩家不爱效率工具，但 Wide 分支一眼认出了这个罕见组合规则，硬生生把总分拉高！
- **Case 3（`app_03` + `iOS` 已知问题组合）**：虽然 App 评分很高（Deep 打高分），但 Wide 分支记住的负向规则直接给出了强烈负分惩罚，成功拦截了糟糕推荐！
- **Case 4（冷启动新 App `app_999_NEW`）**：验证即使遇到训练时从未见过的新 ID，系统也能通过 `<UNK>` 安全降级输出合理概率，不会线上报错。

---

## 第 10 步：个人延伸理解与工业界进阶路线

如果你已经看懂并跑通了这个项目，这里有 3 点我自己的实战思考，能帮你在面试或后续做大项目时更进一步：

1. **Wide & Deep 的最大痛点是什么？**
   - Wide 侧的 `CROSS_FEATURE_PAIRS` 需要工程师**凭业务经验手动写**！如果一个大厂特征有上千列，两两组合就有上百万种，人工根本写不过来。
   - 👉 **业内后续演进**：
     - **DeepFM**（把 Wide 替换成 FM 因子分解机，自动学习所有二阶特征交叉，不用手写规则）；
     - **DCN / DCN-v2**（Deep & Cross Network，用专门的 Cross 层自动学习多阶特征交叉）；
     - **特征哈希 (Feature Hashing)**：当 `user_id`、`item_id` 达到亿级时，无法存下完整词表 JSON，会用 Hash Trick 映射到固定桶数。

2. **为什么很多大厂团队现在依然喜欢保留一个 Wide 分支（或类似残差捷径）？**
   - 因为业务方（运营/产品）经常有强规则需求，或者线上突然出现某个特定组合的坏 Case。纯 Deep 黑盒模型很难针对“某一个特定小组合”快速打补丁，而带有 Linear / Wide 捷径的结构非常容易监控权重、甚至支持增量快速微调（Online Learning）。

3. **实战开发节奏永远比“堆大模型”更重要**：
   - 记住图片最后一句：**Linear baseline + MLP upgrade is a great workflow**。
   - 遇到任何表格数据 / 推荐排序 / 风控二分类任务，先花 20% 的时间把数据切分、防泄漏 Pipeline 和线性基线搭稳；如果连线性模型都跑出 0.99 AUC，先别高兴，99% 是特征泄漏了！基线可靠之后，再上 Deep 和 Wide & Deep，你的每一步迭代都会心里有底。
