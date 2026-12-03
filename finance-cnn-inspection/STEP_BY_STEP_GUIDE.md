# 零基础保姆级指南：金融场景 CNN 实战全流程（银行支票视觉质检与防欺诈）

> 这份文档专为**零基础或刚入门计算机视觉 (CV) 与金融科技 (FinTech) 的同学**编写。
> 它严格对应课程里的 **"Training CNNs in practice"** 5 步黄金法则，并把真实银行/金融风控场景里的工程细节和避坑经验全部拆解清楚。

---

## 第 0 步：1 分钟看懂这张 PPT 的核心思想

先看 PPT 副标题的一句灵魂总结：
> **Data, optimization, and transfer learning matter as much as architecture.**
> （数据质量、训练优化、迁移学习，跟选什么神经网络结构一样重要！）

很多初学者学 CNN 时，以为性能不好是因为网络不够深、不够高级。但在真实金融行业里，**先把数据检查干净、用好数据增强、选对学习率调度、再配合迁移学习**，往往比换一个复杂结构提升大得多！

### 我们选的金融业务场景：银行移动端支票视觉质检（4 分类）
当你用手机银行 App 拍照存入一张支票或提交财务报销凭证时，系统在送去做文字识别（OCR）前，必须先过一道 **CNN 视觉风控质检**：
1. `valid_clear`（合规清晰）：边框、金额、手写签名、银行红章齐全，进入自动入账。
2. `tampered_erasure`（涂改/PS 篡改）：金额或收款区存在涂改液覆盖、色差贴片或涂抹痕迹 → **高危欺诈拦截！**
3. `missing_seal`（缺章/缺签）：缺少银行红色公章或手写签名 → 退回客户补件。
4. `blurry_glare`（模糊/强反光）：手机手抖拍糊或闪光灯反光遮挡 → 提示重拍。

---

## 第 1 步：Pick a baseline (ResNet-18 / MobileNet) and a metric (accuracy, F1)

**对应文件**：[`src/models.py`](src/models.py) & [`configs/config.py`](configs/config.py)

### 1. 这一步在做什么？
- 我们没有自己从头写十几个 `nn.Conv2d` 拼接，而是直接选用工业界最常用的两个成熟基线模型：
  - **ResNet-18**（约 1118 万参数）：服务器端高精度主力基线，带“残差连接 (Skip Connection)”，非常稳健。
  - **MobileNetV2**（约 223 万参数）：轻量级基线，体积只有 ResNet-18 的五分之一，适合直接塞进手机银行 App 里在本地实时预检！
- 我们选定了两个评估指标：**Accuracy（整体准确率）** 和 **Macro-F1（宏平均 F1）**，并额外盯紧高危欺诈类的 **`tampered_erasure` Recall（召回率）**。

### 2. 为什么要这样做？（金融风控视角）
- 在真实银行数据里，正常支票往往占大部分（本项目中正常占 42%，涂改欺诈只占 18%）。
- 如果只看 Accuracy，一个把所有支票都预测成“正常”的偷懒模型也能骗到不错的准确率，但会漏放所有篡改欺诈支票，给银行造成直接资金损失！
- **Macro-F1** 会对 4 个类别平等算分，逼着模型不能忽略数量少的欺诈样本；而 **Tampered Recall** 直接衡量“真实欺诈票据里有多少被成功拦住了”。

---

## 第 2 步：Build the input pipeline: resize, normalize, label checks

**对应文件**：[`src/data_checks.py`](src/data_checks.py) & [`src/dataset.py`](src/dataset.py)

### 1. 这一步在做什么？
在喂给神经网络训练之前，代码做了两件事：
1. **数据与标签体检（`run_label_and_image_checks`）**：
   - 检查每张图片文件是否存在、是否损坏、是不是标准 `RGB` 三通道；
   - 检查 `label_name` 和 `label_id` 是否一一对应、有没有越界或空值；
   - 核对 Train / Val / Test 三个集合之间**绝对没有同一张图片重复出现**；
   - 抽样生成一张 [`outputs/sample_input_checks.png`](outputs/sample_input_checks.png)，让开发者肉眼确认“图片和标签没贴反”。
2. **尺寸统一与标准化（`build_transforms`）**：
   - `Resize((96, 96))`：把图片统一缩放到 CNN 需要的固定大小；
   - `ToTensor()`：把像素从 `0~255` 整数缩放到 `0.0~1.0` 小数；
   - `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`：减去均值、除以标准差。

### 2. 为什么要这样做？
- **为什么一定要做 Label Checks？** 著名 AI 科学家 Karpathy 说过，训练神经网络前最重要的习惯就是“亲眼看一遍输入数据”。在真实项目里，50% 的训练不收敛不是代码写错了，而是标签映射错位、图片读成了全黑或 BGR 通道反了！
- **为什么 Normalize 要写死那串 ImageNet 数字？** 因为后面的迁移学习模型是在 ImageNet 千万张自然图片上预训练的，它已经习惯了这个均值方差下的像素分布。如果你换了别的标准化数字，相当于突然改变了图片亮度和色彩标准，预训练特征会失效。

---

## 第 3 步：Add augmentation: flips/crops/color jitter (for images)

**对应文件**：[`src/dataset.py`](src/dataset.py) 中的 `build_transforms(use_augmentation=True)`

### 1. 这一步在做什么？
只针对**训练集**，每次读取支票图片时随机做以下变换（并在 [`outputs/augmentation_preview.png`](outputs/augmentation_preview.png) 画出原图与 5 张增强效果对比）：
- `RandomResizedCrop(96, scale=(0.82, 1.0))`：随机放大裁剪，模拟手机拍照拿远拿近、边缘没对齐。
- `RandomRotation(8)`：随机旋转 ±8°，模拟手持拍照歪斜。
- `ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.04)`：随机改亮度、对比度、色温，模拟夜晚暖光灯、阴影或不同扫描仪色差。
- `RandomHorizontalFlip(p=0.5)`：50% 概率水平翻转。

### 2. 为什么要这样做？以及金融领域的特殊避坑！
- **为什么有效？** 我们只有 360 张训练支票，如果每轮都看一模一样的图，ResNet-18 很快就会“死记硬背”每张图的固定像素位置。加了增强后，模型被迫去学真正本质的特征（比如“红章的纹理”、“涂改液的色差边界”），泛化能力大幅提升。
- **⚠️ 个人实战理解（金融场景使用 Flip 必须做“标签不变性检查”）**：
  - PPT 里写了 `flips/crops/color jitter`，但**千万不能无脑照抄 `Flip` 到所有金融任务！**
  - **不能用 Flip 的例子**：如果做支票金额 **OCR 数字识别**（“1200”镜像翻转就错乱了）或**量化 K 线图形态识别**（时间轴水平翻转就把上涨趋势变成了下跌趋势，标签直接错了！）。
  - **本项目为什么能用？** 因为本任务判断的是“红章是否存在、是否有涂改补丁、是否模糊反光”，左右镜像不改变票据的合规/欺诈属性。在真实工程里，选任何增强前都要问自己一句：**“做了这个变换后，这张图的真实标签变了吗？”**
- **铁律**：验证集（Val）和测试集（Test）**绝对不能**加随机增强，必须保持固定不变，才能公平打分。

---

## 第 4 步：Train: optimizer (SGD/Adam), LR schedule, early stopping

**对应文件**：[`src/train.py`](src/train.py)

### 1. 这一步做了什么？（4 组消融对比实验）
为了让“数据、优化、迁移学习”的作用一目了然，我们用同一个数据集跑了 4 组对比实验：
1. **`exp1_scratch_no_aug`**：ResNet-18 从头随机训练 + **无增强** + 固定学习率（最简基线）。
2. **`exp2_scratch_aug_opt`**：ResNet-18 从头训练 + **开启数据增强** + `SGD(momentum=0.9)` + **`CosineAnnealingLR` 余弦退火学习率** + **Early Stopping**。
3. **`exp3_transfer_resnet18`**：**ImageNet 预训练 ResNet-18（迁移学习）** + 数据增强 + **差异化学习率 `AdamW`** + 余弦退火 + 早停。
4. **`exp4_transfer_mobilenet`**：**ImageNet 预训练 MobileNetV2** + 同上配置（验证轻量级手机端部署效果）。

### 2. 为什么要这样做？
- **SGD vs AdamW**：SGD + Momentum 往往收敛后泛化上限很稳，但需要合适初始学习率与调度；AdamW 自适应调节每个参数的步长，对迁移学习微调（Fine-tuning）尤其友好、收敛极快。
- **为什么迁移学习要用“差异化学习率”？**
  - `backbone`（骨干特征提取层）已经在百万张图片上学好了“识别边缘、圆环、颜色块”的能力，所以我们用很小的学习率（`3e-4`）轻轻微调，避免一脚踩坏旧知识；
  - `head`（最后 4 分类输出层）是全新随机初始化的，什么都不知道，所以用较大的学习率（`2e-3`）让它快速学会。
- **LR Schedule（余弦退火 `CosineAnnealingLR`）**：训练初期学习率大，快速逼近好区域；后期学习率平滑降到接近 0，帮模型稳稳落进最优谷底不震荡。
- **Early Stopping（早停）**：每轮结束去验证集考一次试，只要连续 4 轮验证集 `Macro-F1` 没创新高就停止，只保存历史上验证集最强的那一份模型权重（`*_best.pt`）。

---

## 第 5 步：Evaluate on a held-out test set; inspect failures

**对应文件**：[`src/evaluate.py`](src/evaluate.py) & [`src/predict.py`](src/predict.py)

### 1. 这一步做了什么？
1. 在训练和早停阶段**从未见过**的 160 张独立测试集（Held-out Test Set）上统一考试，输出 4 组实验的 Accuracy、Macro-F1 和高危欺诈召回率。
2. 画出对比柱状图（`experiment_comparison.png`）、训练曲线（`training_curves.png`）与最优模型的混淆矩阵（`confusion_matrix.png`）。
3. **错题深度复盘（`failure_cases.png`）**：把测试集里预测错的图片（按“预测自信度最高但猜错”优先排序，若错题很少则补充“最险胜的低置信度边界样本”）拼成可视化大图，标出 `True` vs `Pred` 和置信度。
4. **线上风控路由演示（`src/predict.py`）**：展示模型接入银行系统后，怎么结合**人工复核阈值（`0.75`）**做业务决策。

### 2. 为什么要这样做？（个人实战经验）
- **为什么一定要 Inspect Failures（看错题）？**
  - 模型不会告诉你它哪里糊涂。只有亲眼看 `failure_cases.png`，你才会发现真实原因：比如“某张正常支票的红章盖得太淡，叠加轻微倾斜后，模型误以为是 `missing_seal`”，或者“涂改面积太小，在 `96x96` 缩放下模糊成了正常笔迹”。
  - 看到这些具体错因，你才知道下一步该**提高输入分辨率（如改 `224x224`）**、**针对性补充淡印章样本**，还是**把低置信度样本送给人工复核**。
- **金融工程的底线思维（Human-in-the-loop）**：
  - 没有任何模型能做到 100% 永不出错。在金融业务中，模型预测置信度低于阈值（例如 `75%`）的边缘票据，**绝对不能让系统强行自动通过或拒绝**，必须自动路由给人工审核队列！

---

## 第 6 步：一键运行所有步骤

```bash
cd finance-cnn-inspection
pip install -r requirements.txt
python run_all.py
```

跑完后打开 `outputs/` 文件夹，按顺序看这 6 张图，就能完整串联整个项目的全部故事：
1. `sample_input_checks.png`（Step 2 输入体检）
2. `augmentation_preview.png`（Step 3 数据增强对比）
3. `training_curves.png`（Step 4 训练与验证曲线）
4. `experiment_comparison.png`（4 组实验结果硬核对比）
5. `confusion_matrix.png`（Step 5 混淆矩阵）
6. `failure_cases.png`（Step 5 错题与边界难例复盘）
