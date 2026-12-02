"""
Step 4: 核心模型架构 (WideModel, DeepModel, WideAndDeepModel)
-----------------------------------------------------------------
这里清晰对比了业内推荐/广告点击率预测 (CTR) 演进的三个阶段：
1. WideModel (线性基线 + 交叉特征)：
   - 数学形式: logit = w_wide^T * x_sparse + w_num^T * x_num + b
   - 工程技巧: 在 PyTorch 中，用 Embedding(vocab_size, 1) 查表并求和，
     在数学上完全等价于超大规模 One-Hot 向量的线性回归，但速度更快、内存更省！
2. DeepModel (Embedding + MLP 深度学习升级)：
   - 先把离散类别 ID 查表变成稠密向量 (Embedding)，和标准化后的数值特征拼接在一起，
     再送入多层感知机 (MLP: Linear -> LayerNorm -> ReLU -> Dropout) 提取高阶非线性交互。
3. WideAndDeepModel (联合训练 Joint Training)：
   - 公式: P(install) = Sigmoid(logit_wide + logit_deep)
   - 关键区别: 这不是把两个训练好的模型取平均 (Ensemble)，而是把 Wide 和 Deep 的输出相加后
     用同一个 Loss 联合反向传播 (Joint Training)！Wide 负责记硬规则，Deep 负责学通用规律，
     两者在训练时会自动分工互补。
"""

from typing import List, Tuple

import torch
import torch.nn as nn


class WideBranch(nn.Module):
    """Wide 部分：负责记忆 (Memorization) 显式交叉特征与线性主效应。"""

    def __init__(self, wide_vocab_size: int, num_numerical: int):
        super().__init__()
        # padding_idx=0 保证未登录词 <UNK> 的权重恒为 0
        self.sparse_weights = nn.Embedding(wide_vocab_size, 1, padding_idx=0)
        nn.init.zeros_(self.sparse_weights.weight)

        self.num_linear = nn.Linear(num_numerical, 1)

    def forward(self, wide_sparse: torch.Tensor, num_features: torch.Tensor) -> torch.Tensor:
        # wide_sparse shape: (B, num_wide_slots) -> (B, num_wide_slots, 1) -> sum -> (B, 1)
        sparse_logit = self.sparse_weights(wide_sparse).sum(dim=1)
        num_logit = self.num_linear(num_features)
        return (sparse_logit + num_logit).squeeze(-1)

    def l1_penalty(self) -> torch.Tensor:
        """L1 正则化：把不重要的交叉特征权重压成 0，防止死记硬背过拟合。"""
        return self.sparse_weights.weight.abs().sum()


class DeepBranch(nn.Module):
    """Deep 部分：负责泛化 (Generalization) 未知特征组合与连续特征非线性关系。"""

    def __init__(
        self,
        deep_vocab_sizes: List[int],
        num_numerical: int,
        embedding_dim: int = 8,
        hidden_dims: List[int] = [64, 32],
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(num_embeddings=v_size, embedding_dim=embedding_dim, padding_idx=0)
                for v_size in deep_vocab_sizes
            ]
        )
        for emb in self.embeddings:
            nn.init.normal_(emb.weight, mean=0.0, std=0.05)
            with torch.no_grad():
                emb.weight[0].zero_()

        in_dim = len(deep_vocab_sizes) * embedding_dim + num_numerical
        layers: List[nn.Module] = []
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))

        self.mlp = nn.Sequential(*layers)

    def forward(self, deep_cat: torch.Tensor, num_features: torch.Tensor) -> torch.Tensor:
        emb_list = [emb(deep_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(emb_list + [num_features], dim=1)
        return self.mlp(x).squeeze(-1)


class WideModel(nn.Module):
    """阶段 1：纯 Wide 模型（线性基线 + 交叉特征）。"""

    def __init__(self, wide_vocab_size: int, num_numerical: int):
        super().__init__()
        self.wide = WideBranch(wide_vocab_size=wide_vocab_size, num_numerical=num_numerical)

    def forward(
        self,
        wide_sparse: torch.Tensor,
        deep_cat: torch.Tensor,
        num_features: torch.Tensor,
    ) -> torch.Tensor:
        return self.wide(wide_sparse, num_features)

    def l1_penalty(self) -> torch.Tensor:
        return self.wide.l1_penalty()


class DeepModel(nn.Module):
    """阶段 2：纯 Deep 模型（Embedding + MLP 升级）。"""

    def __init__(
        self,
        deep_vocab_sizes: List[int],
        num_numerical: int,
        embedding_dim: int = 8,
        hidden_dims: List[int] = [64, 32],
        dropout: float = 0.2,
    ):
        super().__init__()
        self.deep = DeepBranch(
            deep_vocab_sizes=deep_vocab_sizes,
            num_numerical=num_numerical,
            embedding_dim=embedding_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )

    def forward(
        self,
        wide_sparse: torch.Tensor,
        deep_cat: torch.Tensor,
        num_features: torch.Tensor,
    ) -> torch.Tensor:
        return self.deep(deep_cat, num_features)


class WideAndDeepModel(nn.Module):
    """阶段 3：Wide & Deep 联合训练模型（行业经典融合架构）。"""

    def __init__(
        self,
        wide_vocab_size: int,
        deep_vocab_sizes: List[int],
        num_numerical: int,
        embedding_dim: int = 8,
        hidden_dims: List[int] = [64, 32],
        dropout: float = 0.2,
    ):
        super().__init__()
        self.wide = WideBranch(wide_vocab_size=wide_vocab_size, num_numerical=num_numerical)
        self.deep = DeepBranch(
            deep_vocab_sizes=deep_vocab_sizes,
            num_numerical=num_numerical,
            embedding_dim=embedding_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )

    def forward(
        self,
        wide_sparse: torch.Tensor,
        deep_cat: torch.Tensor,
        num_features: torch.Tensor,
    ) -> torch.Tensor:
        wide_logit = self.wide(wide_sparse, num_features)
        deep_logit = self.deep(deep_cat, num_features)
        return wide_logit + deep_logit

    def forward_with_breakdown(
        self,
        wide_sparse: torch.Tensor,
        deep_cat: torch.Tensor,
        num_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """推理与可解释性分析专用：返回 (总logit, Wide贡献, Deep贡献)。"""
        wide_logit = self.wide(wide_sparse, num_features)
        deep_logit = self.deep(deep_cat, num_features)
        return wide_logit + deep_logit, wide_logit, deep_logit

    def l1_penalty(self) -> torch.Tensor:
        return self.wide.l1_penalty()
