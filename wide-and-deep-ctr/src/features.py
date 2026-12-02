"""
Step 2: 特征工程流水线 (Feature Engineering Pipeline)
-----------------------------------------------------------------
这个文件负责把原始表格数据 (DataFrame) 转换成模型能吃的数字张量：
1. 【防数据泄漏 (No Data Leakage)】：所有的词表映射 (vocab) 和均值方差标准化 (StandardScaler)
   都 **只允许在训练集 (Train) 上 fit**，然后再 transform 验证集和测试集。
2. 【Wide 侧特征】：基础类别特征 + 显式交叉特征 (Cross Features) + 连续特征直接线性项。
   通过词表映射到全局唯一的 sparse index，用来“记忆”特定规则。
3. 【Deep 侧特征】：基础类别特征映射成 Embedding ID（未见过的类别安全映射到 <UNK>=0），
   数值特征做标准化（均值0、方差1），方便神经网络梯度稳定收敛。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from configs.config import (
    CATEGORICAL_COLS,
    CROSS_FEATURE_PAIRS,
    NUMERICAL_COLS,
    TARGET_COL,
)


class WideDeepFeatureProcessor:
    """将原始 DataFrame 转换为 Wide & Deep 模型所需的特征字典。"""

    def __init__(
        self,
        categorical_cols: List[str] = CATEGORICAL_COLS,
        numerical_cols: List[str] = NUMERICAL_COLS,
        cross_feature_pairs: List[Tuple[str, ...]] = CROSS_FEATURE_PAIRS,
        min_cross_freq: int = 2,
    ):
        self.categorical_cols = list(categorical_cols)
        self.numerical_cols = list(numerical_cols)
        self.cross_feature_pairs = [tuple(p) for p in cross_feature_pairs]
        self.min_cross_freq = min_cross_freq

        # Deep 侧：每个类别列各自拥有一套词表 {raw_value -> int_id}，0 固定留给 <UNK>
        self.deep_vocabs: Dict[str, Dict[str, int]] = {}

        # Wide 侧：所有单特征 + 交叉特征共享一个全局稀疏特征词表 {"col=val" -> global_sparse_id}
        # 0 固定留给 <UNK>（未见过或低频过滤掉的特征）
        self.wide_vocab: Dict[str, int] = {"<UNK>": 0}
        self.wide_id_to_name: Dict[int, str] = {0: "<UNK>"}

        # 数值特征标准化器
        self.scaler = StandardScaler()
        self.is_fitted = False

    @staticmethod
    def _make_cross_col_name(cols: Tuple[str, ...]) -> str:
        return "__x__".join(cols)

    def _build_cross_series(self, df: pd.DataFrame, cols: Tuple[str, ...]) -> pd.Series:
        """把多列拼成一列交叉特征字符串，例如 'gamer|Productivity|search_top'。"""
        combined = df[cols[0]].astype(str)
        for col in cols[1:]:
            combined = combined + "|" + df[col].astype(str)
        return combined

    def fit(self, train_df: pd.DataFrame) -> "WideDeepFeatureProcessor":
        """仅在训练集上统计词表与数值均值方差。"""
        # 1. 构建 Deep 侧每个类别列的词表
        self.deep_vocabs = {}
        for col in self.categorical_cols:
            unique_vals = sorted(train_df[col].astype(str).unique().tolist())
            vocab = {"<UNK>": 0}
            for idx, val in enumerate(unique_vals, start=1):
                vocab[val] = idx
            self.deep_vocabs[col] = vocab

        # 2. 构建 Wide 侧全局稀疏词表（包含：单类别特征 + 显式交叉特征）
        self.wide_vocab = {"<UNK>": 0}
        next_id = 1

        # 2a. 加入单类别特征
        for col in self.categorical_cols:
            for val in sorted(train_df[col].astype(str).unique().tolist()):
                token = f"{col}={val}"
                self.wide_vocab[token] = next_id
                next_id += 1

        # 2b. 加入交叉特征（过滤掉出现次数 < min_cross_freq 的极罕见噪声组合）
        for pair in self.cross_feature_pairs:
            cross_name = self._make_cross_col_name(pair)
            cross_series = self._build_cross_series(train_df, pair)
            counts = cross_series.value_counts()
            valid_vals = sorted(counts[counts >= self.min_cross_freq].index.tolist())
            for val in valid_vals:
                token = f"{cross_name}={val}"
                self.wide_vocab[token] = next_id
                next_id += 1

        self.wide_id_to_name = {idx: name for name, idx in self.wide_vocab.items()}

        # 3. 拟合数值特征标准化器 (mean=0, std=1)
        self.scaler.fit(train_df[self.numerical_cols].astype(np.float32).values)
        self.is_fitted = True

        print(f"[FeatureProcessor] 拟合完成:")
        print(f"  - Deep 类别列数: {len(self.deep_vocabs)}")
        print(f"  - Wide 稀疏词表总维度 (含交叉特征): {len(self.wide_vocab):,}")
        return self

    def transform(self, df: pd.DataFrame, include_label: bool = True) -> Dict[str, np.ndarray]:
        """将任意 DataFrame (Train/Val/Test/单条推理) 转换成模型输入数组。"""
        if not self.is_fitted:
            raise RuntimeError("请先在训练集上调用 fit()，再调用 transform()！")

        n = len(df)

        # 1. Deep 侧类别特征 ID 矩阵: shape = (N, num_cat_cols)
        deep_cat = np.zeros((n, len(self.categorical_cols)), dtype=np.int64)
        for j, col in enumerate(self.categorical_cols):
            vocab = self.deep_vocabs[col]
            deep_cat[:, j] = (
                df[col].astype(str).map(vocab).fillna(0).astype(np.int64).values
            )

        # 2. Wide 侧稀疏特征 ID 矩阵: shape = (N, num_cat_cols + num_cross_pairs)
        num_wide_slots = len(self.categorical_cols) + len(self.cross_feature_pairs)
        wide_sparse = np.zeros((n, num_wide_slots), dtype=np.int64)

        slot_idx = 0
        for col in self.categorical_cols:
            tokens = col + "=" + df[col].astype(str)
            wide_sparse[:, slot_idx] = (
                tokens.map(self.wide_vocab).fillna(0).astype(np.int64).values
            )
            slot_idx += 1

        for pair in self.cross_feature_pairs:
            cross_name = self._make_cross_col_name(pair)
            cross_series = self._build_cross_series(df, pair)
            tokens = cross_name + "=" + cross_series
            wide_sparse[:, slot_idx] = (
                tokens.map(self.wide_vocab).fillna(0).astype(np.int64).values
            )
            slot_idx += 1

        # 3. 数值特征标准化 + 截断极端值 [-5, 5] 提升数值稳定性
        num_raw = df[self.numerical_cols].astype(np.float32).values
        num_scaled = self.scaler.transform(num_raw).astype(np.float32)
        num_scaled = np.clip(num_scaled, -5.0, 5.0)

        result: Dict[str, np.ndarray] = {
            "deep_cat": deep_cat,
            "wide_sparse": wide_sparse,
            "num_features": num_scaled,
        }
        if include_label and TARGET_COL in df.columns:
            result["labels"] = df[TARGET_COL].astype(np.float32).values

        return result

    @property
    def deep_vocab_sizes(self) -> List[int]:
        return [len(self.deep_vocabs[col]) for col in self.categorical_cols]

    @property
    def wide_vocab_size(self) -> int:
        return len(self.wide_vocab)

    @property
    def num_numerical_features(self) -> int:
        return len(self.numerical_cols)

    def save(self, path: Path) -> None:
        """保存处理器状态，方便线上推理时原封不动复用。"""
        payload = {
            "categorical_cols": self.categorical_cols,
            "numerical_cols": self.numerical_cols,
            "cross_feature_pairs": [list(p) for p in self.cross_feature_pairs],
            "min_cross_freq": self.min_cross_freq,
            "deep_vocabs": self.deep_vocabs,
            "wide_vocab": self.wide_vocab,
            "scaler_mean": self.scaler.mean_.tolist(),
            "scaler_scale": self.scaler.scale_.tolist(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Path) -> "WideDeepFeatureProcessor":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        proc = cls(
            categorical_cols=payload["categorical_cols"],
            numerical_cols=payload["numerical_cols"],
            cross_feature_pairs=[tuple(p) for p in payload["cross_feature_pairs"]],
            min_cross_freq=payload["min_cross_freq"],
        )
        proc.deep_vocabs = payload["deep_vocabs"]
        proc.wide_vocab = payload["wide_vocab"]
        proc.wide_id_to_name = {int(idx): name for name, idx in proc.wide_vocab.items()}
        proc.scaler.mean_ = np.array(payload["scaler_mean"], dtype=np.float64)
        proc.scaler.scale_ = np.array(payload["scaler_scale"], dtype=np.float64)
        proc.scaler.var_ = proc.scaler.scale_ ** 2
        proc.scaler.n_features_in_ = len(proc.numerical_cols)
        proc.is_fitted = True
        return proc
