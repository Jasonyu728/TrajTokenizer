"""
最小的 forecaster 模型：MLP，从 10D 当前状态预测 16 个 future token。

设计上故意保持极简：先验证 pipeline，下个 task 再加复杂度。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ForecasterMLP(nn.Module):
    """
    输入：(B, state_dim) 当前状态
    输出：(B, K, vocab_size) 16 个位置的 token logits
    """

    def __init__(self, state_dim: int = 10, hidden: int = 256,
                 k_tokens: int = 16, vocab_size: int = 1024,
                 num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.k_tokens = k_tokens
        self.vocab_size = vocab_size

        # 输入归一化 buffer（训练前用数据 fit）
        self.register_buffer("in_mean", torch.zeros(state_dim))
        self.register_buffer("in_std", torch.ones(state_dim))

        layers = [nn.Linear(state_dim, hidden), nn.GELU(), nn.Dropout(dropout)]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU(),
                       nn.Dropout(dropout)]
        layers += [nn.Linear(hidden, k_tokens * vocab_size)]
        self.net = nn.Sequential(*layers)

    @torch.no_grad()
    def fit_input_stats(self, x: torch.Tensor):
        self.in_mean.copy_(x.mean(0))
        self.in_std.copy_(x.std(0).clamp_min(1e-5))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = (state - self.in_mean) / self.in_std
        logits = self.net(x)
        return logits.reshape(-1, self.k_tokens, self.vocab_size)
