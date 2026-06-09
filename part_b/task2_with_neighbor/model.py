"""
Task 2 模型 v2：ego state + neighbor history → 16 个 future token logits。

设计（借鉴 DiffusionPlanner 的 AgentFusionEncoder + FusionEncoder）：
    ego  (B, 10)            → MLP                    → ego_emb (B, H)
    nbrs (B, 32, 21, 11)    → per-frame MLP (11→H)
                            → mask invalid agents
                            → mean pool over time    → nb_emb (B, 32, H)

    Cross-Attention × 2：ego_emb 作 query，nb_emb 作 K/V
        key_padding_mask = ~nbr_valid   ← 屏蔽无效 neighbor
        → ctx (B, H)

    head: ctx → (16, vocab_size)

与 v1 (mean pool) 的关键差异：
    1. cross-attention 让 ego 自己挑哪些 neighbor 重要，而不是平均加权
    2. per-frame 编码保留时序结构，不是 flatten 后扔进 MLP
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CrossAttentionBlock(nn.Module):
    """ego (query) 跨注意力到 neighbors (key/value)。pre-norm + residual + FFN。"""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1,
                 mlp_ratio: float = 4.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        h = int(dim * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(dim, h), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(h, dim),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor,
                key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        # q:  (B, 1, D)
        # kv: (B, M, D)
        # key_padding_mask: (B, M)  True = ignore
        attn_out, _ = self.attn(
            self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv),
            key_padding_mask=key_padding_mask)
        q = q + attn_out
        q = q + self.ff(self.norm_ff(q))
        return q


class NeighborForecaster(nn.Module):
    def __init__(self,
                 state_dim: int = 10,
                 nbr_max: int = 32,
                 nbr_t: int = 21,
                 nbr_f: int = 11,
                 hidden: int = 256,
                 num_heads: int = 4,
                 num_attn_layers: int = 2,
                 k_tokens: int = 16,
                 vocab_size: int = 1024,
                 dropout: float = 0.1):
        super().__init__()
        self.k_tokens = k_tokens
        self.vocab_size = vocab_size
        self.nbr_max = nbr_max

        # 输入归一化 buffer
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))
        self.register_buffer("nbr_mean", torch.zeros(nbr_f))    # per-frame 特征维
        self.register_buffer("nbr_std", torch.ones(nbr_f))

        # ego 编码
        self.ego_enc = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(),
        )

        # per-frame neighbor 编码（先编码每一帧，再 mean pool over time）
        self.frame_enc = nn.Sequential(
            nn.Linear(nbr_f, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(),
        )

        # cross-attention 层
        self.attn_blocks = nn.ModuleList([
            CrossAttentionBlock(hidden, num_heads, dropout)
            for _ in range(num_attn_layers)
        ])

        # 输出头
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, k_tokens * vocab_size),
        )

    @torch.no_grad()
    def fit_input_stats(self, states: torch.Tensor, nbrs: torch.Tensor,
                        nbr_valid: torch.Tensor):
        """
        states: (N, state_dim)
        nbrs:   (N, M, T, F)
        nbr_valid: (N, M)
        """
        self.state_mean.copy_(states.mean(0))
        self.state_std.copy_(states.std(0).clamp_min(1e-5))

        # 只在 valid agent 上估计 per-frame 特征 mean/std
        mask = nbr_valid.bool()                          # (N, M)
        valid_agents = nbrs[mask]                         # (n_valid, T, F)
        if valid_agents.numel() > 0:
            flat = valid_agents.reshape(-1, nbrs.shape[-1])   # (n_valid * T, F)
            self.nbr_mean.copy_(flat.mean(0))
            self.nbr_std.copy_(flat.std(0).clamp_min(1e-5))

    def forward(self,
                state: torch.Tensor,        # (B, state_dim)
                nbrs: torch.Tensor,         # (B, M, T, F)
                nbr_valid: torch.Tensor     # (B, M)
                ) -> torch.Tensor:
        B, M, T, F = nbrs.shape

        # ---- ego ----
        s = (state - self.state_mean) / self.state_std
        ego_emb = self.ego_enc(s)                         # (B, H)

        # ---- neighbors：z-score → 屏蔽无效 → 逐帧编码 → 时间维 mean pool ----
        nb_n = (nbrs - self.nbr_mean) / self.nbr_std       # (B, M, T, F)
        nb_n = nb_n * nbr_valid.unsqueeze(-1).unsqueeze(-1)  # invalid agent 全 0
        nb_t = self.frame_enc(nb_n)                        # (B, M, T, H)
        nb_emb = nb_t.mean(dim=2)                          # (B, M, H)

        # ---- cross-attention：ego query 主动挑 neighbor ----
        q = ego_emb.unsqueeze(1)                           # (B, 1, H)
        kpm = ~nbr_valid.bool()                            # (B, M) True=pad
        # 兜底：若某个 batch 元素所有 neighbor 都无效，强制第 0 位为有效，
        # 避免 softmax(-inf, -inf, ...) 出 NaN
        all_pad = kpm.all(dim=1)                           # (B,)
        if all_pad.any():
            kpm = kpm.clone()
            kpm[all_pad, 0] = False
        for block in self.attn_blocks:
            q = block(q, nb_emb, key_padding_mask=kpm)
        ctx = q.squeeze(1)                                 # (B, H)

        # ---- head ----
        logits = self.head(ctx)                            # (B, K*V)
        return logits.reshape(B, self.k_tokens, self.vocab_size)
