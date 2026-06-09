"""
Task 3 模型：ego state + neighbors + lanes + route → 16 个 future token logits。

设计（借鉴 DiffusionPlanner FusionEncoder）：
    ego   → MLP                          → ego_emb (B, H)
    nbrs  → per-frame MLP + mean pool    → nb_emb  (B, 32, H)
    lanes → per-point MLP + mean pool    → ln_emb  (B, 70, H)
    route → per-point MLP + mean pool    → rt_emb  (B, 25, H)
                                ↑
                       lanes/route 共享 encoder（同 shape）
                       + 各自加 type 嵌入区分

    context = concat([nb_emb, ln_emb, rt_emb])    (B, 127, H)
    key_padding_mask = concat(~nbr_valid, ~lane_valid, ~route_valid)

    ego_emb 作 query → Cross-Attn × 2 with context → ctx (B, H)

    head: ctx → (16, vocab_size) logits
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CrossAttentionBlock(nn.Module):
    """ego (query) cross-attention to context (K/V)。pre-norm + residual + FFN。"""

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

    def forward(self, q, kv, key_padding_mask=None):
        attn_out, _ = self.attn(
            self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv),
            key_padding_mask=key_padding_mask)
        q = q + attn_out
        q = q + self.ff(self.norm_ff(q))
        return q


class MapForecaster(nn.Module):
    def __init__(self,
                 state_dim: int = 10,
                 nbr_t: int = 21, nbr_f: int = 11,
                 lane_p: int = 20, lane_f: int = 12,
                 hidden: int = 256,
                 num_heads: int = 4,
                 num_attn_layers: int = 2,
                 k_tokens: int = 16,
                 vocab_size: int = 1024,
                 dropout: float = 0.1):
        super().__init__()
        self.k_tokens = k_tokens
        self.vocab_size = vocab_size

        # 输入归一化 buffer
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))
        self.register_buffer("nbr_mean", torch.zeros(nbr_f))
        self.register_buffer("nbr_std", torch.ones(nbr_f))
        self.register_buffer("lane_mean", torch.zeros(lane_f))
        self.register_buffer("lane_std", torch.ones(lane_f))

        # ego encoder
        self.ego_enc = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(),
        )

        # neighbor: per-frame encoder
        self.frame_enc = nn.Sequential(
            nn.Linear(nbr_f, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(),
        )

        # lane / route: per-point encoder（共享，因为 shape 一致）
        self.point_enc = nn.Sequential(
            nn.Linear(lane_f, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(),
        )

        # type 嵌入区分三类来源
        self.type_emb = nn.Embedding(3, hidden)   # 0=nbr, 1=lane, 2=route

        # 位置嵌入：(x_scaled, y_scaled, cos, sin) → hidden
        # 关键 trick：让 attention 知道每个 token 的空间位置 / 朝向，
        # 否则它分不清"前方的 lane"和"远处的 lane"
        self.pos_emb = nn.Sequential(
            nn.Linear(4, hidden),
            nn.LayerNorm(hidden),
        )
        # 用于把米级的 (x, y) 压到 ~O(1) 量级，cos/sin 已经在 [-1,1]
        self.register_buffer("pos_xy_scale", torch.tensor([50.0, 50.0, 1.0, 1.0]))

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
    def fit_input_stats(self, states, nbrs, nbr_valid,
                        lanes, lane_valid, route, route_valid):
        self.state_mean.copy_(states.mean(0))
        self.state_std.copy_(states.std(0).clamp_min(1e-5))

        # neighbor: 只取 valid agent 的所有帧
        m_n = nbr_valid.bool()
        valid_nbrs = nbrs[m_n]                              # (n_valid, T, F)
        if valid_nbrs.numel() > 0:
            flat = valid_nbrs.reshape(-1, nbrs.shape[-1])
            self.nbr_mean.copy_(flat.mean(0))
            self.nbr_std.copy_(flat.std(0).clamp_min(1e-5))

        # lane: lanes 和 route 共用 encoder，所以归一化也合并算
        m_l = lane_valid.bool()
        m_r = route_valid.bool()
        valid_l = lanes[m_l].reshape(-1, lanes.shape[-1])
        valid_r = route[m_r].reshape(-1, route.shape[-1])
        if valid_l.numel() + valid_r.numel() > 0:
            cat = torch.cat([valid_l, valid_r], dim=0)
            self.lane_mean.copy_(cat.mean(0))
            self.lane_std.copy_(cat.std(0).clamp_min(1e-5))

    def _encode_neighbors(self, nbrs, nbr_valid):
        """nbrs: (B, M, T, F) -> (B, M, H)"""
        x = (nbrs - self.nbr_mean) / self.nbr_std
        x = x * nbr_valid.unsqueeze(-1).unsqueeze(-1)
        x = self.frame_enc(x)                               # (B, M, T, H)
        return x.mean(dim=2)                                 # (B, M, H)

    def _encode_polylines(self, lines, valid):
        """[已废弃] lines: (B, M, P, F) -> (B, M, H) 的 mean pool 版本，保留以防回退。"""
        x = (lines - self.lane_mean) / self.lane_std
        x = x * valid.unsqueeze(-1).unsqueeze(-1)
        x = self.point_enc(x)
        return x.mean(dim=2)

    def _per_point_tokens(self, lines, line_valid, type_id):
        """
        v3：lane/route 的每个 point 都作为独立 attention token（不再 mean pool）。

        Args:
            lines:      (B, M, P, F)  e.g. (B, 70, 20, 12)
            line_valid: (B, M)         lane-level validity
            type_id:    int            0=nbr, 1=lane, 2=route

        Returns:
            tokens: (B, M*P, H)        per-point embedding + type + pos
            valid:  (B, M*P)           per-point validity mask
        """
        B, M, P, F = lines.shape

        # per-point embedding
        x = (lines - self.lane_mean) / self.lane_std         # (B, M, P, F)
        feat = self.point_enc(x)                              # (B, M, P, H)

        # per-point validity：xy 非零 AND lane 本身是 valid
        pt_xy_nonzero = lines[..., :2].abs().sum(-1) > 1e-3   # (B, M, P)
        pt_valid = pt_xy_nonzero & line_valid.bool().unsqueeze(-1)   # (B, M, P)
        feat = feat * pt_valid.float().unsqueeze(-1)

        # type embedding（标量加到每个 token）
        feat = feat + self.type_emb.weight[type_id]

        # 位置嵌入：(x, y) + 该点到下一点的方向 (cos, sin)
        pt_xy = lines[..., :2]                                # (B, M, P, 2)
        diff = torch.zeros_like(pt_xy)
        diff[..., :-1, :] = pt_xy[..., 1:, :] - pt_xy[..., :-1, :]
        diff[..., -1, :]  = diff[..., -2, :]                  # 末点复用前一段方向
        norm = torch.norm(diff, dim=-1, keepdim=True).clamp_min(1e-3)
        dir_xy = diff / norm                                  # (B, M, P, 2)

        pt_pos = torch.cat([pt_xy, dir_xy], dim=-1)           # (B, M, P, 4)
        pt_pos = pt_pos * pt_valid.float().unsqueeze(-1)
        pt_pos_scaled = pt_pos / self.pos_xy_scale
        feat = feat + self.pos_emb(pt_pos_scaled)

        # flatten M*P 维度
        tokens = feat.reshape(B, M * P, -1)
        valid  = pt_valid.reshape(B, M * P).float()
        return tokens, valid

    def _nbr_pos(self, nbrs, valid):
        """neighbor 取最后一帧的 (x, y, cos, sin)。"""
        pos = nbrs[:, :, -1, :4].clone()                    # (B, M, 4)
        pos = pos * valid.unsqueeze(-1)                     # invalid 置 0
        return pos / self.pos_xy_scale

    def _line_pos(self, lines, valid):
        """polyline 用第 0 个点的 (x, y) + 第 0→1 点的方向 (cos, sin)。"""
        xy = lines[:, :, 0, :2]                             # (B, M, 2)
        diff = lines[:, :, 1, :2] - lines[:, :, 0, :2]      # (B, M, 2)
        norm = torch.norm(diff, dim=-1, keepdim=True).clamp_min(1e-3)
        dir_xy = diff / norm                                # (B, M, 2)
        pos = torch.cat([xy, dir_xy], dim=-1)               # (B, M, 4)
        pos = pos * valid.unsqueeze(-1)
        return pos / self.pos_xy_scale

    def forward(self, state, nbrs, nbr_valid,
                lanes, lane_valid, route, route_valid):
        B = state.size(0)

        # ego
        s = (state - self.state_mean) / self.state_std
        ego_emb = self.ego_enc(s)                            # (B, H)

        # neighbor 仍是 per-agent（mean over time）
        nb_emb = self._encode_neighbors(nbrs, nbr_valid)      # (B, 32, H)
        nb_emb = nb_emb + self.type_emb.weight[0]
        nb_emb = nb_emb + self.pos_emb(self._nbr_pos(nbrs, nbr_valid))

        # lane / route 改成 per-point tokens（每个 point 都进 attention）
        ln_tokens, ln_valid = self._per_point_tokens(lanes, lane_valid, type_id=1)   # (B, 70*20, H)
        rt_tokens, rt_valid = self._per_point_tokens(route, route_valid, type_id=2)  # (B, 25*20, H)

        # 拼成 context + mask（总共 32 + 1400 + 500 = 1932 个 K/V token）
        context = torch.cat([nb_emb, ln_tokens, rt_tokens], dim=1)
        valid   = torch.cat([nbr_valid, ln_valid, rt_valid], dim=1)
        kpm = ~valid.bool()                                   # True = pad

        # 兜底：避免某 batch 元素全 pad
        all_pad = kpm.all(dim=1)
        if all_pad.any():
            kpm = kpm.clone()
            kpm[all_pad, 0] = False

        # cross-attention
        q = ego_emb.unsqueeze(1)
        for block in self.attn_blocks:
            q = block(q, context, key_padding_mask=kpm)
        ctx = q.squeeze(1)                                    # (B, H)

        logits = self.head(ctx)
        return logits.reshape(B, self.k_tokens, self.vocab_size)
