"""
Task 4 模型：DP encoder（处理 nbrs + static + lanes）+ 自写 route encoder + token head。

架构：
    inputs = dict(
        neighbor_agents_past,  static_objects,
        lanes, lanes_speed_limit, lanes_has_speed_limit,
    )
    DP_Encoder(inputs)
        → scene_ctx (B, N=agent+static+lane, H)
        → scene_mask
    RouteEncoder(route, route_valid)
        → route_emb (B, M_r, H)
    EgoEncoder(ego_state)
        → ego_emb (B, H)

    K/V = concat([scene_ctx, route_emb])  (B, N + M_r, H)
    Q   = ego_emb (B, 1, H)

    CrossAttn × 2  →  ctx (B, H)
    TokenHead       →  (B, 16, vocab_size) logits

冻结：tokenizer（来自 part_a）训练全程不动。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .dp_modules.encoder import Encoder


# ----------------------------------------------------------------------
# 配置
# ----------------------------------------------------------------------

@dataclass
class EncoderConfig:
    """DP Encoder 需要的最小配置。"""
    hidden_dim: int = 192
    agent_num: int = 32                       # neighbor agents
    static_objects_num: int = 5
    static_objects_state_dim: int = 10        # static_objects 最后一维（npz 里是 10）
    lane_num: int = 70
    lane_len: int = 20                        # 每条 lane 的点数
    time_len: int = 21                        # neighbor 历史帧数
    encoder_drop_path_rate: float = 0.1
    encoder_depth: int = 3
    num_heads: int = 6
    device: str = "cuda"


# ----------------------------------------------------------------------
# 工具模块
# ----------------------------------------------------------------------

class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 6, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, q, kv, key_padding_mask=None):
        out, _ = self.attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv),
                            key_padding_mask=key_padding_mask)
        q = q + out
        q = q + self.ff(self.norm_ff(q))
        return q


class RouteEncoder(nn.Module):
    """route_lanes 用 per-point MLP + 位置嵌入。"""
    def __init__(self, lane_f: int = 12, hidden: int = 192, dropout: float = 0.1):
        super().__init__()
        self.register_buffer("rt_mean", torch.zeros(lane_f))
        self.register_buffer("rt_std", torch.ones(lane_f))
        self.point_enc = nn.Sequential(
            nn.Linear(lane_f, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.pos_emb = nn.Sequential(
            nn.Linear(4, hidden),
            nn.LayerNorm(hidden),
        )
        self.register_buffer("pos_scale", torch.tensor([50.0, 50.0, 1.0, 1.0]))

    @torch.no_grad()
    def fit_input_stats(self, route, valid):
        m = valid.bool()
        v = route[m]
        if v.numel() > 0:
            flat = v.reshape(-1, route.shape[-1])
            self.rt_mean.copy_(flat.mean(0))
            self.rt_std.copy_(flat.std(0).clamp_min(1e-5))

    def forward(self, route, valid):
        """route: (B, M, P, F), valid: (B, M) → tokens (B, M*P, H), valid (B, M*P)."""
        B, M, P, F = route.shape
        x = (route - self.rt_mean) / self.rt_std
        feat = self.point_enc(x)                                    # (B, M, P, H)
        pt_nz = route[..., :2].abs().sum(-1) > 1e-3                 # (B, M, P)
        pt_valid = pt_nz & valid.bool().unsqueeze(-1)
        feat = feat * pt_valid.float().unsqueeze(-1)

        # 位置嵌入
        xy = route[..., :2]
        diff = torch.zeros_like(xy)
        diff[..., :-1, :] = xy[..., 1:, :] - xy[..., :-1, :]
        diff[..., -1, :]  = diff[..., -2, :]
        norm = torch.norm(diff, dim=-1, keepdim=True).clamp_min(1e-3)
        dir_xy = diff / norm
        pt_pos = torch.cat([xy, dir_xy], dim=-1) * pt_valid.float().unsqueeze(-1)
        feat = feat + self.pos_emb(pt_pos / self.pos_scale)

        return feat.reshape(B, M * P, -1), pt_valid.reshape(B, M * P).float()


class FutureTokenSeqHead(nn.Module):
    """Learned future-token queries + self-attention over the 16 output positions."""

    def __init__(self, hidden: int, k_tokens: int, vocab_size: int,
                 num_heads: int, num_layers: int, dropout: float = 0.1):
        super().__init__()
        self.future_queries = nn.Parameter(torch.randn(k_tokens, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=num_heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.out = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, vocab_size),
        )

    def forward(self, ctx):
        B = ctx.shape[0]
        x = self.future_queries.unsqueeze(0).expand(B, -1, -1) + ctx.unsqueeze(1)
        x = self.decoder(x)
        return self.out(x)


# ----------------------------------------------------------------------
# 总模型
# ----------------------------------------------------------------------

class DPTokenHeadModel(nn.Module):
    def __init__(self, cfg: EncoderConfig,
                 state_dim: int = 10,
                 lane_f: int = 12,
                 k_tokens: int = 16,
                 vocab_size: int = 2048,
                 num_attn_layers: int = 2,
                 head_type: str = "mlp",
                 future_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.k_tokens = k_tokens
        self.vocab_size = vocab_size
        self.head_type = head_type

        H = cfg.hidden_dim
        self.encoder = Encoder(cfg)                       # 来自 DP，原版不改

        # ego encoder
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))
        self.ego_enc = nn.Sequential(
            nn.Linear(state_dim, H), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(H, H), nn.GELU(),
        )

        # route encoder（DP encoder 不处理 route，我们补一个）
        self.route_enc = RouteEncoder(lane_f=lane_f, hidden=H, dropout=dropout)

        # cross-attention：ego query → [scene_ctx, route_tokens]
        self.attn_blocks = nn.ModuleList([
            CrossAttentionBlock(H, num_heads=cfg.num_heads, dropout=dropout)
            for _ in range(num_attn_layers)
        ])

        # token 输出头
        if head_type == "mlp":
            self.head = nn.Sequential(
                nn.LayerNorm(H),
                nn.Linear(H, H), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(H, k_tokens * vocab_size),
            )
        elif head_type == "seq":
            self.head = FutureTokenSeqHead(
                hidden=H,
                k_tokens=k_tokens,
                vocab_size=vocab_size,
                num_heads=cfg.num_heads,
                num_layers=future_layers,
                dropout=dropout,
            )
        else:
            raise ValueError(f"unknown head_type: {head_type}")

    @torch.no_grad()
    def fit_input_stats(self, states, route, route_valid):
        self.state_mean.copy_(states.mean(0))
        self.state_std.copy_(states.std(0).clamp_min(1e-5))
        self.route_enc.fit_input_stats(route, route_valid)

    def forward(self, batch: dict) -> torch.Tensor:
        """
        batch 必须包含：
            ego_current_state, neighbor_agents_past, static_objects,
            lanes, lanes_speed_limit, lanes_has_speed_limit,
            route, route_valid
        """
        ego_state = batch["ego_current_state"]            # (B, 10)
        B = ego_state.shape[0]

        # DP encoder 处理 nbrs / static / lanes
        enc_out = self.encoder({
            "neighbor_agents_past":   batch["neighbor_agents_past"],
            "static_objects":         batch["static_objects"],
            "lanes":                  batch["lanes"],
            "lanes_speed_limit":      batch["lanes_speed_limit"],
            "lanes_has_speed_limit":  batch["lanes_has_speed_limit"],
        })
        scene_ctx = enc_out["encoding"]                    # (B, N, H)
        # DP encoder 没显式返回 mask，所有 token 都视为 valid（内部已处理 padding）
        scene_valid = torch.ones(scene_ctx.shape[:2],
                                 device=scene_ctx.device)  # (B, N)

        # route 独立 encoder
        rt_tokens, rt_valid = self.route_enc(batch["route"], batch["route_valid"])

        # 拼成 K/V
        kv = torch.cat([scene_ctx, rt_tokens], dim=1)      # (B, N + M_r*P, H)
        kv_valid = torch.cat([scene_valid, rt_valid], dim=1)
        kpm = ~kv_valid.bool()

        # 兜底
        all_pad = kpm.all(dim=1)
        if all_pad.any():
            kpm = kpm.clone()
            kpm[all_pad, 0] = False

        # ego query
        s = (ego_state - self.state_mean) / self.state_std
        ego_emb = self.ego_enc(s).unsqueeze(1)             # (B, 1, H)

        # cross-attention
        q = ego_emb
        for block in self.attn_blocks:
            q = block(q, kv, key_padding_mask=kpm)
        ctx = q.squeeze(1)                                  # (B, H)

        logits = self.head(ctx)
        if self.head_type == "mlp":
            logits = logits.reshape(B, self.k_tokens, self.vocab_size)
        return logits
