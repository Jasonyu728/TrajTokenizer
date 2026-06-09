"""
Task 7: scene-conditioned flow matching over VQ trajectory-token latents.

This keeps the Task4 scene encoder path and replaces categorical token logits
with a continuous rectified-flow head over codebook embeddings:

    scene context + noisy token latents z_t + time t -> velocity dz/dt
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn

from part_b.task4_dp_encoder.dp_modules.encoder import Encoder
from part_b.task4_dp_encoder.model import CrossAttentionBlock, EncoderConfig, RouteEncoder


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden: int, freq_dim: int = 128):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(half - 1, 1)
        )
        args = t[:, None] * freqs[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.freq_dim:
            emb = torch.cat([emb, emb.new_zeros(emb.shape[0], 1)], dim=-1)
        return self.mlp(emb)


class TokenLatentFlowModel(nn.Module):
    def __init__(
        self,
        cfg: EncoderConfig,
        latent_dim: int,
        state_dim: int = 10,
        lane_f: int = 12,
        k_tokens: int = 16,
        num_attn_layers: int = 2,
        flow_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.k_tokens = k_tokens
        self.latent_dim = latent_dim

        H = cfg.hidden_dim
        self.encoder = Encoder(cfg)
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))
        self.ego_enc = nn.Sequential(
            nn.Linear(state_dim, H), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(H, H), nn.GELU(),
        )
        self.route_enc = RouteEncoder(lane_f=lane_f, hidden=H, dropout=dropout)
        self.attn_blocks = nn.ModuleList([
            CrossAttentionBlock(H, num_heads=cfg.num_heads, dropout=dropout)
            for _ in range(num_attn_layers)
        ])
        self.token_scene_blocks = nn.ModuleList([
            CrossAttentionBlock(H, num_heads=cfg.num_heads, dropout=dropout)
            for _ in range(num_attn_layers)
        ])

        self.latent_in = nn.Linear(latent_dim, H)
        self.time_emb = TimestepEmbedder(H)
        self.future_pos = nn.Parameter(torch.randn(k_tokens, H) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=H,
            nhead=cfg.num_heads,
            dim_feedforward=H * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.flow_decoder = nn.TransformerEncoder(layer, num_layers=flow_layers)
        self.out = nn.Sequential(
            nn.LayerNorm(H),
            nn.Linear(H, latent_dim),
        )

    @torch.no_grad()
    def fit_input_stats(self, states, route, route_valid):
        self.state_mean.copy_(states.mean(0))
        self.state_std.copy_(states.std(0).clamp_min(1e-5))
        self.route_enc.fit_input_stats(route, route_valid)

    def encode_scene(self, batch: dict):
        ego_state = batch["ego_current_state"]
        ego_norm = (ego_state - self.state_mean) / self.state_std
        ego_ctx = self.ego_enc(ego_norm)

        enc_out = self.encoder({
            "neighbor_agents_past": batch["neighbor_agents_past"],
            "static_objects": batch["static_objects"],
            "lanes": batch["lanes"],
            "lanes_speed_limit": batch["lanes_speed_limit"],
            "lanes_has_speed_limit": batch["lanes_has_speed_limit"],
        })
        scene_ctx = enc_out["encoding"]
        scene_valid = torch.ones(scene_ctx.shape[:2], device=scene_ctx.device)

        rt_tokens, rt_valid = self.route_enc(batch["route"], batch["route_valid"])
        kv = torch.cat([scene_ctx, rt_tokens], dim=1)
        kv_valid = torch.cat([scene_valid, rt_valid], dim=1)
        kpm = ~kv_valid.bool()
        all_pad = kpm.all(dim=1)
        if all_pad.any():
            kpm = kpm.clone()
            kpm[all_pad, 0] = False
        return ego_ctx, kv, kpm

    def encode_context(self, batch: dict) -> torch.Tensor:
        ego_ctx, kv, kpm = self.encode_scene(batch)
        return self.context_from_scene(ego_ctx, kv, kpm)

    def context_from_scene(self, ego_ctx: torch.Tensor, kv: torch.Tensor,
                           kpm: torch.Tensor) -> torch.Tensor:
        q = ego_ctx.unsqueeze(1)
        for block in self.attn_blocks:
            q = block(q, kv, key_padding_mask=kpm)
        return q.squeeze(1)

    def forward_with_scene(self, ego_ctx: torch.Tensor, kv: torch.Tensor,
                           kpm: torch.Tensor, noisy_latents: torch.Tensor,
                           t: torch.Tensor) -> torch.Tensor:
        if noisy_latents.shape[1] != self.k_tokens:
            raise ValueError(f"expected {self.k_tokens} tokens, got {noisy_latents.shape[1]}")
        ctx = self.context_from_scene(ego_ctx, kv, kpm)
        return self.forward_with_context(ctx, kv, kpm, noisy_latents, t)

    def forward_with_context(self, ctx: torch.Tensor, kv: torch.Tensor,
                             kpm: torch.Tensor, noisy_latents: torch.Tensor,
                             t: torch.Tensor) -> torch.Tensor:
        if noisy_latents.shape[1] != self.k_tokens:
            raise ValueError(f"expected {self.k_tokens} tokens, got {noisy_latents.shape[1]}")
        x = self.latent_in(noisy_latents)
        x = x + ctx.unsqueeze(1)
        x = x + self.time_emb(t).unsqueeze(1)
        x = x + self.future_pos.unsqueeze(0)
        for block in self.token_scene_blocks:
            x = block(x, kv, key_padding_mask=kpm)
        x = self.flow_decoder(x)
        return self.out(x)

    def forward(self, batch: dict, noisy_latents: torch.Tensor,
                t: torch.Tensor) -> torch.Tensor:
        ego_ctx, kv, kpm = self.encode_scene(batch)
        return self.forward_with_scene(ego_ctx, kv, kpm, noisy_latents, t)
