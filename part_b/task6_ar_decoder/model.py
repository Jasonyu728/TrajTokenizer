"""
Task 6: DP encoder + autoregressive trajectory-token decoder.

This model reuses the Task4 scene/route/ego context encoder, but replaces the
one-shot 16-token head with a causal token decoder:

    scene context + BOS, token_0, ..., token_{t-1} -> logits_t

Training uses teacher forcing. Inference supports greedy and beam search.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn

from part_b.task4_dp_encoder.model import (
    CrossAttentionBlock,
    EncoderConfig,
    RouteEncoder,
)
from part_b.task4_dp_encoder.dp_modules.encoder import Encoder


class CausalTokenDecoder(nn.Module):
    def __init__(
        self,
        hidden: int,
        vocab_size: int,
        k_tokens: int,
        num_heads: int,
        num_layers: int,
        dropout: float = 0.1,
        use_segment_embedding: bool = False,
        use_roll_state: bool = False,
        segment_dim: int = 15,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.k_tokens = k_tokens
        self.bos_id = vocab_size
        self.use_segment_embedding = use_segment_embedding
        self.use_roll_state = use_roll_state
        self.segment_dim = segment_dim
        self.roll_state_dim = 8
        self.dt_token = 0.5

        self.token_emb = nn.Embedding(vocab_size + 1, hidden)
        if use_segment_embedding:
            self.segment_emb = nn.Sequential(
                nn.Linear(segment_dim, hidden),
                nn.GELU(),
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
            )
        else:
            self.segment_emb = None
        if use_roll_state:
            self.roll_state_emb = nn.Sequential(
                nn.Linear(self.roll_state_dim, hidden),
                nn.GELU(),
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
            )
        else:
            self.roll_state_emb = None
        if use_segment_embedding or use_roll_state:
            self.register_buffer(
                "token_segments",
                torch.zeros(vocab_size + 1, segment_dim),
                persistent=False,
            )
            self.register_buffer(
                "segment_mean",
                torch.zeros(segment_dim),
                persistent=False,
            )
            self.register_buffer(
                "segment_std",
                torch.ones(segment_dim),
                persistent=False,
            )
        self.pos_emb = nn.Parameter(torch.randn(k_tokens, hidden) * 0.02)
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

    @torch.no_grad()
    def set_token_segments(self, token_segments: torch.Tensor):
        if not (self.use_segment_embedding or self.use_roll_state):
            return
        if token_segments.shape != (self.vocab_size, self.segment_dim):
            raise ValueError(
                "expected token_segments "
                f"{(self.vocab_size, self.segment_dim)}, got {tuple(token_segments.shape)}"
            )

        token_segments = token_segments.to(self.token_segments.device).float()
        self.token_segments.zero_()
        self.token_segments[:self.vocab_size].copy_(token_segments)
        self.segment_mean.copy_(token_segments.mean(0))
        self.segment_std.copy_(token_segments.std(0).clamp_min(1e-5))

    def _segment_embedding(self, prev_tokens: torch.Tensor) -> torch.Tensor:
        ids = prev_tokens.clamp(0, self.vocab_size)
        seg = self.token_segments[ids]
        seg = (seg - self.segment_mean) / self.segment_std
        seg = seg.masked_fill((ids == self.bos_id).unsqueeze(-1), 0.0)
        return self.segment_emb(seg)

    def _pack_roll_state(self, x, y, h, speed, yaw_rate, dx_l, dy_l):
        return torch.cat([
            x / 50.0,
            y / 50.0,
            torch.sin(h),
            torch.cos(h),
            speed / 15.0,
            yaw_rate / 1.5,
            dx_l / 10.0,
            dy_l / 5.0,
        ], dim=-1)

    def _rolling_state_embedding(self, prev_tokens: torch.Tensor) -> torch.Tensor:
        B, K = prev_tokens.shape
        ids = prev_tokens.clamp(0, self.vocab_size)
        x = prev_tokens.new_zeros(B, 1, dtype=torch.float32)
        y = prev_tokens.new_zeros(B, 1, dtype=torch.float32)
        h = prev_tokens.new_zeros(B, 1, dtype=torch.float32)
        speed = prev_tokens.new_zeros(B, 1, dtype=torch.float32)
        yaw_rate = prev_tokens.new_zeros(B, 1, dtype=torch.float32)
        dx_l = prev_tokens.new_zeros(B, 1, dtype=torch.float32)
        dy_l = prev_tokens.new_zeros(B, 1, dtype=torch.float32)

        states = [self._pack_roll_state(x, y, h, speed, yaw_rate, dx_l, dy_l)]
        for pos in range(1, K):
            token_id = ids[:, pos]
            valid = (token_id < self.vocab_size).unsqueeze(-1)
            seg = self.token_segments[token_id].reshape(B, -1, 3)
            last = seg[:, -1]
            seg_dx = last[:, 0:1]
            seg_dy = last[:, 1:2]
            seg_dh = last[:, 2:3]

            cos_h = torch.cos(h)
            sin_h = torch.sin(h)
            next_x = x + cos_h * seg_dx - sin_h * seg_dy
            next_y = y + sin_h * seg_dx + cos_h * seg_dy
            next_h = torch.atan2(torch.sin(h + seg_dh), torch.cos(h + seg_dh))
            next_speed = torch.linalg.norm(
                torch.cat([seg_dx, seg_dy], dim=-1), dim=-1, keepdim=True
            ) / self.dt_token
            next_yaw_rate = seg_dh / self.dt_token

            zeros = torch.zeros_like(seg_dx)
            x = torch.where(valid, next_x, x)
            y = torch.where(valid, next_y, y)
            h = torch.where(valid, next_h, h)
            speed = torch.where(valid, next_speed, zeros)
            yaw_rate = torch.where(valid, next_yaw_rate, zeros)
            dx_l = torch.where(valid, seg_dx, zeros)
            dy_l = torch.where(valid, seg_dy, zeros)
            states.append(self._pack_roll_state(x, y, h, speed, yaw_rate, dx_l, dy_l))

        roll_state = torch.stack(states, dim=1)
        return self.roll_state_emb(roll_state)

    def forward(self, ctx: torch.Tensor, prev_tokens: torch.Tensor) -> torch.Tensor:
        B, K = prev_tokens.shape
        if K != self.k_tokens:
            raise ValueError(f"expected {self.k_tokens} prev tokens, got {K}")

        x = self.token_emb(prev_tokens)
        if self.use_segment_embedding:
            x = x + self._segment_embedding(prev_tokens)
        if self.use_roll_state:
            x = x + self._rolling_state_embedding(prev_tokens)
        x = x + self.pos_emb.unsqueeze(0) + ctx.unsqueeze(1)
        mask = torch.triu(
            torch.ones(K, K, dtype=torch.bool, device=prev_tokens.device),
            diagonal=1,
        )
        x = self.decoder(x, mask=mask)
        return self.out(x)


class SmartRecurrentTokenDecoder(nn.Module):
    """
    SMART-style ego-only recurrent token decoder.

    It embeds decoded token geometry instead of treating token ids as ordinary
    words, rolls previous tokens into ego pose/speed/yaw-rate states, and uses a
    recurrent hidden state initialized from scene context to predict next tokens.
    """

    def __init__(
        self,
        hidden: int,
        vocab_size: int,
        k_tokens: int,
        num_layers: int,
        dropout: float = 0.1,
        segment_dim: int = 15,
        context_every_step: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.k_tokens = k_tokens
        self.bos_id = vocab_size
        self.segment_dim = segment_dim
        self.roll_state_dim = 8
        self.dt_token = 0.5
        self.num_layers = max(1, int(num_layers))
        self.context_every_step = context_every_step

        self.bos_emb = nn.Parameter(torch.zeros(hidden))
        self.segment_emb = nn.Sequential(
            nn.Linear(segment_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
        )
        self.roll_state_emb = nn.Sequential(
            nn.Linear(self.roll_state_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
        )
        self.pos_emb = nn.Parameter(torch.randn(k_tokens, hidden) * 0.02)
        self.input_norm = nn.LayerNorm(hidden)
        self.input_drop = nn.Dropout(dropout)
        self.ctx_to_h0 = nn.Linear(hidden, self.num_layers * hidden)
        if context_every_step:
            self.ctx_step = nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
            )
        else:
            self.ctx_step = None
        self.rnn = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=dropout if self.num_layers > 1 else 0.0,
        )
        self.out = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, vocab_size),
        )
        self.register_buffer(
            "token_segments",
            torch.zeros(vocab_size + 1, segment_dim),
            persistent=False,
        )
        self.register_buffer(
            "segment_mean",
            torch.zeros(segment_dim),
            persistent=False,
        )
        self.register_buffer(
            "segment_std",
            torch.ones(segment_dim),
            persistent=False,
        )

    @torch.no_grad()
    def set_token_segments(self, token_segments: torch.Tensor):
        if token_segments.shape != (self.vocab_size, self.segment_dim):
            raise ValueError(
                "expected token_segments "
                f"{(self.vocab_size, self.segment_dim)}, got {tuple(token_segments.shape)}"
            )

        token_segments = token_segments.to(self.token_segments.device).float()
        self.token_segments.zero_()
        self.token_segments[:self.vocab_size].copy_(token_segments)
        self.segment_mean.copy_(token_segments.mean(0))
        self.segment_std.copy_(token_segments.std(0).clamp_min(1e-5))

    def _pack_roll_state(self, x, y, h, speed, yaw_rate, dx_l, dy_l):
        return torch.cat([
            x / 50.0,
            y / 50.0,
            torch.sin(h),
            torch.cos(h),
            speed / 15.0,
            yaw_rate / 1.5,
            dx_l / 10.0,
            dy_l / 5.0,
        ], dim=-1)

    def _rolling_state_features(self, prev_tokens: torch.Tensor) -> torch.Tensor:
        B, K = prev_tokens.shape
        ids = prev_tokens.clamp(0, self.vocab_size)
        x = prev_tokens.new_zeros(B, 1, dtype=torch.float32)
        y = prev_tokens.new_zeros(B, 1, dtype=torch.float32)
        h = prev_tokens.new_zeros(B, 1, dtype=torch.float32)
        speed = prev_tokens.new_zeros(B, 1, dtype=torch.float32)
        yaw_rate = prev_tokens.new_zeros(B, 1, dtype=torch.float32)
        dx_l = prev_tokens.new_zeros(B, 1, dtype=torch.float32)
        dy_l = prev_tokens.new_zeros(B, 1, dtype=torch.float32)

        states = [self._pack_roll_state(x, y, h, speed, yaw_rate, dx_l, dy_l)]
        for pos in range(1, K):
            token_id = ids[:, pos]
            valid = (token_id < self.vocab_size).unsqueeze(-1)
            seg = self.token_segments[token_id].reshape(B, -1, 3)
            last = seg[:, -1]
            seg_dx = last[:, 0:1]
            seg_dy = last[:, 1:2]
            seg_dh = last[:, 2:3]

            cos_h = torch.cos(h)
            sin_h = torch.sin(h)
            next_x = x + cos_h * seg_dx - sin_h * seg_dy
            next_y = y + sin_h * seg_dx + cos_h * seg_dy
            next_h = torch.atan2(torch.sin(h + seg_dh), torch.cos(h + seg_dh))
            next_speed = torch.linalg.norm(
                torch.cat([seg_dx, seg_dy], dim=-1), dim=-1, keepdim=True
            ) / self.dt_token
            next_yaw_rate = seg_dh / self.dt_token

            zeros = torch.zeros_like(seg_dx)
            x = torch.where(valid, next_x, x)
            y = torch.where(valid, next_y, y)
            h = torch.where(valid, next_h, h)
            speed = torch.where(valid, next_speed, zeros)
            yaw_rate = torch.where(valid, next_yaw_rate, zeros)
            dx_l = torch.where(valid, seg_dx, zeros)
            dy_l = torch.where(valid, seg_dy, zeros)
            states.append(self._pack_roll_state(x, y, h, speed, yaw_rate, dx_l, dy_l))

        return torch.stack(states, dim=1)

    def _prev_token_embedding(self, prev_tokens: torch.Tensor) -> torch.Tensor:
        ids = prev_tokens.clamp(0, self.vocab_size)
        seg = self.token_segments[ids]
        seg = (seg - self.segment_mean) / self.segment_std
        is_bos = (ids == self.bos_id).unsqueeze(-1)
        seg = seg.masked_fill(is_bos, 0.0)
        token_feat = self.segment_emb(seg)
        bos = self.bos_emb.view(1, 1, -1).expand_as(token_feat)
        return torch.where(is_bos, bos, token_feat)

    def forward(self, ctx: torch.Tensor, prev_tokens: torch.Tensor) -> torch.Tensor:
        B, K = prev_tokens.shape
        if K != self.k_tokens:
            raise ValueError(f"expected {self.k_tokens} prev tokens, got {K}")

        token_feat = self._prev_token_embedding(prev_tokens)
        roll_feat = self.roll_state_emb(self._rolling_state_features(prev_tokens))
        x = token_feat + roll_feat + self.pos_emb.unsqueeze(0)
        if self.context_every_step:
            x = x + self.ctx_step(ctx).unsqueeze(1)
        x = self.input_drop(self.input_norm(x))
        h0 = self.ctx_to_h0(ctx).reshape(B, self.num_layers, -1).transpose(0, 1).contiguous()
        out, _ = self.rnn(x, h0)
        return self.out(out)


class DPARTokenModel(nn.Module):
    def __init__(
        self,
        cfg: EncoderConfig,
        state_dim: int = 10,
        lane_f: int = 12,
        k_tokens: int = 16,
        vocab_size: int = 2048,
        num_attn_layers: int = 2,
        decoder_layers: int = 4,
        dropout: float = 0.1,
        decoder_type: str = "transformer",
        use_segment_embedding: bool = False,
        use_roll_state: bool = False,
        smart_context_every_step: bool = False,
        segment_dim: int = 15,
    ):
        super().__init__()
        self.k_tokens = k_tokens
        self.vocab_size = vocab_size
        self.bos_id = vocab_size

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
        self.decoder_type = decoder_type
        if decoder_type == "smart_gru":
            self.decoder = SmartRecurrentTokenDecoder(
                hidden=H,
                vocab_size=vocab_size,
                k_tokens=k_tokens,
                num_layers=decoder_layers,
                dropout=dropout,
                segment_dim=segment_dim,
                context_every_step=smart_context_every_step,
            )
        elif decoder_type == "transformer":
            self.decoder = CausalTokenDecoder(
                hidden=H,
                vocab_size=vocab_size,
                k_tokens=k_tokens,
                num_heads=cfg.num_heads,
                num_layers=decoder_layers,
                dropout=dropout,
                use_segment_embedding=use_segment_embedding,
                use_roll_state=use_roll_state,
                segment_dim=segment_dim,
            )
        else:
            raise ValueError(f"unknown decoder_type: {decoder_type}")

    @torch.no_grad()
    def fit_input_stats(self, states, route, route_valid):
        self.state_mean.copy_(states.mean(0))
        self.state_std.copy_(states.std(0).clamp_min(1e-5))
        self.route_enc.fit_input_stats(route, route_valid)

    @torch.no_grad()
    def set_token_segments(self, token_segments: torch.Tensor):
        self.decoder.set_token_segments(token_segments)

    def encode_context(self, batch: dict) -> torch.Tensor:
        ego_state = batch["ego_current_state"]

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
        key_padding_mask = ~kv_valid.bool()

        all_pad = key_padding_mask.all(dim=1)
        if all_pad.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_pad, 0] = False

        state = (ego_state - self.state_mean) / self.state_std
        q = self.ego_enc(state).unsqueeze(1)
        for block in self.attn_blocks:
            q = block(q, kv, key_padding_mask=key_padding_mask)
        return q.squeeze(1)

    def make_teacher_forcing_inputs(self, target_tokens: torch.Tensor) -> torch.Tensor:
        B, K = target_tokens.shape
        prev = torch.full(
            (B, K),
            self.bos_id,
            dtype=torch.long,
            device=target_tokens.device,
        )
        if K > 1:
            prev[:, 1:] = target_tokens[:, :-1]
        return prev

    def decode_from_context(self, ctx: torch.Tensor, prev_tokens: torch.Tensor) -> torch.Tensor:
        return self.decoder(ctx, prev_tokens)

    def forward(self, batch: dict, target_tokens: Optional[torch.Tensor] = None,
                prev_tokens: Optional[torch.Tensor] = None) -> torch.Tensor:
        ctx = self.encode_context(batch)
        if prev_tokens is None:
            if target_tokens is None:
                raise ValueError("forward requires target_tokens or prev_tokens")
            prev_tokens = self.make_teacher_forcing_inputs(target_tokens)
        return self.decode_from_context(ctx, prev_tokens)

    @torch.no_grad()
    def greedy_decode(self, batch: dict) -> torch.Tensor:
        self.eval()
        ctx = self.encode_context(batch)
        B = ctx.shape[0]
        prev = torch.full(
            (B, self.k_tokens),
            self.bos_id,
            dtype=torch.long,
            device=ctx.device,
        )
        pred = torch.empty(
            (B, self.k_tokens),
            dtype=torch.long,
            device=ctx.device,
        )
        for pos in range(self.k_tokens):
            logits = self.decode_from_context(ctx, prev)
            next_token = logits[:, pos].argmax(-1)
            pred[:, pos] = next_token
            if pos + 1 < self.k_tokens:
                prev[:, pos + 1] = next_token
        return pred

    @torch.no_grad()
    def beam_search_decode(self, batch: dict, beam_size: int = 4) -> torch.Tensor:
        self.eval()
        if beam_size <= 1:
            return self.greedy_decode(batch)

        candidates, _ = self.beam_search_decode_candidates(batch, beam_size)
        return candidates[:, 0]

    @torch.no_grad()
    def beam_search_decode_candidates(self, batch: dict, beam_size: int = 4):
        self.eval()
        if beam_size <= 1:
            pred = self.greedy_decode(batch)
            scores = pred.new_zeros(pred.shape[0], 1, dtype=torch.float32)
            return pred.unsqueeze(1), scores

        ctx = self.encode_context(batch)
        B, H = ctx.shape
        V = self.vocab_size
        prev = torch.full(
            (B, beam_size, self.k_tokens),
            self.bos_id,
            dtype=torch.long,
            device=ctx.device,
        )
        tokens = torch.empty(
            (B, beam_size, self.k_tokens),
            dtype=torch.long,
            device=ctx.device,
        )
        scores = torch.full(
            (B, beam_size),
            -1e9,
            dtype=torch.float32,
            device=ctx.device,
        )
        scores[:, 0] = 0.0

        for pos in range(self.k_tokens):
            ctx_rep = ctx[:, None, :].expand(B, beam_size, H).reshape(B * beam_size, H)
            logits = self.decode_from_context(
                ctx_rep,
                prev.reshape(B * beam_size, self.k_tokens),
            )[:, pos].reshape(B, beam_size, V)
            cand_scores = scores.unsqueeze(-1) + torch.log_softmax(logits, dim=-1)
            top_scores, top_ids = cand_scores.reshape(B, beam_size * V).topk(
                beam_size, dim=-1)
            parent = top_ids // V
            next_token = top_ids % V

            gather_index = parent.unsqueeze(-1).expand(-1, -1, self.k_tokens)
            prev = torch.gather(prev, 1, gather_index).clone()
            tokens = torch.gather(tokens, 1, gather_index).clone()
            tokens[:, :, pos] = next_token
            if pos + 1 < self.k_tokens:
                prev[:, :, pos + 1] = next_token
            scores = top_scores
        return tokens, scores

    def _prefixes_to_prev(self, prefixes: Sequence[Sequence[int]], device) -> torch.Tensor:
        prev = torch.full(
            (len(prefixes), self.k_tokens),
            self.bos_id,
            dtype=torch.long,
            device=device,
        )
        for i, prefix in enumerate(prefixes):
            n = min(len(prefix), self.k_tokens - 1)
            if n > 0:
                prev[i, 1:n + 1] = torch.as_tensor(prefix[:n], dtype=torch.long, device=device)
        return prev
