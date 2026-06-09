"""
Train a scene-conditioned flow model in VQ trajectory-token latent space.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from models import build_torch_tokenizer
from part_b.task4_dp_encoder.model import EncoderConfig
from part_b.task4_dp_encoder.train import (
    FullSceneDataset,
    cleanup_distributed,
    setup_distributed,
)
from part_b.task7_token_flow.model import TokenLatentFlowModel
from segments import decode_to_trajectory_torch


def load_cache(path: str):
    d = np.load(path)
    return {
        "states": d["states"].astype(np.float32),
        "nbrs": d["nbrs"].astype(np.float32),
        "static": d["static"].astype(np.float32),
        "lanes": d["lanes"].astype(np.float32),
        "lsl": d["lanes_speed_limit"].astype(np.float32),
        "lhsl": d["lanes_has_speed_limit"].astype(np.bool_),
        "route": d["route"].astype(np.float32),
        "route_valid": d["route_valid"].astype(np.float32),
        "tokens": d["tokens"].astype(np.int64),
        "vocab_size": int(d["vocab_size"]),
    }


def load_vq_tokenizer(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt["args"]
    tok = build_torch_tokenizer(
        a["quantizer"],
        in_dim=15,
        hidden=a["hidden"],
        num_codes=a.get("num_codes", 1024),
        emb_dim=a.get("emb_dim", 64),
        commit_beta=a.get("commit_beta", 0.25),
        levels=tuple(a.get("levels", (8, 8, 5, 5, 5))),
        num_codes_l1=a.get("num_codes_l1", 32),
        num_codes_l2=a.get("num_codes_l2", 256),
    ).to(device)
    tok.load_state_dict(ckpt["state_dict"])
    tok.eval()
    for p in tok.parameters():
        p.requires_grad_(False)
    if not hasattr(tok, "quantizer") or not hasattr(tok.quantizer, "codebook"):
        raise SystemExit("Task7 MVP requires a single-codebook VQ-VAE tokenizer")
    return tok, a


@torch.no_grad()
def token_segments_from_tokenizer(tok):
    codebook = tok.quantizer.codebook
    seg_n = tok.decoder(codebook)
    return seg_n * tok.in_std + tok.in_mean


def build_model(args, cache, latent_dim: int, device: str):
    cfg = EncoderConfig(
        hidden_dim=args.hidden_dim,
        agent_num=cache["nbrs"].shape[1],
        static_objects_num=cache["static"].shape[1],
        static_objects_state_dim=cache["static"].shape[-1],
        lane_num=cache["lanes"].shape[1],
        lane_len=cache["lanes"].shape[2],
        time_len=cache["nbrs"].shape[2],
        encoder_drop_path_rate=args.dropout,
        encoder_depth=args.encoder_depth,
        num_heads=args.num_heads,
        device=device,
    )
    return TokenLatentFlowModel(
        cfg=cfg,
        latent_dim=latent_dim,
        state_dim=cache["states"].shape[1],
        lane_f=cache["lanes"].shape[-1],
        k_tokens=cache["tokens"].shape[1],
        num_attn_layers=args.num_attn_layers,
        flow_layers=args.flow_layers,
        dropout=args.dropout,
    ).to(device)


def make_dataset(cache, idx):
    return FullSceneDataset(
        idx,
        cache["states"], cache["nbrs"], cache["static"], cache["lanes"],
        cache["lsl"], cache["lhsl"], cache["route"], cache["route_valid"],
        cache["tokens"],
    )


def flow_training_sample(z1: torch.Tensor):
    z0 = torch.randn_like(z1)
    t = torch.rand(z1.shape[0], device=z1.device)
    view = (z1.shape[0],) + (1,) * (z1.dim() - 1)
    zt = (1.0 - t.view(view)) * z0 + t.view(view) * z1
    target_v = z1 - z0
    return zt, t, target_v


def clean_from_velocity(zt: torch.Tensor, t: torch.Tensor,
                        velocity: torch.Tensor) -> torch.Tensor:
    view = (zt.shape[0],) + (1,) * (zt.dim() - 1)
    return zt + (1.0 - t.view(view)) * velocity


def decode_latents(tok, latents):
    flat = latents.reshape(-1, latents.shape[-1])
    seg = tok.decoder(flat).reshape(latents.shape[0], latents.shape[1], -1)
    return seg * tok.in_std + tok.in_mean


def decoded_metrics(pred_segments, gt_segments):
    pred_traj = decode_to_trajectory_torch(pred_segments)
    gt_traj = decode_to_trajectory_torch(gt_segments)
    dist = torch.linalg.norm(pred_traj[..., :2] - gt_traj[..., :2], dim=-1)
    return dist.mean(), dist[:, -1].mean()


@torch.no_grad()
def nearest_token_accuracy(pred_latents, target_tokens, codebook):
    flat = pred_latents.reshape(-1, pred_latents.shape[-1])
    idx = torch.cdist(flat, codebook).argmin(-1).reshape_as(target_tokens)
    return (idx == target_tokens).float().mean()


def _route_kinematic_selector_scores(
    batch: dict,
    pred_traj: torch.Tensor,
    *,
    progress_weight: float = 0.10,
    route_weight: float = 1.00,
    smooth_weight: float = 0.05,
    speed_weight: float = 0.10,
    reverse_weight: float = 0.50,
    dt: float = 0.1,
):
    """Score generated trajectories without looking at ground truth."""
    S, C, B, T, _ = pred_traj.shape
    xy = pred_traj[..., :2].float()
    sampled_xy = xy[..., ::5, :]

    progress = sampled_xy[..., 0].amax(dim=-1).clamp_min(0.0)
    lateral_penalty = (
        sampled_xy[..., 1].abs().mean(dim=-1)
        + 0.25 * sampled_xy[..., 1].abs().amax(dim=-1)
    )
    route_penalty = lateral_penalty

    route = batch.get("route")
    if route is not None:
        route_xy = route[..., :2].float()
        point_valid = route_xy.abs().sum(dim=-1) > 1e-3
        route_valid = batch.get("route_valid")
        if route_valid is not None:
            point_valid = point_valid & route_valid.bool().unsqueeze(-1)

        route_points = route_xy.reshape(B, -1, 2)
        point_valid = point_valid.reshape(B, -1)
        has_route = point_valid.any(dim=1).view(1, 1, B)
        if bool(has_route.any()):
            q = sampled_xy.permute(2, 0, 1, 3, 4).reshape(B, S * C * sampled_xy.shape[-2], 2)
            dist = torch.cdist(q, route_points)
            dist = dist.masked_fill(~point_valid[:, None, :], float("inf"))
            nearest = dist.min(dim=-1).values.reshape(B, S, C, sampled_xy.shape[-2])
            nearest = nearest.permute(1, 2, 0, 3)
            candidate_route = (
                nearest.mean(dim=-1)
                + 0.25 * nearest.amax(dim=-1)
            )
            candidate_route = torch.nan_to_num(candidate_route, posinf=1e3)
            route_penalty = torch.where(has_route, candidate_route, route_penalty)

    progress = torch.where(route_penalty > 6.0, progress * 0.5, progress)

    prev_xy = xy.new_zeros(S, C, B, 1, 2)
    dxy = torch.diff(torch.cat([prev_xy, xy], dim=-2), dim=-2)
    speed = torch.linalg.norm(dxy, dim=-1) / max(dt, 1e-3)

    ego_state = batch.get("ego_current_state")
    if ego_state is not None and ego_state.shape[-1] >= 6:
        cur_speed = torch.linalg.norm(ego_state[:, 4:6].float(), dim=-1)
    else:
        cur_speed = speed.new_zeros(B)
    cur_speed = cur_speed.view(1, 1, B, 1).expand(S, C, B, 1)
    accel = torch.diff(torch.cat([cur_speed, speed], dim=-1), dim=-1) / max(dt, 1e-3)
    jerk = torch.diff(accel, dim=-1) / max(dt, 1e-3) if T > 1 else accel.new_zeros(S, C, B, 0)

    heading = pred_traj[..., 2].float()
    raw_dh = torch.diff(heading, dim=-1)
    yaw_rate = torch.atan2(torch.sin(raw_dh), torch.cos(raw_dh)) / max(dt, 1e-3)

    accel_excess = (accel.abs() - 5.0).clamp_min(0.0)
    jerk_excess = (jerk.abs() - 10.0).clamp_min(0.0)
    yaw_excess = (yaw_rate.abs() - 0.8).clamp_min(0.0)
    smooth_penalty = (
        accel_excess.mean(dim=-1)
        + 0.10 * accel_excess.amax(dim=-1)
        + 0.05 * jerk_excess.mean(dim=-1)
        + 0.20 * yaw_excess.mean(dim=-1)
    )
    speed_excess = (
        (speed - 16.0).clamp_min(0.0).mean(dim=-1)
        + 0.10 * (speed - 16.0).clamp_min(0.0).amax(dim=-1)
    )
    reverse_penalty = dxy[..., 0].neg().clamp_min(0.0).mean(dim=-1)

    score = (
        float(progress_weight) * progress
        - float(route_weight) * route_penalty
        - float(smooth_weight) * smooth_penalty
        - float(speed_weight) * speed_excess
        - float(reverse_weight) * reverse_penalty
    )
    parts = {
        "progress": progress,
        "route_penalty": route_penalty,
        "smooth_penalty": smooth_penalty,
        "speed_penalty": speed_excess,
        "reverse_penalty": reverse_penalty,
    }
    return score, parts


@torch.no_grad()
def generate_latents(model, batch, steps, latent_dim, device,
                     flow_objective: str = "velocity"):
    B = batch["ego_current_state"].shape[0]
    x = torch.randn(B, model.k_tokens, latent_dim, device=device)
    dt = 1.0 / float(steps)
    for i in range(steps):
        t = torch.full((B,), i * dt, device=device)
        pred = model(batch, x, t)
        if flow_objective == "clean":
            denom = max(1.0 - i * dt, 1e-3)
            velocity = (pred - x) / denom
        elif flow_objective == "velocity":
            velocity = pred
        else:
            raise ValueError(f"unknown flow_objective: {flow_objective}")
        x = x + dt * velocity
    return x


def _expand_scene_cache(scene_cache, A: int, num_samples: int, B: int):
    ctx, kv, kpm = scene_cache
    ctx_active = ctx.unsqueeze(0).unsqueeze(0).expand(
        A, num_samples, *ctx.shape
    ).reshape(A * num_samples * B, *ctx.shape[1:])
    kv_active = kv.unsqueeze(0).unsqueeze(0).expand(
        A, num_samples, *kv.shape
    ).reshape(A * num_samples * B, *kv.shape[1:])
    kpm_active = kpm.unsqueeze(0).unsqueeze(0).expand(
        A, num_samples, *kpm.shape
    ).reshape(A * num_samples * B, *kpm.shape[1:])
    return ctx_active, kv_active, kpm_active


@torch.no_grad()
def generate_latents_for_steps_from_scene(model, scene_cache, sample_steps,
                                          latent_dim, device,
                                          num_samples: int = 1,
                                          flow_objective: str = "velocity"):
    """Generate samples for multiple ODE step budgets in one batched pass."""
    steps_list = [int(s) for s in sample_steps]
    if not steps_list or any(s <= 0 for s in steps_list):
        raise ValueError(f"sample_steps must be positive integers, got {sample_steps}")
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    steps_list = list(dict.fromkeys(steps_list))

    base_model = model.module if hasattr(model, "module") else model
    B = scene_cache[0].shape[0]
    K = base_model.k_tokens
    S = len(steps_list)
    x = torch.randn(S, num_samples, B, K, latent_dim, device=device)
    steps = torch.tensor(steps_list, dtype=torch.float32, device=device)

    for i in range(int(steps.max().item())):
        active = torch.nonzero(steps > i, as_tuple=False).flatten()
        if active.numel() == 0:
            break

        A = int(active.numel())
        x_active = x[active].reshape(A * num_samples * B, K, latent_dim)
        ctx_active, kv_active, kpm_active = _expand_scene_cache(
            scene_cache, A, num_samples, B)
        active_steps = steps[active]
        dt = 1.0 / active_steps
        t = (i * dt).view(A, 1, 1).expand(
            A, num_samples, B).reshape(A * num_samples * B)
        pred = base_model.forward_with_context(
            ctx_active, kv_active, kpm_active, x_active, t).reshape(
            A, num_samples, B, K, latent_dim)
        if flow_objective == "clean":
            denom = (1.0 - i * dt).clamp_min(1e-3).view(A, 1, 1, 1, 1)
            velocity = (pred - x[active]) / denom
        elif flow_objective == "velocity":
            velocity = pred
        else:
            raise ValueError(f"unknown flow_objective: {flow_objective}")
        x[active] = x[active] + dt.view(A, 1, 1, 1, 1) * velocity

    return {steps: x[i] for i, steps in enumerate(steps_list)}


@torch.no_grad()
def generate_latents_for_steps(model, batch, sample_steps, latent_dim, device,
                               num_samples: int = 1,
                               flow_objective: str = "velocity"):
    base_model = model.module if hasattr(model, "module") else model
    ego_ctx, kv, kpm = base_model.encode_scene(batch)
    scene_cache = (base_model.context_from_scene(ego_ctx, kv, kpm), kv, kpm)
    return generate_latents_for_steps_from_scene(
        base_model, scene_cache, sample_steps, latent_dim, device,
        num_samples=num_samples, flow_objective=flow_objective)


def _maybe_autocast(device, enabled: bool):
    if enabled and str(device).startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def run_eval(model, tok, token_segments, dl, device, sample_steps, max_batches=0,
             amp: bool = False, num_samples: int = 1,
             flow_objective: str = "velocity", sample_chunk_size: int = 1,
             reduce_distributed: bool = False,
             selector: str = "route",
             selector_progress_weight: float = 0.10,
             selector_route_weight: float = 1.00,
             selector_smooth_weight: float = 0.05,
             selector_speed_weight: float = 0.10,
             selector_reverse_weight: float = 0.50):
    model.eval()
    sample_steps = [int(s) for s in sample_steps]
    sample_steps = list(dict.fromkeys(sample_steps))
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if sample_chunk_size <= 0:
        raise ValueError(f"sample_chunk_size must be positive, got {sample_chunk_size}")
    if selector not in ("route", "first"):
        raise ValueError(f"unknown selector: {selector}")
    totals = {s: torch.zeros(18, dtype=torch.float64, device=device) for s in sample_steps}
    codebook = tok.quantizer.codebook.detach()
    n_batches = 0
    with torch.inference_mode():
        for batch in dl:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            target = batch.pop("tokens")
            B, K = target.shape
            gt_segments = token_segments[target].float()
            S = len(sample_steps)

            gt_traj = decode_to_trajectory_torch(gt_segments).unsqueeze(0).unsqueeze(0)
            first_ade = first_fde = first_acc = None
            best_ade = torch.full((S, B), float("inf"), device=device)
            fde_at_minade = torch.full((S, B), float("inf"), device=device)
            oracle_fde = torch.full((S, B), float("inf"), device=device)
            oracle_acc = torch.zeros((S, B), device=device)
            mean_acc_sum = torch.zeros((S, B), device=device)
            selected_score = torch.full((S, B), -float("inf"), device=device)
            selected_ade = torch.full((S, B), float("inf"), device=device)
            selected_fde = torch.full((S, B), float("inf"), device=device)
            selected_acc = torch.zeros((S, B), device=device)
            selected_parts = {
                "progress": torch.zeros((S, B), device=device),
                "route_penalty": torch.zeros((S, B), device=device),
                "smooth_penalty": torch.zeros((S, B), device=device),
                "speed_penalty": torch.zeros((S, B), device=device),
                "reverse_penalty": torch.zeros((S, B), device=device),
            }

            for start in range(0, num_samples, sample_chunk_size):
                cur_samples = min(sample_chunk_size, num_samples - start)
                with _maybe_autocast(device, amp):
                    pred_by_steps = generate_latents_for_steps(
                        model, batch, sample_steps, codebook.shape[-1], device,
                        num_samples=cur_samples, flow_objective=flow_objective)
                    pred_latents = torch.stack(
                        [pred_by_steps[steps] for steps in sample_steps], dim=0)
                    flat_latents = pred_latents.reshape(
                        S * cur_samples * B, K, codebook.shape[-1])
                    pred_segments = decode_latents(tok, flat_latents).float()

                pred_traj = decode_to_trajectory_torch(pred_segments).reshape(
                    S, cur_samples, B, -1, 3)
                xy_dist = torch.linalg.norm(
                    pred_traj[..., :2] - gt_traj[..., :2], dim=-1)
                sample_ade = xy_dist.mean(dim=-1)
                sample_fde = xy_dist[..., -1]

                nearest = torch.cdist(
                    flat_latents.float().reshape(S * cur_samples * B * K, codebook.shape[-1]),
                    codebook.float(),
                ).argmin(-1).reshape(S, cur_samples, B, K)
                acc_per_sample = (
                    nearest == target.unsqueeze(0).unsqueeze(0)
                ).float().mean(dim=-1)

                if start == 0:
                    first_ade = sample_ade[:, 0].mean(dim=1)
                    first_fde = sample_fde[:, 0].mean(dim=1)
                    first_acc = acc_per_sample[:, 0].mean(dim=1)

                chunk_best_ade, best_idx = sample_ade.min(dim=1)
                chunk_fde_at_minade = sample_fde.gather(
                    1, best_idx.unsqueeze(1)).squeeze(1)
                better_ade = chunk_best_ade < best_ade
                best_ade = torch.where(better_ade, chunk_best_ade, best_ade)
                fde_at_minade = torch.where(
                    better_ade, chunk_fde_at_minade, fde_at_minade)
                oracle_fde = torch.minimum(oracle_fde, sample_fde.min(dim=1).values)
                oracle_acc = torch.maximum(oracle_acc, acc_per_sample.max(dim=1).values)
                mean_acc_sum += acc_per_sample.sum(dim=1)

                if selector == "first":
                    if start == 0:
                        selected_score = torch.zeros_like(selected_score)
                        selected_ade = sample_ade[:, 0]
                        selected_fde = sample_fde[:, 0]
                        selected_acc = acc_per_sample[:, 0]
                else:
                    score, score_parts = _route_kinematic_selector_scores(
                        batch,
                        pred_traj,
                        progress_weight=selector_progress_weight,
                        route_weight=selector_route_weight,
                        smooth_weight=selector_smooth_weight,
                        speed_weight=selector_speed_weight,
                        reverse_weight=selector_reverse_weight,
                    )
                    chunk_score, selected_idx = score.max(dim=1)
                    gather_idx = selected_idx.unsqueeze(1)
                    chunk_ade = sample_ade.gather(1, gather_idx).squeeze(1)
                    chunk_fde = sample_fde.gather(1, gather_idx).squeeze(1)
                    chunk_acc = acc_per_sample.gather(1, gather_idx).squeeze(1)
                    chunk_parts = {
                        key: value.gather(1, gather_idx).squeeze(1)
                        for key, value in score_parts.items()
                    }
                    better_score = chunk_score > selected_score
                    selected_score = torch.where(better_score, chunk_score, selected_score)
                    selected_ade = torch.where(better_score, chunk_ade, selected_ade)
                    selected_fde = torch.where(better_score, chunk_fde, selected_fde)
                    selected_acc = torch.where(better_score, chunk_acc, selected_acc)
                    for key, value in chunk_parts.items():
                        selected_parts[key] = torch.where(
                            better_score, value, selected_parts[key])

            mean_acc = mean_acc_sum / float(num_samples)

            for i, steps in enumerate(sample_steps):
                totals[steps][0] += first_ade[i].double() * B
                totals[steps][1] += first_fde[i].double() * B
                totals[steps][2] += first_acc[i].double() * B
                totals[steps][3] += best_ade[i].mean().double() * B
                totals[steps][4] += fde_at_minade[i].mean().double() * B
                totals[steps][5] += oracle_fde[i].mean().double() * B
                totals[steps][6] += oracle_acc[i].mean().double() * B
                totals[steps][7] += mean_acc[i].mean().double() * B
                totals[steps][8] += selected_ade[i].mean().double() * B
                totals[steps][9] += selected_fde[i].mean().double() * B
                totals[steps][10] += selected_acc[i].mean().double() * B
                totals[steps][11] += selected_score[i].mean().double() * B
                totals[steps][12] += selected_parts["progress"][i].mean().double() * B
                totals[steps][13] += selected_parts["route_penalty"][i].mean().double() * B
                totals[steps][14] += selected_parts["smooth_penalty"][i].mean().double() * B
                totals[steps][15] += selected_parts["speed_penalty"][i].mean().double() * B
                totals[steps][16] += selected_parts["reverse_penalty"][i].mean().double() * B
                totals[steps][17] += B

            n_batches += 1
            if max_batches > 0 and n_batches >= max_batches:
                break
    if reduce_distributed:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("reduce_distributed=True requires an initialized process group")
        for v in totals.values():
            dist.all_reduce(v, op=dist.ReduceOp.SUM)
    return {
        str(steps): {
            "ade_m": float(v[0] / v[17]),
            "fde_m": float(v[1] / v[17]),
            "nearest_token_acc": float(v[2] / v[17]),
            "oracle_ade_m": float(v[3] / v[17]),
            "oracle_fde_at_minade_m": float(v[4] / v[17]),
            "oracle_fde_m": float(v[5] / v[17]),
            "oracle_nearest_token_acc": float(v[6] / v[17]),
            "mean_nearest_token_acc": float(v[7] / v[17]),
            "selected_ade_m": float(v[8] / v[17]),
            "selected_fde_m": float(v[9] / v[17]),
            "selected_nearest_token_acc": float(v[10] / v[17]),
            "selected_score": float(v[11] / v[17]),
            "selected_progress_m": float(v[12] / v[17]),
            "selected_route_penalty_m": float(v[13] / v[17]),
            "selected_smooth_penalty": float(v[14] / v[17]),
            "selected_speed_penalty": float(v[15] / v[17]),
            "selected_reverse_penalty_m": float(v[16] / v[17]),
            "selector": selector,
            "num_samples": int(num_samples),
            "sample_chunk_size": int(sample_chunk_size),
            "flow_objective": flow_objective,
            "n": int(v[17].item()),
        }
        for steps, v in totals.items()
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--tokenizer_ckpt", required=True)
    p.add_argument("--out", default="part_b/task7_token_flow/runs/default")
    p.add_argument("--hidden_dim", type=int, default=192)
    p.add_argument("--num_heads", type=int, default=6)
    p.add_argument("--encoder_depth", type=int, default=3)
    p.add_argument("--num_attn_layers", type=int, default=2)
    p.add_argument("--flow_layers", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--segment_loss_weight", type=float, default=1.0)
    p.add_argument("--traj_loss_weight", type=float, default=0.0)
    p.add_argument("--flow_objective", choices=("velocity", "clean"), default="velocity")
    p.add_argument("--sample_steps", default="1,2,4,8")
    p.add_argument("--eval_batches", type=int, default=8)
    p.add_argument("--eval_amp", action="store_true")
    p.add_argument("--eval_num_samples", type=int, default=1)
    p.add_argument("--eval_sample_chunk_size", type=int, default=1)
    p.add_argument("--eval_selector", choices=("route", "first"), default="route")
    p.add_argument("--selector_progress_weight", type=float, default=0.10)
    p.add_argument("--selector_route_weight", type=float, default=1.00)
    p.add_argument("--selector_smooth_weight", type=float, default=0.05)
    p.add_argument("--selector_speed_weight", type=float, default=0.10)
    p.add_argument("--selector_reverse_weight", type=float, default=0.50)
    p.add_argument("--max_train_samples", type=int, default=0)
    p.add_argument("--max_val_samples", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    is_ddp, rank, local_rank, world_size, device = setup_distributed(args)
    is_main = rank == 0
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    out = Path(args.out)
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
        run_args = vars(args).copy()
        run_args.update({"world_size": world_size, "runtime_device": device})
        (out / "args.json").write_text(json.dumps(run_args, indent=2))
    if is_ddp:
        dist.barrier()

    if is_main:
        print(f"[dist] ddp={is_ddp} world_size={world_size} device={device}")
        print(f"[load] cache={args.cache}")
    cache = load_cache(args.cache)
    tok, tok_args = load_vq_tokenizer(args.tokenizer_ckpt, device)
    if cache["vocab_size"] != tok.num_codes:
        raise SystemExit(f"cache vocab {cache['vocab_size']} != tokenizer vocab {tok.num_codes}")
    token_segments = token_segments_from_tokenizer(tok)
    codebook = tok.quantizer.codebook.detach()

    M = len(cache["states"])
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(M)
    n_val = int(M * args.val_ratio)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    if args.max_train_samples > 0:
        train_idx = train_idx[:args.max_train_samples]
    if args.max_val_samples > 0:
        val_idx = val_idx[:args.max_val_samples]
    if is_main:
        print(f"[data] train={len(train_idx)} val={len(val_idx)} "
              f"vocab={tok.num_codes} latent_dim={codebook.shape[-1]}")

    train_ds = make_dataset(cache, train_idx)
    val_ds = make_dataset(cache, val_idx)
    train_sampler = DistributedSampler(
        train_ds,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
    ) if is_ddp else None
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=str(device).startswith("cuda"),
    )
    val_dl = None
    if is_main:
        val_dl = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=str(device).startswith("cuda"),
        )

    model = build_model(args, cache, codebook.shape[-1], device)
    model.fit_input_stats(
        torch.from_numpy(cache["states"][train_idx[:min(8000, len(train_idx))]]).float().to(device),
        torch.from_numpy(cache["route"][train_idx[:min(8000, len(train_idx))]]).float().to(device),
        torch.from_numpy(cache["route_valid"][train_idx[:min(8000, len(train_idx))]]).float().to(device),
    )
    n_param = sum(p.numel() for p in model.parameters()) / 1e6
    if is_main:
        print(f"[model] TokenLatentFlow params={n_param:.2f}M")
    if is_ddp:
        ddp_kwargs = {"find_unused_parameters": True}
        if args.device == "cuda":
            ddp_kwargs["device_ids"] = [local_rank]
            ddp_kwargs["output_device"] = local_rank
        model = DDP(model, **ddp_kwargs)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    sample_steps = [int(x) for x in args.sample_steps.split(",") if x.strip()]
    log_f = open(out / "log.txt", "w", encoding="utf-8") if is_main else None

    def log(msg):
        if is_main:
            print(msg)
            log_f.write(msg + "\n")
            log_f.flush()

    best_val = float("inf")
    for ep in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(ep)
        model.train()
        t0 = time.time()
        totals = torch.zeros(5, dtype=torch.float64, device=device)
        for batch in train_dl:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            target = batch.pop("tokens")
            z1 = codebook[target]
            zt, t, target_v = flow_training_sample(z1)
            pred = model(batch, zt, t)
            if args.flow_objective == "velocity":
                latent_loss = F.mse_loss(pred, target_v)
                pred_z1 = clean_from_velocity(zt, t, pred)
            else:
                pred_z1 = pred
                latent_loss = F.mse_loss(pred_z1, z1)
            pred_segments = decode_latents(tok, pred_z1)
            gt_segments = token_segments[target]
            segment_loss = F.mse_loss(pred_segments, gt_segments)
            ade, fde = decoded_metrics(pred_segments, gt_segments)
            loss = latent_loss + args.segment_loss_weight * segment_loss
            if args.traj_loss_weight > 0:
                loss = loss + args.traj_loss_weight * ade

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            B = target.shape[0]
            totals += torch.tensor(
                [loss.item() * B, latent_loss.item() * B, ade.item() * B, fde.item() * B, B],
                dtype=torch.float64,
                device=device,
            )
        sched.step()
        if is_ddp:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)

        train_loss = float(totals[0] / totals[4])
        train_latent = float(totals[1] / totals[4])
        train_ade = float(totals[2] / totals[4])
        train_fde = float(totals[3] / totals[4])

        if is_main:
            eval_model = model.module if is_ddp else model
            eval_stats = run_eval(
                eval_model, tok, token_segments, val_dl, device, sample_steps,
                max_batches=args.eval_batches,
                amp=args.eval_amp,
                num_samples=args.eval_num_samples,
                flow_objective=args.flow_objective,
                sample_chunk_size=args.eval_sample_chunk_size,
                selector=args.eval_selector,
                selector_progress_weight=args.selector_progress_weight,
                selector_route_weight=args.selector_route_weight,
                selector_smooth_weight=args.selector_smooth_weight,
                selector_speed_weight=args.selector_speed_weight,
                selector_reverse_weight=args.selector_reverse_weight,
            )
            primary = eval_stats[str(sample_steps[min(2, len(sample_steps) - 1)])]
            val_key = primary["ade_m"] + 0.1 * primary["fde_m"]
            log(
                f"ep {ep:03d} | train_loss={train_loss:.4f} latent={train_latent:.4f} "
                f"ade={train_ade:.3f} fde={train_fde:.3f} | "
                f"eval_steps={json.dumps(eval_stats)} | t={time.time() - t0:.1f}s"
            )
            if val_key < best_val:
                best_val = val_key
                torch.save(
                    {
                        "state_dict": eval_model.state_dict(),
                        "args": vars(args),
                        "tokenizer_args": tok_args,
                        "vocab_size": tok.num_codes,
                        "latent_dim": int(codebook.shape[-1]),
                    },
                    out / "best.pt",
                )
        if is_ddp:
            dist.barrier()

    if is_main:
        log(f"[done] best_val_key={best_val:.4f}")
        log_f.close()
    cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()
