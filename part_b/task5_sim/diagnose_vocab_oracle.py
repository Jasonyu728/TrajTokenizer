"""
Offline oracle diagnostics for Task5 progress failures.

This script answers three separate questions:
1. Does the tokenizer vocab contain forward motion primitives?
2. Can GT token sequences in the cache reconstruct route progress safely?
3. Does the predictor place useful progress tokens inside its top-k candidate pool?

It uses the Task4 cache, so it is not a per-scenario closed-loop replay. The
goal is to separate vocab coverage from predictor/search failure.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from part_b.task4_dp_encoder.eval import load_forecaster, load_tokenizer
from part_b.task4_dp_encoder.train import FullSceneDataset
from segments import decode_to_trajectory_batch


def norm_feature(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo < 1e-6:
        return np.zeros_like(values, dtype=np.float32)
    return (values - lo) / (hi - lo + 1e-6)


def route_path(route: np.ndarray, route_valid: np.ndarray | None):
    route_xy = route[..., :2].astype(np.float32)
    if route_valid is not None:
        valid = np.repeat((route_valid > 0.5)[:, None], route_xy.shape[1], axis=1)
    else:
        valid = np.linalg.norm(route_xy, axis=-1) > 1e-3

    points = route_xy[valid]
    points = points[np.isfinite(points).all(axis=-1)]
    if points.shape[0] < 2:
        return None

    diffs = points[1:] - points[:-1]
    seg_len = np.linalg.norm(diffs, axis=-1)
    valid_seg = (seg_len > 0.2) & (seg_len < 8.0)
    if not np.any(valid_seg):
        return None

    s = np.zeros(points.shape[0], dtype=np.float32)
    s[1:] = np.cumsum(np.where(valid_seg, seg_len, 0.0)).astype(np.float32)
    return points.astype(np.float32), s, valid_seg


def project_to_route(xy: np.ndarray, path):
    points, s, valid_seg = path
    p0 = points[:-1][valid_seg]
    p1 = points[1:][valid_seg]
    seg = p1 - p0
    seg_len = np.linalg.norm(seg, axis=-1)
    seg_len2 = np.maximum(seg_len ** 2, 1e-6)
    s0 = s[:-1][valid_seg]

    q = xy.reshape(-1, 2).astype(np.float32)
    rel = q[:, None, :] - p0[None, :, :]
    t = np.clip((rel * seg[None, :, :]).sum(axis=-1) / seg_len2[None, :], 0.0, 1.0)
    proj = p0[None, :, :] + t[..., None] * seg[None, :, :]
    dist2 = ((q[:, None, :] - proj) ** 2).sum(axis=-1)
    idx = dist2.argmin(axis=1)
    route_s = s0[idx] + t[np.arange(q.shape[0]), idx] * seg_len[idx]
    route_d = np.sqrt(np.maximum(dist2[np.arange(q.shape[0]), idx], 0.0))
    return route_s.reshape(xy.shape[:-1]), route_d.reshape(xy.shape[:-1])


def route_progress(traj: np.ndarray, route: np.ndarray, route_valid: np.ndarray | None, max_route: float):
    path = route_path(route, route_valid)
    if path is None:
        return traj[:, -1, 0].astype(np.float32)

    sampled = traj[:, ::5, :2]
    s0, _ = project_to_route(np.zeros((1, 2), dtype=np.float32), path)
    s_traj, d_traj = project_to_route(sampled, path)
    progress = np.maximum(s_traj.max(axis=1) - float(s0[0]), 0.0)
    far = np.percentile(d_traj, 75, axis=1) > max_route * 1.5
    return np.where(far, progress * 0.5, progress).astype(np.float32)


def route_penalty(traj: np.ndarray, route: np.ndarray, route_valid: np.ndarray | None):
    path = route_path(route, route_valid)
    if path is None:
        return np.percentile(np.abs(traj[..., 1]), 90, axis=1).astype(np.float32)

    sampled = traj[:, ::5, :2]
    _, dist = project_to_route(sampled, path)
    p90 = np.percentile(dist, 90, axis=1)
    pmax = np.max(dist, axis=1)
    return (p90 + 0.25 * np.maximum(pmax - 2.5, 0.0)).astype(np.float32)


def safety_penalty(traj: np.ndarray, nbrs: np.ndarray):
    nbr = nbrs[:, -1, :8].astype(np.float32)
    valid = np.isfinite(nbr).all(axis=-1) & (np.linalg.norm(nbr[:, :2], axis=-1) > 1e-3)
    valid &= np.linalg.norm(nbr[:, :2], axis=-1) < 80.0
    if not np.any(valid):
        return np.zeros(traj.shape[0], dtype=np.float32)

    nbr = nbr[valid]
    pos = nbr[:, :2]
    vel = nbr[:, 4:6]
    nbr_w = np.clip(nbr[:, 6], 0.5, 3.0)
    nbr_l = np.clip(nbr[:, 7], 0.5, 8.0)

    ego_half_l = 2.588
    ego_half_w = 1.1485
    nbr_half_l = nbr_l * 0.5
    nbr_half_w = nbr_w * 0.5

    times = (np.arange(traj.shape[1], dtype=np.float32) + 1.0) * 0.1
    nbr_xy = pos[:, None, :] + vel[:, None, :] * times[None, :, None]

    ego_xy = traj[:, :, :2]
    diff = ego_xy[:, None, :, :] - nbr_xy[None, :, :, :]
    long_clear = np.abs(diff[..., 0]) - (ego_half_l + nbr_half_l[None, :, None] + 0.7)
    lat_clear = np.abs(diff[..., 1]) - (ego_half_w + nbr_half_w[None, :, None] + 0.4)
    overlap = np.maximum(-long_clear, 0.0) * np.maximum(-lat_clear, 0.0)
    near = (
        np.maximum(3.0 - long_clear, 0.0) / 3.0
        * np.maximum(1.5 - lat_clear, 0.0) / 1.5
    )

    dt = 0.1
    dxy = np.diff(np.concatenate([np.zeros_like(ego_xy[:, :1]), ego_xy], axis=1), axis=1)
    ego_speed = np.linalg.norm(dxy, axis=-1) / dt
    rel = nbr_xy[None, :, :, :] - ego_xy[:, None, :, :]
    ahead = rel[..., 0] > -1.0
    lat_gate = np.maximum(2.0 - np.abs(rel[..., 1]), 0.0) / 2.0
    desired_gap = ego_half_l + nbr_half_l[None, :, None] + 1.0 + 0.35 * ego_speed[:, None, :]
    gap_violation = np.maximum(desired_gap - rel[..., 0], 0.0) / np.maximum(desired_gap, 1e-3)
    lead = gap_violation * lat_gate * ahead
    return (overlap + 0.25 * near + 0.75 * lead).max(axis=(1, 2)).astype(np.float32)


def longitudinal_accel(traj: np.ndarray, current_vx: float = 0.0):
    dt = 0.1
    xy = traj[..., :2]
    dxy = np.diff(np.concatenate([np.zeros_like(xy[:, :1]), xy], axis=1), axis=1)
    forward_speed = dxy[..., 0] / dt
    speed_for_accel = np.concatenate(
        [np.full_like(forward_speed[:, :1], float(current_vx)), forward_speed], axis=1)
    return np.diff(speed_for_accel, axis=1) / dt


def comfort_penalty(traj: np.ndarray, current_vx: float = 0.0):
    lon_accel = longitudinal_accel(traj, current_vx)
    accel_excess = (
        np.maximum(lon_accel - 2.35, 0.0)
        + np.maximum(-lon_accel - 3.95, 0.0)
    )
    return (accel_excess.max(axis=1) + 0.10 * accel_excess.mean(axis=1)).astype(np.float32)


def smoothness_penalty(traj: np.ndarray, current_vx: float = 0.0):
    dt = 0.1
    xy = traj[..., :2]
    dxy = np.diff(np.concatenate([np.zeros_like(xy[:, :1]), xy], axis=1), axis=1)
    speed = np.linalg.norm(dxy, axis=-1) / dt
    lon_accel = longitudinal_accel(traj, current_vx)
    accel = np.diff(speed, axis=1) / dt
    jerk = np.diff(accel, axis=1) / dt
    heading = np.unwrap(traj[..., 2], axis=1)
    yaw_rate = np.diff(heading, axis=1) / dt
    yaw_accel = np.diff(yaw_rate, axis=1) / dt
    accel_excess = np.maximum(np.abs(accel) - 4.0, 0.0)
    lon_accel_excess = (
        np.maximum(lon_accel - 2.35, 0.0)
        + np.maximum(-lon_accel - 3.95, 0.0)
    )
    jerk_excess = np.maximum(np.abs(jerk) - 8.0, 0.0)
    yaw_excess = np.maximum(np.abs(yaw_rate) - 0.8, 0.0)
    yaw_accel_excess = np.maximum(np.abs(yaw_accel) - 4.0, 0.0)
    speed_excess = np.maximum(speed - 14.0, 0.0)
    reverse_penalty = np.maximum(-dxy[..., 0], 0.0).mean(axis=1)
    return (
        accel_excess.mean(axis=1)
        + 0.20 * accel_excess.max(axis=1)
        + 0.50 * lon_accel_excess.mean(axis=1)
        + 0.50 * lon_accel_excess.max(axis=1)
        + 0.05 * jerk_excess.max(axis=1)
        + 0.50 * yaw_excess.mean(axis=1)
        + 0.20 * yaw_excess.max(axis=1)
        + 0.05 * yaw_accel_excess.max(axis=1)
        + 0.25 * speed_excess.max(axis=1)
        + 0.50 * reverse_penalty
    ).astype(np.float32)


def decode_tokens(token_ids: np.ndarray, token_segments: np.ndarray) -> np.ndarray:
    segments = token_segments[token_ids.reshape(-1)].reshape(token_ids.shape[0], token_ids.shape[1], 15)
    traj = decode_to_trajectory_batch(segments)
    return np.nan_to_num(traj, nan=0.0, posinf=0.0, neginf=0.0)


def candidate_prefixes(
    logits: torch.Tensor,
    token_segments_t: torch.Tensor,
    first_n: int,
    log_topk: int,
    pool_k: int,
    progress_topk: int,
    beam_size: int,
    progress_weight: float,
):
    k_tokens = logits.shape[0]
    vocab = logits.shape[-1]
    first_n = min(first_n, k_tokens)
    log_topk = min(log_topk, vocab)
    pool_k = min(max(log_topk, pool_k), vocab)
    progress_topk = min(max(0, progress_topk), pool_k)
    base_ids = logits.argmax(-1)

    log_probs = torch.log_softmax(logits[:first_n], dim=-1)
    pool_vals, pool_ids = log_probs.topk(pool_k, dim=-1)
    pool_segments = token_segments_t[pool_ids.reshape(-1)].reshape(first_n, pool_k, 5, 3)
    progress_score = pool_segments[..., -1, 0]
    p_min = progress_score.min(dim=-1, keepdim=True).values
    p_max = progress_score.max(dim=-1, keepdim=True).values
    p_norm = (progress_score - p_min) / (p_max - p_min + 1e-6)
    expand_vals = pool_vals + progress_weight * p_norm

    per_pos_choices = []
    for pos in range(first_n):
        choice = list(range(log_topk))
        if progress_topk > 0:
            choice.extend(int(i) for i in torch.topk(progress_score[pos], progress_topk).indices.tolist())
        choice = sorted(set(choice), key=lambda i: float(expand_vals[pos, i].item()), reverse=True)
        per_pos_choices.append(choice)

    beams = [(tuple(), 0.0, 0.0)]
    for pos in range(first_n):
        expanded = []
        for prefix, score, model_score in beams:
            for j in per_pos_choices[pos]:
                expanded.append((
                    prefix + (int(pool_ids[pos, j].item()),),
                    score + float(expand_vals[pos, j].item()),
                    model_score + float(pool_vals[pos, j].item()),
                ))
        expanded.sort(key=lambda x: x[1], reverse=True)
        beams = expanded[:beam_size]

    forced = set()
    base_prefix = tuple(int(x.item()) for x in base_ids[:first_n])
    forced.add(base_prefix)

    token_prefix = []
    for pos in range(first_n):
        local = expand_vals[pos, :log_topk].argmax()
        token_prefix.append(int(pool_ids[pos, local].item()))
    forced.add(tuple(token_prefix))

    progress_prefix = tuple(
        int(pool_ids[pos, int(progress_score[pos].argmax().item())].item())
        for pos in range(first_n)
    )
    forced.add(progress_prefix)

    unique = {prefix: (score, model_score) for prefix, score, model_score in beams}
    for prefix in forced:
        if prefix not in unique:
            model_score = float(log_probs[torch.arange(first_n, device=logits.device),
                                          torch.as_tensor(prefix, device=logits.device)].sum().item())
            unique[prefix] = (model_score, model_score)

    forced_items = [(prefix, unique[prefix]) for prefix in forced if prefix in unique]
    forced_items.sort(key=lambda x: x[1][0], reverse=True)
    regular = [
        item for item in sorted(unique.items(), key=lambda x: x[1][0], reverse=True)
        if item[0] not in forced
    ]
    beams = (forced_items + regular)[:beam_size]

    candidates = []
    model_scores = []
    for prefix, (_, model_score) in beams:
        ids = base_ids.clone()
        ids[:first_n] = torch.as_tensor(prefix, dtype=torch.long, device=logits.device)
        candidates.append(ids.detach().cpu().numpy())
        model_scores.append(model_score / max(first_n, 1))
    return np.stack(candidates, axis=0), np.asarray(model_scores, dtype=np.float32)


def summarize(name: str, values: list[float]):
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return {"name": name, "n": 0}
    return {
        "name": name,
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "p10": float(np.percentile(arr, 10)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="part_b/cache/dataset.npz")
    p.add_argument("--ckpt", default="part_b/task4_dp_encoder/runs/seq_head_ddp/best.pt")
    p.add_argument("--tokenizer_ckpt", default="part_a/runs/vqvae_huge_k2048/best.pt")
    p.add_argument("--out", default="part_b/task5_sim/runs/vocab_oracle.json")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_samples", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--first_n", type=int, default=4)
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--pool", type=int, default=64)
    p.add_argument("--progress_topk", type=int, default=8)
    p.add_argument("--beam", type=int, default=64)
    p.add_argument("--progress_weight", type=float, default=0.35)
    p.add_argument("--model_weight", type=float, default=0.25)
    p.add_argument("--route_weight", type=float, default=0.05)
    p.add_argument("--safety_weight", type=float, default=0.30)
    p.add_argument("--smooth_weight", type=float, default=0.02)
    p.add_argument("--max_route", type=float, default=2.5)
    p.add_argument("--max_safety", type=float, default=0.05)
    p.add_argument("--max_smooth", type=float, default=2.5)
    p.add_argument("--low_ratio", type=float, default=0.5)
    p.add_argument("--good_ratio", type=float, default=0.8)
    p.add_argument("--min_gt_progress", type=float, default=8.0)
    args = p.parse_args()

    cache_path = Path(args.cache)
    if not cache_path.is_absolute():
        cache_path = ROOT / cache_path
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path
    tokenizer_path = Path(args.tokenizer_ckpt)
    if not tokenizer_path.is_absolute():
        tokenizer_path = ROOT / tokenizer_path
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    d = np.load(cache_path)
    cache = {k: d[k] for k in d.files}
    m = len(cache["states"])
    rng = np.random.default_rng(args.seed)
    val_idx = rng.permutation(m)[: int(m * args.val_ratio)]
    if args.max_samples > 0:
        val_idx = val_idx[: args.max_samples]

    ds = FullSceneDataset(
        val_idx,
        cache["states"].astype(np.float32),
        cache["nbrs"].astype(np.float32),
        cache["static"].astype(np.float32),
        cache["lanes"].astype(np.float32),
        cache["lanes_speed_limit"].astype(np.float32),
        cache["lanes_has_speed_limit"].astype(np.bool_),
        cache["route"].astype(np.float32),
        cache["route_valid"].astype(np.float32),
        cache["tokens"].astype(np.int64),
    )
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = load_forecaster(str(ckpt_path), args.device, {
        "nbrs": cache["nbrs"], "static": cache["static"], "lanes": cache["lanes"],
        "states": cache["states"], "tokens": cache["tokens"],
    })
    tok = load_tokenizer(str(tokenizer_path), args.device)

    with torch.inference_mode():
        token_segments_t = tok.decoder(tok.quantizer.codebook) * tok.in_std + tok.in_mean
    token_segments = token_segments_t.detach().cpu().numpy().astype(np.float32)

    seg = token_segments.reshape(token_segments.shape[0], 5, 3)
    final_dx = seg[:, -1, 0]
    final_dy = seg[:, -1, 1]
    final_dh = seg[:, -1, 2]
    primitive_stats = {
        "vocab_size": int(token_segments.shape[0]),
        "forward_dx_gt_0p5": int((final_dx > 0.5).sum()),
        "forward_dx_gt_1p0": int((final_dx > 1.0).sum()),
        "forward_straight_dx_gt_1p0": int(((final_dx > 1.0) & (np.abs(final_dy) < 0.5) & (np.abs(final_dh) < 0.25)).sum()),
        "stationary_dx_abs_lt_0p2": int((np.abs(final_dx) < 0.2).sum()),
        "dx_p10_p50_p90_max": [
            float(np.percentile(final_dx, 10)),
            float(np.percentile(final_dx, 50)),
            float(np.percentile(final_dx, 90)),
            float(final_dx.max()),
        ],
    }

    gt_progress_values = []
    gt_final_x_values = []
    argmax_ratios = []
    argmax_x_ratios = []
    selected_ratios = []
    selected_x_ratios = []
    oracle_ratios = []
    oracle_x_ratios = []
    gt_rank_top5 = []
    gt_rank_top32 = []
    gt_rank_top64 = []

    moving_gt = 0
    argmax_low = 0
    top_pool_has_good = 0
    top_pool_misses_good = 0
    selected_misses_oracle = 0

    worst_cases = []
    sample_offset = 0
    for batch in dl:
        target = batch.pop("tokens").numpy().astype(np.int64)
        np_batch = {k: v.numpy() for k, v in batch.items()}
        torch_batch = {k: v.to(args.device, non_blocking=True) for k, v in batch.items()}

        with torch.inference_mode():
            logits = model(torch_batch)

        pred = logits.argmax(-1).detach().cpu().numpy().astype(np.int64)
        gt_traj = decode_tokens(target, token_segments)
        argmax_traj = decode_tokens(pred, token_segments)

        for b in range(target.shape[0]):
            route = np_batch["route"][b]
            rv = np_batch["route_valid"][b]
            nbrs = np_batch["neighbor_agents_past"][b]
            current_vx = float(np_batch["ego_current_state"][b, 4])

            gt_prog = float(route_progress(gt_traj[b:b + 1], route, rv, args.max_route)[0])
            gt_route = float(route_penalty(gt_traj[b:b + 1], route, rv)[0])
            gt_safe = float(safety_penalty(gt_traj[b:b + 1], nbrs)[0])
            gt_smooth = float(
                smoothness_penalty(gt_traj[b:b + 1], current_vx)[0]
                + 4.0 * comfort_penalty(gt_traj[b:b + 1], current_vx)[0]
            )
            if gt_prog < args.min_gt_progress:
                continue
            if gt_route > args.max_route or gt_safe > args.max_safety:
                continue

            moving_gt += 1
            gt_progress_values.append(gt_prog)
            gt_x = float(gt_traj[b, -1, 0])
            gt_final_x_values.append(gt_x)

            arg_prog = float(route_progress(argmax_traj[b:b + 1], route, rv, args.max_route)[0])
            arg_ratio = arg_prog / max(gt_prog, 1e-3)
            argmax_ratios.append(arg_ratio)
            arg_x_ratio = float(argmax_traj[b, -1, 0]) / max(gt_x, 1e-3)
            argmax_x_ratios.append(arg_x_ratio)
            if arg_ratio < args.low_ratio:
                argmax_low += 1

            sample_logits = logits[b]
            gt_first = torch.as_tensor(target[b, :args.first_n], device=args.device)
            ranks = (torch.argsort(sample_logits[:args.first_n], dim=-1, descending=True) == gt_first[:, None]).nonzero()
            pos_to_rank = {int(pos.item()): int(rank.item()) for pos, rank in ranks}
            gt_rank_top5.extend([1.0 if pos_to_rank.get(pos, 10**9) < 5 else 0.0 for pos in range(args.first_n)])
            gt_rank_top32.extend([1.0 if pos_to_rank.get(pos, 10**9) < 32 else 0.0 for pos in range(args.first_n)])
            gt_rank_top64.extend([1.0 if pos_to_rank.get(pos, 10**9) < 64 else 0.0 for pos in range(args.first_n)])

            cand_ids, model_scores = candidate_prefixes(
                sample_logits,
                token_segments_t,
                args.first_n,
                args.topk,
                args.pool,
                args.progress_topk,
                args.beam,
                args.progress_weight,
            )
            cand_traj = decode_tokens(cand_ids, token_segments)
            prog = route_progress(cand_traj, route, rv, args.max_route)
            rpen = route_penalty(cand_traj, route, rv)
            spen = safety_penalty(cand_traj, nbrs)
            cpen = comfort_penalty(cand_traj, current_vx)
            mpen = smoothness_penalty(cand_traj, current_vx) + 4.0 * cpen

            score = (
                args.model_weight * norm_feature(model_scores)
                + args.progress_weight * norm_feature(prog)
                - args.route_weight * norm_feature(rpen)
                - args.safety_weight * norm_feature(spen)
                - args.smooth_weight * norm_feature(mpen)
            )
            selected = int(np.argmax(score))
            selected_ratio = float(prog[selected] / max(gt_prog, 1e-3))
            selected_ratios.append(selected_ratio)
            selected_x_ratio = float(cand_traj[selected, -1, 0]) / max(gt_x, 1e-3)
            selected_x_ratios.append(selected_x_ratio)

            safe_mask = (
                (rpen <= args.max_route)
                & (spen <= args.max_safety)
                & (mpen <= args.max_smooth)
                & (cpen <= 0.03)
            )
            if np.any(safe_mask):
                safe_indices = np.where(safe_mask)[0]
                oracle = int(safe_indices[np.argmax(prog[safe_indices])])
            else:
                oracle = int(np.argmax(prog - 0.5 * rpen - spen))
            oracle_ratio = float(prog[oracle] / max(gt_prog, 1e-3))
            oracle_ratios.append(oracle_ratio)
            oracle_x_ratio = float(cand_traj[oracle, -1, 0]) / max(gt_x, 1e-3)
            oracle_x_ratios.append(oracle_x_ratio)

            if oracle_ratio >= args.good_ratio:
                top_pool_has_good += 1
            else:
                top_pool_misses_good += 1
            if selected_ratio + 0.1 < oracle_ratio:
                selected_misses_oracle += 1

            if arg_ratio < args.low_ratio:
                worst_cases.append({
                    "cache_index": int(val_idx[sample_offset + b]),
                    "gt_progress": gt_prog,
                    "gt_final_x": gt_x,
                    "argmax_ratio": arg_ratio,
                    "argmax_x_ratio": arg_x_ratio,
                    "selected_ratio": selected_ratio,
                    "selected_x_ratio": selected_x_ratio,
                    "oracle_ratio": oracle_ratio,
                    "oracle_x_ratio": oracle_x_ratio,
                    "gt_route": gt_route,
                    "gt_safety": gt_safe,
                    "gt_smooth": gt_smooth,
                    "argmax_progress": arg_prog,
                    "selected_progress": float(prog[selected]),
                    "oracle_progress": float(prog[oracle]),
                    "selected_route": float(rpen[selected]),
                    "selected_safety": float(spen[selected]),
                    "oracle_route": float(rpen[oracle]),
                    "oracle_safety": float(spen[oracle]),
                })
        sample_offset += target.shape[0]

    worst_cases.sort(key=lambda x: (x["oracle_ratio"] - x["selected_ratio"]), reverse=True)
    result = {
        "config": vars(args),
        "primitive_stats": primitive_stats,
        "num_samples_checked": int(len(val_idx)),
        "moving_safe_gt_samples": int(moving_gt),
        "gt_progress": summarize("gt_progress_m", gt_progress_values),
        "gt_final_x": summarize("gt_final_x_m", gt_final_x_values),
        "argmax_progress_ratio_to_gt": summarize("argmax_ratio", argmax_ratios),
        "argmax_final_x_ratio_to_gt": summarize("argmax_x_ratio", argmax_x_ratios),
        "selected_progress_ratio_to_gt": summarize("selected_ratio", selected_ratios),
        "selected_final_x_ratio_to_gt": summarize("selected_x_ratio", selected_x_ratios),
        "oracle_progress_ratio_to_gt": summarize("oracle_ratio", oracle_ratios),
        "oracle_final_x_ratio_to_gt": summarize("oracle_x_ratio", oracle_x_ratios),
        "gt_token_rank_first_n": {
            "top5": float(np.mean(gt_rank_top5)) if gt_rank_top5 else 0.0,
            "top32": float(np.mean(gt_rank_top32)) if gt_rank_top32 else 0.0,
            "top64": float(np.mean(gt_rank_top64)) if gt_rank_top64 else 0.0,
        },
        "counts": {
            "argmax_low_ratio": int(argmax_low),
            "top_pool_has_good_ratio": int(top_pool_has_good),
            "top_pool_misses_good_ratio": int(top_pool_misses_good),
            "selected_misses_oracle": int(selected_misses_oracle),
        },
        "worst_argmax_low_cases": worst_cases[:20],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n[vocab primitive]")
    print(json.dumps(primitive_stats, indent=2))
    print("\n[oracle summary]")
    for key in [
        "gt_progress",
        "gt_final_x",
        "argmax_progress_ratio_to_gt",
        "argmax_final_x_ratio_to_gt",
        "selected_progress_ratio_to_gt",
        "selected_final_x_ratio_to_gt",
        "oracle_progress_ratio_to_gt",
        "oracle_final_x_ratio_to_gt",
    ]:
        print(json.dumps(result[key], indent=2))
    print("\n[gt token rank in predictor logits, first N]")
    print(json.dumps(result["gt_token_rank_first_n"], indent=2))
    print("\n[counts]")
    print(json.dumps(result["counts"], indent=2))
    print(f"\n[save] {out_path}")


if __name__ == "__main__":
    main()
