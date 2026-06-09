"""
Train/evaluate a learned selector for Task7 token-latent flow candidates.

The flow model and tokenizer stay frozen.  The scorer sees scene context,
candidate token latents, and no-GT trajectory/route features, then ranks the
generated candidates.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from part_b.task4_dp_encoder.train import cleanup_distributed, setup_distributed
from part_b.task7_token_flow.train import (
    _maybe_autocast,
    _route_kinematic_selector_scores,
    build_model,
    decode_latents,
    generate_latents_for_steps_from_scene,
    load_cache,
    load_vq_tokenizer,
    make_dataset,
    token_segments_from_tokenizer,
)
from segments import decode_to_trajectory_torch


class CandidateScorer(nn.Module):
    def __init__(
        self,
        scene_dim: int,
        latent_dim: int,
        feature_dim: int,
        k_tokens: int = 16,
        hidden: int = 192,
        num_heads: int = 6,
        layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.k_tokens = k_tokens
        self.latent_in = nn.Linear(latent_dim, hidden)
        self.future_pos = nn.Parameter(torch.randn(k_tokens, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=num_heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.latent_encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.scene_proj = nn.Sequential(
            nn.LayerNorm(scene_dim),
            nn.Linear(scene_dim, hidden),
            nn.GELU(),
        )
        self.feature_proj = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 3),
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        scene_ctx: torch.Tensor,
        cand_latents: torch.Tensor,
        cand_features: torch.Tensor,
    ) -> torch.Tensor:
        B, N, K, _ = cand_latents.shape
        if K != self.k_tokens:
            raise ValueError(f"expected {self.k_tokens} tokens, got {K}")

        x = self.latent_in(cand_latents.reshape(B * N, K, -1))
        x = x + self.future_pos.unsqueeze(0)
        x = self.latent_encoder(x).mean(dim=1).reshape(B, N, -1)

        scene = self.scene_proj(scene_ctx).unsqueeze(1).expand(-1, N, -1)
        feat = self.feature_proj(cand_features)
        return self.head(torch.cat([scene, x, feat], dim=-1)).squeeze(-1)


def _trajectory_features(batch: dict, cand_traj: torch.Tensor) -> torch.Tensor:
    """No-GT features for candidate scoring. cand_traj is (B, N, T, 3)."""
    B, N, T, _ = cand_traj.shape
    xy = cand_traj[..., :2].float()
    prev_xy = xy.new_zeros(B, N, 1, 2)
    dxy = torch.diff(torch.cat([prev_xy, xy], dim=-2), dim=-2)
    step_dist = torch.linalg.norm(dxy, dim=-1)
    speed = step_dist / 0.1
    accel = torch.diff(speed, dim=-1) / 0.1 if T > 1 else speed.new_zeros(B, N, 0)
    heading = cand_traj[..., 2].float()
    raw_dh = torch.diff(heading, dim=-1)
    yaw_rate = torch.atan2(torch.sin(raw_dh), torch.cos(raw_dh)) / 0.1

    route_score, route_parts = _route_kinematic_selector_scores(
        batch, cand_traj.permute(1, 0, 2, 3).unsqueeze(0))
    route_score = route_score.squeeze(0).transpose(0, 1)
    route_parts = {
        key: value.squeeze(0).transpose(0, 1)
        for key, value in route_parts.items()
    }

    features = [
        xy[..., -1, 0],
        xy[..., -1, 1],
        step_dist.sum(dim=-1),
        speed.mean(dim=-1),
        speed.amax(dim=-1),
        accel.abs().mean(dim=-1) if accel.numel() else speed.new_zeros(B, N),
        yaw_rate.abs().mean(dim=-1) if yaw_rate.numel() else speed.new_zeros(B, N),
        yaw_rate.abs().amax(dim=-1) if yaw_rate.numel() else speed.new_zeros(B, N),
        route_score,
        route_parts["progress"],
        route_parts["route_penalty"],
        route_parts["smooth_penalty"],
        route_parts["reverse_penalty"],
    ]
    return torch.stack(features, dim=-1)


@torch.no_grad()
def generate_candidates(
    flow_model,
    tok,
    token_segments,
    batch: dict,
    target: torch.Tensor,
    *,
    sample_step: int,
    num_samples: int,
    sample_chunk_size: int,
    flow_objective: str,
    amp: bool,
    device: str,
):
    codebook = tok.quantizer.codebook.detach()
    all_latents, all_traj, all_ade, all_fde = [], [], [], []
    gt_segments = token_segments[target].float()
    gt_traj = decode_to_trajectory_torch(gt_segments)
    with _maybe_autocast(device, amp):
        ego_ctx, kv, kpm = flow_model.encode_scene(batch)
        scene_ctx = flow_model.context_from_scene(ego_ctx, kv, kpm)
        scene_cache = (scene_ctx, kv, kpm)

    for start in range(0, num_samples, sample_chunk_size):
        cur_samples = min(sample_chunk_size, num_samples - start)
        with _maybe_autocast(device, amp):
            pred_by_steps = generate_latents_for_steps_from_scene(
                flow_model,
                scene_cache,
                [sample_step],
                codebook.shape[-1],
                device,
                num_samples=cur_samples,
                flow_objective=flow_objective,
            )
            latents = pred_by_steps[int(sample_step)].float()       # (C, B, K, D)
            C, B, K, D = latents.shape
            pred_segments = decode_latents(
                tok, latents.reshape(C * B, K, D)).float()
        pred_traj = decode_to_trajectory_torch(pred_segments).reshape(C, B, -1, 3)
        dist = torch.linalg.norm(
            pred_traj[..., :2] - gt_traj.unsqueeze(0)[..., :2], dim=-1)
        all_latents.append(latents.permute(1, 0, 2, 3).contiguous())
        all_traj.append(pred_traj.permute(1, 0, 2, 3).contiguous())
        all_ade.append(dist.mean(dim=-1).transpose(0, 1).contiguous())
        all_fde.append(dist[..., -1].transpose(0, 1).contiguous())

    return {
        "scene_ctx": scene_ctx.float(),
        "latents": torch.cat(all_latents, dim=1),
        "traj": torch.cat(all_traj, dim=1),
        "ade": torch.cat(all_ade, dim=1),
        "fde": torch.cat(all_fde, dim=1),
    }


def _select(values: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return values.gather(1, idx[:, None]).squeeze(1)


def _batch_stats(scores, ade, fde, label, fde_weight: float = 0.1):
    pred = scores.argmax(dim=1)
    first_ade, first_fde = ade[:, 0], fde[:, 0]
    selected_ade, selected_fde = _select(ade, pred), _select(fde, pred)
    oracle_ade, oracle_idx = ade.min(dim=1)
    oracle_fde = _select(fde, oracle_idx)
    label_cost = _select(ade, label) + float(fde_weight) * _select(fde, label)
    pred_cost = selected_ade + float(fde_weight) * selected_fde
    return torch.stack([
        first_ade.mean(),
        first_fde.mean(),
        selected_ade.mean(),
        selected_fde.mean(),
        oracle_ade.mean(),
        oracle_fde.mean(),
        (pred == label).float().mean(),
        pred_cost.mean(),
        label_cost.mean(),
        torch.as_tensor(float(ade.shape[0]), device=ade.device),
    ])


def _reduce_totals(totals: torch.Tensor, is_ddp: bool):
    if is_ddp:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    return totals


def run_scorer_eval(
    scorer,
    flow_model,
    tok,
    token_segments,
    dl,
    device,
    *,
    sample_steps,
    num_samples,
    sample_chunk_size,
    flow_objective,
    fde_weight,
    amp,
    max_batches=0,
    reduce_distributed=False,
):
    scorer.eval()
    flow_model.eval()
    results = {}
    with torch.inference_mode():
        for step in sample_steps:
            totals = torch.zeros(10, dtype=torch.float64, device=device)
            for batch_i, batch in enumerate(dl):
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                target = batch.pop("tokens")
                cand = generate_candidates(
                    flow_model, tok, token_segments, batch, target,
                    sample_step=int(step),
                    num_samples=num_samples,
                    sample_chunk_size=sample_chunk_size,
                    flow_objective=flow_objective,
                    amp=amp,
                    device=device,
                )
                features = _trajectory_features(batch, cand["traj"]).float()
                scores = scorer(cand["scene_ctx"], cand["latents"].float(), features)
                label = (cand["ade"] + float(fde_weight) * cand["fde"]).argmin(dim=1)
                stats = _batch_stats(
                    scores, cand["ade"], cand["fde"], label, fde_weight).double()
                stats[:9] *= stats[9]
                totals += stats
                if max_batches > 0 and batch_i + 1 >= max_batches:
                    break
            totals = _reduce_totals(totals, reduce_distributed)
            n = totals[9].clamp_min(1.0)
            results[str(step)] = {
                "ade_m": float(totals[0] / n),
                "fde_m": float(totals[1] / n),
                "learned_selected_ade_m": float(totals[2] / n),
                "learned_selected_fde_m": float(totals[3] / n),
                "oracle_ade_m": float(totals[4] / n),
                "oracle_fde_at_minade_m": float(totals[5] / n),
                "selector_top1_acc": float(totals[6] / n),
                "learned_selected_key": float(totals[7] / n),
                "label_key": float(totals[8] / n),
                "num_samples": int(num_samples),
                "sample_chunk_size": int(sample_chunk_size),
                "flow_objective": flow_objective,
                "n": int(totals[9].item()),
            }
    return results


def _build_frozen_flow(args, cache, device):
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    flow_args = argparse.Namespace(**ckpt["args"])
    flow_objective = args.flow_objective or getattr(flow_args, "flow_objective", "velocity")
    tok, _ = load_vq_tokenizer(args.tokenizer_ckpt, device)
    codebook = tok.quantizer.codebook.detach()
    flow_model = build_model(flow_args, cache, codebook.shape[-1], device)
    flow_model.load_state_dict(ckpt["state_dict"])
    flow_model.eval()
    for p in flow_model.parameters():
        p.requires_grad_(False)
    token_segments = token_segments_from_tokenizer(tok)
    return flow_model, tok, token_segments, flow_args, flow_objective


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--ckpt", required=True, help="Frozen Task7 flow checkpoint.")
    p.add_argument("--tokenizer_ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scorer_ckpt", default=None)
    p.add_argument("--mode", choices=("train", "eval"), default="train")
    p.add_argument("--sample_steps", default="8")
    p.add_argument("--num_samples", type=int, default=8)
    p.add_argument("--sample_chunk_size", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--hidden_dim", type=int, default=192)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--fde_weight", type=float, default=0.1)
    p.add_argument("--val_ratio", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--max_train_samples", type=int, default=0)
    p.add_argument("--max_val_samples", type=int, default=0)
    p.add_argument("--eval_batches", type=int, default=0)
    p.add_argument("--flow_objective", choices=("velocity", "clean"), default=None)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    is_ddp, rank, local_rank, world_size, device = setup_distributed(args)
    is_main = rank == 0

    cache = load_cache(args.cache)
    flow_model, tok, token_segments, flow_args, flow_objective = _build_frozen_flow(
        args, cache, device)
    seed = int(args.seed if args.seed is not None else getattr(flow_args, "seed", 0))
    val_ratio = float(args.val_ratio if args.val_ratio is not None else getattr(flow_args, "val_ratio", 0.1))
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)

    M = len(cache["states"])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(M)
    n_val = int(M * val_ratio)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    if args.max_train_samples > 0:
        train_idx = train_idx[:args.max_train_samples]
    if args.max_val_samples > 0:
        val_idx = val_idx[:args.max_val_samples]

    train_ds = make_dataset(cache, train_idx)
    val_ds = make_dataset(cache, val_idx)
    train_sampler = DistributedSampler(
        train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True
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
    val_idx_rank = val_idx[rank::world_size] if is_ddp else val_idx
    val_dl = DataLoader(
        make_dataset(cache, val_idx_rank),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=str(device).startswith("cuda"),
    )
    sample_steps = [int(x) for x in args.sample_steps.split(",") if x.strip()]
    if not sample_steps:
        raise SystemExit("--sample_steps must contain at least one positive integer")

    scorer_state = None
    if args.scorer_ckpt:
        scorer_state = torch.load(args.scorer_ckpt, map_location=device, weights_only=False)
        saved_args = scorer_state.get("args", {})
        if args.mode == "eval":
            args.hidden_dim = int(saved_args.get("hidden_dim", args.hidden_dim))
            args.layers = int(saved_args.get("layers", args.layers))
            args.dropout = float(saved_args.get("dropout", args.dropout))

    with torch.no_grad():
        sample_batch = next(iter(DataLoader(val_ds, batch_size=1, shuffle=False)))
        sample_batch = {k: v.to(device) for k, v in sample_batch.items()}
        sample_batch.pop("tokens")
        scene_dim = int(flow_model.encode_context(sample_batch).shape[-1])
    feature_dim = 13
    latent_dim = int(tok.quantizer.codebook.shape[-1])
    scorer = CandidateScorer(
        scene_dim=scene_dim,
        latent_dim=latent_dim,
        feature_dim=feature_dim,
        k_tokens=cache["tokens"].shape[1],
        hidden=args.hidden_dim,
        num_heads=getattr(flow_args, "num_heads", 6),
        layers=args.layers,
        dropout=args.dropout,
    ).to(device)

    if scorer_state is not None:
        scorer.load_state_dict(scorer_state["state_dict"])
    if is_ddp:
        ddp_kwargs = {}
        if args.device == "cuda":
            ddp_kwargs["device_ids"] = [local_rank]
            ddp_kwargs["output_device"] = local_rank
        scorer = DDP(scorer, **ddp_kwargs)

    out = Path(args.out)
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
        run_args = vars(args).copy()
        run_args.update({
            "world_size": world_size,
            "runtime_device": device,
            "flow_objective": flow_objective,
            "val_ratio_used": val_ratio,
            "seed_used": seed,
        })
        (out / "args.json").write_text(json.dumps(run_args, indent=2))
    if args.mode == "eval":
        results = run_scorer_eval(
            scorer.module if hasattr(scorer, "module") else scorer,
            flow_model, tok, token_segments, val_dl, device,
            sample_steps=sample_steps,
            num_samples=args.num_samples,
            sample_chunk_size=args.sample_chunk_size,
            flow_objective=flow_objective,
            fde_weight=args.fde_weight,
            amp=args.amp,
            max_batches=args.eval_batches,
            reduce_distributed=is_ddp,
        )
        if is_main:
            (out / "eval_results.json").write_text(json.dumps(results, indent=2))
            print(json.dumps(results, indent=2))
        cleanup_distributed(is_ddp)
        return

    opt = torch.optim.AdamW(
        scorer.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_key = float("inf")
    log_f = open(out / "log.txt", "w", encoding="utf-8") if is_main else None

    def log(msg):
        if is_main:
            print(msg)
            log_f.write(msg + "\n")
            log_f.flush()

    if is_main:
        n_param = sum(p.numel() for p in (scorer.module if hasattr(scorer, "module") else scorer).parameters()) / 1e6
        print(f"[dist] ddp={is_ddp} world_size={world_size} device={device}")
        print(f"[data] train={len(train_idx)} val={len(val_idx)}")
        print(f"[scorer] params={n_param:.2f}M samples={args.num_samples} steps={sample_steps}")

    for ep in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(ep)
        scorer.train()
        t0 = time.time()
        totals = torch.zeros(11, dtype=torch.float64, device=device)
        for batch in train_dl:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            target = batch.pop("tokens")
            step_idx = int(torch.randint(len(sample_steps), (1,), device=device).item())
            sample_step = sample_steps[step_idx]
            cand = generate_candidates(
                flow_model, tok, token_segments, batch, target,
                sample_step=sample_step,
                num_samples=args.num_samples,
                sample_chunk_size=args.sample_chunk_size,
                flow_objective=flow_objective,
                amp=args.amp,
                device=device,
            )
            with torch.no_grad():
                features = _trajectory_features(batch, cand["traj"]).float()
                label = (cand["ade"] + args.fde_weight * cand["fde"]).argmin(dim=1)

            scores = scorer(cand["scene_ctx"], cand["latents"].float(), features)
            loss = F.cross_entropy(scores, label)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
            opt.step()

            stats = _batch_stats(
                scores.detach(), cand["ade"], cand["fde"], label, args.fde_weight).double()
            B = target.shape[0]
            totals[0] += loss.detach().double() * B
            totals[1:10] += stats[:9] * B
            totals[10] += B

        if is_ddp:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        n = totals[10].clamp_min(1.0)

        eval_results = run_scorer_eval(
            scorer.module if hasattr(scorer, "module") else scorer,
            flow_model, tok, token_segments, val_dl, device,
            sample_steps=sample_steps,
            num_samples=args.num_samples,
            sample_chunk_size=args.sample_chunk_size,
            flow_objective=flow_objective,
            fde_weight=args.fde_weight,
            amp=args.amp,
            max_batches=args.eval_batches,
            reduce_distributed=is_ddp,
        )
        primary = eval_results[str(sample_steps[-1])]
        val_key = primary["learned_selected_ade_m"] + 0.1 * primary["learned_selected_fde_m"]
        log(
            f"ep {ep:03d} | loss={float(totals[0] / n):.4f} "
            f"train_selected={float(totals[3] / n):.3f}/{float(totals[4] / n):.3f} "
            f"train_oracle={float(totals[5] / n):.3f}/{float(totals[6] / n):.3f} "
            f"top1={float(totals[7] / n):.3f} | "
            f"eval={json.dumps(eval_results)} | t={time.time() - t0:.1f}s"
        )
        if is_main and val_key < best_key:
            best_key = val_key
            eval_scorer = scorer.module if hasattr(scorer, "module") else scorer
            torch.save({
                "state_dict": eval_scorer.state_dict(),
                "args": vars(args),
                "flow_args": vars(flow_args),
                "flow_ckpt": args.ckpt,
                "tokenizer_ckpt": args.tokenizer_ckpt,
                "scene_dim": scene_dim,
                "latent_dim": latent_dim,
                "feature_dim": feature_dim,
            }, out / "best.pt")
            (out / "eval_results.json").write_text(json.dumps(eval_results, indent=2))
        if is_ddp:
            dist.barrier()

    if is_main:
        log(f"[done] best_key={best_key:.4f}")
        log_f.close()
    cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()
