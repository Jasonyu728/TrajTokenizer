"""
Evaluate a Task7 token-latent flow checkpoint with several sampling budgets.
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
from torch.utils.data import DataLoader

from part_b.task4_dp_encoder.train import cleanup_distributed, setup_distributed
from part_b.task7_token_flow.train import (
    build_model,
    load_cache,
    load_vq_tokenizer,
    make_dataset,
    run_eval,
    token_segments_from_tokenizer,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tokenizer_ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sample_steps", default="1,2,4,8")
    p.add_argument("--val_ratio", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--num_samples", type=int, default=1)
    p.add_argument("--sample_chunk_size", type=int, default=1)
    p.add_argument("--selector", choices=("route", "first"), default="route")
    p.add_argument("--selector_progress_weight", type=float, default=0.10)
    p.add_argument("--selector_route_weight", type=float, default=1.00)
    p.add_argument("--selector_smooth_weight", type=float, default=0.05)
    p.add_argument("--selector_speed_weight", type=float, default=0.10)
    p.add_argument("--selector_reverse_weight", type=float, default=0.50)
    p.add_argument("--flow_objective", choices=("velocity", "clean"), default=None)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    is_ddp, rank, local_rank, world_size, device = setup_distributed(args)
    is_main = rank == 0

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        candidates = sorted(Path("part_b/task7_token_flow/runs").glob("*/best.pt"))
        hint = ""
        if candidates:
            hint = "\nAvailable checkpoints:\n" + "\n".join(f"  {p}" for p in candidates)
        raise SystemExit(f"checkpoint not found: {ckpt_path}{hint}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    train_args = argparse.Namespace(**ckpt["args"])
    if args.val_ratio is not None:
        train_args.val_ratio = args.val_ratio
    if args.seed is not None:
        train_args.seed = args.seed
    flow_objective = args.flow_objective or getattr(train_args, "flow_objective", "clean")
    torch.manual_seed(train_args.seed + rank)
    np.random.seed(train_args.seed + rank)

    cache = load_cache(args.cache)
    tok, _ = load_vq_tokenizer(args.tokenizer_ckpt, device)
    token_segments = token_segments_from_tokenizer(tok)
    codebook = tok.quantizer.codebook
    model = build_model(train_args, cache, codebook.shape[-1], device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    M = len(cache["states"])
    rng = np.random.default_rng(train_args.seed)
    perm = rng.permutation(M)
    n_val = int(M * train_args.val_ratio)
    val_idx = perm[:n_val]
    if args.max_samples > 0:
        val_idx = val_idx[:args.max_samples]
    total_eval_samples = len(val_idx)
    if is_ddp:
        val_idx = val_idx[rank::world_size]
    if is_main:
        print(
            f"[dist] ddp={is_ddp} world_size={world_size} device={device} "
            f"total_eval={total_eval_samples}"
        )
    dl = DataLoader(
        make_dataset(cache, val_idx),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=str(device).startswith("cuda"),
    )

    steps_list = [int(x) for x in args.sample_steps.split(",") if x.strip()]
    t0 = time.time()
    results = run_eval(
        model, tok, token_segments, dl, device, steps_list, amp=args.amp,
        num_samples=args.num_samples,
        flow_objective=flow_objective,
        sample_chunk_size=args.sample_chunk_size,
        selector=args.selector,
        selector_progress_weight=args.selector_progress_weight,
        selector_route_weight=args.selector_route_weight,
        selector_smooth_weight=args.selector_smooth_weight,
        selector_speed_weight=args.selector_speed_weight,
        selector_reverse_weight=args.selector_reverse_weight,
        reduce_distributed=is_ddp)
    if is_main:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(json.dumps(results, indent=2))
        print(
            f"[eval] steps={steps_list} samples={args.num_samples} "
            f"chunk={args.sample_chunk_size} "
            f"objective={flow_objective} selector={args.selector} "
            f"amp={args.amp} t={time.time() - t0:.1f}s"
        )
        print(f"[save] {out_path}")
    cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()
