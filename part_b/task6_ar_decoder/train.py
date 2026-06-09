"""
Train Task6 autoregressive token decoder.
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
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from part_b.task4_dp_encoder.model import EncoderConfig
from part_b.task4_dp_encoder.train import (
    FullSceneDataset,
    build_class_weights,
    cleanup_distributed,
    decoded_token_metrics,
    load_token_segments,
    setup_distributed,
    topk_accuracy,
    weighted_focal_token_loss,
)
from part_b.task6_ar_decoder.model import DPARTokenModel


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


def build_model(args, cache, device):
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
    return DPARTokenModel(
        cfg=cfg,
        state_dim=cache["states"].shape[1],
        lane_f=cache["lanes"].shape[-1],
        k_tokens=cache["tokens"].shape[1],
        vocab_size=cache["vocab_size"],
        num_attn_layers=args.num_attn_layers,
        decoder_layers=args.decoder_layers,
        dropout=args.dropout,
        decoder_type=args.decoder_type,
        use_segment_embedding=args.use_segment_embedding,
        use_roll_state=args.use_roll_state,
        smart_context_every_step=args.smart_context_every_step,
    ).to(device)


def scheduled_prefix_corrupt_prob(args, ep: int) -> float:
    if args.prefix_corrupt_prob <= 0:
        return 0.0
    if args.prefix_corrupt_warmup <= 0:
        return args.prefix_corrupt_prob
    scale = min(1.0, float(ep + 1) / float(args.prefix_corrupt_warmup))
    return args.prefix_corrupt_prob * scale


@torch.no_grad()
def make_prefix_training_inputs(model, batch, target, corrupt_prob: float,
                                hist_drop_prob: float):
    owner = model.module if isinstance(model, DDP) else model
    prev = owner.make_teacher_forcing_inputs(target)
    if corrupt_prob <= 0 and hist_drop_prob <= 0:
        return prev

    prev = prev.clone()
    if corrupt_prob > 0:
        logits = model(batch, target_tokens=target)
        pred = logits.argmax(-1)
        mask = torch.rand(prev[:, 1:].shape, device=prev.device) < corrupt_prob
        prev_tail = prev[:, 1:]
        prev_tail[mask] = pred[:, :-1][mask]
    if hist_drop_prob > 0:
        mask = torch.rand(prev[:, 1:].shape, device=prev.device) < hist_drop_prob
        prev_tail = prev[:, 1:]
        prev_tail[mask] = owner.bos_id
    return prev


def requires_token_segments(args) -> bool:
    return (
        args.decoder_type == "smart_gru"
        or args.use_segment_embedding
        or args.use_roll_state
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default="part_b/task6_ar_decoder/runs/default")
    p.add_argument("--tokenizer_ckpt", default=None,
                   help="Optional; enables decoded ADE/FDE metrics during training.")
    p.add_argument("--hidden_dim", type=int, default=192)
    p.add_argument("--num_heads", type=int, default=6)
    p.add_argument("--encoder_depth", type=int, default=3)
    p.add_argument("--num_attn_layers", type=int, default=2)
    p.add_argument("--decoder_layers", type=int, default=4)
    p.add_argument("--decoder_type", choices=["transformer", "smart_gru"],
                   default="transformer")
    p.add_argument("--smart_context_every_step", action="store_true",
                   help="For smart_gru, inject scene context into every recurrent step.")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--class_balance_beta", type=float, default=0.0)
    p.add_argument("--class_weight_max", type=float, default=5.0)
    p.add_argument("--focal_gamma", type=float, default=0.0)
    p.add_argument("--use_segment_embedding", action="store_true",
                   help="Embed decoded token segment geometry in addition to token ids.")
    p.add_argument("--use_roll_state", action="store_true",
                   help="Condition each AR step on pose/speed/yaw-rate rolled out from previous tokens.")
    p.add_argument("--prefix_corrupt_prob", type=float, default=0.0,
                   help="Final probability of replacing a teacher-forced prefix token with model prediction.")
    p.add_argument("--prefix_corrupt_warmup", type=int, default=5,
                   help="Linearly warm prefix corruption over this many epochs.")
    p.add_argument("--hist_drop_prob", type=float, default=0.0,
                   help="SMART-style probability of hiding teacher-forced historical prefix tokens.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    is_ddp, rank, local_rank, world_size, device = setup_distributed(args)
    is_main = rank == 0
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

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
        print(f"[load] {args.cache}")
    cache = load_cache(args.cache)
    M = len(cache["states"])
    if is_main:
        print(f"[data] M={M}, vocab={cache['vocab_size']}, tokens={cache['tokens'].shape}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(M)
    n_val = int(M * args.val_ratio)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    class_weights_np = build_class_weights(
        cache["tokens"][train_idx],
        cache["vocab_size"],
        args.class_balance_beta,
        args.class_weight_max,
    )
    class_weights = None
    if class_weights_np is not None:
        class_weights = torch.from_numpy(class_weights_np).float().to(device)
        if is_main:
            seen = class_weights_np[class_weights_np > 0]
            print("[loss] class-balanced focal "
                  f"beta={args.class_balance_beta} gamma={args.focal_gamma} "
                  f"weight_med={np.median(seen):.3f} weight_max={seen.max():.3f}")
    elif is_main:
        print(f"[loss] CE focal_gamma={args.focal_gamma}")

    token_segments = None
    if args.tokenizer_ckpt:
        token_segments = load_token_segments(args.tokenizer_ckpt, device)
        if token_segments.shape[0] != cache["vocab_size"]:
            raise SystemExit("tokenizer vocab size does not match cache vocab_size")
        if is_main:
            print(f"[metrics] decoded ADE/FDE enabled token_segments={tuple(token_segments.shape)}")
    elif requires_token_segments(args):
        raise SystemExit("SMART/geometry decoder options require --tokenizer_ckpt")

    train_ds = FullSceneDataset(
        train_idx,
        cache["states"], cache["nbrs"], cache["static"], cache["lanes"],
        cache["lsl"], cache["lhsl"], cache["route"], cache["route_valid"],
        cache["tokens"],
    )
    val_ds = FullSceneDataset(
        val_idx,
        cache["states"], cache["nbrs"], cache["static"], cache["lanes"],
        cache["lsl"], cache["lhsl"], cache["route"], cache["route_valid"],
        cache["tokens"],
    )
    train_sampler = DistributedSampler(
        train_ds, num_replicas=world_size, rank=rank,
        shuffle=True, drop_last=True,
    ) if is_ddp else None
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=True,
    )
    val_dl = None
    if is_main:
        val_dl = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

    model = build_model(args, cache, device)
    n_param = sum(p.numel() for p in model.parameters()) / 1e6
    if is_main:
        print(f"[model] DPARTokenModel params={n_param:.2f}M")
    sub = train_idx[:min(8000, len(train_idx))]
    model.fit_input_stats(
        torch.from_numpy(cache["states"][sub]).float().to(device),
        torch.from_numpy(cache["route"][sub]).float().to(device),
        torch.from_numpy(cache["route_valid"][sub]).float().to(device),
    )
    if requires_token_segments(args):
        model.set_token_segments(token_segments)
        if is_main:
            print("[model] token segment geometry enabled")
    if is_ddp:
        ddp_kwargs = {}
        if args.device == "cuda":
            ddp_kwargs["device_ids"] = [local_rank]
            ddp_kwargs["output_device"] = local_rank
        model = DDP(model, **ddp_kwargs)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    log_f = open(out / "log.txt", "w", encoding="utf-8") if is_main else None

    def log(msg):
        if is_main:
            print(msg)
            log_f.write(msg + "\n")
            log_f.flush()

    log(f"args: {vars(args)}")
    best_val = float("inf")
    for ep in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(ep)
        model.train()
        t0 = time.time()
        corrupt_prob = scheduled_prefix_corrupt_prob(args, ep)
        totals = torch.zeros(6, dtype=torch.float64, device=device)
        for batch in train_dl:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            target = batch.pop("tokens")
            if corrupt_prob > 0 or args.hist_drop_prob > 0:
                prev = make_prefix_training_inputs(
                    model, batch, target, corrupt_prob, args.hist_drop_prob)
                logits = model(batch, prev_tokens=prev)
            else:
                logits = model(batch, target_tokens=target)
            loss = weighted_focal_token_loss(
                logits, target, class_weights, args.focal_gamma)
            pred = logits.argmax(-1)
            ade, fde = decoded_token_metrics(pred, target, token_segments)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            B = target.size(0)
            totals += torch.tensor([
                loss.item() * B,
                topk_accuracy(logits, target, 1) * B,
                ade.item() * B,
                fde.item() * B,
                B,
                0.0,
            ], dtype=torch.float64, device=device)
        sched.step()
        if is_ddp:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        train_loss = float(totals[0] / totals[4])
        train_acc = float(totals[1] / totals[4])
        train_ade = float(totals[2] / totals[4])
        train_fde = float(totals[3] / totals[4])

        if is_main:
            eval_model = model.module if is_ddp else model
            eval_model.eval()
            v_loss, v_acc, v_ade, v_fde, v_n = 0.0, 0.0, 0.0, 0.0, 0
            with torch.no_grad():
                for batch in val_dl:
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    target = batch.pop("tokens")
                    logits = eval_model(batch, target_tokens=target)
                    loss = weighted_focal_token_loss(
                        logits, target, class_weights, args.focal_gamma)
                    pred = logits.argmax(-1)
                    ade, fde = decoded_token_metrics(pred, target, token_segments)
                    B = target.size(0)
                    v_loss += loss.item() * B
                    v_acc += topk_accuracy(logits, target, 1) * B
                    v_ade += ade.item() * B
                    v_fde += fde.item() * B
                    v_n += B
            val_loss = v_loss / v_n
            log(f"ep {ep:03d} | "
                f"train_loss={train_loss:.4f} acc1={train_acc:.3f} "
                f"ade={train_ade:.3f} fde={train_fde:.3f} | "
                f"val_loss={val_loss:.4f} tf_acc1={v_acc / v_n:.3f} "
                f"tf_ade={v_ade / v_n:.3f} tf_fde={v_fde / v_n:.3f} | "
                f"prefix_p={corrupt_prob:.3f} hist_drop={args.hist_drop_prob:.3f} | "
                f"t={time.time() - t0:.1f}s")
            if val_loss < best_val:
                best_val = val_loss
                torch.save({
                    "state_dict": eval_model.state_dict(),
                    "args": vars(args),
                    "vocab_size": cache["vocab_size"],
                }, out / "best.pt")
        if is_ddp:
            dist.barrier()

    if is_main:
        log(f"[done] best_val_loss={best_val:.4f}")
        log_f.close()
    cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()
