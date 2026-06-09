"""
Task 4 训练脚本：DP encoder + token head 预测 ego 未来 16 个 token。

输入字段从 part_b/cache/dataset.npz 读取（必须包含 static/lanes_speed_limit/...）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from models import build_torch_tokenizer
from part_b.task4_dp_encoder.model import DPTokenHeadModel, EncoderConfig
from segments import decode_to_trajectory_torch


class FullSceneDataset(Dataset):
    """提供 DP encoder + token head 所需的全部字段。"""

    def __init__(self, idx, states, nbrs, static, lanes, lsl, lhsl,
                 route, route_valid, tokens):
        self.idx = idx
        self.states = states; self.nbrs = nbrs; self.static = static
        self.lanes = lanes; self.lsl = lsl; self.lhsl = lhsl
        self.route = route; self.route_valid = route_valid
        self.tokens = tokens

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        k = self.idx[i]
        return {
            "ego_current_state":     self.states[k],
            "neighbor_agents_past":  self.nbrs[k],
            "static_objects":        self.static[k],
            "lanes":                 self.lanes[k],
            "lanes_speed_limit":     self.lsl[k],
            "lanes_has_speed_limit": self.lhsl[k],
            "route":                 self.route[k],
            "route_valid":           self.route_valid[k],
            "tokens":                self.tokens[k],
        }


def topk_accuracy(logits, target, k=1):
    topk = logits.topk(k, dim=-1).indices
    correct = (topk == target.unsqueeze(-1)).any(-1).float()
    return float(correct.mean())


def build_class_weights(tokens, vocab_size, beta, max_weight):
    if beta <= 0:
        return None

    counts = np.bincount(tokens.reshape(-1), minlength=vocab_size).astype(np.float64)
    weights = np.zeros(vocab_size, dtype=np.float32)
    seen = counts > 0
    weights[seen] = (1.0 - beta) / (1.0 - np.power(beta, counts[seen]))

    sample_mean = float((weights * counts).sum() / counts.sum())
    weights = weights / max(sample_mean, 1e-12)
    weights = np.minimum(weights, max_weight)

    sample_mean = float((weights * counts).sum() / counts.sum())
    weights = weights / max(sample_mean, 1e-12)
    return weights.astype(np.float32)


def weighted_focal_token_loss(logits, target, class_weights=None,
                              focal_gamma=0.0):
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_target = target.reshape(-1)
    log_probs = F.log_softmax(flat_logits, dim=-1)
    log_pt = log_probs.gather(1, flat_target[:, None]).squeeze(1)
    loss = -log_pt

    if focal_gamma > 0:
        pt = log_pt.exp()
        loss = loss * (1.0 - pt).pow(focal_gamma)

    if class_weights is None:
        return loss.mean()

    weights = class_weights[flat_target]
    return (loss * weights).sum() / weights.sum().clamp_min(1e-6)


def load_token_segments(tokenizer_ckpt, device):
    ckpt = torch.load(tokenizer_ckpt, map_location="cpu", weights_only=False)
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

    if not hasattr(tok, "quantizer") or not hasattr(tok.quantizer, "codebook"):
        raise NotImplementedError("trajectory loss currently supports VQ-VAE-style tokenizers")

    with torch.no_grad():
        codebook = tok.quantizer.codebook
        seg_norm = tok.decoder(codebook)
        token_segments = seg_norm * tok.in_std + tok.in_mean
    return token_segments.detach()


def trajectory_aux_loss(logits, target, token_segments,
                        ade_weight=0.0, fde_weight=0.0):
    if token_segments is None or (ade_weight <= 0 and fde_weight <= 0):
        z = logits.new_zeros(())
        return z, z, z

    probs = torch.softmax(logits, dim=-1)
    pred_segments = torch.matmul(probs, token_segments)       # (B, K, 15)
    gt_segments = token_segments[target]                     # (B, K, 15)

    pred_traj = decode_to_trajectory_torch(pred_segments)
    gt_traj = decode_to_trajectory_torch(gt_segments)
    dist = torch.linalg.norm(pred_traj[..., :2] - gt_traj[..., :2], dim=-1)
    ade = dist.mean()
    fde = dist[:, -1].mean()
    loss = ade_weight * ade + fde_weight * fde
    return loss, ade.detach(), fde.detach()


def decoded_token_metrics(token_ids, target, token_segments):
    if token_segments is None:
        z = target.new_zeros((), dtype=torch.float32)
        return z, z

    pred_segments = token_segments[token_ids]
    gt_segments = token_segments[target]
    pred_traj = decode_to_trajectory_torch(pred_segments)
    gt_traj = decode_to_trajectory_torch(gt_segments)
    dist = torch.linalg.norm(pred_traj[..., :2] - gt_traj[..., :2], dim=-1)
    return dist.mean().detach(), dist[:, -1].mean().detach()


def build_soft_label_neighbors(token_segments, topk, sigma):
    if topk <= 1 or sigma <= 0:
        return None, None

    topk = min(int(topk), token_segments.shape[0])
    dist = torch.cdist(token_segments, token_segments)       # (V, V)
    nn_dist, nn_ids = dist.topk(topk, largest=False, dim=-1)
    probs = torch.softmax(-(nn_dist ** 2) / (2 * sigma * sigma), dim=-1)
    return nn_ids.detach(), probs.detach()


def soft_label_token_loss(logits, target, neighbor_ids, neighbor_probs):
    if neighbor_ids is None or neighbor_probs is None:
        return logits.new_zeros(())

    log_probs = F.log_softmax(logits, dim=-1)
    ids = neighbor_ids[target]                               # (B, K, T)
    probs = neighbor_probs[target]                           # (B, K, T)
    gathered = log_probs.gather(-1, ids)
    return -(probs * gathered).sum(-1).mean()


def setup_distributed(args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 0, 1, args.device

    backend = "nccl" if args.device == "cuda" and torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if args.device == "cuda":
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        device = args.device
    return True, rank, local_rank, world_size, device


def cleanup_distributed(is_ddp):
    if is_ddp:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default="./runs/default")
    p.add_argument("--hidden_dim", type=int, default=192)
    p.add_argument("--num_heads", type=int, default=6)
    p.add_argument("--encoder_depth", type=int, default=3)
    p.add_argument("--num_attn_layers", type=int, default=2)
    p.add_argument("--head_type", choices=["mlp", "seq"], default="mlp")
    p.add_argument("--future_layers", type=int, default=2,
                   help="Number of future-token self-attention layers for --head_type seq.")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--class_balance_beta", type=float, default=0.0,
                   help="Effective-number class balance beta; 0 disables.")
    p.add_argument("--class_weight_max", type=float, default=5.0,
                   help="Clamp rare-token class weights before renormalizing.")
    p.add_argument("--focal_gamma", type=float, default=0.0,
                   help="Focal loss gamma; 0 keeps plain CE.")
    p.add_argument("--tokenizer_ckpt", default=None,
                   help="Tokenizer checkpoint required when trajectory loss is enabled.")
    p.add_argument("--traj_loss_weight", type=float, default=0.0,
                   help="Weight for differentiable decoded trajectory ADE loss.")
    p.add_argument("--fde_loss_weight", type=float, default=0.0,
                   help="Weight for differentiable decoded final displacement loss.")
    p.add_argument("--soft_label_topk", type=int, default=0,
                   help="Use tokenizer-neighbor soft labels with this top-k; 0 disables.")
    p.add_argument("--soft_label_sigma", type=float, default=0.02,
                   help="RBF sigma in segment space for tokenizer-neighbor soft labels.")
    p.add_argument("--soft_label_weight", type=float, default=0.0,
                   help="Blend weight: token_loss=(1-w)*hard+w*soft.")
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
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
        with open(out / "args.json", "w") as f:
            json.dump(run_args, f, indent=2)
    if is_ddp:
        dist.barrier()

    # ---- load cache ----
    if is_main:
        print(f"[dist] ddp={is_ddp} world_size={world_size} device={device}")
        print(f"[load] {args.cache}")
    d = np.load(args.cache)
    states     = d["states"].astype(np.float32)              # (M, 10)
    nbrs       = d["nbrs"].astype(np.float32)                # (M, 32, 21, 11)
    static     = d["static"].astype(np.float32)              # (M, 5, 10)
    lanes      = d["lanes"].astype(np.float32)               # (M, 70, 20, 12)
    lsl        = d["lanes_speed_limit"].astype(np.float32)   # (M, 70, 1)
    lhsl       = d["lanes_has_speed_limit"].astype(np.bool_) # (M, 70, 1)
    route      = d["route"].astype(np.float32)               # (M, 25, 20, 12)
    route_valid = d["route_valid"].astype(np.float32)        # (M, 25)
    tokens     = d["tokens"].astype(np.int64)                # (M, 16)
    vocab_size = int(d["vocab_size"])
    M = len(states)
    if is_main:
        print(f"[data] M={M}, vocab={vocab_size}, lanes={lanes.shape}")

    # ---- split ----
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(M)
    n_val = int(M * args.val_ratio)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    class_weights_np = build_class_weights(
        tokens[train_idx], vocab_size,
        args.class_balance_beta, args.class_weight_max)
    if class_weights_np is None:
        class_weights = None
        if is_main and args.focal_gamma > 0:
            print(f"[loss] focal CE gamma={args.focal_gamma}")
        elif is_main:
            print("[loss] plain cross entropy")
    else:
        class_weights = torch.from_numpy(class_weights_np).float().to(device)
        seen = class_weights_np[class_weights_np > 0]
        if is_main:
            print("[loss] class-balanced token loss "
                  f"beta={args.class_balance_beta} gamma={args.focal_gamma} "
                  f"weight_min={seen.min():.3f} weight_med={np.median(seen):.3f} "
                  f"weight_max={seen.max():.3f}")

    use_traj_loss = args.traj_loss_weight > 0 or args.fde_loss_weight > 0
    use_soft_labels = args.soft_label_topk > 1 and args.soft_label_weight > 0
    if (use_traj_loss or use_soft_labels) and args.tokenizer_ckpt is None:
        raise SystemExit("--tokenizer_ckpt is required for trajectory loss or soft labels")
    token_segments = None
    soft_neighbor_ids, soft_neighbor_probs = None, None
    if args.tokenizer_ckpt is not None:
        token_segments = load_token_segments(args.tokenizer_ckpt, device)
        if token_segments.shape[0] != vocab_size:
            raise SystemExit(
                f"tokenizer vocab ({token_segments.shape[0]}) != cache vocab ({vocab_size})")
        if is_main and not (use_traj_loss or use_soft_labels):
            print(f"[metrics] argmax decoded ADE/FDE enabled token_segments={tuple(token_segments.shape)}")
    if use_soft_labels:
        soft_neighbor_ids, soft_neighbor_probs = build_soft_label_neighbors(
            token_segments, args.soft_label_topk, args.soft_label_sigma)
        if is_main:
            print("[loss] tokenizer soft labels "
                  f"topk={args.soft_label_topk} sigma={args.soft_label_sigma} "
                  f"weight={args.soft_label_weight}")
    if use_traj_loss:
        if is_main:
            print("[loss] trajectory aux "
                  f"ade_w={args.traj_loss_weight} fde_w={args.fde_loss_weight} "
                  f"token_segments={tuple(token_segments.shape)}")

    train_ds = FullSceneDataset(train_idx, states, nbrs, static, lanes, lsl, lhsl,
                                 route, route_valid, tokens)
    val_ds   = FullSceneDataset(val_idx,   states, nbrs, static, lanes, lsl, lhsl,
                                 route, route_valid, tokens)

    train_sampler = DistributedSampler(
        train_ds, num_replicas=world_size, rank=rank,
        shuffle=True, drop_last=True) if is_ddp else None
    train_dl = DataLoader(train_ds, batch_size=args.batch_size,
                           shuffle=(train_sampler is None),
                           sampler=train_sampler,
                           num_workers=args.num_workers, drop_last=True,
                           pin_memory=True)
    val_dl = None
    if is_main:
        val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    # ---- model ----
    cfg = EncoderConfig(
        hidden_dim=args.hidden_dim,
        agent_num=nbrs.shape[1],
        static_objects_num=static.shape[1],
        static_objects_state_dim=static.shape[-1],
        lane_num=lanes.shape[1],
        lane_len=lanes.shape[2],
        time_len=nbrs.shape[2],
        encoder_drop_path_rate=args.dropout, encoder_depth=args.encoder_depth,
        num_heads=args.num_heads, device=device,
    )
    model = DPTokenHeadModel(
        cfg=cfg, state_dim=states.shape[1], lane_f=lanes.shape[-1],
        k_tokens=tokens.shape[1], vocab_size=vocab_size,
        num_attn_layers=args.num_attn_layers,
        head_type=args.head_type,
        future_layers=args.future_layers,
        dropout=args.dropout,
    ).to(device)
    n_param = sum(p.numel() for p in model.parameters()) / 1e6
    if is_main:
        print(f"[model] DPTokenHead  params={n_param:.2f}M")

    # input stats
    sample_n = min(8000, len(train_idx))
    sub = train_idx[:sample_n]
    model.fit_input_stats(
        torch.from_numpy(states[sub]).float().to(device),
        torch.from_numpy(route[sub]).float().to(device),
        torch.from_numpy(route_valid[sub]).float().to(device),
    )
    if is_ddp:
        ddp_kwargs = {}
        if args.device == "cuda":
            ddp_kwargs["device_ids"] = [local_rank]
            ddp_kwargs["output_device"] = local_rank
        model = DDP(model, **ddp_kwargs)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    log_f = open(out / "log.txt", "w", encoding="utf-8") if is_main else None
    def log(s):
        if is_main:
            print(s); log_f.write(s + "\n"); log_f.flush()
    log(f"args: {vars(args)}")

    best_val = float("inf")
    for ep in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(ep)
        model.train()
        t0 = time.time()
        tot_loss, tot_token_loss, tot_ade, tot_fde, tot_acc, n = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        for batch in train_dl:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            target = batch.pop("tokens")
            logits = model(batch)                          # (B, K, V)
            hard_token_loss = weighted_focal_token_loss(
                logits, target, class_weights, args.focal_gamma)
            soft_token_loss = soft_label_token_loss(
                logits, target, soft_neighbor_ids, soft_neighbor_probs)
            if use_soft_labels:
                w = args.soft_label_weight
                token_loss = (1.0 - w) * hard_token_loss + w * soft_token_loss
            else:
                token_loss = hard_token_loss
            traj_loss, ade_loss, fde_loss = trajectory_aux_loss(
                logits, target, token_segments,
                args.traj_loss_weight, args.fde_loss_weight)
            argmax_ade, argmax_fde = decoded_token_metrics(
                logits.argmax(-1), target, token_segments)
            loss = token_loss + traj_loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            B = target.size(0)
            tot_loss += loss.item() * B
            tot_token_loss += token_loss.item() * B
            tot_ade += argmax_ade.item() * B
            tot_fde += argmax_fde.item() * B
            tot_acc  += topk_accuracy(logits, target, 1) * B
            n += B
        sched.step()
        train_stats = torch.tensor([tot_loss, tot_token_loss, tot_ade, tot_fde,
                                    tot_acc, n], dtype=torch.float64,
                                   device=device)
        if is_ddp:
            dist.all_reduce(train_stats, op=dist.ReduceOp.SUM)
        train_loss = float(train_stats[0] / train_stats[5])
        train_token_loss = float(train_stats[1] / train_stats[5])
        train_ade = float(train_stats[2] / train_stats[5])
        train_fde = float(train_stats[3] / train_stats[5])
        train_acc = float(train_stats[4] / train_stats[5])

        # val
        if is_main:
            eval_model = model.module if is_ddp else model
            eval_model.eval()
            v_loss, v_token_loss, v_ade, v_fde, v_acc, v_n = 0.0, 0.0, 0.0, 0.0, 0.0, 0
            with torch.no_grad():
                for batch in val_dl:
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    target = batch.pop("tokens")
                    logits = eval_model(batch)
                    hard_token_loss = weighted_focal_token_loss(
                        logits, target, class_weights, args.focal_gamma)
                    soft_token_loss = soft_label_token_loss(
                        logits, target, soft_neighbor_ids, soft_neighbor_probs)
                    if use_soft_labels:
                        w = args.soft_label_weight
                        token_loss = (1.0 - w) * hard_token_loss + w * soft_token_loss
                    else:
                        token_loss = hard_token_loss
                    traj_loss, ade_loss, fde_loss = trajectory_aux_loss(
                        logits, target, token_segments,
                        args.traj_loss_weight, args.fde_loss_weight)
                    argmax_ade, argmax_fde = decoded_token_metrics(
                        logits.argmax(-1), target, token_segments)
                    loss = token_loss + traj_loss
                    B = target.size(0)
                    v_loss += loss.item() * B
                    v_token_loss += token_loss.item() * B
                    v_ade += argmax_ade.item() * B
                    v_fde += argmax_fde.item() * B
                    v_acc  += topk_accuracy(logits, target, 1) * B
                    v_n += B
            val_loss = v_loss / v_n
            val_token_loss = v_token_loss / v_n
            val_ade = v_ade / v_n
            val_fde = v_fde / v_n
            val_acc = v_acc / v_n

            log(f"ep {ep:03d} | train_loss={train_loss:.4f} acc1={train_acc:.3f} | "
                f"train_tok={train_token_loss:.4f} arg_ade={train_ade:.3f} arg_fde={train_fde:.3f} | "
                f"val_loss={val_loss:.4f} acc1={val_acc:.3f} "
                f"val_tok={val_token_loss:.4f} arg_ade={val_ade:.3f} arg_fde={val_fde:.3f} | "
                f"t={time.time()-t0:.1f}s")

            if val_loss < best_val:
                best_val = val_loss
                torch.save({"state_dict": eval_model.state_dict(), "args": vars(args),
                            "vocab_size": vocab_size},
                           out / "best.pt")
        if is_ddp:
            dist.barrier()
    log(f"[done] best_val_loss={best_val:.4f}")
    if log_f is not None:
        log_f.close()
    cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()
