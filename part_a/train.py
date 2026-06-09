"""
训练 VQ-VAE 或 FSQ。

Loss = SmoothL1(x_hat, x) + commit_loss   (FSQ 的 commit_loss = 0)

python train.py \
    --cache ./cache/ego_50k.npz \
    --quantizer vqvae --num_codes 1024 --emb_dim 64 \
    --epochs 50 --batch_size 256 \
    --out ./runs/vqvae_traj
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models import build_torch_tokenizer
from segments import decode_to_trajectory_torch


class TrajectoryDataset(Dataset):
    """保留 (N, K, D) 的 trajectory 结构，每个 item 是 (K, D)。

    保留结构是为了支持轨迹级 loss：训练时需要把 16 个 segment 拼起来 rolling decode。
    模型 forward 仍在展平后的 (B*K, D) 上做，等价于原 FlatSegmentDataset。
    """

    def __init__(self, arr: np.ndarray):
        self.x = arr.astype(np.float32)   # (N, K, D)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx]                # (K, D)


def parse_levels(s: str):
    return tuple(int(v) for v in s.split(","))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default="./runs/default")
    p.add_argument("--quantizer", choices=["vqvae", "fsq", "rvq"], required=True)
    # VQ-VAE
    p.add_argument("--num_codes", type=int, default=1024)
    p.add_argument("--emb_dim", type=int, default=64)
    p.add_argument("--commit_beta", type=float, default=0.25)
    # FSQ
    p.add_argument("--levels", type=parse_levels, default=(8, 8, 5, 5, 5))
    # HR-VQ
    p.add_argument("--num_codes_l1", type=int, default=32,
                   help="L1 (粗) 码本大小")
    p.add_argument("--num_codes_l2", type=int, default=256,
                   help="L2 (细) 码本大小")
    # 共用
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=256,
                   help="trajectory 数（不是 segment 数）。256 traj × 16 seg = 4096 段")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=2)
    # 轨迹级 loss
    p.add_argument("--traj_loss_weight", type=float, default=0.0,
                   help="rolling decoded (x,y) 的 SmoothL1 权重，0 = 关闭")
    p.add_argument("--heading_loss_weight", type=float, default=0.0,
                   help="rolling decoded heading（用 cos/sin 表示）的 SmoothL1 权重，"
                        "相对 xy 分量。仅当 traj_loss_weight>0 时生效。0=不加 heading loss")
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "args.json", "w") as f:
        json.dump({k: (list(v) if isinstance(v, tuple) else v)
                   for k, v in vars(args).items()}, f, indent=2)

    # ---- data ----
    print(f"[load] {args.cache}")
    segs = np.load(args.cache)["segments"]               # (N, K, 15)
    print(f"[data] shape={segs.shape}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(segs))
    n_val = int(len(segs) * args.val_ratio)
    val_arr   = segs[perm[:n_val]]
    train_arr = segs[perm[n_val:]]

    train_dl = DataLoader(TrajectoryDataset(train_arr),
                          batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, drop_last=True,
                          pin_memory=True)
    val_dl = DataLoader(TrajectoryDataset(val_arr),
                        batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)

    # ---- model ----
    model = build_torch_tokenizer(
        args.quantizer,
        in_dim=15, hidden=args.hidden,
        num_codes=args.num_codes, emb_dim=args.emb_dim,
        commit_beta=args.commit_beta,
        levels=args.levels,
        num_codes_l1=args.num_codes_l1,
        num_codes_l2=args.num_codes_l2,
    ).to(args.device)
    print(f"[model] {args.quantizer}  num_codes={model.num_codes}  "
          f"params={sum(p.numel() for p in model.parameters())/1e3:.1f}K")

    # 用训练集估计输入 mean/std，写入模型 buffer（推理时也用同一份）
    sample_x = torch.from_numpy(
        train_arr.reshape(-1, train_arr.shape[-1])[:200_000]
    ).float().to(args.device)
    if hasattr(model, "fit_input_stats"):
        model.fit_input_stats(sample_x)
        print(f"[stats] in_mean={model.in_mean.cpu().numpy().round(3)}")
        print(f"[stats] in_std ={model.in_std.cpu().numpy().round(3)}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    log_path = out / "log.txt"
    log_f = open(log_path, "w", encoding="utf-8")

    def log(s: str):
        print(s)
        log_f.write(s + "\n")
        log_f.flush()

    log(f"args: {vars(args)}")
    best_val = float("inf")

    tlw = args.traj_loss_weight    # 简写
    hlw = args.heading_loss_weight

    for ep in range(args.epochs):
        # ---- train ----
        model.train()
        t0 = time.time()
        tot_rec, tot_q, tot_traj, n = 0.0, 0.0, 0.0, 0
        for x_traj in train_dl:
            x_traj = x_traj.to(args.device, non_blocking=True)   # (B, K, D)
            B, K, D = x_traj.shape
            x_flat = x_traj.reshape(B * K, D)                    # (B*K, D)

            x_hat_flat, _, q_loss = model(x_flat)
            x_hat_traj = x_hat_flat.reshape(B, K, D)

            rec = F.smooth_l1_loss(x_hat_flat, x_flat)
            traj_loss = x_traj.new_zeros(())
            if tlw > 0:
                pred_xyh = decode_to_trajectory_torch(x_hat_traj)  # (B, K*5, 3)
                gt_xyh   = decode_to_trajectory_torch(x_traj)
                xy_loss = F.smooth_l1_loss(pred_xyh[..., :2], gt_xyh[..., :2])
                if hlw > 0:
                    # heading 用 cos/sin 表示，避开 ±π 绕环不连续
                    pred_cs = torch.stack(
                        [torch.cos(pred_xyh[..., 2]),
                         torch.sin(pred_xyh[..., 2])], dim=-1)
                    gt_cs = torch.stack(
                        [torch.cos(gt_xyh[..., 2]),
                         torch.sin(gt_xyh[..., 2])], dim=-1)
                    h_loss = F.smooth_l1_loss(pred_cs, gt_cs)
                    traj_loss = xy_loss + hlw * h_loss
                else:
                    traj_loss = xy_loss

            loss = rec + q_loss + tlw * traj_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            tot_rec += rec.item() * B
            tot_q += float(q_loss) * B
            tot_traj += float(traj_loss) * B
            n += B
        sched.step()
        train_rec  = tot_rec / n
        train_q    = tot_q / n
        train_traj = tot_traj / n

        # ---- val ----
        model.eval()
        v_rec_sum, v_traj_sum, v_n, used = 0.0, 0.0, 0, set()
        with torch.no_grad():
            for x_traj in val_dl:
                x_traj = x_traj.to(args.device, non_blocking=True)
                B, K, D = x_traj.shape
                x_flat = x_traj.reshape(B * K, D)
                x_hat_flat, idx, _ = model(x_flat)
                x_hat_traj = x_hat_flat.reshape(B, K, D)

                v_rec_sum += F.smooth_l1_loss(x_hat_flat, x_flat,
                                              reduction="sum").item() / D
                if tlw > 0:
                    pred_xyh = decode_to_trajectory_torch(x_hat_traj)
                    gt_xyh   = decode_to_trajectory_torch(x_traj)
                    # val 只统计 xy 部分，方便和老 log 对齐
                    v_traj_sum += F.smooth_l1_loss(
                        pred_xyh[..., :2], gt_xyh[..., :2],
                        reduction="sum").item() / pred_xyh.shape[1] / 2
                v_n += B * K
                used.update(idx.cpu().numpy().tolist())
        val_rec  = v_rec_sum / v_n
        val_traj = v_traj_sum / max(v_n // K, 1) if tlw > 0 else 0.0
        util = len(used) / model.num_codes

        log(f"ep {ep:03d} | train_rec={train_rec:.5f} q={train_q:.5f} "
            f"traj={train_traj:.5f} | val_rec={val_rec:.5f} val_traj={val_traj:.4f} "
            f"util={util:.3f} | t={time.time() - t0:.1f}s")

        if val_rec < best_val:
            best_val = val_rec
            torch.save({"state_dict": model.state_dict(),
                        "args": vars(args)}, out / "best.pt")

    log(f"[done] best_val={best_val:.5f}")
    log_f.close()


if __name__ == "__main__":
    main()
