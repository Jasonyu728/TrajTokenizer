"""
Task 2 训练：ego state + neighbor history → 16 个 future token logits。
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import NeighborForecaster


class TaskDataset(Dataset):
    def __init__(self, states, nbrs, nbr_valid, tokens):
        self.states = states.astype(np.float32)
        self.nbrs = nbrs.astype(np.float32)
        self.nbr_valid = nbr_valid.astype(np.float32)
        self.tokens = tokens.astype(np.int64)

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        return (self.states[idx], self.nbrs[idx],
                self.nbr_valid[idx], self.tokens[idx])


def topk_accuracy(logits, target, k=1):
    topk = logits.topk(k, dim=-1).indices
    correct = (topk == target.unsqueeze(-1)).any(-1).float()
    return float(correct.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default="./runs/default")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # ---- data ----
    d = np.load(args.cache)
    states    = d["states"]                # (M, 10)
    nbrs      = d["nbrs"]                  # (M, 32, 21, 11)
    nbr_valid = d["nbr_valid"]             # (M, 32)
    tokens    = d["tokens"]                # (M, 16)
    vocab_size = int(d["vocab_size"])
    state_dim = states.shape[-1]
    M, nbr_max, nbr_t, nbr_f = nbrs.shape
    k_tokens = tokens.shape[-1]
    print(f"[data] states={states.shape} nbrs={nbrs.shape} "
          f"tokens={tokens.shape} vocab={vocab_size}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(states))
    n_val = int(len(states) * args.val_ratio)
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    train_dl = DataLoader(
        TaskDataset(states[tr_idx], nbrs[tr_idx],
                    nbr_valid[tr_idx], tokens[tr_idx]),
        batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True, pin_memory=True)
    val_dl = DataLoader(
        TaskDataset(states[val_idx], nbrs[val_idx],
                    nbr_valid[val_idx], tokens[val_idx]),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers)

    # ---- model ----
    model = NeighborForecaster(
        state_dim=state_dim,
        nbr_max=nbr_max, nbr_t=nbr_t, nbr_f=nbr_f,
        hidden=args.hidden,
        k_tokens=k_tokens, vocab_size=vocab_size,
        dropout=args.dropout,
    ).to(args.device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"[model] NeighborForecaster  params={n_param/1e6:.2f}M")

    # 用训练集 fit 输入 mean/std
    model.fit_input_stats(
        torch.from_numpy(states[tr_idx]).float().to(args.device),
        torch.from_numpy(nbrs[tr_idx]).float().to(args.device),
        torch.from_numpy(nbr_valid[tr_idx]).float().to(args.device),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    log_path = out / "log.txt"
    log_f = open(log_path, "w", encoding="utf-8")

    def log(s):
        print(s)
        log_f.write(s + "\n"); log_f.flush()

    log(f"args: {vars(args)}")
    best_val = float("inf")

    for ep in range(args.epochs):
        # ---- train ----
        model.train()
        t0 = time.time()
        tot_loss, tot_acc1, n = 0.0, 0.0, 0
        for state, nb, nv, target in train_dl:
            state = state.to(args.device, non_blocking=True)
            nb    = nb.to(args.device, non_blocking=True)
            nv    = nv.to(args.device, non_blocking=True)
            target = target.to(args.device, non_blocking=True)
            logits = model(state, nb, nv)
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size), target.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            B = state.size(0)
            tot_loss += loss.item() * B
            tot_acc1 += topk_accuracy(logits, target, k=1) * B
            n += B
        sched.step()
        train_loss = tot_loss / n
        train_acc1 = tot_acc1 / n

        # ---- val ----
        model.eval()
        v_loss, v_acc1, v_acc5, v_n = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for state, nb, nv, target in val_dl:
                state = state.to(args.device, non_blocking=True)
                nb    = nb.to(args.device, non_blocking=True)
                nv    = nv.to(args.device, non_blocking=True)
                target = target.to(args.device, non_blocking=True)
                logits = model(state, nb, nv)
                v_loss += F.cross_entropy(
                    logits.reshape(-1, vocab_size),
                    target.reshape(-1), reduction="sum").item() / k_tokens
                v_acc1 += topk_accuracy(logits, target, k=1) * state.size(0)
                v_acc5 += topk_accuracy(logits, target, k=5) * state.size(0)
                v_n += state.size(0)
        val_loss = v_loss / v_n
        val_acc1 = v_acc1 / v_n
        val_acc5 = v_acc5 / v_n

        log(f"ep {ep:03d} | train_ce={train_loss:.4f} acc1={train_acc1:.3f} "
            f"| val_ce={val_loss:.4f} acc1={val_acc1:.3f} acc5={val_acc5:.3f} "
            f"| t={time.time() - t0:.1f}s")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"state_dict": model.state_dict(),
                        "args": vars(args)}, out / "best.pt")

    log(f"[done] best_val_ce={best_val:.4f}")
    log_f.close()


if __name__ == "__main__":
    main()
