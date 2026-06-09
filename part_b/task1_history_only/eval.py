"""
Task 1 详细评测：
    - token 准确率（top-1 / top-5 / top-10）
    - 用预测 token 解码出轨迹，对比 GT 算 ADE / FDE
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from model import ForecasterMLP
from segments import K_TOKENS, SEG_DIM, decode_to_trajectory_batch
from models import build_torch_tokenizer


def load_forecaster(ckpt_path, device, state_dim, vocab_size, k_tokens=16):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt["args"]
    model = ForecasterMLP(
        state_dim=state_dim, hidden=a["hidden"],
        k_tokens=k_tokens, vocab_size=vocab_size,
        num_layers=a["num_layers"], dropout=a.get("dropout", 0.0),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def load_tokenizer(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt["args"]
    model = build_torch_tokenizer(
        a["quantizer"],
        in_dim=15, hidden=a["hidden"],
        num_codes=a.get("num_codes", 1024),
        emb_dim=a.get("emb_dim", 64),
        commit_beta=a.get("commit_beta", 0.25),
        levels=tuple(a.get("levels", (8, 8, 5, 5, 5))),
        num_codes_l1=a.get("num_codes_l1", 32),
        num_codes_l2=a.get("num_codes_l2", 256),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def decode_tokens_to_segments(token_ids: torch.Tensor,
                              tokenizer) -> np.ndarray:
    """
    用 tokenizer 的 codebook lookup + decoder 把 token id 还原回 segment。
    token_ids: (N, 16) long
    return: (N, 16, 15) numpy
    """
    # 不同 tokenizer 内部结构不同，统一走"对应 codebook 的反查 + decoder"
    # 简单做法：从 codebook 取 embedding，过 decoder
    # 对 VQ-VAE：quantizer.codebook 是 (num_codes, emb_dim)
    # 对 FSQ：没有显式 codebook，需要走 reverse mapping
    # 这里只支持 VQ-VAE / HR-VQ
    device = token_ids.device
    N, K = token_ids.shape
    flat = token_ids.reshape(-1)
    q = tokenizer.quantizer

    if hasattr(q, "codebook"):                # vanilla VQ-VAE
        z_q = q.codebook[flat]                # (N*K, D)
    elif hasattr(q, "q1") and hasattr(q, "q2"):  # HR-VQ
        idx1 = flat // q.num_codes_l2
        idx2 = flat % q.num_codes_l2
        z_q = q.q1.codebook[idx1] + q.q2.codebook[idx2]
    else:
        raise NotImplementedError("only VQ-VAE / HR-VQ supported for now")

    x_hat_n = tokenizer.decoder(z_q)                    # (N*K, in_dim)
    x_hat = x_hat_n * tokenizer.in_std + tokenizer.in_mean
    return x_hat.reshape(N, K, -1).cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--ckpt", required=True, help="forecaster best.pt")
    p.add_argument("--tokenizer_ckpt", required=True,
                   help="vqvae_traj/best.pt，用于把预测 token 解码回轨迹")
    p.add_argument("--out", default="./eval_results.json")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    # ---- data ----
    d = np.load(args.cache)
    states = d["states"].astype(np.float32)
    tokens = d["tokens"].astype(np.int64)
    vocab_size = int(d["vocab_size"])
    k_tokens = tokens.shape[-1]

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(states))
    n_val = int(len(states) * args.val_ratio)
    val_idx = perm[:n_val]
    val_states = states[val_idx]
    val_tokens = tokens[val_idx]
    print(f"[val] {val_states.shape[0]} scenarios")

    # ---- models ----
    fc = load_forecaster(args.ckpt, args.device,
                         state_dim=states.shape[-1],
                         vocab_size=vocab_size, k_tokens=k_tokens)
    tok = load_tokenizer(args.tokenizer_ckpt, args.device)

    # ---- forward ----
    all_logits, all_pred = [], []
    with torch.no_grad():
        for i in range(0, len(val_states), args.batch_size):
            s = torch.from_numpy(val_states[i:i + args.batch_size]).to(args.device)
            logits = fc(s)                                 # (B, K, V)
            all_logits.append(logits.cpu())
            all_pred.append(logits.argmax(-1).cpu())
    logits = torch.cat(all_logits, dim=0)                  # (N_val, K, V)
    pred = torch.cat(all_pred, dim=0)                       # (N_val, K)
    target = torch.from_numpy(val_tokens)

    # ---- token accuracy ----
    def topk(k):
        tk = logits.topk(k, dim=-1).indices
        return float(((tk == target.unsqueeze(-1)).any(-1).float()).mean())

    acc1 = topk(1)
    acc5 = topk(5)
    acc10 = topk(10)
    acc_per_pos = [float(((pred[:, j] == target[:, j]).float()).mean())
                   for j in range(k_tokens)]
    print(f"\n[token accuracy]")
    print(f"  top-1  = {acc1:.4f}")
    print(f"  top-5  = {acc5:.4f}")
    print(f"  top-10 = {acc10:.4f}")
    print(f"  per-position top-1: {[round(a, 3) for a in acc_per_pos]}")

    # ---- decode 回轨迹算 ADE/FDE ----
    print(f"\n[decode tokens -> trajectory]")
    pred_segs = decode_tokens_to_segments(pred.to(args.device), tok)   # (N, 16, 15)
    gt_segs   = decode_tokens_to_segments(target.to(args.device), tok)  # GT tokens -> GT decoded

    traj_pred = decode_to_trajectory_batch(pred_segs)      # (N, 80, 3)
    traj_gt   = decode_to_trajectory_batch(gt_segs)
    dxy = traj_pred[..., :2] - traj_gt[..., :2]
    dist = np.linalg.norm(dxy, axis=-1)                    # (N, 80)
    ade = float(dist.mean())
    fde = float(dist[:, -1].mean())

    print(f"  ADE = {ade:.4f} m")
    print(f"  FDE = {fde:.4f} m")
    print(f"  注：以上是相对 GT-token-decoded 轨迹的误差，反映"
          f"\"token 预测错"
          f"\"带来的纯增量误差，不含 tokenizer 重构损失。")

    # ---- 保存 ----
    res = {
        "n_val": int(val_states.shape[0]),
        "vocab_size": vocab_size,
        "token_acc_top1": acc1,
        "token_acc_top5": acc5,
        "token_acc_top10": acc10,
        "token_acc_per_position": acc_per_pos,
        "ade_m": ade,
        "fde_m": fde,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n[save] {out_path}")


if __name__ == "__main__":
    main()
