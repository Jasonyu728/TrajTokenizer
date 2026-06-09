"""
Task 4 评测：开环 token 准确率 + greedy decode 后的 ADE/FDE。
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
from torch.utils.data import DataLoader

from part_b.task4_dp_encoder.model import DPTokenHeadModel, EncoderConfig
from part_b.task4_dp_encoder.train import FullSceneDataset
from models import build_torch_tokenizer
from segments import decode_to_trajectory_batch, K_TOKENS, STEP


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


def load_forecaster(ckpt_path: str, device: str, ref_cache: dict):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt["args"]
    cfg = EncoderConfig(
        hidden_dim=a["hidden_dim"],
        agent_num=ref_cache["nbrs"].shape[1],
        static_objects_num=ref_cache["static"].shape[1],
        static_objects_state_dim=ref_cache["static"].shape[-1],
        lane_num=ref_cache["lanes"].shape[1],
        lane_len=ref_cache["lanes"].shape[2],
        time_len=ref_cache["nbrs"].shape[2],
        encoder_drop_path_rate=a["dropout"], encoder_depth=a["encoder_depth"],
        num_heads=a["num_heads"], device=device,
    )
    model = DPTokenHeadModel(
        cfg=cfg,
        state_dim=ref_cache["states"].shape[1],
        lane_f=ref_cache["lanes"].shape[-1],
        k_tokens=ref_cache["tokens"].shape[1],
        vocab_size=ckpt["vocab_size"],
        num_attn_layers=a["num_attn_layers"],
        head_type=a.get("head_type", "mlp"),
        future_layers=a.get("future_layers", 2),
        dropout=a["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tokenizer_ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    d = np.load(args.cache)
    cache = {k: d[k] for k in d.files}
    M = len(cache["states"])
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(M)
    n_val = int(M * args.val_ratio)
    val_idx = perm[:n_val]
    print(f"[val] {n_val} scenarios")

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
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = load_forecaster(args.ckpt, args.device, {
        "nbrs": cache["nbrs"], "static": cache["static"], "lanes": cache["lanes"],
        "states": cache["states"], "tokens": cache["tokens"],
    })
    tok = load_tokenizer(args.tokenizer_ckpt, args.device)

    # 收集预测和 GT
    all_pred, all_gt = [], []
    with torch.no_grad():
        for batch in dl:
            batch = {k: v.to(args.device, non_blocking=True) for k, v in batch.items()}
            target = batch.pop("tokens")
            logits = model(batch)
            pred = logits.argmax(-1)
            all_pred.append(pred.cpu().numpy())
            all_gt.append(target.cpu().numpy())
    pred = np.concatenate(all_pred, axis=0)            # (N, 16)
    gt   = np.concatenate(all_gt, axis=0)              # (N, 16)

    # token accuracy
    top1 = float((pred == gt).mean())
    per_pos = (pred == gt).mean(axis=0).tolist()

    # top-5 / top-10 需重新做 forward（lazy: 这里只算 top-1）
    # 简化版只输出 top-1
    print(f"\n[token accuracy]\n  top-1 = {top1:.4f}")
    print(f"  per-position top-1: {[round(x, 3) for x in per_pos]}")

    # 解码到轨迹算 FDE
    # 用 tokenizer 把每个 token id 还原成 segment，再 rolling decode
    # tokenizer 的 codebook 直接取一下
    with torch.no_grad():
        if hasattr(tok, "quantizer") and hasattr(tok.quantizer, "codebook"):
            # VQ-VAE：直接 lookup codebook
            codebook = tok.quantizer.codebook                  # (V, emb_dim)
            pred_emb = codebook[pred.flatten()]                # (N*16, emb_dim)
            gt_emb   = codebook[gt.flatten()]
            # 通过 decoder 还原成 segment
            pred_seg = tok.decoder(pred_emb).cpu().numpy()
            gt_seg   = tok.decoder(gt_emb).cpu().numpy()
            # 反归一化
            in_std  = tok.in_std.cpu().numpy()
            in_mean = tok.in_mean.cpu().numpy()
            pred_seg = pred_seg * in_std + in_mean
            gt_seg   = gt_seg   * in_std + in_mean
            pred_seg = pred_seg.reshape(pred.shape[0], K_TOKENS, -1)
            gt_seg   = gt_seg.reshape(gt.shape[0], K_TOKENS, -1)
        else:
            raise NotImplementedError("only support VQ-VAE-style tokenizer here")

    pred_traj = decode_to_trajectory_batch(pred_seg)         # (N, 80, 3)
    gt_traj   = decode_to_trajectory_batch(gt_seg)
    dxy = pred_traj[..., :2] - gt_traj[..., :2]
    dist = np.linalg.norm(dxy, axis=-1)
    ade = float(dist.mean())
    fde = float(dist[:, -1].mean())
    print(f"\n  ADE = {ade:.4f} m\n  FDE = {fde:.4f} m")

    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump({
        "n_val": int(n_val),
        "vocab_size": int(cache["vocab_size"]),
        "token_acc_top1": top1,
        "token_acc_per_position": per_pos,
        "ade_m": ade,
        "fde_m": fde,
    }, open(out_path, "w"), indent=2)
    print(f"\n[save] {out_path}")


if __name__ == "__main__":
    main()
