"""
三种 tokenizer 的统一评测：
    seg_mse, seg_mae, ade_m, fde_m, codebook_util, perplexity

ade/fde 通过 rolling 解码到 80 帧轨迹后计算（这是最贴近下游用法的指标）。

python part_a/evaluate.py \
    --cache part_a/cache/ego_50k.npz \
    --ckpt part_a/runs/vqvae_traj_w0.01/best.pt \
    --ckpt part_a/runs/vqvae_traj_w0.5/best.pt \
    --ckpt part_a/runs/vqvae_traj_w1.0/best.pt \
    --ckpt part_a/runs/vqvae_traj_w2.0/best.pt \
    --out part_a/results_optim.txt




"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from models import (KMeansTokenizer, VQVAETokenizer, FSQTokenizer,
                    build_torch_tokenizer)
from segments import K_TOKENS, decode_to_trajectory_batch


# ----------------------------------------------------------------------

def load_torch(ckpt_path: str, device: str) -> torch.nn.Module:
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


def compute_metrics(gt: np.ndarray, pred: np.ndarray,
                    idx: np.ndarray, num_codes: int) -> dict:
    """
    gt, pred : (N, K, 15)
    idx      : (N, K)
    """
    diff = gt - pred
    seg_mse = float((diff ** 2).mean())
    seg_mae = float(np.abs(diff).mean())

    # rolling 解码到 80 帧轨迹
    traj_gt = decode_to_trajectory_batch(gt)             # (N, 80, 3)
    traj_pr = decode_to_trajectory_batch(pred)
    dxy = traj_gt[..., :2] - traj_pr[..., :2]
    dist = np.linalg.norm(dxy, axis=-1)                  # (N, 80)
    ade = float(dist.mean())
    fde = float(dist[:, -1].mean())

    flat = idx.flatten()
    unique, counts = np.unique(flat, return_counts=True)
    util = len(unique) / num_codes
    p = counts / counts.sum()
    perplexity = float(np.exp(-(p * np.log(p + 1e-12)).sum()))

    return {
        "seg_mse": seg_mse,
        "seg_mae": seg_mae,
        "ade_m":   ade,
        "fde_m":   fde,
        "util":    float(util),
        "perplexity": perplexity,
        "used_codes": int(len(unique)),
        "total_codes": int(num_codes),
    }


def format_table(results: dict) -> str:
    cols = ["method", "seg_mse", "seg_mae", "ade_m", "fde_m",
            "util", "perplexity", "used/total"]
    rows = [cols]
    for name, m in results.items():
        rows.append([
            name,
            f"{m['seg_mse']:.5f}",
            f"{m['seg_mae']:.5f}",
            f"{m['ade_m']:.4f}",
            f"{m['fde_m']:.4f}",
            f"{m['util']:.3f}",
            f"{m['perplexity']:.1f}",
            f"{m['used_codes']}/{m['total_codes']}",
        ])
    widths = [max(len(r[i]) for r in rows) for i in range(len(cols))]

    def fmt(r):
        return " | ".join(c.ljust(w) for c, w in zip(r, widths))

    sep = "-+-".join("-" * w for w in widths)
    out = [fmt(rows[0]), sep] + [fmt(r) for r in rows[1:]]
    return "\n".join(out)


# ----------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--ckpt", action="append", default=[],
                   help="torch ckpt path (可重复)")
    p.add_argument("--kmeans", action="append", default=[],
                   help="k-means centroids .npz (可重复)")
    p.add_argument("--out", default="./results.txt")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true",
                   help="加上这个 flag 才会重写整个 results 文件；"
                        "默认行为是增量追加（同名条目会被新结果覆盖）")
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    segs = np.load(args.cache)["segments"]            # (N, K, 15)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(segs))
    n_val = int(len(segs) * args.val_ratio)
    val = segs[perm[:n_val]].astype(np.float32)       # (Nv, K, 15)
    val_flat = val.reshape(-1, val.shape[-1])         # (Nv*K, 15)
    print(f"[val] {val.shape}")

    # ---- 增量模式：读取已有结果 ----
    out = Path(args.out)
    json_path = out.with_suffix(".json")
    if args.overwrite or not json_path.exists():
        results = {}
        if args.overwrite:
            print(f"[mode] overwrite: ignoring existing results")
    else:
        with open(json_path, encoding="utf-8") as f:
            results = json.load(f)
        print(f"[mode] append: loaded {len(results)} existing methods "
              f"from {json_path}")

    new_names = []

    # ---- K-means ----
    for k_path in args.kmeans:
        name = "kmeans-" + Path(k_path).stem
        print(f"[eval] {name}")
        tok = KMeansTokenizer.load(k_path)
        recon, idx = tok.encode_decode(val_flat)
        recon = recon.reshape(val.shape).astype(np.float32)
        idx = idx.reshape(val.shape[:2])
        results[name] = compute_metrics(val, recon, idx, tok.num_codes)
        new_names.append(name)

    # ---- torch (VQ-VAE / FSQ / RVQ) ----
    for c in args.ckpt:
        name = Path(c).parent.name
        print(f"[eval] {name}")
        m = load_torch(c, args.device)
        recon, idx = m.encode_decode(val_flat)
        recon = recon.reshape(val.shape).astype(np.float32)
        idx = idx.reshape(val.shape[:2])
        results[name] = compute_metrics(val, recon, idx, m.num_codes)
        new_names.append(name)

    if not results:
        raise SystemExit("no method to evaluate. pass --kmeans or --ckpt.")

    table = format_table(results)
    print("\n" + table)
    out.write_text(table + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[save] {out} (+ .json)")
    print(f"[new]  this run added/updated: {new_names}")
    print(f"[total] {len(results)} methods now in result file")


if __name__ == "__main__":
    main()
