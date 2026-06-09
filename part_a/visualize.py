"""
两张图：
    usage.png             ：码字使用频率（排序后的对数直方图）
    token_semantics.png   ：把 segment 投到 (Σdx, Σdy) 平面，按 token id 染色
                            —— 看 token 是否聚出"加速/减速/变道"等语义。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from part_a.evaluate import load_torch
from models import KMeansTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--ckpt", default=None, help="torch ckpt path")
    p.add_argument("--kmeans", default=None, help="kmeans .npz")
    p.add_argument("--out_dir", default="./viz")
    p.add_argument("--n_samples", type=int, default=50_000)
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if not (args.ckpt or args.kmeans):
        raise SystemExit("pass --ckpt or --kmeans")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 取 segment 样本 ----
    segs = np.load(args.cache)["segments"]
    flat = segs.reshape(-1, segs.shape[-1]).astype(np.float32)
    rng = np.random.default_rng(0)
    n = min(args.n_samples, len(flat))
    take = rng.choice(len(flat), n, replace=False)
    x = flat[take]

    # ---- encode ----
    if args.ckpt:
        m = load_torch(args.ckpt, args.device)
        _, idx = m.encode_decode(x)
        num_codes = m.num_codes
        tag = Path(args.ckpt).parent.name
    else:
        tok = KMeansTokenizer.load(args.kmeans)
        _, idx = tok.encode_decode(x)
        num_codes = tok.num_codes
        tag = Path(args.kmeans).stem

    # ---- 图 1：码字使用频率 ----
    counts = np.bincount(idx, minlength=num_codes)
    plt.figure(figsize=(10, 4))
    plt.bar(np.arange(num_codes), np.sort(counts)[::-1])
    plt.yscale("log")
    plt.xlabel("code id (sorted by count)")
    plt.ylabel("count (log scale)")
    plt.title(f"[{tag}] codebook usage  "
              f"(used {(counts > 0).sum()}/{num_codes})")
    plt.tight_layout()
    plt.savefig(out_dir / "usage.png", dpi=150)
    plt.close()

    # ---- 图 2：token 语义散点 ----
    # segment shape: (15,) = 5 frames × (dx, dy, dh)
    seg2d = x.reshape(-1, 5, 3)
    total_dx = seg2d[:, :, 0].sum(-1)                  # 0.5s 内总前向位移 (m)
    total_dy = seg2d[:, :, 1].sum(-1)                  # 0.5s 内总横向位移 (m)

    # ---- 图 2a：top-20 高频 token（看主流模式）----
    top = np.argsort(counts)[::-1][:20]
    mask = np.isin(idx, top)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(total_dx[mask], total_dy[mask],
               c=idx[mask], s=3, cmap="tab20", alpha=0.6)
    ax.set_xlabel("Σ dx in 0.5s (m)")
    ax.set_ylabel("Σ dy in 0.5s (m)")
    ax.set_title(f"[{tag}] top-20 token semantics (longitudinal motion)")
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    plt.tight_layout()
    plt.savefig(out_dir / "token_semantics_top20.png", dpi=150)
    plt.close()

    # ---- 图 2b：全部码字（看是否有侧向 token）----
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(total_dx, total_dy, c=idx, s=1, cmap="hsv", alpha=0.4)
    ax.set_xlabel("Σ dx in 0.5s (m)")
    ax.set_ylabel("Σ dy in 0.5s (m)")
    ax.set_title(f"[{tag}] all-token semantics  "
                 f"(dx range: [{total_dx.min():.1f}, {total_dx.max():.1f}], "
                 f"dy range: [{total_dy.min():.2f}, {total_dy.max():.2f}])")
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    plt.tight_layout()
    plt.savefig(out_dir / "token_semantics_all.png", dpi=150)
    plt.close()

    # ---- 图 2c：放大 y 轴（看侧向细节）----
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(total_dx, total_dy, c=idx, s=2, cmap="hsv", alpha=0.5)
    ax.set_xlabel("Σ dx in 0.5s (m)")
    ax.set_ylabel("Σ dy in 0.5s (m)  [zoomed]")
    ax.set_ylim(-0.3, 0.3)
    ax.set_title(f"[{tag}] lateral motion (y-axis zoomed)")
    ax.axhline(0, color="gray", lw=0.5)
    plt.tight_layout()
    plt.savefig(out_dir / "token_semantics_lateral.png", dpi=150)
    plt.close()

    print(f"[save] {out_dir}/usage.png, {out_dir}/token_semantics.png")


if __name__ == "__main__":
    main()
