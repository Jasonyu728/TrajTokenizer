"""
拟合 K-means baseline。
不参考任何已有的聚类代码，直接 sklearn.cluster.KMeans 一把梭。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import KMeansTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, help="segments cache .npz")
    p.add_argument("--save", required=True)
    p.add_argument("--num_codes", type=int, default=1024)
    p.add_argument("--max_samples", type=int, default=200_000)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    data = np.load(args.cache)
    segs = data["segments"]                       # (N, K, 15)
    print(f"[load] segments {segs.shape}")

    # 与 train.py 保持一致的训练/验证切分（用同样的 seed/val_ratio）
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(segs))
    n_val = int(len(segs) * args.val_ratio)
    train = segs[perm[n_val:]]                    # 只用训练集 fit
    print(f"[split] train={train.shape[0]}, val={n_val} (val 留给 evaluate.py)")

    print(f"[fit] KMeans k={args.num_codes} on up to {args.max_samples} samples ...")
    tok = KMeansTokenizer.fit(
        train, num_codes=args.num_codes,
        max_samples=args.max_samples, seed=args.seed)

    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    tok.save(args.save)
    print(f"[save] {args.save}  centroids={tok.centroids.shape}")


if __name__ == "__main__":
    main()
