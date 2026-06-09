"""
从 nuPlan 处理后的 .npz 文件批量提取轨迹 segment，存成一个大的 .npz 缓存。

输入字段（任选其一）：
    source = 'ego'  -> 读 ego_agent_future          (80, 3)
    source = 'nbr'  -> 读 neighbor_agents_future    (N, 80, ≥3)

输出：
    cache.npz 里存:
        segments : (M, K_TOKENS, SEG_DIM) float32
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
from tqdm import tqdm

from segments import K_TOKENS, SEG_DIM, T_FUT, extract_segments


def _is_valid_traj(traj: np.ndarray,
                   min_displacement: float = 0.0) -> bool:
    """过滤无效轨迹。
    Args:
        min_displacement: 8 秒位移阈值（米），< 该值的轨迹丢弃。
                          默认 0 仅去除全零 padding；用 1.0 可去掉静止/极慢轨迹。
    """
    if traj.shape[0] < T_FUT:
        return False
    if not np.isfinite(traj).all():
        return False
    span = np.linalg.norm(traj[-1, :2] - traj[0, :2])
    # 全零 padding
    if span < 1e-3 and np.abs(traj[:, :2]).max() < 1e-3:
        return False
    # 静止/慢速过滤
    if span < min_displacement:
        return False
    return True


def extract_from_ego(npz, min_disp: float = 0.0) -> list:
    if "ego_agent_future" not in npz.files:
        return []
    traj = npz["ego_agent_future"]
    if traj.ndim != 2 or traj.shape[1] < 3:
        return []
    if not _is_valid_traj(traj, min_disp):
        return []
    seg = extract_segments(traj[:T_FUT, :3])
    return [seg] if seg.shape[0] == K_TOKENS else []


def extract_from_nbr(npz, min_disp: float = 0.0) -> list:
    if "neighbor_agents_future" not in npz.files:
        return []
    all_traj = npz["neighbor_agents_future"]
    if all_traj.ndim != 3 or all_traj.shape[-1] < 3:
        return []
    out = []
    for i in range(all_traj.shape[0]):
        traj = all_traj[i]
        if not _is_valid_traj(traj, min_disp):
            continue
        seg = extract_segments(traj[:T_FUT, :3])
        if seg.shape[0] == K_TOKENS:
            out.append(seg)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz_dir", required=True)
    p.add_argument("--save", required=True, help=".npz cache output path")
    p.add_argument("--source", choices=["ego", "nbr"], default="ego")
    p.add_argument("--max_files", type=int, default=-1)
    p.add_argument("--pattern", default="*.npz")
    p.add_argument("--min_displacement", type=float, default=0.0,
                   help="8 秒位移小于该值（米）的轨迹丢弃；推荐 1.0 过滤静止")
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.npz_dir, args.pattern)))
    if args.max_files > 0:
        files = files[:args.max_files]
    print(f"[scan] {len(files)} files in {args.npz_dir}")
    if not files:
        raise SystemExit("no npz files found")

    extractor = extract_from_ego if args.source == "ego" else extract_from_nbr
    all_segs = []
    n_fail = 0
    for f in tqdm(files, desc="extract"):
        try:
            with np.load(f, allow_pickle=False) as d:
                segs_list = extractor(d, args.min_displacement)
        except Exception:
            n_fail += 1
            continue
        all_segs.extend(segs_list)

    if not all_segs:
        raise SystemExit("got 0 valid trajectories; check field names / data")

    arr = np.stack(all_segs, axis=0).astype(np.float32)  # (M, K, 15)
    print(f"[done] {arr.shape}, failed files: {n_fail}")

    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(save_path, segments=arr)
    print(f"[save] {save_path}  size={save_path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
