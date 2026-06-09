"""
Task 3 数据集构建：在 Task 2 基础上额外提取 lanes 和 route_lanes。

输入字段：
    ego_current_state       (10,)
    neighbor_agents_past    (32, 21, 11)
    lanes                   (70, 20, 12)
    route_lanes             (25, 20, 12)
    ego_agent_future        (80, 3)  → tokenize 成 (16,)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from tqdm import tqdm

from segments import K_TOKENS, T_FUT, extract_segments
from models import build_torch_tokenizer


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


def extract_one(npz):
    """提取 (ego_state, nbrs, lanes, route, future_traj)。"""
    needed = ["ego_current_state", "neighbor_agents_past",
              "lanes", "route_lanes", "ego_agent_future"]
    if any(k not in npz.files for k in needed):
        return None
    state = npz["ego_current_state"]
    nbrs  = npz["neighbor_agents_past"]
    lanes = npz["lanes"]
    route = npz["route_lanes"]
    fut   = npz["ego_agent_future"]
    if state.shape != (10,):
        return None
    if nbrs.ndim != 3 or lanes.ndim != 3 or route.ndim != 3:
        return None
    if fut.shape[0] < T_FUT or fut.shape[1] < 3:
        return None
    arrs = [state, nbrs, lanes, route, fut]
    if not all(np.isfinite(a).all() for a in arrs):
        return None
    span = np.linalg.norm(fut[-1, :2] - fut[0, :2])
    if span < 1.0:
        return None
    return (state.astype(np.float32),
            nbrs.astype(np.float32),
            lanes.astype(np.float32),
            route.astype(np.float32),
            fut[:T_FUT, :3].astype(np.float32))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz_dir", required=True)
    p.add_argument("--tokenizer_ckpt", required=True)
    p.add_argument("--save", required=True)
    p.add_argument("--max_files", type=int, default=-1)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.npz_dir, "*.npz")))
    if args.max_files > 0:
        files = files[:args.max_files]
    print(f"[scan] {len(files)} files in {args.npz_dir}")

    states, nbrs_l, lanes_l, route_l, futs = [], [], [], [], []
    for f in tqdm(files, desc="extract"):
        try:
            with np.load(f, allow_pickle=False) as d:
                item = extract_one(d)
        except Exception:
            continue
        if item is None:
            continue
        s, n, ln, rt, fut = item
        states.append(s)
        nbrs_l.append(n)
        lanes_l.append(ln)
        route_l.append(rt)
        futs.append(fut)
    if not states:
        raise SystemExit("got 0 valid scenarios")

    # 检查 shape 一致性
    n_shape = nbrs_l[0].shape
    ln_shape = lanes_l[0].shape
    rt_shape = route_l[0].shape
    assert all(n.shape == n_shape for n in nbrs_l), "neighbor shapes differ"
    assert all(l.shape == ln_shape for l in lanes_l), "lane shapes differ"
    assert all(r.shape == rt_shape for r in route_l), "route shapes differ"

    states = np.stack(states, axis=0)
    nbrs   = np.stack(nbrs_l, axis=0)
    lanes  = np.stack(lanes_l, axis=0)
    route  = np.stack(route_l, axis=0)
    futs   = np.stack(futs, axis=0)
    print(f"[extract] {len(states)} scenarios")
    print(f"  states={states.shape}  nbrs={nbrs.shape}")
    print(f"  lanes={lanes.shape}   route={route.shape}")

    # ---- segments & tokens ----
    print("[segments] extracting...")
    segs_list = [extract_segments(fut) for fut in tqdm(futs, desc="seg")]
    segs = np.stack(segs_list, axis=0).astype(np.float32)

    print(f"[tokenize] loading: {args.tokenizer_ckpt}")
    tok = load_tokenizer(args.tokenizer_ckpt, args.device)
    seg_flat = segs.reshape(-1, segs.shape[-1])
    print(f"[tokenize] encoding {len(seg_flat)} segments...")
    _, ids = tok.encode_decode(seg_flat, batch=args.batch_size * 16)
    tokens = ids.reshape(segs.shape[0], K_TOKENS).astype(np.int32)

    # ---- validity masks ----
    # neighbor: 用最后一帧 (x,y) 是否非零
    nbr_valid = (np.abs(nbrs[:, :, -1, :2]).sum(-1) > 1e-3).astype(np.float32)
    # lane: 用最后一个点 (x,y) 是否非零
    lane_valid = (np.abs(lanes[:, :, -1, :2]).sum(-1) > 1e-3).astype(np.float32)
    # route_lane: 同上
    route_valid = (np.abs(route[:, :, -1, :2]).sum(-1) > 1e-3).astype(np.float32)
    print(f"[mask] avg valid: "
          f"nbr={nbr_valid.sum(-1).mean():.1f}/{nbrs.shape[1]}  "
          f"lane={lane_valid.sum(-1).mean():.1f}/{lanes.shape[1]}  "
          f"route={route_valid.sum(-1).mean():.1f}/{route.shape[1]}")

    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(save_path,
             states=states.astype(np.float32),
             nbrs=nbrs.astype(np.float32),
             nbr_valid=nbr_valid,
             lanes=lanes.astype(np.float32),
             lane_valid=lane_valid,
             route=route.astype(np.float32),
             route_valid=route_valid,
             tokens=tokens,
             vocab_size=np.int32(tok.num_codes))
    print(f"[save] {save_path}  size={save_path.stat().st_size/1e9:.2f} GB")
    print(f"[stats] token usage: {len(np.unique(tokens))}/{tok.num_codes} "
          f"({100*len(np.unique(tokens))/tok.num_codes:.1f}%)")


if __name__ == "__main__":
    main()
