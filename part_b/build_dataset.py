"""
Part B 统一数据构建脚本——所有 Task 共用同一份 cache。

输出 cache 字段：
    states       (M, 10)              ego 当前状态           [Task 1/2/3]
    tokens       (M, 16)              vqvae 编码的未来 token  [Task 1/2/3]
    nbrs         (M, 32, 21, 11)      neighbor 历史 2.1s     [Task 2/3]
    nbr_valid    (M, 32)              neighbor 有效性 mask    [Task 2/3]
    lanes        (M, 70, 20, 12)      附近车道线              [Task 3]
    lane_valid   (M, 70)              lane 有效性 mask        [Task 3]
    route        (M, 25, 20, 12)      ego 应走的路线          [Task 3]
    route_valid  (M, 25)              route 有效性 mask       [Task 3]
    vocab_size                         码本大小

各 Task 的 train.py / eval.py 通过字段名按需读取，不需要的字段会被忽略。
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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
    """从一个 npz 提取所有字段（含 DP encoder 需要的 static_objects / speed_limit）。"""
    needed = ["ego_current_state", "neighbor_agents_past",
              "lanes", "route_lanes", "ego_agent_future",
              "static_objects",
              "lanes_speed_limit", "lanes_has_speed_limit"]
    if any(k not in npz.files for k in needed):
        return None
    state    = npz["ego_current_state"]
    nbrs     = npz["neighbor_agents_past"]
    lanes    = npz["lanes"]
    route    = npz["route_lanes"]
    fut      = npz["ego_agent_future"]
    static   = npz["static_objects"]
    lsl      = npz["lanes_speed_limit"]
    lhsl     = npz["lanes_has_speed_limit"]

    if state.shape != (10,):
        return None
    if nbrs.ndim != 3 or lanes.ndim != 3 or route.ndim != 3:
        return None
    if fut.shape[0] < T_FUT or fut.shape[1] < 3:
        return None
    if not all(np.isfinite(x).all() for x in [state, nbrs, lanes, route, fut, static, lsl]):
        return None
    if np.linalg.norm(fut[-1, :2] - fut[0, :2]) < 1.0:
        return None
    return (state.astype(np.float32),
            nbrs.astype(np.float32),
            lanes.astype(np.float32),
            route.astype(np.float32),
            fut[:T_FUT, :3].astype(np.float32),
            static.astype(np.float32),
            lsl.astype(np.float32),
            lhsl.astype(np.bool_))


def _validity_mask(arr_xyf: np.ndarray) -> np.ndarray:
    """
    arr_xyf: (M, N, P, F)  对每个 N（agent/lane/route 元素）判断是否有效。
    判据：N 维度上至少有一个 point 的 (x, y) 非零。
    返回 (M, N) float32 mask（1=valid, 0=pad）。
    """
    xy = arr_xyf[..., :2]                                   # (M, N, P, 2)
    return (np.abs(xy).sum(axis=(-2, -1)) > 1e-3).astype(np.float32)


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

    # ---- 1. 提取所有字段 ----
    states, nbrs_l, lanes_l, route_l, futs = [], [], [], [], []
    static_l, lsl_l, lhsl_l = [], [], []
    for f in tqdm(files, desc="extract"):
        try:
            with np.load(f, allow_pickle=False) as d:
                item = extract_one(d)
        except Exception:
            continue
        if item is None:
            continue
        s, n, ln, rt, fut, st, sl, hsl = item
        states.append(s)
        nbrs_l.append(n)
        lanes_l.append(ln)
        route_l.append(rt)
        futs.append(fut)
        static_l.append(st)
        lsl_l.append(sl)
        lhsl_l.append(hsl)
    if not states:
        raise SystemExit("got 0 valid scenarios")

    # shape 一致性检查
    for name, arr_list in [("nbrs", nbrs_l), ("lanes", lanes_l),
                           ("route", route_l), ("static", static_l)]:
        shapes = set(a.shape for a in arr_list)
        if len(shapes) > 1:
            raise SystemExit(f"{name} shapes differ: {shapes}")

    states = np.stack(states,   axis=0)      # (M, 10)
    nbrs   = np.stack(nbrs_l,   axis=0)      # (M, 32, 21, 11)
    lanes  = np.stack(lanes_l,  axis=0)      # (M, 70, 20, 12)
    route  = np.stack(route_l,  axis=0)      # (M, 25, 20, 12)
    futs   = np.stack(futs,     axis=0)      # (M, 80, 3)
    static = np.stack(static_l, axis=0)      # (M, 5, 10)
    lsl    = np.stack(lsl_l,    axis=0)      # (M, 70, 1)
    lhsl   = np.stack(lhsl_l,   axis=0)      # (M, 70, 1) bool
    print(f"[extract] M={len(states)}")
    print(f"  nbrs ={nbrs.shape}  lanes={lanes.shape}  route={route.shape}")
    print(f"  static={static.shape}  lsl={lsl.shape}  lhsl={lhsl.shape}")

    # ---- 2. trajectory -> segments ----
    print("[segments] extracting...")
    segs = np.stack([extract_segments(fut) for fut in tqdm(futs, desc="seg")],
                    axis=0).astype(np.float32)            # (M, 16, 15)

    # ---- 3. segments -> tokens via vqvae ----
    print(f"[tokenize] loading: {args.tokenizer_ckpt}")
    tok = load_tokenizer(args.tokenizer_ckpt, args.device)
    seg_flat = segs.reshape(-1, segs.shape[-1])
    print(f"[tokenize] encoding {len(seg_flat)} segments...")
    _, ids = tok.encode_decode(seg_flat, batch=args.batch_size * 16)
    tokens = ids.reshape(segs.shape[0], K_TOKENS).astype(np.int32)

    # ---- 4. 有效性 mask ----
    # nbr 用 last frame 的 (x,y) 判（沿用 Task 2 的做法）
    nbr_last = nbrs[:, :, -1, :2]
    nbr_valid = (np.abs(nbr_last).sum(-1) > 1e-3).astype(np.float32)
    # lane / route 用所有 point 的 (x,y) 是否全 0 判
    lane_valid  = _validity_mask(lanes)
    route_valid = _validity_mask(route)
    print(f"[mask] nbr  avg valid: {nbr_valid.sum(-1).mean():.1f}/{nbrs.shape[1]}")
    print(f"[mask] lane avg valid: {lane_valid.sum(-1).mean():.1f}/{lanes.shape[1]}")
    print(f"[mask] route avg valid: {route_valid.sum(-1).mean():.1f}/{route.shape[1]}")

    # ---- 5. 保存 ----
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(save_path,
             states=states,
             nbrs=nbrs,
             nbr_valid=nbr_valid,
             lanes=lanes,
             lane_valid=lane_valid,
             route=route,
             route_valid=route_valid,
             static=static,
             lanes_speed_limit=lsl,
             lanes_has_speed_limit=lhsl,
             tokens=tokens,
             vocab_size=np.int32(tok.num_codes))
    size_mb = save_path.stat().st_size / 1e6
    print(f"[save] {save_path}  ({size_mb:.0f} MB)")
    print(f"[stats] token usage: {len(np.unique(tokens))}/{tok.num_codes} "
          f"({100 * len(np.unique(tokens)) / tok.num_codes:.1f}%)")


if __name__ == "__main__":
    main()
