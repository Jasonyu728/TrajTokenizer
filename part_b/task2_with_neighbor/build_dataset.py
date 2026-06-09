"""
Task 2 数据集构建：在 Task 1 基础上额外提取 neighbor_agents_past。

输入字段：
    ego_current_state       (10,)
    neighbor_agents_past    (32, 21, 11)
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
    """提取 (ego_state, nbrs_past, future_traj)。"""
    needed = ["ego_current_state", "neighbor_agents_past", "ego_agent_future"]
    if any(k not in npz.files for k in needed):
        return None
    state = npz["ego_current_state"]
    nbrs = npz["neighbor_agents_past"]
    fut = npz["ego_agent_future"]
    if state.shape != (10,):
        return None
    if nbrs.ndim != 3:
        return None
    if fut.shape[0] < T_FUT or fut.shape[1] < 3:
        return None
    if not (np.isfinite(state).all() and np.isfinite(fut).all()
            and np.isfinite(nbrs).all()):
        return None
    # 过滤几乎不动的轨迹
    span = np.linalg.norm(fut[-1, :2] - fut[0, :2])
    if span < 1.0:
        return None
    return (state.astype(np.float32),
            nbrs.astype(np.float32),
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

    # ---- 1. 提取 (state, nbrs, future) ----
    states, nbrs_list, futs = [], [], []
    for f in tqdm(files, desc="extract"):
        try:
            with np.load(f, allow_pickle=False) as d:
                item = extract_one(d)
        except Exception:
            continue
        if item is None:
            continue
        s, n, fut = item
        states.append(s)
        nbrs_list.append(n)
        futs.append(fut)
    if not states:
        raise SystemExit("got 0 valid scenarios")

    # 统一 neighbor shape：所有 npz 的 (N_max, T, F) 应一致；不一致就截/补
    n_shapes = [n.shape for n in nbrs_list]
    assert all(s == n_shapes[0] for s in n_shapes), \
        f"neighbor shapes differ across files: {set(n_shapes)}"

    states = np.stack(states, axis=0)              # (M, 10)
    nbrs   = np.stack(nbrs_list, axis=0)           # (M, 32, 21, 11)
    futs   = np.stack(futs, axis=0)                # (M, 80, 3)
    print(f"[extract] {len(states)} scenarios   nbrs shape={nbrs.shape}")

    # ---- 2. trajectory -> segments ----
    print("[segments] extracting...")
    segs_list = [extract_segments(fut) for fut in tqdm(futs, desc="seg")]
    segs = np.stack(segs_list, axis=0).astype(np.float32)   # (M, 16, 15)

    # ---- 3. segments -> tokens 用 vqvae ----
    print(f"[tokenize] loading tokenizer: {args.tokenizer_ckpt}")
    tok = load_tokenizer(args.tokenizer_ckpt, args.device)
    seg_flat = segs.reshape(-1, segs.shape[-1])
    print(f"[tokenize] encoding {len(seg_flat)} segments...")
    _, ids = tok.encode_decode(seg_flat, batch=args.batch_size * 16)
    tokens = ids.reshape(segs.shape[0], K_TOKENS).astype(np.int32)

    # ---- 4. neighbor 有效性 mask：用 last 帧 (x,y) 是否非零判断 ----
    nbr_last = nbrs[:, :, -1, :2]                         # (M, 32, 2)
    nbr_valid = (np.abs(nbr_last).sum(-1) > 1e-3).astype(np.float32)
    print(f"[mask] avg valid neighbors per scenario: "
          f"{nbr_valid.sum(-1).mean():.1f}/{nbrs.shape[1]}")

    # ---- 5. 保存 ----
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(save_path,
             states=states.astype(np.float32),
             nbrs=nbrs.astype(np.float32),
             nbr_valid=nbr_valid,
             tokens=tokens,
             vocab_size=np.int32(tok.num_codes))
    print(f"[save] {save_path}")
    print(f"  states={states.shape}  nbrs={nbrs.shape}  "
          f"valid={nbr_valid.shape}  tokens={tokens.shape}")
    print(f"[stats] token usage: {len(np.unique(tokens))}/{tok.num_codes} "
          f"({100 * len(np.unique(tokens)) / tok.num_codes:.1f}%)")


if __name__ == "__main__":
    main()
